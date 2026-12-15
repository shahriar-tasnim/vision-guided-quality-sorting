"""Benchmark Anomalib models on the same canonical images, scored per part like ``evaluate``.

    pip install anomalib            # tested against anomalib 2.9
    python -m learned_inspection.anomalib_benchmark --train ~/li_data/train --test ~/li_data/test \\
           --keys rectangle_h30 --channel rgb --models Patchcore AnomalyDINO Padim --out ~/li_bench

Each model is trained on ``<train>/<key>/<channel>/good`` and scores every image in
``<test>/<key>/<channel>/{good,defect}``. Image scores are then combined per presented part
(median over its frames) and the same part-level metrics as ``evaluate`` are reported: AUROC,
average precision and recall at zero false rejects. These are threshold-free, so Anomalib's
own normalisation and thresholds do not matter, and the numbers sit side by side with
``evaluate`` on the same parts. Anomalib's default pre-processing resizes to a square image.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluate import auroc, average_precision


def build_model(name: str, pretrained: bool):
    from anomalib import models as M
    if name == "Patchcore":
        return M.Patchcore(pre_trained=pretrained)
    if name == "Padim":
        return M.Padim(pre_trained=pretrained)
    if name == "AnomalyDINO":
        return M.AnomalyDINO()
    if name == "EfficientAd":
        return M.EfficientAd()
    return getattr(M, name)()


def part_scores(preds) -> dict:
    """{sid: (label, [frame scores])} from Engine.predict output."""
    out = defaultdict(lambda: [None, []])
    for batch in preds:
        for path, score in zip(batch.image_path, batch.pred_score.reshape(-1).tolist()):
            p = Path(path)
            sid = re.sub(r"_f\d+$", "", p.stem)
            out[sid][0] = "DEFECT" if p.parent.name == "defect" else "GOOD"
            out[sid][1].append(float(score))
    return out


def run(a) -> dict:
    from anomalib.data import Folder
    from anomalib.engine import Engine

    results = {}
    for key in a.keys:
        tr = Path(a.train).expanduser() / key / a.channel
        te = Path(a.test).expanduser() / key / a.channel
        for name in a.models:
            dm = Folder(name=f"{key}_{a.channel}", normal_dir=tr / "good", abnormal_dir=te / "defect",
                        normal_test_dir=te / "good", train_batch_size=a.batch_size, eval_batch_size=a.batch_size,
                        num_workers=a.workers, val_split_mode="same_as_test", seed=0)
            model = build_model(name, not a.no_pretrained)
            kw = dict(default_root_dir=str(Path(a.out).expanduser() / "anomalib" / key / a.channel / name), logger=False)
            if a.epochs:
                kw["max_epochs"] = a.epochs
            if a.accelerator:
                kw["accelerator"] = a.accelerator
            engine = Engine(**kw)
            engine.fit(model=model, datamodule=dm)
            preds = engine.predict(model=model, datamodule=dm, return_predictions=True)
            ps = part_scores(preds)
            g = np.array([np.median(v) for lab, v in ps.values() if lab == "GOOD"])
            d = np.array([np.median(v) for lab, v in ps.values() if lab == "DEFECT"])
            r = dict(n_good=len(g), n_defect=len(d), auroc=auroc(g, d), average_precision=average_precision(g, d),
                     recall_at_zero_fp=float((d > g.max()).mean()) if len(g) and len(d) else float("nan"))
            results[f"{key}/{a.channel}/{name}"] = r
            print(f"== {key} [{a.channel}] {name}: AUROC {r['auroc']:.3f}  AP {r['average_precision']:.3f}  "
                  f"recall@0FP {r['recall_at_zero_fp']:.1%}  ({r['n_good']} GOOD / {r['n_defect']} DEFECT parts)")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / f"anomalib_{a.channel}.json").write_text(json.dumps(results, indent=1))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--channel", choices=["rgb", "geom"], default="rgb")
    ap.add_argument("--models", nargs="+", default=["Patchcore", "AnomalyDINO", "Padim"])
    ap.add_argument("--out", default="anomalib_bench")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=0, help="only for trained models (EfficientAd, ...)")
    ap.add_argument("--accelerator", default="", help="e.g. gpu / cpu (default: Lightning picks)")
    ap.add_argument("--no-pretrained", action="store_true", help="random backbones (pipeline tests only)")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()

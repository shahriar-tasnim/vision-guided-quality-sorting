"""Fit one InspectionModel per model key from GOOD parts only.

    python -m learned_inspection.train --data ~/li_dataset --out ~/li_models

Per key (e.g. ``rectangle_h30``):
1. GOOD presentations are split into ``--folds`` groups. Splits are by presentation, never by
   frame: frames of one presentation are near-duplicates and would make the GOOD scores look
   better than they are.
2. For each fold, memory banks are built from the other folds and the held-out GOOD parts
   are scored. These out-of-fold scores give each signal's normalisation (robust median/MAD)
   and the decision threshold: the highest out-of-fold GOOD score plus ``--margin`` (in
   z-units). DEFECT samples are not needed and not used. Set the threshold on labelled
   defects later with ``evaluate --fit-threshold``, on data you don't then test on.
3. The final banks are built from every GOOD part and saved to ``<out>/<key>/model.pt``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .canonical import blob_score, rotations_for
from .dataset import list_keys, load_samples, pick_frames, read_frame
from .detector import ABS_FLOOR, Extractor, InspectionModel, PatchKNN, default_device, robust_stats


def _rot(a: np.ndarray, r: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(a, r)) if r else a


def train_key(data: str, key: str, out: str, a) -> dict:
    goods = load_samples(data, key, ["good"])
    n = len(goods)
    if n < 3:
        print(f"[{key}] only {n} GOOD presentation(s); need at least 3 - skipped")
        return dict(key=key, skipped=True, n_good=n)
    signals = [s.strip() for s in a.signals.split(",") if s.strip()]
    knn_sigs = [s for s in signals if s in ("rgb", "geom")]
    use_blob = "blob" in signals
    rots = rotations_for(goods[0].square, rot180=not a.no_rot180)
    t0 = time.time()

    ext_cache: Dict = {}

    def make_det(sig: str) -> PatchKNN:
        bb = a.rgb_backbone if sig == "rgb" else a.geom_backbone
        ck = (bb, not a.no_pretrained)
        if ck not in ext_cache:
            ext_cache[ck] = Extractor(bb, pretrained=not a.no_pretrained)
        return PatchKNN(bb, a.image_size, pretrained=not a.no_pretrained, device=a.device, bank_limit=a.bank_limit,
                        coreset=a.coreset, top_frac=a.top_frac, extractor=ext_cache[ck])

    dets = {s: make_det(s) for s in knn_sigs}

    # cache training features: per sample, per signal, list of (frame x rotation) feature tensors
    train_feats: Dict[str, Dict[str, List[torch.Tensor]]] = {s.sid: {g: [] for g in knn_sigs} for s in goods}
    for smp in goods:
        for fr in pick_frames(smp.frames, a.train_frames):
            rgb, geom, region, _ = read_frame(fr)
            for r in rots:
                for g in knn_sigs:
                    img = rgb if g == "rgb" else geom
                    train_feats[smp.sid][g].append(dets[g].fg_features(_rot(img, r), _rot(region, r)).half().cpu())

    rng = np.random.default_rng(a.seed)
    order = rng.permutation(n)
    folds = min(a.folds, n)
    fold_of = {goods[i].sid: f for f, idx in enumerate(np.array_split(order, folds)) for i in idx}

    # out-of-fold raw scores of every GOOD frame
    oof: Dict[str, List[Dict[str, float]]] = {s.sid: [] for s in goods}
    for f in range(folds):
        held = [s for s in goods if fold_of[s.sid] == f]
        trn = [s for s in goods if fold_of[s.sid] != f]
        for g in knn_sigs:
            dets[g].fit_features([t for s in trn for t in train_feats[s.sid][g]], seed=a.seed)
        for smp in held:
            for fr in pick_frames(smp.frames, a.score_frames):
                rgb, geom, region, view = read_frame(fr)
                raw = {g: dets[g].score(rgb if g == "rgb" else geom, region)[0] for g in knn_sigs}
                if use_blob:
                    raw["blob"] = blob_score(view)
                oof[smp.sid].append(raw)
        print(f"[{key}] fold {f + 1}/{folds} done ({time.time() - t0:.0f}s)")

    norm = {}
    for g in signals:
        vals = [r[g] for frames in oof.values() for r in frames]
        norm[g] = robust_stats(vals, abs_floor=ABS_FLOOR.get(g, 1e-6))
    model = InspectionModel(key, {}, use_blob, norm, threshold=0.0)
    sample_scores = {}
    for sid, frames in oof.items():
        s, med = model.aggregate([model.z_scores(r) for r in frames])
        sample_scores[sid] = dict(score=s, per_signal=med)
    oof_vals = np.array([v["score"] for v in sample_scores.values()])
    threshold = float(oof_vals.max() + a.margin)

    for g in knn_sigs:
        dets[g].fit_features([t for s in goods for t in train_feats[s.sid][g]], seed=a.seed)
    info = dict(created=datetime.now().isoformat(), n_good=n, folds=folds, rotations=list(rots),
                train_frames=a.train_frames, score_frames=a.score_frames, margin=a.margin,
                threshold_source="max out-of-fold GOOD + margin",
                oof_good=dict(max=float(oof_vals.max()), p95=float(np.percentile(oof_vals, 95)),
                              median=float(np.median(oof_vals))),
                bank_sizes={g: int(dets[g].bank.shape[0]) for g in knn_sigs}, data=str(data))
    model = InspectionModel(key, dets, use_blob, norm, threshold, info)
    path = model.save(out)
    (path / "oof_good_scores.json").write_text(json.dumps(sample_scores, indent=1))
    print(f"[{key}] {n} GOOD parts, signals={signals}, threshold={threshold:.2f} "
          f"(max OOF GOOD {oof_vals.max():.2f}) -> {path}  [{time.time() - t0:.0f}s]")
    return dict(key=key, n_good=n, threshold=threshold, path=str(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset root written by the logger")
    ap.add_argument("--out", required=True, help="where to save models")
    ap.add_argument("--keys", nargs="*", help="model keys to train (default: all with GOOD data)")
    ap.add_argument("--signals", default="rgb,geom,blob", help="comma list of rgb, geom, blob")
    ap.add_argument("--rgb-backbone", default="dinov2_vits14")
    ap.add_argument("--geom-backbone", default="dinov2_vits14")
    ap.add_argument("--image-size", type=int, default=448, help="long side fed to the backbone (px)")
    ap.add_argument("--train-frames", type=int, default=2, help="frames per GOOD presentation in the bank")
    ap.add_argument("--score-frames", type=int, default=5, help="frames per presentation when scoring")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--margin", type=float, default=1.0, help="threshold = max OOF GOOD score + margin (z)")
    ap.add_argument("--bank-limit", type=int, default=40000)
    ap.add_argument("--coreset", choices=["greedy", "random"], default="greedy")
    ap.add_argument("--top-frac", type=float, default=0.01)
    ap.add_argument("--no-rot180", action="store_true", help="do not add 180-deg rotated GOOD images")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--no-pretrained", action="store_true", help="random backbone weights (pipeline tests only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    keys = a.keys or list_keys(a.data)
    results = [train_key(a.data, k, a.out, a) for k in keys]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "train_summary.json").write_text(json.dumps(dict(args=vars(a), results=results), indent=1))


if __name__ == "__main__":
    main()

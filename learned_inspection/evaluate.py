"""Score a labelled dataset with trained models and report detection metrics.

    python -m learned_inspection.evaluate --models ~/li_models --data ~/li_test --out ~/li_report

Reports per model key, at the part (presentation) level, with DEFECT as the positive class:
* threshold-free: AUROC, average precision, and recall when no GOOD part may be rejected
  (threshold just above the highest GOOD score)
* at the model's saved threshold: confusion matrix, accuracy, precision, recall, F1
* AUROC of each signal on its own (rgb / geom / blob), to show which one does the work
* if the presentations were logged by the perception node, the calibrated rule checks on the
  same parts, plus "either" (rules OR learned) and "both" (rules AND learned)
* recall per defect type when the metadata has ``defect_type`` (twin data)

``--fit-threshold`` instead *sets* each model's threshold on this data: the midpoint between
the highest GOOD score and the next DEFECT score. Use a validation set for this and a
separate test set for the reported numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch

from .dataset import list_keys, load_samples, pick_frames, read_frame
from .detector import InspectionModel, amap_overlay, default_device


# ------------------------------------------------------------------------------------------
def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUROC; ties count half."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    allv = np.concatenate([neg, pos])
    ranks = np.empty(len(allv))
    order = np.argsort(allv, kind="mergesort")
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                       # average ranks of ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def average_precision(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(pos) == 0:
        return float("nan")
    s = np.concatenate([neg, pos])
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def confusion(pred_defect: np.ndarray, is_defect: np.ndarray) -> dict:
    tp = int((pred_defect & is_defect).sum())
    fp = int((pred_defect & ~is_defect).sum())
    fn = int((~pred_defect & is_defect).sum())
    tn = int((~pred_defect & ~is_defect).sum())
    eps = 1e-12
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, accuracy=(tp + tn) / max(1, tp + fp + fn + tn),
                precision=tp / (tp + fp + eps) if tp + fp else float("nan"),
                recall=tp / (tp + fn + eps) if tp + fn else float("nan"),
                f1=2 * tp / (2 * tp + fp + fn + eps) if tp + fp + fn else float("nan"))


def midpoint_threshold(good: np.ndarray, defect: np.ndarray) -> float:
    gmax = float(np.max(good))
    above = defect[defect > gmax]
    return (gmax + float(above.min())) / 2 if len(above) else gmax + 0.5


# ------------------------------------------------------------------------------------------
def score_samples(model: InspectionModel, samples, n_frames: int, maps_dir: Optional[Path] = None) -> List[dict]:
    rows = []
    for smp in samples:
        fz, fraw = [], []
        best = None
        for fr in pick_frames(smp.frames, n_frames):
            rgb, geom, region, view = read_frame(fr)
            raw, maps = model.raw_scores(rgb, geom, region, view, want_maps=maps_dir is not None)
            z = model.z_scores(raw)
            fz.append(z)
            fraw.append(raw)
            if maps_dir is not None and (best is None or max(z.values()) > best[0]):
                best = (max(z.values()), rgb, geom, maps, fr.name)
        score, med = model.aggregate(fz)
        rules = smp.meta.get("rules") or {}
        row = dict(sid=smp.sid, key=smp.key, label=smp.label, score=score, pred_defect=score > model.threshold,
                   **{f"z_{k}": v for k, v in med.items()},
                   **{f"raw_{k}": float(np.median([r[k] for r in fraw])) for k in fraw[0]},
                   rules_defect=(None if "is_good" not in rules else (not rules["is_good"])),
                   rules_reason=rules.get("reason"),
                   defect_type=smp.meta.get("defect_type"), severity=smp.meta.get("severity"))
        rows.append(row)
        if best is not None:
            _, rgb, geom, maps, name = best
            panels = [amap_overlay(rgb, maps["rgb"]) if "rgb" in maps else rgb,
                      amap_overlay(geom, maps["geom"]) if "geom" in maps else geom]
            img = np.concatenate(panels, 1)
            tag = "TP" if (row["label"] == "DEFECT" and row["pred_defect"]) else \
                  "FN" if row["label"] == "DEFECT" else ("FP" if row["pred_defect"] else "TN")
            maps_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(maps_dir / f"{tag}_{score:+.1f}_{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return rows


def summarise(rows: List[dict], threshold: float) -> dict:
    y = np.array([r["label"] == "DEFECT" for r in rows])
    s = np.array([r["score"] for r in rows])
    good, bad = s[~y], s[y]
    out = dict(n_good=int((~y).sum()), n_defect=int(y.sum()), auroc=auroc(good, bad),
               average_precision=average_precision(good, bad), threshold=threshold)
    if len(good) and len(bad):
        gmax = good.max()
        out["recall_at_zero_fp"] = float((bad > gmax).mean())
    out["learned"] = confusion(s > threshold, y)
    sig = sorted({k[2:] for r in rows for k in r if k.startswith("z_")})
    out["auroc_per_signal"] = {g: auroc(np.array([r[f"z_{g}"] for r in rows if r["label"] != "DEFECT"]),
                                        np.array([r[f"z_{g}"] for r in rows if r["label"] == "DEFECT"])) for g in sig}
    if all(r["rules_defect"] is not None for r in rows):
        rd = np.array([bool(r["rules_defect"]) for r in rows])
        out["rules"] = confusion(rd, y)
        out["either"] = confusion(rd | (s > threshold), y)
        out["both"] = confusion(rd & (s > threshold), y)
    types = sorted({r["defect_type"] for r in rows if r["label"] == "DEFECT" and r["defect_type"]})
    if types:
        out["recall_per_defect_type"] = {}
        for t in types:
            for sev in sorted({r["severity"] for r in rows if r["defect_type"] == t}, key=str):
                sel = [r for r in rows if r["label"] == "DEFECT" and r["defect_type"] == t and r["severity"] == sev]
                out["recall_per_defect_type"][f"{t}/{sev}"] = dict(
                    n=len(sel), recall=float(np.mean([r["score"] > threshold for r in sel])))
    return out


def _fmt(c: dict) -> str:
    return (f"acc {c['accuracy']:.1%}  prec {c['precision']:.1%}  rec {c['recall']:.1%}  F1 {c['f1']:.3f}  "
            f"(TP {c['TP']} FP {c['FP']} FN {c['FN']} TN {c['TN']})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="", help="report folder (report.json, scores.csv, maps/)")
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--frames", type=int, default=5, help="frames per presentation to score")
    ap.add_argument("--save-maps", action="store_true", help="save anomaly-map overlays per part")
    ap.add_argument("--fit-threshold", action="store_true", help="set and save thresholds from this data")
    ap.add_argument("--device", default=default_device())
    a = ap.parse_args(argv)

    keys = a.keys or [k for k in list_keys(a.data) if (Path(a.models) / k / "model.pt").exists()]
    out = Path(a.out) if a.out else None
    report, all_rows, ext_cache = {}, [], {}
    for key in keys:
        mdir = Path(a.models) / key
        if not (mdir / "model.pt").exists():
            print(f"[{key}] no model in {mdir} - skipped")
            continue
        samples = load_samples(a.data, key, ["good", "defect"])
        if not samples:
            continue
        model = InspectionModel.load(str(mdir), a.device, ext_cache)
        rows = score_samples(model, samples, a.frames, (out / "maps" / key) if (out and a.save_maps) else None)
        if a.fit_threshold:
            y = np.array([r["label"] == "DEFECT" for r in rows])
            s = np.array([r["score"] for r in rows])
            if y.any() and (~y).any():
                old = model.threshold
                model.threshold = midpoint_threshold(s[~y], s[y])
                model.info["threshold_source"] = f"evaluate --fit-threshold on {a.data}"
                shutil.copy(mdir / "model.pt", mdir / "model.pt.bak")
                model.save(a.models)
                for r in rows:
                    r["pred_defect"] = r["score"] > model.threshold
                print(f"[{key}] threshold {old:.2f} -> {model.threshold:.2f} (backup: model.pt.bak)")
        summ = summarise(rows, model.threshold)
        report[key] = summ
        all_rows += rows
        print(f"\n== {key}: {summ['n_good']} GOOD / {summ['n_defect']} DEFECT parts")
        print(f"   AUROC {summ['auroc']:.3f}   AP {summ['average_precision']:.3f}   "
              f"recall@0FP {summ.get('recall_at_zero_fp', float('nan')):.1%}")
        print("   per signal AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in summ["auroc_per_signal"].items()))
        print(f"   learned (thr {model.threshold:.2f}): {_fmt(summ['learned'])}")
        for name in ("rules", "either", "both"):
            if name in summ:
                print(f"   {name:<7}: {_fmt(summ[name])}")
        for t, v in summ.get("recall_per_defect_type", {}).items():
            print(f"   recall {t:<24} {v['recall']:.0%} (n={v['n']})")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
        if all_rows:
            cols = sorted({k for r in all_rows for k in r}, key=lambda c: (c not in ("key", "sid", "label", "score"), c))
            with open(out / "scores.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(all_rows)
        print(f"\nreport written to {out}")
    return report


if __name__ == "__main__":
    main()

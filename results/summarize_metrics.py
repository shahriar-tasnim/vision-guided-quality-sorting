#!/usr/bin/env python3
"""Aggregate the defect-detection sessions in results/metrics/ into one table.

Each JSON file is a session written by perception/foundationpose_ros_multi.py with
``--collect_metrics`` (every detection was hand-labelled GOOD/DEFECT on the spot).
"DEFECT" is the positive class.

    python3 results/summarize_metrics.py            # markdown table to stdout
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METRICS_DIR = Path(__file__).resolve().parent / "metrics"


def confusion(detections):
    tp = tn = fp = fn = 0
    for d in detections:
        gt, pred = d["ground_truth"] == "DEFECT", d["predicted"] == "DEFECT"
        tp += gt and pred
        tn += (not gt) and (not pred)
        fp += (not gt) and pred
        fn += gt and (not pred)
    return tp, tn, fp, fn


def scores(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return n, acc, prec, rec, f1


def fmt(x):
    return "–" if x != x else f"{x:.1%}"  # NaN -> dash


def load_sessions(metrics_dir: Path = METRICS_DIR):
    by_object = defaultdict(list)
    sessions = 0
    for path in sorted(metrics_dir.glob("*/*.json")):
        data = json.loads(path.read_text())
        sessions += 1
        for d in data["detections"]:
            by_object[d["object_name"]].append(d)
    return by_object, sessions


def main() -> int:
    by_object, sessions = load_sessions()
    if not by_object:
        print(f"no metrics found in {METRICS_DIR}", file=sys.stderr)
        return 1
    print(f"Sessions: {sessions}\n")
    print("| Object | Samples (good / defect) | Accuracy | Precision | Recall | F1 | TP | TN | FP | FN |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    everything = []
    for name in sorted(by_object):
        dets = by_object[name]
        everything += dets
        tp, tn, fp, fn = confusion(dets)
        n, acc, prec, rec, f1 = scores(tp, tn, fp, fn)
        good = sum(d["ground_truth"] == "GOOD" for d in dets)
        print(f"| {name} | {n} ({good} / {n - good}) | {fmt(acc)} | {fmt(prec)} | {fmt(rec)} | "
              f"{fmt(f1)} | {tp} | {tn} | {fp} | {fn} |")
    tp, tn, fp, fn = confusion(everything)
    n, acc, prec, rec, f1 = scores(tp, tn, fp, fn)
    good = sum(d["ground_truth"] == "GOOD" for d in everything)
    print(f"| **All** | **{n} ({good} / {n - good})** | **{fmt(acc)}** | **{fmt(prec)}** | **{fmt(rec)}** | "
          f"**{fmt(f1)}** | {tp} | {tn} | {fp} | {fn} |")
    t = [d["detection_time_ms"] / 1000 for d in everything if d.get("detection_time_ms")]
    if t:
        print(f"\nMedian time per labelled detection: {statistics.median(t):.1f} s "
              "(includes the operator's manual GOOD/DEFECT key press)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Part-level detection metrics shared by evaluate.py and vlm_evaluate.py (numpy only)."""

from __future__ import annotations

import numpy as np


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

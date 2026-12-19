"""Run the VLM inspector over a logged dataset and report part-level metrics.

    python -m learned_inspection.vlm_evaluate --data ~/li_data/test --refs ~/li_data/train \
           --out ~/li_vlm_report [--patchcore ~/li_report/scores.csv]

Same layout and metrics as ``evaluate.py`` (DEFECT = positive, one score per presented part):
AUROC, average precision, recall at zero false rejects, and the confusion matrix of the
VLM's own GOOD/DEFECT verdict. The part score is the median ``defect_probability`` over the
scored frames; the part is DEFECT when the majority of frame verdicts say so.

Also reported when available:
* the rule checks on the same parts (logged by the perception node), and rules OR / AND VLM
* ``--patchcore scores.csv`` from ``evaluate.py --out``: the learned detector on the same parts,
  learned OR / AND VLM, and how often the two agree
* twin data: recall per defect type/size, and how often the VLM named the right defect type

Every API answer is appended to ``<out>/vlm_answers.jsonl`` as soon as it arrives. Re-running
with the same ``--out`` skips parts already answered, so an interrupted run costs nothing
twice. ``--dry-run`` lists what would be sent and how many requests that is, without calling
the API.
"""

from __future__ import annotations

import argparse
import csv
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .dataset import list_keys, load_samples, pick_frames
from .metrics import auroc, average_precision, confusion
from .vlm import DEFAULT_EFFORT, DEFAULT_MODEL, Reference, VLMInspector, load_rgb

# twin_synth defect names -> VLM defect_type vocabulary (for the "named the right type" check)
TYPE_ALIASES = {"corner_chip": {"chip", "missing_material"}, "rim_chip": {"chip", "missing_material"},
                "edge_notch": {"notch", "chip", "missing_material"}, "top_dent": {"dent", "deformation"},
                "through_hole": {"hole", "missing_material"}, "hole": {"hole", "missing_material"},
                "dent": {"dent", "deformation"}, "chip": {"chip", "missing_material"},
                "notch": {"notch", "chip", "missing_material"}}


def load_refs(root, key: str, n: int, use_geom: bool) -> List[Reference]:
    """n GOOD presentations spread over the reference set, middle frame of each."""
    good = load_samples(root, key, ["good"]) if root else []
    if not good or n <= 0:
        return []
    idx = sorted(set(np.linspace(0, len(good) - 1, min(n, len(good))).round().astype(int)))
    out = []
    for i in idx:
        fr = pick_frames(good[i].frames, 1)[0]
        out.append(Reference(load_rgb(fr.rgb), load_rgb(fr.geom) if use_geom else None))
    return out


def _load_answers(path: Path) -> Dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("verdict") is not None:      # retry failed requests on the next run
                    done[r["frame"]] = r
    return done


def _part_row(smp, answers: List[dict], patch: Optional[dict]) -> dict:
    ok = [a for a in answers if a.get("verdict")]
    probs = [float(np.clip(a["verdict"]["defect_probability"], 0, 1)) for a in ok]
    votes = [a["verdict"]["verdict"] == "DEFECT" for a in ok]
    best = max(ok, key=lambda a: a["verdict"]["defect_probability"]) if ok else None
    rules = smp.meta.get("rules") or {}
    row = dict(sid=smp.sid, key=smp.key, label=smp.label, n_frames=len(ok),
               score=float(np.median(probs)) if probs else float("nan"),
               pred_defect=bool(np.mean(votes) > 0.5) if votes else None,
               vlm_type=best["verdict"]["defect_type"] if best else None,
               vlm_location=best["verdict"]["location"] if best else None,
               vlm_confidence=best["verdict"]["confidence"] if best else None,
               vlm_description=best["verdict"]["description"] if best else None,
               rules_defect=(None if "is_good" not in rules else (not rules["is_good"])),
               defect_type=smp.meta.get("defect_type"), severity=smp.meta.get("severity"))
    if patch is not None:
        row["patch_score"] = float(patch["score"])
        row["patch_defect"] = str(patch["pred_defect"]).lower() in ("true", "1")
    return row


def summarise(rows: List[dict]) -> dict:
    rows = [r for r in rows if r["pred_defect"] is not None]
    y = np.array([r["label"] == "DEFECT" for r in rows])
    s = np.array([r["score"] for r in rows])
    p = np.array([bool(r["pred_defect"]) for r in rows])
    good, bad = s[~y], s[y]
    out = dict(n_good=int((~y).sum()), n_defect=int(y.sum()), auroc=auroc(good, bad),
               average_precision=average_precision(good, bad), vlm=confusion(p, y))
    if len(good) and len(bad):
        out["recall_at_zero_fp"] = float((bad > good.max()).mean())
    if rows and all(r["rules_defect"] is not None for r in rows):
        rd = np.array([bool(r["rules_defect"]) for r in rows])
        out["rules"] = confusion(rd, y)
        out["rules_or_vlm"] = confusion(rd | p, y)
        out["rules_and_vlm"] = confusion(rd & p, y)
    if rows and all("patch_score" in r for r in rows):
        ps = np.array([r["patch_score"] for r in rows])
        pd = np.array([r["patch_defect"] for r in rows])
        out["patchcore_auroc"] = auroc(ps[~y], ps[y])
        out["patchcore"] = confusion(pd, y)
        out["patchcore_or_vlm"] = confusion(pd | p, y)
        out["patchcore_and_vlm"] = confusion(pd & p, y)
        out["agreement_patchcore_vlm"] = float((pd == p).mean())
    types = sorted({r["defect_type"] for r in rows if r["label"] == "DEFECT" and r["defect_type"]})
    if types:
        out["recall_per_defect_type"] = {}
        for t in types:
            for sev in sorted({r["severity"] for r in rows if r["defect_type"] == t}, key=str):
                sel = [r for r in rows if r["label"] == "DEFECT" and r["defect_type"] == t and r["severity"] == sev]
                out["recall_per_defect_type"][f"{t}/{sev}"] = dict(
                    n=len(sel), recall=float(np.mean([r["pred_defect"] for r in sel])))
        named = [r for r in rows if r["label"] == "DEFECT" and r["pred_defect"] and r["defect_type"] in TYPE_ALIASES]
        if named:
            out["type_named_correctly"] = float(np.mean([r["vlm_type"] in TYPE_ALIASES[r["defect_type"]]
                                                         for r in named]))
    return out


def _fmt(c: dict) -> str:
    return (f"acc {c['accuracy']:.1%}  prec {c['precision']:.1%}  rec {c['recall']:.1%}  F1 {c['f1']:.3f}  "
            f"(TP {c['TP']} FP {c['FP']} FN {c['FN']} TN {c['TN']})")


def main(argv=None, inspector: Optional[VLMInspector] = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="labelled dataset to score (logger layout)")
    ap.add_argument("--refs", default="", help="dataset with GOOD parts to use as references (e.g. the train set)")
    ap.add_argument("--n-refs", type=int, default=2, help="GOOD reference presentations per key (0 = none)")
    ap.add_argument("--out", required=True, help="report folder (answers are cached here)")
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--frames", type=int, default=1, help="frames per presentation sent to the VLM")
    ap.add_argument("--limit", type=int, default=0, help="score at most N parts per key and label (0 = all)")
    ap.add_argument("--patchcore", default="", help="scores.csv from evaluate.py on the same data")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--no-geom", action="store_true", help="send colour views only")
    ap.add_argument("--no-fallback", action="store_true", help="disable server-side refusal fallback")
    ap.add_argument("--workers", type=int, default=4, help="parallel API requests")
    ap.add_argument("--dry-run", action="store_true", help="count requests, call nothing")
    a = ap.parse_args(argv)

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ans_path = out / "vlm_answers.jsonl"
    done = _load_answers(ans_path)
    patch = {}
    if a.patchcore:
        with open(Path(a.patchcore).expanduser()) as f:
            patch = {(r["key"], r["sid"]): r for r in csv.DictReader(f)}

    keys = a.keys or list_keys(a.data)
    plan = []          # (key, sample, frame)
    samples_by_key, refs_by_key = {}, {}
    for key in keys:
        samples = []
        for lab in ("good", "defect"):
            s = load_samples(a.data, key, [lab])
            samples += s[:a.limit] if a.limit > 0 else s
        if not samples:
            continue
        samples_by_key[key] = samples
        refs_by_key[key] = load_refs(a.refs, key, a.n_refs, not a.no_geom)
        if a.refs and a.n_refs > 0 and not refs_by_key[key]:
            print(f"[{key}] no GOOD references in {a.refs}: scoring without references")
        for smp in samples:
            for fr in pick_frames(smp.frames, a.frames):
                if fr.name not in done:
                    plan.append((key, smp, fr))
    n_cached = sum(len(pick_frames(s.frames, a.frames)) for v in samples_by_key.values() for s in v) - len(plan)
    print(f"{len(plan)} request(s) to send, {n_cached} already answered in {ans_path}  "
          f"(model {a.model}, effort {a.effort}, refs/key {a.n_refs}, frames/part {a.frames})")
    if a.dry_run:
        return {}

    if plan:
        insp = inspector or VLMInspector(a.model, a.effort, use_geom=not a.no_geom, fallback=not a.no_fallback)
        lock = threading.Lock()

        def work(item):
            key, smp, fr = item
            geom = load_rgb(fr.geom) if not a.no_geom else None
            res = insp.inspect(load_rgb(fr.rgb), geom, refs_by_key[key], smp.meta.get("res_mm"), key)
            rec = dict(frame=fr.name, sid=smp.sid, key=key, label=smp.label, **res.to_dict())
            with lock, open(ans_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            return rec

        n_err, tok = 0, dict(input_tokens=0, output_tokens=0, cache_read_input_tokens=0)
        with ThreadPoolExecutor(max(1, a.workers)) as ex:
            for i, fut in enumerate(as_completed([ex.submit(work, it) for it in plan]), 1):
                rec = fut.result()
                for k in tok:
                    tok[k] += rec["usage"].get(k, 0) or 0
                if rec["verdict"] is None:
                    n_err += 1
                    print(f"  ! {rec['frame']}: {rec['error']}")
                elif i % 10 == 0 or i == len(plan):
                    print(f"  {i}/{len(plan)} answered")
        print(f"tokens: input {tok['input_tokens']}, cache read {tok['cache_read_input_tokens']}, "
              f"output {tok['output_tokens']}" + (f";  {n_err} failed (re-run to retry)" if n_err else ""))
        done = _load_answers(ans_path)

    report, all_rows = {}, []
    for key, samples in samples_by_key.items():
        rows = []
        for smp in samples:
            ans = [done[fr.name] for fr in pick_frames(smp.frames, a.frames) if fr.name in done]
            rows.append(_part_row(smp, ans, patch.get((key, smp.sid)) if patch else None))
        summ = summarise(rows)
        report[key] = summ
        all_rows += rows
        print(f"\n== {key}: {summ['n_good']} GOOD / {summ['n_defect']} DEFECT parts")
        print(f"   VLM AUROC {summ['auroc']:.3f}   AP {summ['average_precision']:.3f}   "
              f"recall@0FP {summ.get('recall_at_zero_fp', float('nan')):.1%}")
        print(f"   vlm     : {_fmt(summ['vlm'])}")
        if "patchcore_auroc" in summ:
            print(f"   patchcore AUROC {summ['patchcore_auroc']:.3f}   agreement with VLM "
                  f"{summ['agreement_patchcore_vlm']:.1%}")
        for name in ("rules", "rules_or_vlm", "rules_and_vlm", "patchcore", "patchcore_or_vlm", "patchcore_and_vlm"):
            if name in summ:
                print(f"   {name:<17}: {_fmt(summ[name])}")
        for t, v in summ.get("recall_per_defect_type", {}).items():
            print(f"   recall {t:<24} {v['recall']:.0%} (n={v['n']})")
        if "type_named_correctly" in summ:
            print(f"   defect type named correctly on detected defects: {summ['type_named_correctly']:.0%}")

    (out / "vlm_report.json").write_text(json.dumps(report, indent=1, default=float))
    if all_rows:
        cols = sorted({k for r in all_rows for k in r}, key=lambda c: (c not in ("key", "sid", "label", "score"), c))
        with open(out / "vlm_scores.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(all_rows)
    print(f"\nreport written to {out}")
    return report


if __name__ == "__main__":
    main()

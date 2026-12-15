"""Write canonical views (plus the raw RGB-D crop) of every inspected part to disk.

Layout, one folder per model key (part name + resting height, e.g. ``rectangle_h30``)::

    <root>/<key>/rgb/<label>/<sid>_f03.png       canonical colour      (Anomalib Folder layout)
    <root>/<key>/geom/<label>/<sid>_f03.png      canonical geometry    (Anomalib Folder layout)
    <root>/<key>/view/<label>/<sid>_f03.npz      residual + masks (for blob_score / re-encoding)
    <root>/<key>/raw/<label>/<sid>_f03.npz       raw colour/depth/mask crop, K, pose (re-processing)
    <root>/<key>/meta/<label>/<sid>.json         one record per presented part

``<label>`` is ``good``, ``defect`` or ``unlabeled``. ``<sid>`` identifies one presentation
of a part (all of its frames). Train/test splits and cross-validation are grouped by
``<sid>``, because frames of one presentation are near-duplicates.

To fix a wrong label later: ``python -m learned_inspection.logger relabel <root> <sid> good``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .canonical import CanonicalView

LABEL_DIRS = {"GOOD": "good", "DEFECT": "defect", None: "unlabeled", "": "unlabeled"}
KINDS = ("rgb", "geom", "view", "raw")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


class InspectionLogger:
    """Buffer the frames of one presented part; write them when the label is known."""

    def __init__(self, root: str, save_raw: bool = True, raw_pad_px: int = 24):
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.save_raw = save_raw
        self.raw_pad = raw_pad_px
        self._frames: list = []
        self.sid: Optional[str] = None
        self.obj_name: Optional[str] = None

    # ------------------------------------------------------------------
    def start(self, obj_name: str = "part", sid: Optional[str] = None) -> str:
        self.obj_name = obj_name
        self.sid = sid or f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{obj_name}"
        self._frames = []
        return self.sid

    def add(self, frame_idx: int, view: CanonicalView, color=None, depth=None, mask=None, K=None,
            T_cam_obj=None, extra: Optional[dict] = None) -> None:
        raw = None
        if self.save_raw and color is not None and mask is not None:
            ys, xs = np.nonzero(np.asarray(mask) > 0)
            if len(xs):
                p = self.raw_pad
                H, W = mask.shape[:2]
                x0, y0 = max(0, xs.min() - p), max(0, ys.min() - p)
                x1, y1 = min(W, xs.max() + p + 1), min(H, ys.max() + p + 1)
                Kc = np.array(K, dtype=float).copy()
                Kc[0, 2] -= x0
                Kc[1, 2] -= y0
                raw = dict(color=np.ascontiguousarray(color[y0:y1, x0:x1]),
                           depth_mm=np.round(np.asarray(depth)[y0:y1, x0:x1] * 1000).astype(np.uint16),
                           mask=(np.asarray(mask)[y0:y1, x0:x1] > 0), K=Kc, offset=np.array([x0, y0]),
                           T_cam_obj=np.asarray(T_cam_obj, dtype=float))
        self._frames.append(dict(idx=int(frame_idx), view=view, raw=raw, extra=extra or {}))

    @property
    def n_frames(self) -> int:
        return len(self._frames)

    def discard(self) -> None:
        self._frames = []
        self.sid = None

    # ------------------------------------------------------------------
    def finish(self, label: Optional[str], info: Optional[dict] = None) -> Optional[Path]:
        """Write the buffered frames. ``label``: "GOOD", "DEFECT" or None (unlabeled)."""
        if not self._frames or self.sid is None:
            self.discard()
            return None
        lab = LABEL_DIRS.get(label.upper() if isinstance(label, str) else label, "unlabeled")
        key = self._frames[0]["view"].key
        base = self.root / key
        frames_meta = []
        for fr in self._frames:
            v: CanonicalView = fr["view"]
            if v.key != key:          # part flipped to another face mid-presentation: skip frame
                continue
            name = f"{self.sid}_f{fr['idx']:02d}"
            for kind in KINDS:
                (base / kind / lab).mkdir(parents=True, exist_ok=True)
            # images are saved as given (the node passes RGB -> stored as RGB via cvtColor)
            cv2.imwrite(str(base / "rgb" / lab / f"{name}.png"), cv2.cvtColor(v.rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(base / "geom" / lab / f"{name}.png"), cv2.cvtColor(v.geom, cv2.COLOR_RGB2BGR))
            np.savez_compressed(base / "view" / lab / f"{name}.npz", **v.arrays(),
                                res_mm=v.res_mm, square=v.square, face=np.array(v.face))
            if fr["raw"] is not None:
                np.savez_compressed(base / "raw" / lab / f"{name}.npz", **fr["raw"])
            frames_meta.append(dict(name=name, idx=fr["idx"], face=list(v.face), info=v.info, **fr["extra"]))
        (base / "meta" / lab).mkdir(parents=True, exist_ok=True)
        meta = dict(sid=self.sid, object=self.obj_name, key=key, label=lab.upper() if lab != "unlabeled" else None,
                    saved_at=datetime.now().isoformat(), res_mm=self._frames[0]["view"].res_mm,
                    square=bool(self._frames[0]["view"].square), frames=frames_meta, **(info or {}))
        path = base / "meta" / lab / f"{self.sid}.json"
        path.write_text(json.dumps(_jsonable(meta), indent=1))
        self.discard()
        return path


# ----------------------------------------------------------------------------------------------
def relabel(root: str, sid: str, new_label: str) -> int:
    """Move every file of one presentation to another label folder and update its meta."""
    root = Path(root).expanduser()
    new = {"GOOD": "good", "DEFECT": "defect", "UNLABELED": "unlabeled"}[new_label.upper()]
    moved = 0
    for key_dir in [p for p in root.iterdir() if p.is_dir()]:
        for kind in KINDS + ("meta",):
            for lab in ("good", "defect", "unlabeled"):
                if lab == new:
                    continue
                for f in (key_dir / kind / lab).glob(f"{sid}*"):
                    dst = key_dir / kind / new / f.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), dst)
                    moved += 1
                    if kind == "meta":
                        m = json.loads(dst.read_text())
                        m["label"] = None if new == "unlabeled" else new.upper()
                        dst.write_text(json.dumps(m, indent=1))
    return moved


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("relabel", help="move one presentation to another label")
    r.add_argument("root")
    r.add_argument("sid")
    r.add_argument("label", choices=["good", "defect", "unlabeled", "GOOD", "DEFECT", "UNLABELED"])
    a = ap.parse_args(argv)
    if a.cmd == "relabel":
        print(f"moved {relabel(a.root, a.sid, a.label)} file(s)")


if __name__ == "__main__":
    main()

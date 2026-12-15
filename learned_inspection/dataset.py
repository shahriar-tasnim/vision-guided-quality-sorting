"""Read datasets written by ``InspectionLogger``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class Frame:
    name: str
    rgb: Path
    geom: Path
    view: Path


@dataclass
class Sample:
    sid: str
    key: str
    label: Optional[str]          # "GOOD" | "DEFECT" | None
    frames: List[Frame]
    meta: dict = field(default_factory=dict)

    @property
    def square(self) -> bool:
        return bool(self.meta.get("square", False))


def list_keys(root) -> List[str]:
    root = Path(root).expanduser()
    return sorted(p.name for p in root.iterdir() if (p / "meta").is_dir())


def load_samples(root, key: str, labels: Sequence[str] = ("good", "defect")) -> List[Sample]:
    base = Path(root).expanduser() / key
    out = []
    for lab in labels:
        for mp in sorted((base / "meta" / lab).glob("*.json")):
            meta = json.loads(mp.read_text())
            frames = []
            for fm in meta.get("frames", []):
                n = fm["name"]
                fr = Frame(n, base / "rgb" / lab / f"{n}.png", base / "geom" / lab / f"{n}.png",
                           base / "view" / lab / f"{n}.npz")
                if fr.rgb.exists() and fr.geom.exists() and fr.view.exists():
                    frames.append(fr)
            if frames:
                label = {"good": "GOOD", "defect": "DEFECT"}.get(lab)
                out.append(Sample(meta["sid"], key, label, frames, meta))
    return out


def read_frame(fr: Frame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, SimpleNamespace]:
    """(rgb, geom, region, view) with images as RGB uint8 and ``view`` usable by blob_score."""
    rgb = cv2.cvtColor(cv2.imread(str(fr.rgb), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    geom = cv2.cvtColor(cv2.imread(str(fr.geom), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    z = np.load(fr.view)
    view = SimpleNamespace(residual_mm=z["residual_mm"].astype(np.float32), expected=z["expected"],
                           observed=z["observed"], occluded=z["occluded"], depth_valid=z["depth_valid"],
                           region=z["region"], res_mm=float(z["res_mm"]), square=bool(z["square"]))
    return rgb, geom, view.region, view


def pick_frames(frames: Sequence[Frame], n: int) -> List[Frame]:
    """n frames spread evenly over a presentation (all if n <= 0)."""
    if n <= 0 or n >= len(frames):
        return list(frames)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in sorted(set(idx))]

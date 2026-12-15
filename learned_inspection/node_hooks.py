"""Glue between ``perception/foundationpose_ros_multi.py`` and the learned-inspection code.

The node calls four methods. ROS, FoundationPose and SAM are not needed here, so the same
code also runs in the digital-twin data generator (``twin_synth.py``).

    hooks.begin()                                    new part in view
    hooks.on_frame(color, depth, mask, K, pose, obj_name, mesh, to_origin)   every tracked frame
    is_good, info = hooks.decide(rule_is_good, ...)  at the decision (after DECISION_FRAMES)
    hooks.finish(label)                              once the label is known (or None)

``pose`` is the OBB-centre pose the node already computes: ``pose @ inv(to_origin)``.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .canonical import PartReference, canonicalize
from .logger import InspectionLogger

DECISIONS = ("rules", "learned", "either", "both")


class NodeHooks:
    def __init__(self, log_dir: str = "", log_label: str = "ask", log_every: int = 5, save_raw: bool = True,
                 model_dir: str = "", decision: str = "either", device: Optional[str] = None,
                 res_mm: float = 0.5, log: Callable[[str], None] = print):
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        self.log = log
        self.every = max(1, int(log_every))
        self.res_mm = res_mm
        self.decision = decision
        self.log_label = (log_label or "ask").upper()
        self.logger = InspectionLogger(log_dir, save_raw=save_raw) if log_dir else None
        self.model_dir = model_dir
        self.device = device
        self._models: Dict[str, object] = {}
        self._missing: set = set()
        self._ext_cache: dict = {}
        self._refs: Dict[str, PartReference] = {}
        self.begin()
        if model_dir:
            import torch  # noqa: F401  (fail early if the learned path cannot run)
            from .detector import default_device
            self.device = device or default_device()
            self.log(f"[learned] models from {model_dir}, decision='{decision}', device={self.device}")
        if self.logger:
            self.log(f"[learned] logging canonical views every {self.every} frame(s) to {self.logger.root} "
                     f"(label: {self.log_label})")

    # ------------------------------------------------------------------
    @property
    def wants_label_prompt(self) -> bool:
        return self.logger is not None and self.log_label == "ASK"

    def begin(self) -> None:
        self._k = 0
        self._frames: List[dict] = []
        self.obj_name: Optional[str] = None
        self.last_text = ""
        if getattr(self, "logger", None) is not None:
            self.logger.discard()

    def _ref(self, obj_name: str, mesh, to_origin) -> PartReference:
        to = None if to_origin is None else np.asarray(to_origin, dtype=float)
        ref = self._refs.get(obj_name)
        if ref is None or (to is not None and not np.allclose(ref.to_origin, to)):
            t0 = time.time()
            ref = PartReference(obj_name, mesh, to, res_mm=self.res_mm)
            self._refs[obj_name] = ref
            self.log(f"[learned] reference for '{obj_name}' built ({time.time() - t0:.1f}s, "
                     f"extents {np.round(ref.extents * 1000, 1).tolist()} mm)")
        return ref

    def _model(self, key: str):
        if not self.model_dir or key in self._missing:
            return None
        if key not in self._models:
            from pathlib import Path
            from .detector import InspectionModel
            p = Path(self.model_dir).expanduser() / key
            if not (p / "model.pt").exists():
                self._missing.add(key)
                self.log(f"[learned] no model for '{key}' in {self.model_dir}: rule-based decision only")
                return None
            self._models[key] = InspectionModel.load(str(p), self.device, self._ext_cache)
            self.log(f"[learned] loaded model '{key}' (threshold {self._models[key].threshold:.2f})")
        return self._models[key]

    # ------------------------------------------------------------------
    def on_frame(self, color, depth, mask, K, pose_center, obj_name: str, mesh, to_origin=None,
                 extra: Optional[dict] = None) -> Optional[dict]:
        """Process one tracked frame (only every ``log_every``-th frame does any work)."""
        self._k += 1
        if (self._k - 1) % self.every:
            return None
        if self.logger is None and not self.model_dir:
            return None
        t0 = time.time()
        ref = self._ref(obj_name, mesh, to_origin)
        view = canonicalize(color, depth, mask, np.asarray(K, float), np.asarray(pose_center, float), ref)
        rec = dict(idx=self._k, key=view.key, t_canon_ms=(time.time() - t0) * 1000, **(extra or {}))
        model = self._model(view.key)
        if model is not None:
            t1 = time.time()
            raw, _ = model.raw_scores(view.rgb, view.geom, view.region, view)
            z = model.z_scores(raw)
            rec.update(raw=raw, z=z, t_score_ms=(time.time() - t1) * 1000)
            self.last_text = f"Learned[{view.key}]: z={max(z.values()):+.1f} (thr {model.threshold:.1f})"
        self._frames.append(rec)
        if self.logger is not None:
            if self.logger.sid is None or self.obj_name != obj_name:
                self.logger.start(obj_name)
            self.logger.add(self._k, view, color, depth, mask, K, pose_center,
                            extra={k: v for k, v in rec.items() if k not in ("idx", "key")})
        self.obj_name = obj_name
        return rec

    def learned_result(self) -> Optional[dict]:
        scored = [f for f in self._frames if "z" in f]
        if not scored:
            return None
        key = scored[0]["key"]
        model = self._models.get(key)
        score, med = model.aggregate([f["z"] for f in scored])
        return dict(key=key, score=score, per_signal=med, threshold=model.threshold,
                    is_defect=bool(score > model.threshold), n_frames=len(scored))

    def decide(self, rule_is_good: bool, rule_quality: float = float("nan"), rule_reason: str = "",
               rule_stats: Optional[dict] = None):
        """Combine the rule checks with the learned model. Returns (is_good, info)."""
        lr = self.learned_result()
        rule_defect = not rule_is_good
        if lr is None or self.decision == "rules":
            final_defect, used = rule_defect, "rules"
        elif self.decision == "learned":
            final_defect, used = lr["is_defect"], "learned"
        elif self.decision == "either":
            final_defect, used = rule_defect or lr["is_defect"], "either"
        else:
            final_defect, used = rule_defect and lr["is_defect"], "both"
        self._decision_info = dict(
            rules=dict(is_good=bool(rule_is_good), quality=float(rule_quality), reason=rule_reason,
                       stats={k: float(v) for k, v in (rule_stats or {}).items() if np.isscalar(v)}),
            learned=lr, decision_mode=used, final_is_good=not final_defect)
        return (not final_defect), self._decision_info

    def finish(self, label: Optional[str] = None, info: Optional[dict] = None) -> Optional[str]:
        """Write the logged frames. ``label`` = "GOOD"/"DEFECT"/None; a fixed --log_label wins."""
        path = None
        if self.logger is not None and self.logger.n_frames:
            lab = self.log_label if self.log_label in ("GOOD", "DEFECT") else label
            meta = dict(getattr(self, "_decision_info", {}) or {})
            meta.update(info or {})
            p = self.logger.finish(lab, meta)
            path = str(p) if p else None
            if path:
                self.log(f"[learned] saved {lab or 'unlabeled'} sample -> {path}")
        self._decision_info = {}
        self.begin()
        return path

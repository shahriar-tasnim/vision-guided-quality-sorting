"""Patch nearest-neighbour anomaly detection (PatchCore / AnomalyDINO style), trained on GOOD only.

Each canonical image is cut into patch features by a frozen, pre-trained backbone. Training
stores the features of GOOD patches in a memory bank. At test time each patch is scored by
its distance to the nearest GOOD patch. The image score is the mean of the top 1 % patch
distances (the aggregation AnomalyDINO uses), and the patch distances form an anomaly map
that shows *where* the defect is.

Backbones (all through ``timm``; weights download once from the Hugging Face hub)
    dinov2_vits14   ViT-S/14 DINOv2 patch tokens (AnomalyDINO). Good default for RGB.
    dinov2_vitb14   ViT-B/14 DINOv2, slower, sometimes better.
    wide_resnet50   WideResNet-50 layer2+layer3 with 3x3 neighbourhood pooling (PatchCore).
    raw             raw 8x8 pixel patches, no weights. A sanity baseline that suits the
                    geometry image, and the only option on a machine without the weights.

``InspectionModel`` combines up to three signals for one model key (part + resting face):
    rgb   PatchKNN on the canonical colour image
    geom  PatchKNN on the canonical geometry image (CAD depth residual, occupancy, height)
    blob  weight-free area of the largest region that disagrees with the CAD model
Each raw score is turned into a z-score using robust statistics of out-of-fold GOOD scores.
The part score is the max z over signals, after taking each signal's median over the frames
of one presentation. A part is DEFECT when that score exceeds ``threshold``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .canonical import blob_score

BACKBONES = {
    "dinov2_vits14": dict(kind="vit", timm="vit_small_patch14_dinov2.lvd142m", stride=14),
    "dinov2_vitb14": dict(kind="vit", timm="vit_base_patch14_dinov2.lvd142m", stride=14),
    "wide_resnet50": dict(kind="cnn", timm="wide_resnet50_2.tv_in1k", stride=8),
    "raw": dict(kind="raw", timm=None, stride=4),
}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------------------------
# Feature extractors
# ------------------------------------------------------------------------------------------
class Extractor(torch.nn.Module):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        if name not in BACKBONES:
            raise ValueError(f"unknown backbone '{name}', choose from {list(BACKBONES)}")
        cfg = BACKBONES[name]
        self.name, self.kind, self.stride = name, cfg["kind"], cfg["stride"]
        self.pretrained = pretrained
        if self.kind == "vit":
            import timm
            self.net = timm.create_model(cfg["timm"], pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        elif self.kind == "cnn":
            import timm
            self.net = timm.create_model(cfg["timm"], pretrained=pretrained, features_only=True, out_indices=(2, 3))
        else:
            self.net = None
        if self.net is not None:
            self.net.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) float in [0, 1]. Returns (B, C, H/stride, W/stride)."""
        B, _, H, W = x.shape
        if self.kind == "raw":
            xr = x - 0.5
            k = 2 * self.stride
            pad = (k - self.stride) // 2
            p = F.unfold(xr, kernel_size=k, stride=self.stride, padding=pad)          # (B, 3k^2, L)
            return p.view(B, -1, H // self.stride, W // self.stride)
        xn = (x - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
        if self.kind == "vit":
            tok = self.net.forward_features(xn)                                      # (B, P+N, C)
            npre = getattr(self.net, "num_prefix_tokens", 1)
            tok = tok[:, npre:, :]
            h, w = H // self.stride, W // self.stride
            return tok.transpose(1, 2).reshape(B, -1, h, w)
        f2, f3 = self.net(xn)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], 1)


# ------------------------------------------------------------------------------------------
# Memory-bank detector
# ------------------------------------------------------------------------------------------
def greedy_coreset(x: torch.Tensor, n: int, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """PatchCore's greedy k-centre subsampling (on a random projection). Returns indices."""
    N = x.shape[0]
    if n >= N:
        return torch.arange(N, device=x.device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = x.float()
    if z.shape[1] > proj_dim:
        P = torch.randn(z.shape[1], proj_dim, generator=g).to(z) / math.sqrt(proj_dim)
        z = z @ P
    idx = [int(torch.randint(N, (1,), generator=g))]
    mind = torch.cdist(z, z[idx[0]:idx[0] + 1]).squeeze(1)
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        idx.append(i)
        mind = torch.minimum(mind, torch.cdist(z, z[i:i + 1]).squeeze(1))
    return torch.tensor(idx, device=x.device)


class PatchKNN:
    def __init__(self, backbone: str = "dinov2_vits14", image_size: int = 448, pretrained: bool = True,
                 device: Optional[str] = None, bank_limit: int = 40000, coreset: str = "greedy",
                 top_frac: float = 0.01, fg_thresh: float = 0.3, extractor: Optional[Extractor] = None):
        self.backbone, self.image_size, self.pretrained = backbone, int(image_size), bool(pretrained)
        self.device = device or default_device()
        self.bank_limit, self.coreset, self.top_frac, self.fg_thresh = int(bank_limit), coreset, float(top_frac), float(fg_thresh)
        self.ext = (extractor or Extractor(backbone, pretrained)).to(self.device)
        self.bank: Optional[torch.Tensor] = None

    # -- preprocessing ------------------------------------------------------------------------
    def _size(self, h: int, w: int) -> Tuple[int, int]:
        s = self.ext.stride
        scale = self.image_size / max(h, w)
        return max(s, int(round(h * scale / s)) * s), max(s, int(round(w * scale / s)) * s)

    @torch.no_grad()
    def embed(self, img: np.ndarray, region: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
        """Patch features (h*w, C) and the foreground patch mask (h, w)."""
        H, W = self._size(*img.shape[:2])
        im = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA if W < img.shape[1] else cv2.INTER_LINEAR)
        x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].float().div(255).to(self.device)
        f = self.ext(x)[0]                                     # (C, h, w)
        C, h, w = f.shape
        fg = cv2.resize(region.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > self.fg_thresh
        return f.reshape(C, -1).T.contiguous(), fg

    # -- training -----------------------------------------------------------------------------
    @torch.no_grad()
    def fg_features(self, img: np.ndarray, region: np.ndarray) -> torch.Tensor:
        """Foreground patch features only (what goes into the memory bank)."""
        f, fg = self.embed(img, region)
        return f[torch.from_numpy(fg.reshape(-1)).to(f.device)]

    @torch.no_grad()
    def fit_features(self, feats: Sequence[torch.Tensor], seed: int = 0) -> "PatchKNN":
        feats = [f for f in feats if f.shape[0]]
        if not feats:
            raise RuntimeError("no foreground patches in the training images")
        bank = torch.cat([f.to(self.device).float() for f in feats])
        if bank.shape[0] > self.bank_limit:
            if self.coreset == "greedy":
                idx = greedy_coreset(bank, self.bank_limit, seed=seed)
            else:
                g = torch.Generator(device="cpu").manual_seed(seed)
                idx = torch.randperm(bank.shape[0], generator=g)[: self.bank_limit].to(bank.device)
            bank = bank[idx]
        self.bank = bank.contiguous()
        return self

    def fit(self, items: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int = 0) -> "PatchKNN":
        return self.fit_features([self.fg_features(img, region) for img, region in items], seed=seed)

    # -- inference ----------------------------------------------------------------------------
    @torch.no_grad()
    def nn_dist(self, q: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        best = None
        for i in range(0, self.bank.shape[0], chunk):
            d = torch.cdist(q.float(), self.bank[i:i + chunk]).min(1).values
            best = d if best is None else torch.minimum(best, d)
        return best

    @torch.no_grad()
    def score_features(self, f: torch.Tensor, fg: np.ndarray) -> Tuple[float, np.ndarray]:
        amap = np.full(fg.shape, np.nan, np.float32)
        sel = fg.reshape(-1)
        if not sel.any():
            return 0.0, amap
        d = self.nn_dist(f[torch.from_numpy(sel).to(f.device)]).cpu().numpy()
        amap.reshape(-1)[sel] = d
        k = max(1, int(math.ceil(self.top_frac * len(d))))
        return float(np.sort(d)[-k:].mean()), amap

    @torch.no_grad()
    def score(self, img: np.ndarray, region: np.ndarray) -> Tuple[float, np.ndarray]:
        """(image score, anomaly map on the patch grid with NaN outside the region)."""
        return self.score_features(*self.embed(img, region))

    # -- persistence --------------------------------------------------------------------------
    def config(self) -> dict:
        return dict(backbone=self.backbone, image_size=self.image_size, pretrained=self.pretrained,
                    bank_limit=self.bank_limit, coreset=self.coreset, top_frac=self.top_frac, fg_thresh=self.fg_thresh)

    def state(self) -> dict:
        return dict(config=self.config(), bank=self.bank.half().cpu())

    @classmethod
    def from_state(cls, st: dict, device: Optional[str] = None, extractor_cache: Optional[dict] = None) -> "PatchKNN":
        cfg = dict(st["config"])
        ext = None
        if extractor_cache is not None:
            ck = (cfg["backbone"], cfg["pretrained"])
            if ck not in extractor_cache:
                extractor_cache[ck] = Extractor(cfg["backbone"], cfg["pretrained"])
            ext = extractor_cache[ck]
        m = cls(device=device, extractor=ext, **cfg)
        m.bank = st["bank"].to(m.device).float()
        return m


# ------------------------------------------------------------------------------------------
# Multi-signal model for one key
# ------------------------------------------------------------------------------------------
def robust_stats(x: Sequence[float], abs_floor: float, rel_floor: float = 0.02) -> Tuple[float, float]:
    """(centre, scale) of GOOD scores: median, and the spread of the upper tail.

    The scale is the larger of (p90 - median) / 1.28 and 1.4826 * MAD, so a signal with a
    heavy upper tail on GOOD parts gets a larger scale. Under max-fusion each signal then
    contributes about the same share of false rejects at a given threshold.
    """
    x = np.asarray(x, dtype=float)
    mu = float(np.median(x))
    mad = float(1.4826 * np.median(np.abs(x - mu)))
    tail = float((np.percentile(x, 90) - mu) / 1.2816) if len(x) >= 10 else 0.0
    return mu, max(mad, tail, abs_floor, rel_floor * abs(mu))


ABS_FLOOR = {"blob": 2.0}        # mm^2: a GOOD part may show a couple of mm^2 of noise


class InspectionModel:
    """All signals, normalisation and threshold for one model key."""

    def __init__(self, key: str, knn: Dict[str, PatchKNN], use_blob: bool, norm: Dict[str, Tuple[float, float]],
                 threshold: float, info: Optional[dict] = None):
        self.key, self.knn, self.use_blob = key, knn, use_blob
        self.norm, self.threshold, self.info = norm, float(threshold), info or {}

    @property
    def signals(self) -> List[str]:
        return list(self.knn) + (["blob"] if self.use_blob else [])

    def raw_scores(self, rgb: np.ndarray, geom: np.ndarray, region: np.ndarray, view=None,
                   want_maps: bool = False) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        raw, maps = {}, {}
        for name, det in self.knn.items():
            img = rgb if name == "rgb" else geom
            s, amap = det.score(img, region)
            raw[name] = s
            if want_maps:
                maps[name] = amap
        if self.use_blob and view is not None:
            raw["blob"] = blob_score(view)
        return raw, maps

    def z_scores(self, raw: Dict[str, float]) -> Dict[str, float]:
        return {k: (v - self.norm[k][0]) / self.norm[k][1] for k, v in raw.items() if k in self.norm}

    @staticmethod
    def aggregate(frame_z: Sequence[Dict[str, float]]) -> Tuple[float, Dict[str, float]]:
        """Median over frames per signal, then max over signals."""
        keys = sorted({k for z in frame_z for k in z})
        med = {k: float(np.median([z[k] for z in frame_z if k in z])) for k in keys}
        return (max(med.values()) if med else float("nan")), med

    # -- persistence --------------------------------------------------------------------------
    def save(self, out_dir: str) -> Path:
        out = Path(out_dir) / self.key
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(key=self.key, knn={k: d.state() for k, d in self.knn.items()}, use_blob=self.use_blob,
                        norm=self.norm, threshold=self.threshold, info=self.info), out / "model.pt")
        (out / "model.json").write_text(json.dumps(dict(
            key=self.key, signals=self.signals, threshold=self.threshold,
            norm={k: list(v) for k, v in self.norm.items()},
            knn={k: d.config() for k, d in self.knn.items()}, info=self.info), indent=1))
        return out

    @classmethod
    def load(cls, model_dir: str, device: Optional[str] = None,
             extractor_cache: Optional[dict] = None) -> "InspectionModel":
        st = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=False)
        knn = {k: PatchKNN.from_state(v, device, extractor_cache) for k, v in st["knn"].items()}
        return cls(st["key"], knn, st["use_blob"], {k: tuple(v) for k, v in st["norm"].items()},
                   st["threshold"], st.get("info", {}))


def amap_overlay(img: np.ndarray, amap: np.ndarray, vmax: Optional[float] = None) -> np.ndarray:
    """Upsample a patch anomaly map onto the canonical image (RGB uint8 in and out)."""
    a = np.nan_to_num(amap, nan=0.0)
    vmax = vmax or (np.nanmax(amap) if np.isfinite(amap).any() else 1.0) or 1.0
    a = cv2.resize(np.clip(a / vmax, 0, 1).astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(a, (0, 0), 2)
    heat = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return cv2.addWeighted(img, 0.55, heat, 0.45, 0)

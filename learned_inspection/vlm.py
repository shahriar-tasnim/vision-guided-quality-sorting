"""Vision-language-model inspection of canonical top views (cloud API, Claude by default).

The patch-kNN detector says *how unusual* a part looks. A VLM can say *what* is wrong and
*where*, in words, and needs no GOOD training set beyond a couple of reference images. This
module sends one part's canonical colour view (optionally its geometry image, and one or more
GOOD reference views of the same part and face) to the Claude API and gets back a structured
verdict:

    verdict            GOOD | DEFECT
    defect_probability 0..1, used as the part score for AUROC / AP
    defect_type        none, chip, notch, dent, hole, crack, scratch, ...
    location           coarse 3x3 position on the canonical view (top-left ... bottom-right)
    confidence         low | medium | high
    description        one or two sentences a person can read

It runs alongside the learned detector, not instead of it. ``vlm_evaluate.py`` runs it over a
logged dataset and reports the same part-level metrics as ``evaluate.py``.

Credentials: ``ant auth login`` (browser sign-in, Claude Console account) or
``export ANTHROPIC_API_KEY=...``. Nothing is read from the repository.

One-off check of a single image::

    python -m learned_inspection.vlm --rgb part.png --geom part_geom.png --ref good1.png --res-mm 0.5
"""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence

import cv2
import numpy as np
from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

DefectType = Literal["none", "chip", "notch", "dent", "hole", "crack", "scratch", "missing_material",
                     "extra_material", "discoloration", "contamination", "deformation", "other"]
Location = Literal["none", "top-left", "top", "top-right", "left", "center", "right",
                   "bottom-left", "bottom", "bottom-right", "edge", "whole-part"]


class VLMVerdict(BaseModel):
    """Structured answer the model must return (enforced by structured outputs)."""
    description: str
    verdict: Literal["GOOD", "DEFECT"]
    defect_probability: float
    defect_type: DefectType
    location: Location
    confidence: Literal["low", "medium", "high"]


SYSTEM_PROMPT = """\
You are the visual quality inspector of a robotic sorting cell. A wrist-mounted RGB-D camera \
looks down at machined/printed parts lying on a table. Each part is shown to you as a \
pose-normalised, metric top view of its upper face, rendered from the measured pose and the \
part's CAD model:

* The same point on the part always lands on the same pixel, whatever the part's position or \
rotation on the table. A GOOD reference view of the same part and face is therefore aligned \
pixel-for-pixel with the part under inspection, except that symmetric parts may appear \
rotated by 180 degrees (and square faces by 90 degrees). Treat such rotations as normal.
* Black pixels are background, table, or cells hidden from the camera. A thin band along the \
outline is deliberately masked, so slightly ragged or dark outer edges are normal.
* The scale is given in each request (millimetres per pixel).

When a GEOMETRY image is included, it encodes the depth measurement against the CAD model:
* red channel: depth residual. Mid grey (128) = matches CAD; brighter = material missing \
(surface lower than CAD, e.g. a dent, chip or hole); darker = extra material.
* green channel: occupancy vs CAD. 255 = CAD expects material but none was seen \
(missing corner, notch, hole); 0 = material where CAD expects none; 128 = as expected.
* blue channel: measured height above the table, scaled to the part height.
Depth noise is about 1-2 mm, so small speckle or a faint uniform tint is sensor noise. \
A coherent blob or a clean region of missing occupancy is a real geometric defect.

A DEFECT is any physical damage or manufacturing fault visible on the top face: chipped or \
broken corners and edges, notches, dents, holes that are not in the reference, cracks, deep \
scratches, missing or extra material, warping, burns/discolouration, or contamination stuck \
to the part. Lighting changes, mild glare, small colour shifts, slight blur, sensor noise and \
small misalignment against the reference are NOT defects.

Compare the part against the GOOD reference(s) when given, decide, and fill in every field:
* description: one or two plain sentences on what you see and why you decided.
* defect_probability: your calibrated probability, 0.0 to 1.0, that the part is defective. \
Use the whole range; reserve values near 0 or 1 for clear cases.
* location: where on the image the main defect is (3x3 grid, 'edge' for along an outline, \
'whole-part' for global issues, 'none' if GOOD).
* defect_type 'none' and location 'none' for GOOD parts."""


# ----------------------------------------------------------------------------------------------
def _png_block(img_rgb: np.ndarray, min_long_side: int, cache: bool = False) -> dict:
    """RGB uint8 image -> base64 PNG image content block (upscaled so small crops stay legible)."""
    img = np.ascontiguousarray(img_rgb)
    h, w = img.shape[:2]
    s = max(1.0, min_long_side / max(h, w))
    if s > 1.0:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(buf.tobytes()).decode("ascii")}}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def load_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@dataclass
class Reference:
    """A GOOD reference: canonical colour view, optional geometry image."""
    rgb: np.ndarray
    geom: Optional[np.ndarray] = None


@dataclass
class VLMResult:
    verdict: Optional[VLMVerdict]
    model: str = ""
    stop_reason: str = ""
    error: Optional[str] = None
    usage: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict is not None

    @property
    def score(self) -> float:
        return float(np.clip(self.verdict.defect_probability, 0.0, 1.0)) if self.verdict else float("nan")

    def to_dict(self) -> dict:
        return dict(verdict=self.verdict.model_dump() if self.verdict else None, model=self.model,
                    stop_reason=self.stop_reason, error=self.error, usage=self.usage)


class VLMInspector:
    """Ask a Claude model whether a canonical part view shows a defect."""

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT, use_geom: bool = True,
                 min_long_side: int = 768, max_tokens: int = 16000, fallback: bool = True, client=None):
        if client is None:
            import anthropic   # imported here so the rest of the package works without it
            client = anthropic.Anthropic()   # ANTHROPIC_API_KEY or an `ant auth login` profile
        self.client = client
        self.model = model
        self.effort = effort
        self.use_geom = use_geom
        self.min_long_side = min_long_side
        self.max_tokens = max_tokens
        self.fallback = fallback

    # ------------------------------------------------------------------
    def build_content(self, rgb: np.ndarray, geom: Optional[np.ndarray] = None,
                      refs: Sequence[Reference] = (), res_mm: Optional[float] = None,
                      part: str = "") -> List[dict]:
        """User-message content. References come first and end in a cache breakpoint, so every
        part of the same key re-uses them from the prompt cache."""
        geom = geom if self.use_geom else None
        content: List[dict] = []
        scale = f"{res_mm:g} mm per pixel at the original resolution" if res_mm else "unknown"
        if refs:
            content.append({"type": "text", "text": f"GOOD reference views of part '{part or 'unknown'}' "
                                                    f"(scale: {scale})."})
            for i, r in enumerate(refs):
                last_ref = i == len(refs) - 1
                content.append({"type": "text", "text": f"Reference {i + 1} - colour:"})
                rg = r.geom if self.use_geom else None
                content.append(_png_block(r.rgb, self.min_long_side, cache=last_ref and rg is None))
                if rg is not None:
                    content.append({"type": "text", "text": f"Reference {i + 1} - geometry:"})
                    content.append(_png_block(rg, self.min_long_side, cache=last_ref))
        content.append({"type": "text", "text": f"PART UNDER INSPECTION '{part or 'unknown'}' "
                                                f"(scale: {scale}) - colour:"})
        content.append(_png_block(rgb, self.min_long_side))
        if geom is not None:
            content.append({"type": "text", "text": "PART UNDER INSPECTION - geometry:"})
            content.append(_png_block(geom, self.min_long_side))
        content.append({"type": "text", "text": "Inspect the part and return your verdict."})
        return content

    def inspect(self, rgb: np.ndarray, geom: Optional[np.ndarray] = None, refs: Sequence[Reference] = (),
                res_mm: Optional[float] = None, part: str = "") -> VLMResult:
        import anthropic
        kw = dict(model=self.model, max_tokens=self.max_tokens,
                  system=[{"type": "text", "text": SYSTEM_PROMPT}],
                  messages=[{"role": "user", "content": self.build_content(rgb, geom, refs, res_mm, part)}],
                  output_config={"effort": self.effort}, output_format=VLMVerdict)
        if self.fallback:   # re-run a policy decline on a fallback model inside the same call
            kw.update(betas=[FALLBACK_BETA], fallbacks="default")
        try:
            resp = self.client.beta.messages.parse(**kw)
        except anthropic.BadRequestError as e:
            return VLMResult(None, self.model, error=f"bad request: {e.message}")
        except anthropic.AuthenticationError:
            return VLMResult(None, self.model, error="authentication failed: run `ant auth login` "
                                                     "or set ANTHROPIC_API_KEY")
        except anthropic.RateLimitError:
            return VLMResult(None, self.model, error="rate limited after retries")
        except anthropic.APIStatusError as e:
            return VLMResult(None, self.model, error=f"API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return VLMResult(None, self.model, error=f"connection error: {e}")
        u = resp.usage
        usage = {k: getattr(u, k, None) or 0 for k in
                 ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
        if resp.stop_reason == "refusal":
            return VLMResult(None, resp.model, resp.stop_reason, "model declined", usage)
        if resp.stop_reason == "max_tokens":
            return VLMResult(None, resp.model, resp.stop_reason, "hit max_tokens", usage)
        try:
            verdict = resp.parsed_output
        except Exception as e:   # malformed JSON should not happen with structured outputs
            return VLMResult(None, resp.model, resp.stop_reason, f"parse error: {e}", usage)
        if verdict is None:
            return VLMResult(None, resp.model, resp.stop_reason, "no structured output", usage)
        return VLMResult(verdict, resp.model, resp.stop_reason, None, usage)


# ----------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb", required=True, help="canonical colour view (PNG)")
    ap.add_argument("--geom", help="canonical geometry image of the same frame")
    ap.add_argument("--ref", nargs="*", default=[], help="GOOD reference colour views")
    ap.add_argument("--ref-geom", nargs="*", default=[], help="geometry images of the references (same order)")
    ap.add_argument("--part", default="", help="part name / key, e.g. rectangle_h30")
    ap.add_argument("--res-mm", type=float, default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--no-geom", action="store_true", help="send the colour view only")
    ap.add_argument("--no-fallback", action="store_true", help="disable server-side refusal fallback")
    a = ap.parse_args(argv)

    rg = [load_rgb(p) for p in a.ref_geom]
    refs = [Reference(load_rgb(p), rg[i] if i < len(rg) else None) for i, p in enumerate(a.ref)]
    insp = VLMInspector(a.model, a.effort, use_geom=not a.no_geom, fallback=not a.no_fallback)
    res = insp.inspect(load_rgb(a.rgb), load_rgb(a.geom) if a.geom else None, refs, a.res_mm, a.part)
    print(json.dumps(res.to_dict(), indent=1))
    return res


if __name__ == "__main__":
    main()

"""Offline tests for the VLM inspector: no API key, no network, no torch.

    python -m pytest -q learned_inspection/tests/test_vlm.py
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

anthropic = pytest.importorskip("anthropic")
from learned_inspection import vlm, vlm_evaluate  # noqa: E402


def _img(seed, h=60, w=100):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def _verdict(p, defect=None):
    d = p > 0.5 if defect is None else defect
    return vlm.VLMVerdict(description="x", verdict="DEFECT" if d else "GOOD", defect_probability=p,
                          defect_type="chip" if d else "none", location="top-left" if d else "none",
                          confidence="high")


class FakeClient:
    """Stands in for anthropic.Anthropic(); returns a canned parsed response."""

    def __init__(self, fn):
        self.calls = []
        self.fn = fn
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kw):
        self.calls.append(kw)
        v, stop = self.fn(kw)
        usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(parsed_output=v, stop_reason=stop, model=kw["model"], usage=usage)


def test_content_puts_cache_breakpoint_on_last_reference():
    insp = vlm.VLMInspector(client=FakeClient(None))
    refs = [vlm.Reference(_img(1), _img(2)), vlm.Reference(_img(3), _img(4))]
    content = insp.build_content(_img(5), _img(6), refs, 0.5, "rectangle_h30")
    imgs = [c for c in content if c["type"] == "image"]
    assert len(imgs) == 6
    cached = [i for i, c in enumerate(content) if "cache_control" in c]
    assert len(cached) == 1 and content[cached[0]] is imgs[3]     # geometry of the last reference
    assert content[-1]["type"] == "text"
    # small crops are upscaled to min_long_side
    png = np.frombuffer(__import__("base64").b64decode(imgs[0]["source"]["data"]), np.uint8)
    assert max(cv2.imdecode(png, cv2.IMREAD_COLOR).shape[:2]) == 768


def test_no_geom_sends_colour_only():
    insp = vlm.VLMInspector(use_geom=False, client=FakeClient(None))
    content = insp.build_content(_img(5), _img(6), [vlm.Reference(_img(1), _img(2))])
    assert sum(c["type"] == "image" for c in content) == 2


def test_inspect_request_and_refusal():
    fc = FakeClient(lambda kw: (_verdict(0.9), "end_turn"))
    res = vlm.VLMInspector(client=fc).inspect(_img(1), _img(2))
    kw = fc.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["output_format"] is vlm.VLMVerdict
    assert kw["output_config"] == {"effort": "medium"} and kw["fallbacks"] == "default"
    assert res.ok and res.score == pytest.approx(0.9) and res.verdict.defect_type == "chip"

    fc = FakeClient(lambda kw: (None, "refusal"))
    res = vlm.VLMInspector(client=fc, fallback=False).inspect(_img(1))
    assert not res.ok and res.error == "model declined" and "fallbacks" not in fc.calls[0]


class _Handler(BaseHTTPRequestHandler):
    bodies = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        _Handler.bodies.append((dict(self.headers), body))
        answer = _verdict(0.8).model_dump_json()
        msg = dict(id="msg_1", type="message", role="assistant", model=body["model"], stop_reason="end_turn",
                   stop_sequence=None, content=[{"type": "text", "text": answer}],
                   usage=dict(input_tokens=100, output_tokens=20, cache_read_input_tokens=50,
                              cache_creation_input_tokens=0))
        data = json.dumps(msg).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_real_sdk_request_shape():
    """Drive the real SDK against a local stub server: checks the wire format end to end."""
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = anthropic.Anthropic(api_key="test", base_url=f"http://127.0.0.1:{srv.server_port}", max_retries=0)
        res = vlm.VLMInspector(client=client).inspect(_img(1), _img(2), [vlm.Reference(_img(3))], 0.5, "cube_h40")
    finally:
        srv.shutdown()
    headers, body = _Handler.bodies[-1]
    assert res.ok and res.score == pytest.approx(0.8), res.error
    assert res.usage["cache_read_input_tokens"] == 50
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default" and "server-side-fallback" in headers.get("anthropic-beta", "")
    assert "thinking" not in body and "temperature" not in body


def _write_dataset(root: Path, key="rectangle_h30", n_good=3, n_defect=3):
    for lab, n in (("good", n_good), ("defect", n_defect)):
        for i in range(n):
            sid = f"{lab}{i}"
            frames = []
            for f in range(3):
                name = f"{sid}_f{f:02d}"
                for kind in ("rgb", "geom"):
                    (root / key / kind / lab).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(root / key / kind / lab / f"{name}.png"), _img(i * 10 + f))
                (root / key / "view" / lab).mkdir(parents=True, exist_ok=True)
                (root / key / "view" / lab / f"{name}.npz").write_bytes(b"")
                frames.append(dict(name=name, idx=f))
            meta = dict(sid=sid, key=key, label=lab.upper(), res_mm=0.5, frames=frames,
                        rules=dict(is_good=(lab == "good") or i == 2),
                        defect_type="corner_chip" if lab == "defect" else None,
                        severity="large" if lab == "defect" else None)
            (root / key / "meta" / lab).mkdir(parents=True, exist_ok=True)
            (root / key / "meta" / lab / f"{sid}.json").write_text(json.dumps(meta))


def test_vlm_evaluate_metrics_and_resume(tmp_path):
    _write_dataset(tmp_path / "test")
    _write_dataset(tmp_path / "train", n_defect=0)
    # VLM says DEFECT on defect1/defect2, misses defect0, one false alarm on good2
    probs = {"good0": 0.05, "good1": 0.1, "good2": 0.6, "defect0": 0.3, "defect1": 0.9, "defect2": 0.95}

    order = iter(["good0", "good1", "good2", "defect0", "defect1", "defect2"])   # workers=1 keeps order

    def fn(kw):
        texts = [c["text"] for c in kw["messages"][0]["content"] if c["type"] == "text"]
        assert any("Reference 2" in t for t in texts)        # two GOOD refs from --refs
        return _verdict(probs[next(order)]), "end_turn"

    fc = FakeClient(fn)
    args = ["--data", str(tmp_path / "test"), "--refs", str(tmp_path / "train"), "--out", str(tmp_path / "out"),
            "--workers", "1"]
    rep = vlm_evaluate.main(args, inspector=vlm.VLMInspector(client=fc))["rectangle_h30"]
    assert len(fc.calls) == 6                                  # one frame per part by default
    assert rep["n_good"] == 3 and rep["n_defect"] == 3
    assert rep["auroc"] == pytest.approx(8 / 9)
    assert rep["vlm"]["TP"] == 2 and rep["vlm"]["FP"] == 1 and rep["vlm"]["FN"] == 1
    assert rep["rules"]["TP"] == 2 and rep["rules_or_vlm"]["TP"] == 3
    assert rep["type_named_correctly"] == 1.0
    assert (tmp_path / "out" / "vlm_scores.csv").exists()

    # second run: everything cached, no API calls
    fc2 = FakeClient(lambda kw: pytest.fail("should not call the API"))
    rep2 = vlm_evaluate.main(args, inspector=vlm.VLMInspector(client=fc2))["rectangle_h30"]
    assert rep2["auroc"] == pytest.approx(rep["auroc"])

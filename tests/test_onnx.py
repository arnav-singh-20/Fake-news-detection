"""ONNX export, ONNX Runtime inference and PyTorch parity, on a tiny untrained model (no downloads)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from make_dummy_model import make  # noqa: E402

from src.export_onnx import export  # noqa: E402
from src.predictor import OnnxPredictor, TransformerPredictor  # noqa: E402

TEXTS = [
    "The city council voted on Tuesday to approve the new budget, officials said. " * 6,
    "BREAKING secret the media does not want you to know about the election. " * 4,
    "Short text.",
    "word " * 800,  # longer than max_len: must be truncated, not crash
]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    src = make(d / "torch", tiny=True)
    export(src, d / "onnx", max_len=64, quantize=True)
    return src, d / "onnx"


def test_files_written(models):
    _, onnx_dir = models
    for f in ("model.onnx", "model.int8.onnx", "meta.json", "tokenizer_config.json"):
        assert (onnx_dir / f).exists()


def test_fp32_matches_pytorch(models):
    src, onnx_dir = models
    ref = TransformerPredictor(src, max_len=64).proba(TEXTS)
    got = OnnxPredictor(onnx_dir, variant="fp32", max_len=64).proba(TEXTS)
    np.testing.assert_allclose(got, ref, atol=1e-4)


def test_int8_close_to_pytorch(models):
    src, onnx_dir = models
    ref = TransformerPredictor(src, max_len=64).proba(TEXTS)
    got = OnnxPredictor(onnx_dir, variant="int8", max_len=64).proba(TEXTS)
    assert np.max(np.abs(got - ref)) < 0.1


def test_order_and_batching_invariant(models):
    """proba sorts by length internally; results must still line up with the inputs."""
    _, onnx_dir = models
    p = OnnxPredictor(onnx_dir, variant="fp32", max_len=64)
    all_at_once = p.proba(TEXTS, batch_size=2)
    one_by_one = np.array([p.proba([t])[0] for t in TEXTS])
    np.testing.assert_allclose(all_at_once, one_by_one, atol=1e-5)


def test_predict_and_explain_shape(models):
    _, onnx_dir = models
    out = OnnxPredictor(onnx_dir, variant="int8", max_len=64).predict(TEXTS[0], explain=True)
    assert out["label"] in {"FAKE", "REAL"}
    assert 0 <= out["p_fake"] <= 1
    assert isinstance(out["explanation"], list)


def test_info_reports_runtime(models):
    _, onnx_dir = models
    assert "ONNX Runtime" in OnnxPredictor(onnx_dir, variant="int8").info()["model"]

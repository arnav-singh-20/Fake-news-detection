"""Export the fine-tuned transformer to ONNX, optionally quantize it to INT8, and verify parity.

    python -m src.export_onnx                         # models/transformer -> models/onnx
    python -m src.export_onnx --no-quantize
    python -m src.export_onnx --model-dir models/transformer --out-dir models/onnx --opset 17

Writes to the output directory:
    model.onnx        FP32 graph, dynamic batch and sequence axes
    model.int8.onnx   dynamic INT8 quantization (skipped with --no-quantize)
    tokenizer files   copied so the directory is self-contained
    meta.json         training meta plus export info and the parity report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .train_baselines import MODELS_DIR

ONNX_DIR = MODELS_DIR / "onnx"
SAMPLE_TEXTS = [
    "The city council voted on Tuesday to approve the new budget, officials said. " * 8,
    "BREAKING: shocking secret the media does not want you to know about the election, insiders reveal. " * 6,
    "Researchers published a study on regional unemployment figures, and economists responded cautiously. " * 12,
    "Short text with only a handful of words.",
]


def _input_names(tokenizer) -> list[str]:
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in tokenizer.model_input_names]
    return names or ["input_ids", "attention_mask"]


def export(model_dir: Path, out_dir: Path, max_len: int = 256, opset: int = 17, quantize: bool = True) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    model.config.return_dict = False
    names = _input_names(tok)

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *args):
            return self.m(**dict(zip(names, args)))[0]

    enc = tok(SAMPLE_TEXTS[:2], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    args = tuple(enc[n] for n in names)
    fp32 = out_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            Wrapper(model), args, str(fp32), input_names=names, output_names=["logits"],
            dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "logits": {0: "batch"}},
            opset_version=opset, dynamo=False,
        )
    files = {"fp32": fp32.name}

    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        int8 = out_dir / "model.int8.onnx"
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
        files["int8"] = int8.name

    tok.save_pretrained(out_dir)
    src_meta = json.loads((model_dir / "meta.json").read_text()) if (model_dir / "meta.json").exists() else {}
    meta = {**src_meta, "max_len": max_len, "onnx": {"opset": opset, "inputs": names, "files": files}}
    meta["onnx"]["parity"] = check_parity(model_dir, out_dir, max_len)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def check_parity(model_dir: Path, out_dir: Path, max_len: int = 256) -> dict:
    """Compare each ONNX variant with the PyTorch model on a few texts."""
    from .predictor import OnnxPredictor, TransformerPredictor

    ref = TransformerPredictor(model_dir, max_len=max_len)
    ref_p = ref.proba(SAMPLE_TEXTS)
    report = {}
    for variant in ("fp32", "int8"):
        if not (out_dir / ("model.onnx" if variant == "fp32" else "model.int8.onnx")).exists():
            continue
        p = OnnxPredictor(out_dir, variant=variant, max_len=max_len).proba(SAMPLE_TEXTS)
        report[variant] = {
            "max_abs_diff_p_fake": round(float(np.max(np.abs(p - ref_p))), 6),
            "label_agreement": float(np.mean((p >= 0.5) == (ref_p >= 0.5))),
        }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(MODELS_DIR / "transformer"))
    ap.add_argument("--out-dir", default=str(ONNX_DIR))
    ap.add_argument("--max-len", type=int, default=None, help="Defaults to the max_len stored in meta.json (256)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args()

    model_dir, out_dir = Path(args.model_dir), Path(args.out_dir)
    if not (model_dir / "config.json").exists():
        raise SystemExit(f"No fine-tuned transformer in {model_dir}. Run src.train_transformer first.")
    meta_path = model_dir / "meta.json"
    max_len = args.max_len or (json.loads(meta_path.read_text()).get("max_len", 256) if meta_path.exists() else 256)

    meta = export(model_dir, out_dir, max_len, args.opset, quantize=not args.no_quantize)
    for f in out_dir.glob("*.onnx"):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")
    print("Parity vs PyTorch:", json.dumps(meta["onnx"]["parity"], indent=2))


if __name__ == "__main__":
    main()

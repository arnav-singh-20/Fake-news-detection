"""Benchmark inference backends: PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8 (and the TF-IDF baseline).

    python -m src.benchmark                                  # uses models/transformer and models/onnx
    python -m src.benchmark --torch-dir models/transformer --onnx-dir models/onnx --threads 4
    python -m src.benchmark --backends torch onnx-fp32 onnx-int8 --batch-sizes 1 8 32 --runs 30

Each backend runs in its own subprocess so memory (peak RSS) is measured cleanly.
Reports latency p50/p95 per batch size, throughput, on-disk size, memory, the time of the occlusion
explanation used by /api/predict, and (when the labelled test split exists) accuracy / macro-F1.
Results go to reports/metrics/<dataset>/benchmark.json and reports/benchmark_<dataset>.md.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .metrics import METRICS_DIR
from .prepare import PROCESSED
from .train_baselines import MODELS_DIR

ROOT = Path(__file__).resolve().parents[1]
ALL_BACKENDS = ["torch", "torch-gpu", "onnx-fp32", "onnx-int8", "baseline"]
FILLER = ("The city council voted on Tuesday to approve the new budget, officials said, after weeks of debate "
          "over spending priorities, local taxes and the future of public transport in the region. ")


def load_texts(dataset: str, n: int, max_len_words: int = 400):
    """Return (texts, labels|None). Real cleaned test articles if available, otherwise synthetic text."""
    f = PROCESSED / dataset / "test.csv"
    if f.exists():
        import pandas as pd
        df = pd.read_csv(f, keep_default_na=False)
        return df["text_clean"].tolist()[:n], df["label"].values[:n]
    rng = np.random.default_rng(0)
    texts = [(FILLER * 40).split() for _ in range(n)]
    texts = [" ".join(t[: int(rng.integers(120, max_len_words))]) for t in texts]
    return texts, None


def build(backend: str, args):
    from . import predictor as P
    if backend.startswith("torch"):
        import torch
        torch.set_num_threads(args.threads)
        # "torch" is forced onto the CPU so it is compared like-for-like with ONNX Runtime on the CPU.
        return P.TransformerPredictor(args.torch_dir, device="cuda" if backend == "torch-gpu" else "cpu")
    if backend.startswith("onnx"):
        return P.OnnxPredictor(args.onnx_dir, variant=backend.split("-")[1], num_threads=args.threads)
    return P.BaselinePredictor()


def size_mb(backend: str, args) -> float:
    if backend.startswith("torch"):
        return sum(f.stat().st_size for f in Path(args.torch_dir).glob("*.safetensors")) / 1e6 or \
               sum(f.stat().st_size for f in Path(args.torch_dir).glob("*.bin")) / 1e6
    if backend.startswith("onnx"):
        return (Path(args.onnx_dir) / ("model.onnx" if backend.endswith("fp32") else "model.int8.onnx")).stat().st_size / 1e6
    return (MODELS_DIR / "baseline_logreg.joblib").stat().st_size / 1e6


def current_rss_mb() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def pct(a, q):
    return float(np.percentile(a, q))


def run_worker(args) -> dict:
    backend = args.worker
    texts, labels = load_texts(args.dataset, args.n_texts)
    rss_before = current_rss_mb()  # after imports, before the model is loaded
    pred = build(backend, args)
    pred.proba(texts[:4])  # warm-up (graph optimization, allocator, caches)
    res = {"backend": backend, "size_mb": round(size_mb(backend, args), 1), "latency_ms": {}}
    for bs in args.batch_sizes:
        times = []
        for r in range(args.runs + 3):
            batch = [texts[(r * bs + i) % len(texts)] for i in range(bs)]
            t = time.perf_counter()
            pred.proba(batch)
            times.append((time.perf_counter() - t) * 1000)
        times = times[3:]  # drop 3 extra warm-up runs
        res["latency_ms"][str(bs)] = {"p50": round(pct(times, 50), 2), "p95": round(pct(times, 95), 2),
                                      "throughput_per_s": round(bs / (np.median(times) / 1000), 1)}
    # The cost of one /api/predict call with explanations (about 150 occlusion re-scores of the article).
    long_text = max(texts, key=len)
    ex = []
    for _ in range(max(3, args.runs // 5)):
        t = time.perf_counter()
        pred.predict(long_text, explain=True)
        ex.append((time.perf_counter() - t) * 1000)
    res["predict_with_explain_ms"] = {"p50": round(pct(ex, 50), 1), "p95": round(pct(ex, 95), 1)}
    # Extra memory the backend needs on top of the interpreter and imports (peak during the whole benchmark).
    res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - rss_before, 1)
    if labels is not None:
        from .metrics import compute
        p = pred.proba(texts)
        m = compute(labels, (p >= 0.5).astype(int), p)
        res["quality"] = {"n": len(texts), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
    return res


def available(backend: str, args) -> bool:
    if backend == "torch-gpu":
        try:
            import torch
            return torch.cuda.is_available() and (Path(args.torch_dir) / "config.json").exists()
        except ImportError:
            return False
    if backend == "torch":
        return (Path(args.torch_dir) / "config.json").exists()
    if backend.startswith("onnx"):
        return (Path(args.onnx_dir) / ("model.onnx" if backend.endswith("fp32") else "model.int8.onnx")).exists()
    return (MODELS_DIR / "baseline_logreg.joblib").exists()


def markdown(results: list[dict], batch_sizes, threads: int, synthetic: bool) -> str:
    base = next((r for r in results if r["backend"] == "torch"), None)
    lines = [f"# Inference benchmark ({threads} CPU threads)", "",
             "`torch` and `onnx-*` run on the CPU; `torch-gpu` (if present) runs on the GPU and is shown for reference.", ""]
    if synthetic:
        lines += ["> Synthetic text and/or untrained weights: latency, size and memory are valid, quality columns "
                  "are not reported.", ""]
    hdr = ["Backend", "Size MB", "Model memory MB (peak RSS delta)"] + [f"bs={b} p50 / p95 ms" for b in batch_sizes] + \
          ["Throughput/s (largest bs)", "predict+explain p50 ms"]
    if any("quality" in r for r in results):
        hdr += ["Accuracy", "Macro-F1"]
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in results:
        row = [r["backend"], r["size_mb"], r["peak_rss_mb"]]
        row += [f"{r['latency_ms'][str(b)]['p50']} / {r['latency_ms'][str(b)]['p95']}" for b in batch_sizes]
        row += [r["latency_ms"][str(batch_sizes[-1])]["throughput_per_s"], r["predict_with_explain_ms"]["p50"]]
        if "quality" in r:
            row += [r["quality"]["accuracy"], r["quality"]["macro_f1"]]
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    if base:
        lines += ["", "Speed-up vs PyTorch FP32 (p50 latency, predict+explain):", ""]
        for r in results:
            if r is base or r["backend"] in ("baseline", "torch-gpu"):
                continue
            sp = {b: round(base["latency_ms"][str(b)]["p50"] / r["latency_ms"][str(b)]["p50"], 2) for b in batch_sizes}
            ex = round(base["predict_with_explain_ms"]["p50"] / r["predict_with_explain_ms"]["p50"], 2)
            lines.append(f"- {r['backend']}: " + ", ".join(f"bs={b} {v}x" for b, v in sp.items()) +
                         f", predict+explain {ex}x, size {round(base['size_mb'] / r['size_mb'], 2)}x smaller")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="mcintire")
    ap.add_argument("--torch-dir", default=str(MODELS_DIR / "transformer"))
    ap.add_argument("--onnx-dir", default=str(MODELS_DIR / "onnx"))
    ap.add_argument("--backends", nargs="+", default=ALL_BACKENDS, choices=ALL_BACKENDS)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--n-texts", type=int, default=623, help="Test articles used (also for quality)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out-name", default="benchmark")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        print("RESULT " + json.dumps(run_worker(args)))
        return

    results = []
    for b in args.backends:
        if not available(b, args):
            print(f"skip {b}: model files not found")
            continue
        cmd = [sys.executable, "-m", "src.benchmark", "--worker", b, "--dataset", args.dataset,
               "--torch-dir", args.torch_dir, "--onnx-dir", args.onnx_dir, "--runs", str(args.runs),
               "--n-texts", str(args.n_texts), "--threads", str(args.threads),
               "--batch-sizes", *map(str, args.batch_sizes)]
        print(f"benchmarking {b} ...", flush=True)
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        line = next((l for l in out.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line is None:
            print(out.stderr[-2000:])
            raise SystemExit(f"{b} failed")
        results.append(json.loads(line[7:]))

    synthetic = not (PROCESSED / args.dataset / "test.csv").exists()
    (METRICS_DIR / args.dataset).mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / args.dataset / f"{args.out_name}.json").write_text(
        json.dumps({"threads": args.threads, "synthetic_inputs": synthetic, "results": results}, indent=2))
    md = markdown(results, args.batch_sizes, args.threads, synthetic)
    (ROOT / "reports" / f"{args.out_name}_{args.dataset}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

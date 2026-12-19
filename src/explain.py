from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .metrics import FIG_DIR, METRICS_DIR, save_json
from .predictor import load_predictor
from .prepare import PROCESSED


def plot_top_features(tops: dict, path, k: int = 15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fake = tops["fake"][:k]
    real = tops["real"][:k]
    names = [n.replace("word__", "").replace("char__", "chr:") for n, _ in real[::-1]] + \
            [n.replace("word__", "").replace("char__", "chr:") for n, _ in fake[::-1]]
    vals = [v for _, v in real[::-1]] + [v for _, v in fake[::-1]]
    colors = ["#2563eb" if v < 0 else "#dc2626" for v in vals]
    fig, ax = plt.subplots(figsize=(6.5, 7.5), dpi=150)
    ax.barh(range(len(vals)), vals, color=colors, height=0.7)
    ax.set_yticks(range(len(vals)), names, fontsize=8)
    ax.axvline(0, color="#6b7280", lw=0.8)
    ax.set_xlabel("Logistic regression coefficient  (← real   |   fake →)")
    ax.set_title("Strongest features, TF-IDF + Logistic Regression", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="mcintire")
    ap.add_argument("--model", default="auto", choices=["auto", "baseline", "transformer", "onnx"])
    ap.add_argument("--n-errors", type=int, default=10)
    args = ap.parse_args()

    tops_path = METRICS_DIR / args.dataset / "top_features.json"
    if tops_path.exists():
        tops = json.loads(tops_path.read_text())["cleaned"]
        plot_top_features(tops, FIG_DIR / args.dataset / "top_features.png")

    predictor = load_predictor(args.model)
    test = pd.read_csv(PROCESSED / args.dataset / "test.csv", keep_default_na=False)
    p = predictor.proba(test["text_clean"].tolist())
    pred = (p >= 0.5).astype(int)
    wrong = np.where(pred != test["label"].values)[0]
    wrong = wrong[np.argsort(-np.abs(p[wrong] - 0.5))][: args.n_errors]

    errors = []
    for i in wrong:
        text = test["text_clean"].iloc[i]
        errors.append({
            "true": "FAKE" if test["label"].iloc[i] else "REAL",
            "predicted": "FAKE" if pred[i] else "REAL",
            "p_fake": round(float(p[i]), 4),
            "snippet": text[:400],
            "top_words": predictor.explain(text, float(p[i]), top_k=8, max_words=120),
        })
    save_json({"model": predictor.kind, "n_test_errors": int((pred != test["label"].values).sum()),
               "n_test": len(test), "most_confident_errors": errors}, "error_analysis", args.dataset)
    print(f"{len(errors)} confident errors written to reports/metrics/{args.dataset}/error_analysis.json")
    for e in errors[:3]:
        print(f"\n[{e['true']} predicted {e['predicted']} p_fake={e['p_fake']}] {e['snippet'][:200]}...")
        print("   drivers:", [(w["word"], w["impact"]) for w in e["top_words"][:5]])


if __name__ == "__main__":
    main()

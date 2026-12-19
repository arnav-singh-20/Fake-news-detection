from __future__ import annotations

import argparse
import json

from .metrics import FIG_DIR, METRICS_DIR, REPORTS

NAMES = {"logreg": "TF-IDF + Logistic Regression", "linear_svm": "TF-IDF + Linear SVM",
         "naive_bayes": "TF-IDF + Complement NB"}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def row(name, r):
    t, o = r.get("test", {}), r.get("ood", {})
    return (f"| {name} | {pct(t.get('accuracy'))} | {pct(t.get('macro_f1'))} | {pct(t.get('roc_auc'))} "
            f"| {pct(o.get('accuracy'))} | {pct(o.get('macro_f1'))} | {pct(o.get('roc_auc'))} |")


def plot(models, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [m[0].replace("TF-IDF + ", "") for m in models]
    test = [100 * m[1]["test"]["macro_f1"] for m in models]
    ood = [100 * m[1]["ood"]["macro_f1"] for m in models]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    b1 = ax.bar(x - 0.19, test, 0.36, label="In-domain test", color="#1f4e8c")
    b2 = ax.bar(x + 0.19, ood, 0.36, label="Out-of-domain (LIAR)", color="#e08a3c")
    ax.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    ax.axhline(50, color="#9ca3af", lw=0.8, ls="--")
    ax.text(len(labels) - 0.5, 51, "chance", fontsize=8, color="#6b7280", ha="right")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy on familiar sources vs. an unseen domain", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mcintire")
    args = ap.parse_args()
    mdir = METRICS_DIR / args.dataset

    base = json.loads((mdir / "baselines.json").read_text())
    models = [(NAMES.get(r["model"], r["model"]), r) for r in base["models"]]
    if (mdir / "transformer.json").exists():
        tr = json.loads((mdir / "transformer.json").read_text())
        models.append((f"Fine-tuned {tr['model'].split('/')[-1]}", tr))

    stats_path = REPORTS.parent / "data" / "processed" / args.dataset / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    ref = base.get("reference", {})

    lines = [f"# Results: {args.dataset}", ""]
    if stats:
        lines += [f"Data after cleaning and de-duplication: {stats.get('train_rows')} train / "
                  f"{stats.get('val_rows')} val / {stats.get('test_rows')} test articles "
                  f"(loaded {stats.get('loaded')}). Out-of-domain set: {stats.get('ood_liar_rows')} LIAR claims.", ""]
    lines += ["## Model comparison (%)", "",
              "| Model | Test acc | Test macro-F1 | Test ROC-AUC | OOD acc | OOD macro-F1 | OOD ROC-AUC |",
              "|---|---|---|---|---|---|---|"]
    lines += [row(n, r) for n, r in models]
    lines += ["", f"Majority-class reference: test {pct(ref.get('test_majority_class_accuracy'))}%, "
                  f"OOD {pct(ref.get('ood_majority_class_accuracy'))}%.", ""]

    lines += ["## Leakage audit: Logistic Regression (%)", "",
              "| Setting | Test acc | Test macro-F1 | OOD acc |", "|---|---|---|---|"]
    main_lr = next(r for r in base["models"] if r["model"] == "logreg")
    lines.append(f"| Cleaned text (main model) | {pct(main_lr['test']['accuracy'])} | "
                 f"{pct(main_lr['test']['macro_f1'])} | {pct(main_lr['ood']['accuracy'])} |")
    for r in base["leakage_audit"]:
        lines.append(f"| {r['experiment']} | {pct(r['test']['accuracy'])} | {pct(r['test']['macro_f1'])} "
                     f"| {pct(r['ood']['accuracy'])} |")
    lines += ["", "- **raw vs cleaned**: the gap is the accuracy that came from source signatures "
              "(datelines, share bars, URLs).",
              "- **probe [:100]**: a model that sees only the first 100 characters. Accuracy far above 50% "
              "means the label is predictable from the opening line alone (source style, topic, period).",
              "- **dates masked**: dates, years and weekdays replaced by a placeholder, to test whether the model "
              "relies on *when* articles were collected.", ""]

    tops_path = mdir / "top_features.json"
    if tops_path.exists():
        tops = json.loads(tops_path.read_text())["cleaned"]
        lines += ["## Strongest features (Logistic Regression, cleaned text)", "",
                  "- Fake: " + ", ".join(f"`{f.replace('word__', '')}`" for f, _ in tops["fake"][:20]),
                  "- Real: " + ", ".join(f"`{f.replace('word__', '')}`" for f, _ in tops["real"][:20]), ""]

    plot(models, FIG_DIR / args.dataset / "model_comparison.png")
    lines += [f"![Model comparison](figures/{args.dataset}/model_comparison.png)", ""]
    out = REPORTS / f"results_{args.dataset}.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

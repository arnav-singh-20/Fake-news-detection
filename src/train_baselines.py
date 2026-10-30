from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .clean import mask_dates
from .data import ROOT
from .metrics import FIG_DIR, compute, plot_confusion, save_json
from .prepare import PROCESSED

MODELS_DIR = ROOT / "models"
PROBE_CHARS = 100


def load_splits(dataset: str):
    d = PROCESSED / dataset
    if not (d / "train.csv").exists():
        raise SystemExit(f"No processed data for '{dataset}'. Run: python -m src.prepare --dataset {dataset}")
    splits = {s: pd.read_csv(d / f"{s}.csv", keep_default_na=False) for s in ("train", "val", "test")}
    splits["ood"] = pd.read_csv(d / "ood_liar.csv", keep_default_na=False)
    return splits


def make_features(char: bool):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, max_features=200_000,
                           sublinear_tf=True, strip_accents="unicode", lowercase=True)
    if not char:
        return word
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=150_000,
                            sublinear_tf=True, lowercase=True)
    return FeatureUnion([("word", word), ("char", chars)])


def scores_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def fit_select(make_clf, grid, Xtr, ytr, Xva, yva):
    best = None
    for value in grid:
        clf = make_clf(value).fit(Xtr, ytr)
        f1 = compute(yva, clf.predict(Xva))["macro_f1"]
        if best is None or f1 > best[0]:
            best = (f1, value, clf)
    return best[2], best[1]


CLASSIFIERS = {
    "logreg": (lambda C: LogisticRegression(C=C, max_iter=3000, solver="liblinear"), [0.5, 1, 2, 4, 8, 16]),
    "linear_svm": (lambda C: LinearSVC(C=C), [0.05, 0.1, 0.5, 1]),
    "naive_bayes": (lambda a: ComplementNB(alpha=a), [0.03, 0.1, 0.3, 1.0]),
}


def run_experiment(name, splits, text_col, char, classifiers, transform=None):
    get = (lambda df: df[text_col].map(transform)) if transform else (lambda df: df[text_col])
    feats = make_features(char)
    t0 = time.time()
    Xtr = feats.fit_transform(get(splits["train"]))
    X = {s: feats.transform(get(splits[s])) for s in ("val", "test", "ood")}
    y = {s: splits[s]["label"].values for s in splits}
    out = {}
    for clf_name in classifiers:
        make_clf, grid = CLASSIFIERS[clf_name]
        clf, hp = fit_select(make_clf, grid, Xtr, y["train"], X["val"], y["val"])
        res = {"experiment": name, "model": clf_name, "text": text_col, "hyperparam": hp,
               "char_ngrams": char, "n_features": int(Xtr.shape[1])}
        for s in ("val", "test", "ood"):
            res[s] = compute(y[s], clf.predict(X[s]), scores_of(clf, X[s]))
        res["seconds"] = round(time.time() - t0, 1)
        out[clf_name] = {"result": res, "pipeline": Pipeline([("features", feats), ("clf", clf)])}
        print(f"  {name:<22} {clf_name:<12} test acc={res['test']['accuracy']:.4f} "
              f"F1={res['test']['macro_f1']:.4f} | OOD acc={res['ood']['accuracy']:.4f}")
    return out


def top_features(pipeline, k=25):
    feats, clf = pipeline.named_steps["features"], pipeline.named_steps["clf"]
    names = feats.get_feature_names_out()
    coef = clf.coef_[0]
    order = np.argsort(coef)
    return {"fake": [(names[i], round(float(coef[i]), 3)) for i in order[::-1][:k]],
            "real": [(names[i], round(float(coef[i]), 3)) for i in order[:k]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="mcintire")
    ap.add_argument("--char", action="store_true",
                    help="Add character 3-5 gram features (better, but needs much more RAM on big datasets)")
    args = ap.parse_args()

    splits = load_splits(args.dataset)
    print(f"Train={len(splits['train'])} Val={len(splits['val'])} Test={len(splits['test'])} OOD={len(splits['ood'])}")

    print("\n[1] Main models on CLEANED text")
    main_runs = run_experiment("cleaned", splits, "text_clean", args.char, list(CLASSIFIERS))

    print("\n[2] Leakage audit")
    raw_run = run_experiment("raw (no cleaning)", splits, "text_raw", args.char, ["logreg"])
    probe_raw = run_experiment("probe raw[:100]", splits, "text_raw", False, ["logreg"],
                               transform=lambda t: t[:PROBE_CHARS])
    probe_clean = run_experiment("probe cleaned[:100]", splits, "text_clean", False, ["logreg"],
                                 transform=lambda t: t[:PROBE_CHARS])

    dates_masked = run_experiment("cleaned + dates masked", splits, "text_clean", args.char, ["logreg"],
                                  transform=mask_dates)

    results = [r["result"] for r in main_runs.values()]
    leakage = [raw_run["logreg"]["result"], probe_raw["logreg"]["result"],
               probe_clean["logreg"]["result"], dates_masked["logreg"]["result"]]
    ood_y = splits["ood"]["label"].values
    majority = {"ood_majority_class_accuracy": round(float(max(ood_y.mean(), 1 - ood_y.mean())), 4),
                "test_majority_class_accuracy": round(float(max(splits["test"]["label"].mean(),
                                                               1 - splits["test"]["label"].mean())), 4)}
    save_json({"models": results, "leakage_audit": leakage, "reference": majority}, "baselines", args.dataset)
    print(f"\nReference: majority-class accuracy test={majority['test_majority_class_accuracy']} "
          f"OOD={majority['ood_majority_class_accuracy']}")

    best = main_runs["logreg"]
    MODELS_DIR.mkdir(exist_ok=True)
    bundle = {"pipeline": best["pipeline"], "dataset": args.dataset, "metrics": best["result"],
              "label_names": {0: "REAL", 1: "FAKE"}}
    joblib.dump(bundle, MODELS_DIR / "baseline_logreg.joblib", compress=3)

    tops = top_features(best["pipeline"])
    tops_raw = top_features(raw_run["logreg"]["pipeline"])
    save_json({"cleaned": tops, "raw": tops_raw}, "top_features", args.dataset)

    for name, run in main_runs.items():
        plot_confusion(run["result"]["test"]["confusion_matrix"], f"{name} - test ({args.dataset})",
                       FIG_DIR / args.dataset / f"cm_{name}_test.png")
    plot_confusion(best["result"]["ood"]["confusion_matrix"], f"logreg - LIAR out-of-domain",
                   FIG_DIR / args.dataset / "cm_logreg_ood.png")

    print("\nTop FAKE-indicating features (cleaned LR):", [f for f, _ in tops["fake"][:15]])
    print("Top REAL-indicating features (cleaned LR):", [f for f, _ in tops["real"][:15]])
    print(f"\nSaved model -> {MODELS_DIR / 'baseline_logreg.joblib'}")


if __name__ == "__main__":
    main()

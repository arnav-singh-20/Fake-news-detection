from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .clean import remove_leakage
from .train_baselines import MODELS_DIR

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its
this that these those he she they we you i his her their our your them him us me my not no so than then
there here also has have had do does did will would can could should may might just about into over after
before up out who whom which what when where why how all any each more most other some such only own same
very s t don""".split())


class Predictor:
    kind = "base"

    def proba(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def info(self) -> dict:
        return {}

    def predict(self, text: str, explain: bool = True, top_k: int = 12, max_words: int = 150) -> dict:
        text = remove_leakage(text)
        p = float(self.proba([text])[0])
        out = {
            "label": "FAKE" if p >= 0.5 else "REAL",
            "p_fake": round(p, 4),
            "confidence": round(max(p, 1 - p), 4),
            "n_words": len(text.split()),
            "warnings": [],
        }
        if out["n_words"] < 40:
            out["warnings"].append("Very short text: the model was trained on full news articles, so "
                                   "predictions on headlines or single claims are unreliable.")
        if 0.4 <= p <= 0.6:
            out["warnings"].append("Low confidence: the model is close to 50/50 on this text.")
        if explain:
            out["explanation"] = self.explain(text, p, top_k, max_words)
        return out

    def explain(self, text: str, base_p: float, top_k: int, max_words: int) -> list[dict]:
        counts: dict[str, int] = {}
        for w in WORD_RE.findall(text):
            lw = w.lower()
            if lw not in STOP and len(lw) > 2:
                counts[lw] = counts.get(lw, 0) + 1
        words = sorted(counts, key=counts.get, reverse=True)[:max_words]
        if not words:
            return []
        variants = [re.sub(rf"(?i)\b{re.escape(w)}\b", " ", text) for w in words]
        probs = self.proba(variants)
        impact = base_p - probs
        order = np.argsort(-np.abs(impact))[:top_k]
        return [{"word": words[i], "impact": round(float(impact[i]), 4),
                 "direction": "fake" if impact[i] > 0 else "real"} for i in order if abs(impact[i]) > 1e-4]


class BaselinePredictor(Predictor):
    kind = "baseline"

    def __init__(self, path: str | Path = MODELS_DIR / "baseline_logreg.joblib"):
        import joblib
        self.bundle = joblib.load(path)
        self.pipeline = self.bundle["pipeline"]

    def proba(self, texts):
        return self.pipeline.predict_proba(list(texts))[:, 1]

    def info(self):
        m = self.bundle["metrics"]
        return {"model": "TF-IDF + Logistic Regression", "trained_on": self.bundle["dataset"],
                "test": m["test"], "ood": m["ood"]}


class TransformerPredictor(Predictor):
    kind = "transformer"

    def __init__(self, path: str | Path = MODELS_DIR / "transformer", max_len: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text()) if (self.path / "meta.json").exists() else {}
        self.max_len = max_len or self.meta.get("max_len", 256)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).to(self.device).eval()

    def proba(self, texts, batch_size: int = 32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(list(texts[i:i + batch_size]), truncation=True, max_length=self.max_len,
                               padding=True, return_tensors="pt").to(self.device)
                out.append(self.torch.softmax(self.model(**enc).logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def info(self):
        return {"model": self.meta.get("base_model", "transformer"), "trained_on": self.meta.get("dataset"),
                "test": self.meta.get("test"), "ood": self.meta.get("ood")}


def load_predictor(kind: str = "auto") -> Predictor:
    if kind in ("auto", "transformer") and (MODELS_DIR / "transformer" / "config.json").exists():
        return TransformerPredictor()
    if kind == "transformer":
        raise SystemExit("No fine-tuned transformer in models/transformer. Run src.train_transformer first.")
    return BaselinePredictor()

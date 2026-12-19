"""Create an UNTRAINED DistilBERT-shaped model with a toy tokenizer, for latency/parity checks and tests
when no fine-tuned weights are available (e.g. offline). Accuracy numbers from it are meaningless;
speed, size and ONNX-vs-PyTorch parity are valid because the architecture and sizes are the same.

    python tools/make_dummy_model.py --out /tmp/dummy_distilbert            # full size (66M params)
    python tools/make_dummy_model.py --out /tmp/tiny --tiny
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification


def make(out: Path, tiny: bool = False, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    vocab_size = 1000 if tiny else 30522
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = "the of and to in is that for it as was with be by on not he this are or his from at which but have an".split()
    vocab = specials + words + [f"tok{i}" for i in range(vocab_size - len(specials) - len(words))]
    (out / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(str(out / "vocab.txt"), do_lower_case=True, model_input_names=["input_ids", "attention_mask"]
                      ).save_pretrained(out)
    cfg = DistilBertConfig(vocab_size=vocab_size, num_labels=2, id2label={0: "REAL", 1: "FAKE"},
                           label2id={"REAL": 0, "FAKE": 1},
                           **(dict(dim=64, hidden_dim=128, n_layers=2, n_heads=2) if tiny else {}))
    model = DistilBertForSequenceClassification(cfg)
    torch.nn.init.normal_(model.classifier.weight, std=0.5)  # larger logits make the parity check meaningful
    model.save_pretrained(out)
    (out / "meta.json").write_text(json.dumps({"dataset": "dummy", "base_model": "distilbert-untrained",
                                               "max_len": 256}, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    print(make(Path(a.out), a.tiny))

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .metrics import FIG_DIR, compute, plot_confusion, save_json
from .prepare import PROCESSED
from .train_baselines import MODELS_DIR


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


def make_collate(tokenizer):
    def collate(batch):
        labels = torch.tensor([b.pop("labels") for b in batch])
        padded = tokenizer.pad(batch, return_tensors="pt")
        padded["labels"] = labels
        return padded
    return collate


@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        labels.append(batch.pop("labels").numpy())
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(**batch).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="mcintire")
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1, help="Fraction of steps used for LR warm-up")
    ap.add_argument("--patience", type=int, default=1, help="Early-stopping patience (epochs)")
    ap.add_argument("--max-train-samples", type=int, help="Subsample training data (quick experiments)")
    ap.add_argument("--text-col", default="text_clean", choices=["text_clean", "text_raw"])
    ap.add_argument("--out", default=str(MODELS_DIR / "transformer"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}" + ("" if use_amp else "  (no GPU: this will be slow; use Colab for full runs)"))

    d = PROCESSED / args.dataset
    splits = {s: pd.read_csv(d / f"{s}.csv", keep_default_na=False) for s in ("train", "val", "test")}
    splits["ood"] = pd.read_csv(d / "ood_liar.csv", keep_default_na=False)
    if args.max_train_samples:
        splits["train"] = splits["train"].sample(n=min(args.max_train_samples, len(splits["train"])),
                                                 random_state=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "REAL", 1: "FAKE"}, label2id={"REAL": 0, "FAKE": 1}
    ).to(device)

    collate = make_collate(tokenizer)
    loaders = {}
    for s, df in splits.items():
        ds = TextDataset(df[args.text_col], df["label"], tokenizer, args.max_len)
        loaders[s] = DataLoader(ds, batch_size=args.batch_size if s == "train" else args.batch_size * 2,
                                shuffle=(s == "train"), collate_fn=collate)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)], "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(params, lr=args.lr)
    total = len(loaders["train"]) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, math.ceil(args.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out = Path(args.out)
    best_f1, bad_epochs, history = -1.0, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(loaders["train"], 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = model(**batch).loss
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 50 == 0 or step == len(loaders["train"]):
                print(f"  epoch {epoch} step {step}/{len(loaders['train'])} loss {running / step:.4f}")

        p, y = predict(model, loaders["val"], device, use_amp)
        val = compute(y, (p >= 0.5).astype(int), p)
        history.append({"epoch": epoch, "train_loss": round(running / len(loaders["train"]), 4), "val": val})
        print(f"Epoch {epoch}: val acc={val['accuracy']:.4f} macro-F1={val['macro_f1']:.4f}")

        if val["macro_f1"] > best_f1:
            best_f1, bad_epochs = val["macro_f1"], 0
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
        else:
            bad_epochs += 1
            if bad_epochs > args.patience:
                print("Early stopping.")
                break

    model = AutoModelForSequenceClassification.from_pretrained(out).to(device)
    result = {"experiment": "transformer", "model": args.model, "text": args.text_col,
              "max_len": args.max_len, "epochs_run": len(history), "lr": args.lr,
              "train_rows": len(splits["train"]), "history": history}
    for s in ("val", "test", "ood"):
        p, y = predict(model, loaders[s], device, use_amp)
        result[s] = compute(y, (p >= 0.5).astype(int), p)
    result["seconds"] = round(time.time() - t0, 1)
    save_json(result, "transformer", args.dataset)
    (out / "meta.json").write_text(json.dumps({"dataset": args.dataset, "base_model": args.model,
                                               "max_len": args.max_len, "test": result["test"],
                                               "ood": result["ood"]}, indent=2))
    plot_confusion(result["test"]["confusion_matrix"], f"{args.model} - test ({args.dataset})",
                   FIG_DIR / args.dataset / "cm_transformer_test.png")
    print(f"TEST: {json.dumps(result['test'])}")
    print(f"OOD : {json.dumps(result['ood'])}")
    print(f"Saved model -> {out}")


if __name__ == "__main__":
    main()

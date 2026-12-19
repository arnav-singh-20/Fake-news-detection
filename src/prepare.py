from __future__ import annotations

import argparse
import json

from sklearn.model_selection import train_test_split

from .clean import build_text, dedup_key, drop_near_duplicates, normalize, remove_leakage
from .data import ROOT, load

PROCESSED = ROOT / "data" / "processed"


def prepare_frame(df, near_dup: bool = True, min_chars: int = 50):
    stats = {"loaded": len(df)}
    df = df.copy()
    combined = [build_text(t, b) for t, b in zip(df["title"], df["body"])]
    df["text_raw"] = [normalize(t) for t in combined]
    df["text_clean"] = [remove_leakage(t) for t in combined]

    df = df[df["text_clean"].str.len() >= min_chars]
    stats["after_drop_short"] = len(df)

    key = df["text_clean"].map(dedup_key)
    conflicting = df.groupby(key)["label"].transform("nunique") > 1
    stats["conflicting_label_rows"] = int(conflicting.sum())
    df = df[~conflicting]
    df = df[~df["text_clean"].map(dedup_key).duplicated()]
    stats["after_exact_dedup"] = len(df)

    if near_dup:
        df = df[drop_near_duplicates(df["text_clean"])]
        stats["after_near_dedup"] = len(df)
    return df[["text_raw", "text_clean", "label"]].reset_index(drop=True), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="mcintire", choices=["mcintire", "welfake", "isot"])
    ap.add_argument("--path", help="Path to the Kaggle file/folder (welfake / isot)")
    ap.add_argument("--fake-label", type=int, choices=[0, 1],
                    help="WELFake only: raw label value that means FAKE (auto-detected if omitted)")
    ap.add_argument("--no-near-dup", action="store_true", help="Skip MinHash near-duplicate removal")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = PROCESSED / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    df, stats = prepare_frame(load(args.dataset, args.path, args.fake_label), near_dup=not args.no_near_dup)

    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=args.seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=args.seed)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(out / f"{name}.csv", index=False)
        stats[f"{name}_rows"] = len(part)
        stats[f"{name}_fake_ratio"] = round(float(part["label"].mean()), 4)

    ood, ood_stats = prepare_frame(load("liar"), near_dup=False, min_chars=20)
    ood.to_csv(out / "ood_liar.csv", index=False)
    stats["ood_liar_rows"] = len(ood)
    stats["ood_liar_fake_ratio"] = round(float(ood["label"].mean()), 4)

    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Saved splits to {out}")


if __name__ == "__main__":
    main()

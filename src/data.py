from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

URLS = {
    "mcintire": {
        "fake_or_real_news.csv": "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv",
    },
    "liar": {
        f"{s}.tsv": f"https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/{s}.tsv"
        for s in ("train", "valid", "test")
    },
}

LIAR_FAKE = {"pants-fire", "false", "barely-true"}
LIAR_REAL = {"mostly-true", "true"}
LIAR_COLS = ["id", "label", "statement", "subject", "speaker", "job", "state", "party",
             "barely_true_c", "false_c", "half_true_c", "mostly_true_c", "pants_fire_c", "context"]


def download(name: str) -> Path:
    out = RAW_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS[name].items():
        dest = out / fname
        if dest.exists() and dest.stat().st_size > 0:
            continue
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest)
    return out


def _finish(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df["source"] = source
    return df[["title", "body", "label", "source"]].reset_index(drop=True)


def load_mcintire() -> pd.DataFrame:
    path = download("mcintire") / "fake_or_real_news.csv"
    df = pd.read_csv(path)
    df = df.rename(columns={"text": "body"})
    df["label"] = (df["label"].str.upper() == "FAKE").astype(int)
    return _finish(df, "mcintire")


def load_liar() -> pd.DataFrame:
    folder = download("liar")
    parts = [pd.read_csv(folder / f"{s}.tsv", sep="\t", header=None, names=LIAR_COLS, quoting=3)
             for s in ("train", "valid", "test")]
    df = pd.concat(parts, ignore_index=True)
    df = df[df["label"].isin(LIAR_FAKE | LIAR_REAL)].copy()
    df["label"] = df["label"].isin(LIAR_FAKE).astype(int)
    df["title"] = ""
    df["body"] = df["statement"]
    return _finish(df, "liar")


def load_welfake(path: str | Path, fake_label: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"text": "body"}).dropna(subset=["body"])
    if fake_label is None:
        has_reuters = df["body"].str.contains("Reuters", na=False)
        rate = has_reuters.groupby(df["label"]).mean()
        real_label = int(rate.idxmax())
        fake_label = 1 - real_label
        print(f"[welfake] 'Reuters' rate by raw label: {rate.round(3).to_dict()} "
              f"-> inferring raw label {fake_label} = FAKE. Override with --fake-label if wrong.")
    df["label"] = (df["label"] == fake_label).astype(int)
    return _finish(df, "welfake")


def load_isot(folder: str | Path) -> pd.DataFrame:
    folder = Path(folder)
    fake = pd.read_csv(folder / "Fake.csv").assign(label=1)
    true = pd.read_csv(folder / "True.csv").assign(label=0)
    df = pd.concat([fake, true], ignore_index=True).rename(columns={"text": "body"})
    return _finish(df, "isot")


def load(name: str, path: str | None = None, fake_label: int | None = None) -> pd.DataFrame:
    if name == "mcintire":
        return load_mcintire()
    if name == "liar":
        return load_liar()
    if name == "welfake":
        if not path:
            raise SystemExit("welfake needs --path to WELFake_Dataset.csv (download from Kaggle)")
        return load_welfake(path, fake_label)
    if name == "isot":
        if not path:
            raise SystemExit("isot needs --path to the folder containing Fake.csv and True.csv")
        return load_isot(path)
    raise SystemExit(f"Unknown dataset: {name}")

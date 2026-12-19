from __future__ import annotations

import re
import unicodedata


LEAKAGE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^\s*[A-Z][A-Za-z.,/ \-]{0,80}\(Reuters\)\s*[-–—]\s*"), ""),
    (re.compile(r"\(Reuters\)|\bReuters\b", re.I), " "),
    (re.compile(r"(?:\b(?:Google|Pinterest|Digg|Linkedin|Reddit|Stumbleupon|Print|Delicious|"
                r"Pocket|Tumblr|Facebook|Twitter|Email|WhatsApp)\b\s*){3,}", re.I), " "),
    (re.compile(r"Featured image (?:via|credit)[^\n]*", re.I), " "),
    (re.compile(r"(?:Photo|Image) (?:credit|via|by)\s*:?[^\n]{0,80}", re.I), " "),
    (re.compile(r"21st Century Wire[^\n]*", re.I), " "),
    (re.compile(r"\(Reprinted from[^)]*\)", re.I), " "),
    (re.compile(r"Send (?:him|her|them) an email at[^\n]*", re.I), " "),
    (re.compile(r"\[email(?:&#160;|\s)protected\]", re.I), " "),
    (re.compile(r"\bgetty images\b", re.I), " "),
    (re.compile(r"[—–-]\s*[^\n()]{0,60}\(@\w+\)\s*\w+ \d{1,2}, \d{4}"), " "),
    (re.compile(r"pic\.twitter\.com/\S+", re.I), " "),
    (re.compile(r"https?://\S+|www\.\S+", re.I), " "),
    (re.compile(r"@\w+"), " "),
]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def remove_leakage(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    for pattern, repl in LEAKAGE_PATTERNS:
        text = pattern.sub(repl, text)
    return normalize(text)


def build_text(title: str, body: str) -> str:
    title, body = str(title).strip(), str(body).strip()
    if title and not body.startswith(title):
        return f"{title}. {body}" if body else title
    return body


def dedup_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def drop_near_duplicates(texts: "pd.Series", threshold: float = 0.9, num_perm: int = 64,
                         shingle: int = 5) -> "pd.Series":
    import pandas as pd
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    keep = []
    for i, t in enumerate(texts):
        words = dedup_key(t).split()
        grams = {" ".join(words[j:j + shingle]) for j in range(max(1, len(words) - shingle + 1))}
        m = MinHash(num_perm=num_perm, seed=1)
        m.update_batch([g.encode("utf8") for g in grams])
        if lsh.query(m):
            keep.append(False)
        else:
            lsh.insert(str(i), m)
            keep.append(True)
    return pd.Series(keep, index=texts.index)


_MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
           r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_DATE_PATTERNS = [
    re.compile(rf"\b(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+(?:19|20)\d{{2}})?\b", re.I),
    re.compile(rf"\b(?:{_MONTHS})\b(?=\s+(?:19|20)\d{{2}})", re.I),
    re.compile(r"\b(?:19|20)\d{2}\b"),
    re.compile(r"\b(?:january|february|march|april|june|july|august|september|october|november|december)\b", re.I),
    re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I),
]


def mask_dates(text: str) -> str:
    for p in _DATE_PATTERNS:
        text = p.sub(" DATE ", text)
    return re.sub(r"\s+", " ", text).strip()

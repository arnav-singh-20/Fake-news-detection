import pandas as pd

from src.clean import build_text, drop_near_duplicates, mask_dates, remove_leakage


def test_reuters_dateline_removed():
    out = remove_leakage("WASHINGTON (Reuters) - The Senate voted on Tuesday to pass the bill.")
    assert "Reuters" not in out and out.startswith("The Senate")


def test_share_bar_and_signatures_removed():
    out = remove_leakage("Google Pinterest Digg Linkedin Reddit Print The story begins here. Featured image via Twitter")
    assert out == "The story begins here."


def test_urls_handles_removed():
    out = remove_leakage("Read more at https://example.com/x and follow @someone now pic.twitter.com/abc123")
    assert "http" not in out and "@" not in out and "pic.twitter" not in out


def test_build_text_does_not_repeat_title():
    assert build_text("Title", "Title and body") == "Title and body"
    assert build_text("Title", "Body") == "Title. Body"


def test_mask_dates():
    assert mask_dates("On October 28, 2016 he spoke on Monday") == "On DATE he spoke on DATE"


def test_near_duplicates_dropped():
    base = " ".join(f"word{i}" for i in range(300))
    other = " ".join(f"token{i}" for i in range(300))
    texts = pd.Series([base, base + " one extra sentence", other])
    assert drop_near_duplicates(texts).tolist() == [True, False, True]

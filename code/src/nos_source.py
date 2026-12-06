"""Dutch human texts from the NOS news articles (dataset v1.1, decided on 20 Nov 2026).

Why this file exists
--------------------
Until 20 Nov 2026 the Dutch human texts came from MULTITuDEv3. Its Dutch texts all come from
Global Voices, whose Dutch edition is a translation project. The supervisor advised a source
that was written in Dutch. The new source is the Kaggle dataset "Dutch News Articles": articles
of the Dutch public broadcaster NOS from January 2010 to March 2022, collected from the NOS
website by the dataset's author. The English and Turkish texts are not touched by this file.

What it does
------------
1. Reads the NOS file and checks that it is exactly the file that was examined (SHA-256).
2. Leaves out every article that is not plain article text: morning briefings, texts that open
   with a byline, texts with a sub-heading inside the running text, and so on (``RULES``).
   Texts are LEFT OUT, not repaired. The file has about 150,000 articles of the right length
   and 800 are needed, so there is no reason to change a single character of a text.
3. Hands the remaining texts to ``textprep.select_human``, the same function with the same
   settings that chose the English texts (150-600 words, no repeats, no run of capital words,
   random draw with seed 42, generators assigned in alternation).

Every left-out article is counted with one reason: the first rule that applies, in the order of
``RULES``. The counts go into the report, so nothing is dropped silently.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import textprep as tp

MODULE_VERSION = "2026-11-20"

# The file that was examined on 20 Nov 2026: the copy of the Kaggle dataset "Dutch News Articles"
# (kaggle.com/datasets/maxscheijen/dutch-news-articles) on Hugging Face, uploaded in March 2022.
NOS_URL = "https://huggingface.co/datasets/ebrigham/NOS-news/resolve/main/nos-news.csv"
NOS_SHA256 = "1e75f482327a4cb48483ccdc679eadfc0e70b3f0f8700132e83221bfc1e016b0"
NOS_BYTES = 414_457_874
NOS_ROWS = 237_861
NOS_COLUMNS = ("datetime", "title", "content", "category", "url")
SOURCE = "NOS/dutch-news-articles"          # written into the field ``source`` of every Dutch human text
LANGUAGE = "nl"
MIN_WORDS, MAX_WORDS = 150, 600             # the window that was used for English

# ---------------------------------------------------------------------------
# The leave-out rules
# ---------------------------------------------------------------------------

# 1. Items that are not articles, recognised by their title: the daily morning briefing
#    ("Wekdienst 13/10: ...") and picture, video and live items.
_TITLE_NOT_AN_ARTICLE = re.compile(r"\s*(?:wekdienst|video|in beeld|live)\b", re.I)
# 2. A byline at the start ("Door verslaggever ...", "Door correspondent ...") or the greeting of a briefing.
_OPENING_NOT_ARTICLE_TEXT = ("Door ", "Goedemorgen")
# 3. A text must end with a full stop, question mark or exclamation mark (closing quotation marks or
#    brackets may follow). A text that ends otherwise usually stops where a video or tweet stood.
_FINAL_MARK = re.compile(r"[.!?][\"')\]]*$")
# 4. Words that point to something on the web page ("Bekijk hier ...", "onderstaande beelden", "klik").
_POINTS_TO_THE_PAGE = re.compile(
    r"\b(?:bekijk|onderstaand\w*|hieronder|hierboven|klik\w*|lees (?:ook|meer|hier|verder)|zie (?:ook|hier))\b", re.I)
# 5. A web address, an e-mail address or a user name.
_WEB_ADDRESS = re.compile(r"https?://|www\.|@")
# 6. A colon directly before a capitalised word that does not open a quotation ("... goed te zien: De
#    gemeente ..."). On the page a video or picture stood between the two; in the file they are joined.
_COLON_BEFORE_NEW_SENTENCE = re.compile(r": [A-ZÀ-Þ][a-zà-ÿ]")
# 7. A sub-heading inside the running text. In the file a sub-heading has no full stop and no line of its
#    own, so it looks like this: "... zei de minister. Kritiek De oppositie vindt ...". The rule: after a
#    sentence end comes a label of one to four words (only the first one capitalised), directly followed
#    by a capitalised word that usually starts a Dutch sentence. The rule is rough on purpose: it also
#    catches some ordinary sentences ("... gezegd. Volgens De Telegraaf ..."), which costs nothing here,
#    and it misses sub-headings that are followed by another kind of word.
_SENTENCE_STARTERS = (
    "De|Het|Een|In|Op|Volgens|Er|Dat|Dit|Ook|Als|Na|Bij|Voor|Maar|Toch|Zo|Hij|Zij|Ze|We|Wij|Die|Deze|Daar|Dan|Nu|Want|"
    "Met|Om|Uit|Door|Wat|Wie|Hoe|Waarom|Sinds|Tijdens|Vorig|Vorige|Volgende|Tot|Aan|Over|Onder|Tegen|Zonder|Daarom|"
    "Daarnaast|Bovendien|Eerder|Later|Gisteren|Vandaag|Morgen|Ik|Je|U|Wel|Niet|Geen|Al|Alle|Veel|Twee|Drie|Toen|"
    "Terwijl|Omdat|Hoewel|Dus|Zelfs|Juist|Vooral|Inmiddels|Minister|Premier|Burgemeester|Wethouder")
_SUBHEADING = re.compile(
    r"[.!?][\"')]* "                                              # a sentence end
    r"[A-ZÀ-Þ0-9][\w'-]*(?: [a-zà-ÿ0-9][\w'-]*){0,3} "            # a label of one to four words
    r"(?:" + _SENTENCE_STARTERS + r")\b")                         # a usual first word of a sentence

# name of the rule -> what it means in plain words (written into the report)
RULES = {
    "title_marks_briefing_or_media_item": "the title starts with Wekdienst, Video, In beeld or Live",
    "opens_with_byline_or_greeting": "the text starts with 'Door ' (a byline in nearly all cases) or 'Goedemorgen'",
    "no_final_mark_at_end": "the text does not end with . ! or ? (closing quotation marks or brackets may follow)",
    "points_to_the_page": "bekijk, onderstaand..., hieronder, hierboven, klik..., lees ook/meer/hier/verder, zie ook/hier",
    "web_address_or_at_sign": "http://, https://, www. or @",
    "colon_before_new_sentence": "a colon directly before a capitalised word that does not open a quotation",
    "subheading_candidate": "after a sentence end a label of one to four words, directly followed by a usual first "
                            "word of a Dutch sentence (rough rule: also catches some ordinary sentences)",
}


def leave_out_reason(title: str, text: str) -> str | None:
    """The first rule of ``RULES`` that applies to a normalised text, or None if the text is kept."""
    if _TITLE_NOT_AN_ARTICLE.match(title or ""):
        return "title_marks_briefing_or_media_item"
    if text.startswith(_OPENING_NOT_ARTICLE_TEXT):
        return "opens_with_byline_or_greeting"
    if not _FINAL_MARK.search(text):
        return "no_final_mark_at_end"
    if _POINTS_TO_THE_PAGE.search(text):
        return "points_to_the_page"
    if _WEB_ADDRESS.search(text):
        return "web_address_or_at_sign"
    if _COLON_BEFORE_NEW_SENTENCE.search(text):
        return "colon_before_new_sentence"
    if _SUBHEADING.search(text):
        return "subheading_candidate"
    return None


# ---------------------------------------------------------------------------
# Reading the file
# ---------------------------------------------------------------------------


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_nos(path: str, expected_sha256: str | None = NOS_SHA256) -> tuple[list[dict], dict]:
    """Rows of the NOS file in file order, and facts about the file.

    Each row is a dict with ``row`` (its position in the file, starting at 0) and the five columns
    of the file as text. With ``expected_sha256`` set, any other file is refused: the row numbers
    are part of the text ids, so they must refer to one fixed file."""
    sha = file_sha256(path)
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"This is not the NOS file that was examined. SHA-256 of this file: {sha}; "
                         f"expected: {expected_sha256}.")
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)       # every cell as text; "NA" stays "NA"
    missing = [c for c in NOS_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing in the NOS file: {missing}. It has: {list(df.columns)}.")
    rows = [{"row": i, **{c: v for c, v in zip(NOS_COLUMNS, values)}}
            for i, values in enumerate(zip(*(df[c] for c in NOS_COLUMNS)))]
    dates = [r["datetime"] for r in rows if r["datetime"]]
    info = {"sha256": sha, "rows": len(rows), "columns": list(NOS_COLUMNS),
            "datetime_min": min(dates) if dates else None, "datetime_max": max(dates) if dates else None}
    return rows, info


# ---------------------------------------------------------------------------
# Leaving out and selecting
# ---------------------------------------------------------------------------


def filter_articles(rows: list[dict], min_words: int = MIN_WORDS, max_words: int = MAX_WORDS) -> tuple[list[dict], dict]:
    """Keep the rows that are plain article text of the right length.

    Returns (kept_rows, report). The report accounts for every row:
    rows = empty + outside_length_window + sum(left_out_first_reason) + kept."""
    kept, reasons = [], Counter({name: 0 for name in RULES})
    n_empty = n_length = 0
    for r in rows:
        text = tp.normalize_text(r["content"])
        if not text:
            n_empty += 1
            continue
        if not (min_words <= tp.word_count(text) <= max_words):
            n_length += 1
            continue
        why = leave_out_reason(r["title"], text)
        if why:
            reasons[why] += 1
            continue
        kept.append(r)
    report = {
        "rows": len(rows), "empty": n_empty, "outside_length_window": n_length,
        "in_length_window": len(rows) - n_empty - n_length,
        "left_out_first_reason": dict(reasons), "left_out": sum(reasons.values()), "kept": len(kept),
        "kept_per_year": dict(sorted(Counter(r["datetime"][:4] for r in kept).items())),
        "kept_per_category": dict(Counter(r["category"] for r in kept).most_common()),
        "window_words": [min_words, max_words], "rules_in_order": dict(RULES),
    }
    return kept, report


def select_dutch_human(rows: list[dict], n: int = 700, n_reserve: int = 100, min_words: int = MIN_WORDS,
                       max_words: int = MAX_WORDS, seed: int = 42) -> tuple[list[dict], dict]:
    """The Dutch human texts: leave out, then draw with ``textprep.select_human``.

    Returns (records, report). A record has the fields that ``select_human`` gives every language
    (id, language, source, orig_index, role, generator, n_words, text) and four fields from the
    NOS file for tracing a text back and for the error analysis (published, category, url, title).
    The id is ``nl_nos`` plus the row number in the NOS file, for example ``nl_nos012345``; the Dutch
    ids of dataset v1.0 (``nl_`` plus six digits) cannot be mistaken for it."""
    kept, report = filter_articles(rows, min_words, max_words)
    by_row = {r["row"]: r for r in kept}
    records, selection = tp.select_human([r["content"] for r in kept], LANGUAGE, SOURCE, n=n, n_reserve=n_reserve,
                                         min_words=min_words, max_words=max_words, seed=seed,
                                         indices=[r["row"] for r in kept])
    for rec in records:
        meta = by_row[rec["orig_index"]]
        rec["id"] = f"{LANGUAGE}_nos{rec['orig_index']:06d}"
        rec.update(published=meta["datetime"], category=meta["category"], url=meta["url"], title=meta["title"])
    report["selection"] = selection
    report["drawn"] = {
        "n": len(records),
        "per_role": dict(Counter(r["role"] for r in records)),
        "per_generator_in_sample": dict(Counter(r["generator"] for r in records if r["role"] == "sample")),
        "per_year": dict(sorted(Counter(r["published"][:4] for r in records).items())),
        "per_category": dict(Counter(r["category"] for r in records).most_common()),
    }
    report["module_version"] = MODULE_VERSION
    return records, report

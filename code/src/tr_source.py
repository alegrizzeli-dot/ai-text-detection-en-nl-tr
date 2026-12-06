"""Turkish human texts from trnews-64, with leave-out rules (proposed on 21 Nov 2026 for dataset v1.2).

Why this file exists
--------------------
The Turkish human texts of datasets v1.0 and v1.1 were drawn from trnews-64 with the general rules
only (200-600 words, no run of four capital words, no repeats). On 21 Nov 2026 the texts were read
for the first time. Two things stood out:

* trnews-64 holds "news articles and columns". About a third of the drawn texts are opinion
  columns (first person, questions to the reader, trailing dots), while every AI text is a news
  article, because the prompt asks for one.
* About a third carry leftovers of the source: spaces inside quotation marks, a space before a
  suffix, sub-headings in capitals, the newspaper's name and the headline glued to the text,
  broken words, written-out ``\\n``.

Both separate the two classes for reasons that have nothing to do with who wrote the text.

What it does
------------
1. Reads the test and validation parts of trnews-64 (5,000 articles each; one article per block,
   blocks separated by empty lines; github.com/tdd-ai/trnews-64, CC BY 4.0).
2. Leaves out every article that shows a sign of a column or a leftover of the source (``RULES``).
   Texts are LEFT OUT, not repaired, as for the Dutch source (``nos_source.py``).
3. Hands the remaining texts to ``textprep.select_human`` with the settings used for Turkish so
   far (200-600 words, no repeats, no run of capital words, random draw with seed 42, generators
   assigned in alternation).

Every left-out article is counted with one reason: the first rule that applies, in the order of
``RULES``.

Where the rules are applied (the same for both classes)
-------------------------------------------------------
* To a WHOLE text, in the form in which the build uses it (``whole_text_reason``): a source article
  when the human texts are drawn, and a generated text in the quality check of the Turkish run,
  where a caught text is generated again like any other rejected text. "The form in which the build
  uses it" means: link notes and an opening place line removed, missing spaces put back, an
  unfinished last sentence dropped (``as_the_build_uses_it``). The rule on the end of a text is not
  used here, because the build never keeps the end of a whole text as it stands.
* To both FINAL texts of a Turkish pair when the dataset is built with ``dataset.RULES_V1_2``
  (``leave_out_reason``, all rules). A final text is the start of a whole text, cut after a
  sentence, so a whole text that passes gives a final text that passes.

The rules are rough on purpose. They also leave out some plain news texts (a report that quotes a
question without quotation marks, for example). What the rules cannot see is counted after the
build by the scan (``cue_scan.py``): a headline glued to the start without any marker, a column
without any sign.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import textprep as tp

MODULE_VERSION = "2026-11-21"

ARCHIVE_URL = "https://zenodo.org/record/5180654/files/trnews-64.tar.bz2?download=1"   # as in the repository's README
SPLITS = ("test", "val")                    # the two parts that are used, in this order
FILE_NAMES = {"test": "trnews-64.test.raw", "val": "trnews-64.val.raw"}
ARTICLES_PER_SPLIT = 5000                   # README of the repository; the test part was counted on 15 Nov 2026
SOURCE = "trnews-64"                        # the field ``source`` is "trnews-64/test" or "trnews-64/val"
LANGUAGE = "tr"
MIN_WORDS, MAX_WORDS = 200, 600             # the window used for Turkish since 14 Nov 2026
ID_LETTER = {"test": "t", "val": "v"}       # ids: tr_t004028 (test part), tr_v000017 (validation part)

# ---------------------------------------------------------------------------
# The leave-out rules
# ---------------------------------------------------------------------------

_UP = "A-ZÇĞİÖŞÜÂÎÛ"
_LOW = "a-zçğıöşüâîû"
# 1. A text must end with a full stop, question mark or exclamation mark (closing quotation marks or
#    brackets may follow).
_FINAL_MARK = re.compile(r"[.!?][\"')\]]*$")
# 2. The text starts with a word of five or more capitals: the newspaper's name with the headline glued
#    to the text ("CUMHURİYET Vahşete döndü İktidarın, ..."), the name of a column, a place line. The rule
#    cannot tell these from a text that begins with a long abbreviation ("BOTAŞ'taki", "UNESCO Dünya ..."):
#    such texts are left out as well (6 of the 27 texts it caught in the trial of 21 Nov).
_STARTS_IN_CAPITALS = re.compile(rf"^[{_UP}]{{5,}}(?![{_LOW}])")
# 3. Three or more words in capitals in a row: a sub-heading inside the text
#    ("... ileri sürüldü. ARSAYI ARKADAŞI BULMUŞTU Deniz Baykal'a ..."). A comma breaks the row, so that a
#    list of abbreviations ("CHP, MHP, BDP") does not count.
_CAPITALS_IN_A_ROW = re.compile(rf"(?:(?<![{_UP}{_LOW}])[{_UP}]{{2,}}['’]?[{_UP}]*[.!?:;]?\s+){{2}}[{_UP}]{{2,}}")
# 4. A space inside quotation marks: a mark with a space on both sides, or a space before a closing mark
#    (" Yeri doldurulmaz " denir ya).
_SPACE_INSIDE_QUOTATION_MARKS = re.compile(r'(?:^| )" |[^\W\d_.,!?] "(?=[ .,;:!?]|$)')
# 5. A suffix that stands apart from its word (Yaşar Kemal 'in; Ofluoğlu' nun). After a closing mark the
#    words da, de, ya, ne and ki do not count: they are ordinary words ('one minute' da dahil; '...' ya da '...').
_SUFFIX = r"(?:n?[ıiuü]n|y?[ae]|[dt][ae]n?|y?[ıiuü]|l[ae]r?|l[ae]r[ıi]n?|n[ae]|n[dt][ae]n?|[ıiuü]n[ae]|s[ıiuü]n?|l[ıiuü]|ki|yl[ae]|[dt][ıiuü]r)"
_END = r"(?=[ .,;:!?]|$)"
_SUFFIX_APART = re.compile(rf"[{_UP}][^\W\d_]+ ['’]{_SUFFIX}{_END}|[^\W\d_]['’] (?!(?:da|de|ya|ne|ki){_END}){_SUFFIX}{_END}")
# 6. A space before a comma or a final mark ("yazar" . Peki), three dots apart.
_SPACE_BEFORE_MARK = re.compile(r"(?<!\.) [,.;:!?](?= |$)")
# 7. A backslash: the characters \n or \t written out.
_BACKSLASH = re.compile(r"\\")
# 8. A free-standing small letter other than "o" (the only one-letter word of running Turkish text):
#    a broken word (Karabulut'u n katil zanlısı; tutuld u).
#    The letter x between two numbers is a multiplication sign (1080 x 1920) and does not count; neither
#    does the phrase "rent a car", which Turkish uses as it is.
_BROKEN_WORD = re.compile(rf"(?:^| )(?!o )(?!x \d)(?!a car\b)[{_LOW}](?= )")
# 9. A web address, an e-mail address or a user name.
_WEB_ADDRESS = re.compile(r"https?://|www\.|@")
# 10. An asterisk, a bullet or a square bracket: footnote marks, list items, hidden e-mail addresses,
#     editors' notes; in a generated text a placeholder ("[şehrin adı] Belediye Başkanı").
_MARKUP = re.compile(r"[*•■▪●◦\[\]]")
# 11. Signs of an opinion column, looked for OUTSIDE quotation marks: a first-person word or verb form,
#     a question mark, an exclamation mark, three dots.
_FIRST_PERSON = re.compile(
    r"(?i:\b(?:ben|bence|bana|benim|beni|bende|benden|sanırım|galiba|doğrusu|yazımı|yazımda|yazıma|köşemde|okurlarım)\b)"
    rf"|[{_LOW}][ıiuü]yoru[mz]\b|[{_LOW}][ae]c[ae]ğ[ıi]m\b")
_QUOTED = re.compile(r'"[^"]*"')

RULES = {
    "no_final_mark_at_end": "the text does not end with . ! or ? (closing quotation marks or brackets may follow)",
    "starts_in_capitals": "the text starts with a word of five or more capitals (newspaper name with a glued headline, "
                          "name of a column, place line; a long abbreviation such as BOTAŞ is caught as well)",
    "capitals_in_a_row": "three or more words in capitals in a row, without a comma between them (a sub-heading inside "
                         "the text)",
    "space_inside_quotation_marks": "a double quotation mark with a space on both sides, or a space before a closing mark",
    "suffix_apart": "a suffix that stands apart from its word (Kemal 'in; Ofluoğlu' nun); after a closing mark the "
                    "words da, de, ya, ne, ki do not count",
    "space_before_mark": "a space before a comma or a final mark",
    "backslash": "a backslash (the characters \\n or \\t written out)",
    "broken_word": "a free-standing small letter other than 'o' (a broken word); x between numbers and 'rent a car' "
                   "do not count",
    "web_address_or_at_sign": "http://, https://, www. or @",
    "asterisk_bullet_or_square_bracket": "an asterisk, a bullet or a square bracket",
    "column_first_person": "outside quotation marks: a first-person word (ben, bence, bana, benim, sanırım, doğrusu, yazımı ...) "
                           "or verb form (-iyorum, -iyoruz, -eceğim)",
    "column_question_mark": "outside quotation marks: a question mark",
    "column_exclamation_mark": "outside quotation marks: an exclamation mark",
    "column_three_dots": "outside quotation marks: three dots",
}
SOURCE_LEFTOVER_RULES = tuple(RULES)[:10]       # the rest are the signs of a column


def outside_quotation_marks(text: str) -> str:
    """The text without what stands between double quotation marks. An opening mark without a partner
    hides everything after it: a text that was cut inside a long quotation ends that way."""
    rest = _QUOTED.sub(" ", text)
    cut = rest.find('"')
    return rest if cut < 0 else rest[:cut]


def leave_out_reason(text: str, end_rule: bool = True) -> str | None:
    """The first rule of ``RULES`` that applies to a normalised text, or None if the text is kept.
    end_rule=False: without the rule on the end of the text (see ``whole_text_reason``)."""
    if end_rule and not _FINAL_MARK.search(text):
        return "no_final_mark_at_end"
    if _STARTS_IN_CAPITALS.search(text):
        return "starts_in_capitals"
    if _CAPITALS_IN_A_ROW.search(text):
        return "capitals_in_a_row"
    if _SPACE_INSIDE_QUOTATION_MARKS.search(text):
        return "space_inside_quotation_marks"
    if _SUFFIX_APART.search(text):
        return "suffix_apart"
    if _SPACE_BEFORE_MARK.search(text):
        return "space_before_mark"
    if _BACKSLASH.search(text):
        return "backslash"
    if _BROKEN_WORD.search(text):
        return "broken_word"
    if _WEB_ADDRESS.search(text):
        return "web_address_or_at_sign"
    if _MARKUP.search(text):
        return "asterisk_bullet_or_square_bracket"
    outside = outside_quotation_marks(text)
    if _FIRST_PERSON.search(outside):
        return "column_first_person"
    if "?" in outside:
        return "column_question_mark"
    if "!" in outside:
        return "column_exclamation_mark"
    if "..." in outside:
        return "column_three_dots"
    return None


def all_reasons(text: str) -> list[str]:
    """Every rule that applies to a normalised text (for descriptions; the selection uses the first)."""
    outside = outside_quotation_marks(text)
    tests = {
        "no_final_mark_at_end": not _FINAL_MARK.search(text),
        "starts_in_capitals": bool(_STARTS_IN_CAPITALS.search(text)),
        "capitals_in_a_row": bool(_CAPITALS_IN_A_ROW.search(text)),
        "space_inside_quotation_marks": bool(_SPACE_INSIDE_QUOTATION_MARKS.search(text)),
        "suffix_apart": bool(_SUFFIX_APART.search(text)),
        "space_before_mark": bool(_SPACE_BEFORE_MARK.search(text)),
        "backslash": bool(_BACKSLASH.search(text)),
        "broken_word": bool(_BROKEN_WORD.search(text)),
        "web_address_or_at_sign": bool(_WEB_ADDRESS.search(text)),
        "asterisk_bullet_or_square_bracket": bool(_MARKUP.search(text)),
        "column_first_person": bool(_FIRST_PERSON.search(outside)),
        "column_question_mark": "?" in outside,
        "column_exclamation_mark": "!" in outside,
        "column_three_dots": "..." in outside,
    }
    return [name for name in RULES if tests[name]]


WHOLE_TEXT_RULES = tuple(RULES)[1:]       # every rule but the one on the end of a text


def as_the_build_uses_it(text: str) -> str:
    """A whole normalised text in the form in which the build uses it, before it cuts a pair to length.

    The build (``dataset._try_pair`` with the rules of dataset v1.1) first repairs every text of both
    classes: link notes in square brackets are removed, an opening place line is removed, missing
    spaces are put back. Then it drops an unfinished last sentence (``dataset.harmonize_pair``).
    The final text of the dataset is the start of the result, cut after a sentence."""
    repaired, _ = tp.repair_formatting(text, notes=True, spacing=True, commas=True, opening=True)
    return tp.trim_incomplete_tail(repaired)


def whole_text_reason(text: str) -> str | None:
    """For a WHOLE normalised text (an article of the source, or a cleaned generated text): the first
    rule that applies to the text in the form in which the build uses it, or None.

    The rule on the end of a text is left aside. The build cuts nearly every text after one of its
    sentences and drops an unfinished last sentence, so how a whole text ends (an agency's name in
    brackets, a sentence cut off by the token limit) does not reach the dataset. That rule guards the
    final texts at the build."""
    return leave_out_reason(as_the_build_uses_it(text), end_rule=False)


def generation_rule(language: str, text: str) -> str | None:
    """The check of the Turkish run on a generated text, in the form that ``quality.check_generated``
    expects: (language, cleaned text) -> name of a rule or None. Texts of other languages pass."""
    return whole_text_reason(text) if language == LANGUAGE else None


# ---------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_trnews(paths: dict[str, str], articles_per_split: int = ARTICLES_PER_SPLIT) -> tuple[list[dict], dict]:
    """Articles of the given parts in the order of ``SPLITS``, and facts about the files.

    ``paths`` maps "test" and "val" to the raw files. Each article is a dict with ``split``,
    ``position`` (its place in that file, starting at 0), ``index`` (its place in the combined list)
    and ``text``. The position is part of the text id, so the files must be the published ones:
    a file with a number of articles far from 5,000 is refused."""
    missing = [s for s in SPLITS if s not in paths]
    if missing:
        raise ValueError(f"Parts of trnews-64 that are missing: {missing}. Needed: {list(SPLITS)}.")
    articles, info = [], {}
    for split in SPLITS:
        texts = tp.load_trnews(paths[split])
        if not (0.9 * articles_per_split <= len(texts) <= 1.1 * articles_per_split):
            raise ValueError(f"The file for the {split} part of trnews-64 was read as {len(texts):,} articles; "
                             f"the published part has {articles_per_split:,}. This is not that file.")
        info[split] = {"file": paths[split].replace("\\", "/").rsplit("/", 1)[-1], "sha256": file_sha256(paths[split]),
                       "articles": len(texts)}
        for position, text in enumerate(texts):
            articles.append({"split": split, "position": position, "index": len(articles), "text": text})
    return articles, info


# ---------------------------------------------------------------------------
# Leaving out and selecting
# ---------------------------------------------------------------------------


def filter_articles(articles: list[dict], min_words: int = MIN_WORDS, max_words: int = MAX_WORDS) -> tuple[list[dict], dict]:
    """Keep the articles that are plain news text of the right length.

    The length is counted on the normalised article, as for every language; the rules look at the
    article in the form in which the build uses it (``whole_text_reason``).
    Returns (kept, report). The report accounts for every article:
    articles = empty + outside_length_window + sum(left_out_first_reason) + kept."""
    kept, reasons = [], Counter({name: 0 for name in WHOLE_TEXT_RULES})
    n_empty = n_length = 0
    in_window, left_out_per_part = Counter(), Counter({s: 0 for s in SPLITS})
    for a in articles:
        text = tp.normalize_text(a["text"])
        if not text:
            n_empty += 1
            continue
        if not (min_words <= tp.word_count(text) <= max_words):
            n_length += 1
            continue
        in_window[a["split"]] += 1
        why = whole_text_reason(text)
        if why:
            reasons[why] += 1
            left_out_per_part[a["split"]] += 1
            continue
        kept.append(a)
    left_out = sum(reasons.values())
    report = {
        "articles": len(articles), "articles_per_part": dict(Counter(a["split"] for a in articles)),
        "empty": n_empty, "outside_length_window": n_length,
        "in_length_window": len(articles) - n_empty - n_length, "in_length_window_per_part": dict(in_window),
        "left_out_first_reason": dict(reasons), "left_out": left_out, "left_out_per_part": dict(left_out_per_part),
        "left_out_source_leftover": sum(reasons[name] for name in SOURCE_LEFTOVER_RULES if name in reasons),
        "left_out_column_sign": left_out - sum(reasons[name] for name in SOURCE_LEFTOVER_RULES if name in reasons),
        "kept": len(kept), "kept_per_part": dict(Counter(a["split"] for a in kept)),
        "window_words": [min_words, max_words],
        "rules_in_order": {name: RULES[name] for name in WHOLE_TEXT_RULES},
        "rules_look_at": "the whole article in the form in which the build uses it: link notes and an opening place "
                         "line removed, missing spaces put back, an unfinished last sentence dropped",
    }
    return kept, report


def text_id(split: str, position: int) -> str:
    return f"{LANGUAGE}_{ID_LETTER[split]}{position:06d}"


def select_turkish_human(articles: list[dict], n: int = 700, n_reserve: int = 100, min_words: int = MIN_WORDS,
                         max_words: int = MAX_WORDS, seed: int = 42) -> tuple[list[dict], dict]:
    """The Turkish human texts: leave out, then draw with ``textprep.select_human``.

    Returns (records, report). A record has the fields that ``select_human`` gives every language
    (id, language, source, orig_index, role, generator, n_words, text) and two more for tracing a
    text back: ``part`` and ``position`` in that part's file. The id is ``tr_t`` or ``tr_v`` plus the
    position, for example ``tr_t004028``; the Turkish ids of datasets v1.0 and v1.1 (``tr_`` plus six
    digits) cannot be mistaken for it. ``orig_index`` is the place in the combined list (test part
    first)."""
    kept, report = filter_articles(articles, min_words, max_words)
    by_index = {a["index"]: a for a in kept}
    records, selection = tp.select_human([a["text"] for a in kept], LANGUAGE, SOURCE, n=n, n_reserve=n_reserve,
                                         min_words=min_words, max_words=max_words, seed=seed,
                                         indices=[a["index"] for a in kept])
    for rec in records:
        meta = by_index[rec["orig_index"]]
        rec["id"] = text_id(meta["split"], meta["position"])
        rec["source"] = f"{SOURCE}/{meta['split']}"
        rec.update(part=meta["split"], position=meta["position"])
    report["selection"] = selection
    report["drawn"] = {
        "n": len(records),
        "per_role": dict(Counter(r["role"] for r in records)),
        "per_generator_in_sample": dict(Counter(r["generator"] for r in records if r["role"] == "sample")),
        "per_part": dict(Counter(r["part"] for r in records)),
    }
    report["module_version"] = MODULE_VERSION
    return records, report

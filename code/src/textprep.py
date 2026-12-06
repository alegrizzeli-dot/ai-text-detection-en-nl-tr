"""Text preparation shared by human-written and AI-generated texts.

Principle: both classes go through the SAME normalisation, so that a detector
cannot tell them apart by layout or typography (paragraph breaks, markdown,
curly quotes) instead of by language use.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter

# typographic variants -> one plain form (applied to every text)
_CHAR_MAP = {
    "‘": "'", "’": "'", "‚": "'", "′": "'", "´": "'", "`": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "–": "-", "—": "-", "−": "-", "…": "...", " ": " ",
}
_CHAR_RE = re.compile("|".join(map(re.escape, _CHAR_MAP)))
_SENT_END = ".!?"
# Link-language tags such as "[en]" (frequent in Global Voices articles, never in LLM output)
_LANG_TAG = re.compile(r"\s*\[[a-z]{2}\]")


def count_lang_tags(text: str) -> int:
    return len(_LANG_TAG.findall(text))
_UPPER_WORD = re.compile(r"^[^\Wa-zçğıöşü\d_]{2,}$")  # all-capitals word, any alphabet


def normalize_text(text: str) -> str:
    """One paragraph, plain punctuation, single spaces."""
    text = unicodedata.normalize("NFC", text)
    text = _CHAR_RE.sub(lambda m: _CHAR_MAP[m.group()], text)
    text = _LANG_TAG.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,;:!?])(?=\s|$)", r"\1", text)      # "word , word" -> "word, word"
    text = re.sub(r"(?<=\w)\s+\.(?=\s|$)", ".", text)        # "word . Word" -> "word. Word"
    return text


def word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Sentence ends
# ---------------------------------------------------------------------------

# A full stop does not always end a sentence. After "U.S.", "Dr." or the Turkish ordinal "19."
# the sentence goes on, so these positions are not used to cut a text or to trim its tail.
_ABBREVIATIONS = frozenset("""
mr mrs ms dr prof gen sen rep gov lt col sgt capt cmdr st jr sr vs etc inc ltd corp co no
jan feb mar apr jun jul aug sep sept oct nov dec
dhr mevr mw drs ir ing nr ca bijv bv enz blz jl incl excl resp evt
doç yrd av sn vb vd bkz tic san şti org alb yzb mah cad sok tel
""".split())
_INITIALS = re.compile(r"(?:[^\W\d_]\.)+")         # U.S.   A.B.D.   M.   o.a.
_SHORT_NUMBER = re.compile(r"\d{1,3}\.")           # 19.    (ordinals, numbered lists)
_END_MARKS = re.compile(r"[.!?]+[\"')\]]*")        # sentence-final marks plus closing quotes or brackets
_END_MARKS_SPACE = re.compile(r"[.!?]+[\"')\]]*\s+")
# "deal.Officials": a sentence end glued to the next sentence (a lost space or line break in the source)
_GLUED_END = re.compile(r"[a-zçğıöşü]{2}[.!?]+[\"')\]]*[A-ZÇĞİÖŞÜ][a-zçğıöşü]")


def weak_sentence_end(text: str) -> bool:
    """True if ``text`` ends in an abbreviation, initials or a short number plus full stop."""
    last = text.split()[-1].strip("\"'()[]")
    if not last.endswith("."):
        return False
    return bool(_INITIALS.fullmatch(last) or _SHORT_NUMBER.fullmatch(last)) or last[:-1].lower() in _ABBREVIATIONS


def _can_start_sentence(text: str, pos: int = 0) -> bool:
    """An optional opening quote or bracket, then an upper-case letter or a digit."""
    if pos < len(text) and text[pos] in "\"'([":
        pos += 1
    if pos >= len(text):
        return False
    ch = text[pos]
    return ch.isdigit() or (ch.isalpha() and not ch.islower())


def split_sentences(text: str) -> list[str]:
    """Simple splitter, identical for all three languages: a sentence ends at . ! or ?
    (plus closing quotes or brackets) when a space follows and the next sentence starts
    with an upper-case letter, a digit or an opening quote.

    Nothing is removed: joining the sentences with single spaces gives back a normalised
    text exactly. (Until 15 Nov 2026 the closing quote or bracket after the full stop was
    lost at every sentence boundary; see README, changes of 16 Nov.)"""
    parts, start = [], 0
    for m in _END_MARKS_SPACE.finditer(text):
        if _can_start_sentence(text, m.end()):
            parts.append(text[start:m.end()].strip())
            start = m.end()
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def count_glued_sentence_ends(text: str) -> int:
    """How many sentence ends are glued to the next sentence without a space ("deal.Officials").
    The splitter does not see these, so a text with many of them seems to have very long sentences."""
    return len(_GLUED_END.findall(text))


def truncate_to_words(text: str, max_words: int) -> str:
    """Keep whole sentences from the start while staying within max_words."""
    out, n = [], 0
    for sent in split_sentences(text):
        w = word_count(sent)
        if out and n + w > max_words:
            break
        out.append(sent)
        n += w
    return " ".join(out)


def trim_incomplete_tail(text: str) -> str:
    """Drop a cut-off last sentence (generation stopped at the token limit, or the source
    article ends mid-sentence).

    The text is cut back to its last real sentence end. A full stop inside a number
    ("3.5", "1.500", "17.30") or after an abbreviation, initials or an ordinal ("U.S.",
    "Dr.", "19.") is not a sentence end. (Until 15 Nov 2026 the text was cut at its last
    full stop of any kind, which could leave "... reached 3." as the ending.)"""
    text = text.rstrip()
    if not text or text[-1] in _SENT_END + "\"')":
        return text
    for m in reversed(list(_END_MARKS.finditer(text))):            # candidate ends, the last one first
        head, rest = text[: m.end()], text[m.end():]
        inside_number = text[m.start() - 1: m.start()].isdigit() and rest[:1].isdigit()
        followed_by_sentence = rest[:1].isspace() or (_can_start_sentence(rest) and not inside_number)
        if followed_by_sentence and not weak_sentence_end(head):
            return head
    return text


def has_caps_run(text: str, n: int = 4) -> bool:
    """True if the text contains n consecutive all-capitals words.
    In trnews-64 these are inline sub-headings; such articles are excluded."""
    run = 0
    for tok in text.split():
        tok = tok.strip(".,;:!?\"'()-")
        run = run + 1 if _UPPER_WORD.match(tok) else 0
        if run >= n:
            return True
    return False


# The title line of a generated text (decision D21 part a, 20 Nov 2026; code version 2026-11-20).
# The models usually open with a headline of their own, which repeats the headline they were given.
# The rule of 14 Nov drops such a line only when it has at most 14 words and no final mark, so longer
# titles, and titles that end in a quotation mark or a question mark, stayed at the start of the text.
TITLE_MAX_WORDS = 30          # a line without a final mark and at most this many words is a title, not a paragraph
TITLE_SIMILARITY = 0.9        # a line that is the given headline is a title, whatever it ends with
_TITLE_LABEL = re.compile(r"^\W*(?:titel|title|kop|headline|ba[şs]l[ıi]k)\s*:", re.I)      # Dutch, English, Turkish
_LINE_HAS_END = re.compile(r"[.!?][\"')\]]*$")


def title_reason(line: str, headline: str | None = None) -> str | None:
    """Why a line at the start of a generated text is its title: "label", "headline" or "no_final_mark".
    None means that the line is article text."""
    import difflib

    if _TITLE_LABEL.match(line):
        return "label"
    a, b = normalize_text(line).lower(), normalize_text(headline or "").lower()
    if b and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= TITLE_SIMILARITY:
        return "headline"
    if not _LINE_HAS_END.search(normalize_text(line)) and word_count(line) <= TITLE_MAX_WORDS:
        return "no_final_mark"
    return None


def clean_generated(raw: str, finish_reason: str | None = None, headline: str | None = None,
                    drop_title: bool = False) -> tuple[str, dict]:
    """Turn raw LLM output into the same one-paragraph form as the human texts.

    Removes markdown marks and layout-only lines (title, sub-headings, a short
    preamble ending in a colon), then normalises. Returns (text, flags) where
    the flags record what was removed, for the data-quality report.

    drop_title (D21 part a): in an output of more than one line, every line before the first
    line of article text is also dropped when ``title_reason`` calls it a title. With
    drop_title=False the function is the one of code version 2026-11-17.
    """
    flags = {"had_markdown": bool(re.search(r"\*\*|__|^#+\s", raw, flags=re.M)),
             "dropped_lines": 0, "trimmed_tail": False}
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    kept = []
    for k, ln in enumerate(lines):
        ln = re.sub(r"^#+\s*", "", ln)                 # markdown heading marks
        ln = re.sub(r"\*\*|__", "", ln)                # bold marks
        ln = re.sub(r"^[-*•]\s+", "", ln).strip()      # bullet marks
        short = word_count(ln) <= 14
        no_end = ln[-1:] not in _SENT_END + "\"')"
        cut_off_last = finish_reason == "length" and k == len(lines) - 1
        if len(lines) > 1 and short and no_end and not cut_off_last:   # title / sub-heading / "Here is ...:" line
            flags["dropped_lines"] += 1
            continue
        if drop_title and not kept and len(lines) > 1 and not cut_off_last:
            why = title_reason(ln, headline)
            if why:                                    # a title that the rule above let through
                flags["dropped_lines"] += 1
                flags["title_dropped_as"] = why
                flags["title_words"] = word_count(ln)
                continue
        kept.append(ln)
    text = normalize_text(" ".join(kept))
    if finish_reason == "length":
        trimmed = trim_incomplete_tail(text)
        flags["trimmed_tail"] = trimmed != text
        text = trimmed
    return text, flags


# ---------------------------------------------------------------------------
# Repairs at dataset building (code version 2026-11-17; decisions D15 part 1 and D17)
# ---------------------------------------------------------------------------
#
# The human texts of MULTITuDEv3 arrive with two leftovers of the web pages they were taken from:
#   - notes about the links of the page in square brackets ("[en - alle links]"), and
#   - paragraphs that were joined without a space ("... the deal.Officials said ...").
# The AI texts have neither, so both would mark the class, and only in English and Dutch.
# Both repairs run on every text of both classes at the start of dataset building. Neither
# changes a word of an article: the first deletes a note, the second only inserts spaces.

_BRACKET_NOTE = re.compile(r"\s*\[([^\[\]]{0,80})\]")
_NOTE_ALL_LINKS = re.compile(r"\balle\s+links\b", re.I)                    # "en - alle links", "alle links - fr"
_NOTE_LINK_LANG = re.compile(r"\s*(?:links?\s*-\s*[a-z]{2,3}|[a-z]{2,3}\s*-\s*links?)\s*", re.I)    # "link - eng"
_NOTE_CODE_LIST = re.compile(r"\s*[a-z]{2}(?:\s*[,/]\s*[a-z]{2})*\s*")    # "en", "en, ar", "ja/en"


def is_link_note(content: str) -> bool:
    """True if the content of a square bracket is a note on links or languages, not part of the article.

    Three shapes: it contains the phrase "alle links" (Dutch for "all links"); it has the form
    "link - eng"; or it is a two-letter lower-case language code or a list of such codes
    ("en", "en, ar", "ja/en"). The word "links" alone is not enough: in Dutch it also means
    "left", as in the caption note "[links]". Left-out passages "[...]", "[sic]" and words that an
    editor added inside a quotation are never notes.
    """
    return bool(_NOTE_ALL_LINKS.search(content) or _NOTE_LINK_LANG.fullmatch(content)
                or _NOTE_CODE_LIST.fullmatch(content))


def remove_link_notes(text: str) -> tuple[str, int]:
    """Delete link and language notes in square brackets (see ``is_link_note``).
    Returns (text, number of notes removed)."""
    removed = 0

    def drop(m: re.Match) -> str:
        nonlocal removed
        if is_link_note(m.group(1)):
            removed += 1
            return ""
        return m.group(0)

    out = _BRACKET_NOTE.sub(drop, text)
    if removed:                                   # tidy the spaces around the place where a note stood
        # safety net, checked on every text: apart from spaces, exactly the notes are gone
        notes_only = "".join(m.group(0) for m in _BRACKET_NOTE.finditer(text) if is_link_note(m.group(1)))
        assert len(out.replace(" ", "")) == len(text.replace(" ", "")) - len(notes_only.replace(" ", "")), \
            "remove_link_notes removed more than the notes"
        out = re.sub(r"\s+", " ", out).strip()
        out = re.sub(r"\s+([,;:!?])(?=\s|$)", r"\1", out)
        out = re.sub(r"(?<=\w)\s+\.(?=\s|$)", ".", out)
    return out, removed


_CLOSERS = "\"')]"
_GLUE_CANDIDATE = re.compile(r"([.!?]+)([\"')\]]*)(?=\S)")      # marks, closing marks, then no space
_COMMA_GLUE = re.compile(r"(?<=[^\W\d_])[,;:](?=[^\W\d_])")     # a comma, semicolon or colon between two letters
_WEB_TOKEN = re.compile(r"www\.|https?:|://|[^\s@]@[^\s@]+\.", re.I)    # web address or e-mail address
_ENTITY_NAME = re.compile(r"&[A-Za-z]{2,8}$")                   # "&quot" or "&amp" right before a semicolon
_LETTERS = re.compile(r"[^\W\d_]+")
# abbreviations written with a full stop inside and no space: "200 v.Chr.", "n.Chr.", "M.Sc", "D.Phil", "B.Ed"
_DOTTED_ABBREVIATION_TAILS = frozenset("chr sc phil ed tech eng mus litt".split())


def _token_around(text: str, i: int) -> str:
    """The run of non-space characters that contains position i."""
    start = text.rfind(" ", 0, i) + 1
    end = text.find(" ", i)
    return text[start: len(text) if end < 0 else end]


def _countable_quotes(text: str, q: str) -> list[int]:
    """Positions of the quotation mark ``q``. An apostrophe inside a word ("don't", "foto's") is not one."""
    out = []
    for i, ch in enumerate(text):
        if ch != q:
            continue
        inside_word = q == "'" and 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()
        if not inside_word:
            out.append(i)
    return out


def find_missing_spaces(text: str, commas: bool = True) -> tuple[list[tuple[int, str]], Counter]:
    """Find the places where a space is missing after the end of a sentence (or after a comma).

    Returns (places, left_alone). ``places`` is a sorted list of (position, kind): a space belongs
    in front of ``text[position]``. ``left_alone`` counts places that look alike but are not touched.

    A place qualifies when a full stop, question mark or exclamation mark (plus closing quotation
    marks or brackets) is directly followed by
      - a capital letter and a lower-case letter: "deal.Officials", "2015.The", "U.S.Army";
      - a one-letter word, initials or a word in capitals, but only after a clear sentence end (two
        lower-case letters, a digit or a closing mark), so that "Ph.D", "U.S.A" and "J.K. Rowling"
        stay as they are: "believe it.A spokesman", "ended.NATO said", "söyledi.T.C. Merkez Bankası";
      - an opening bracket: "Einde.(Zie ook ...)";
      - a Dutch sentence start with a shortened word: "vergissing.'s Avonds".
    Nothing happens where a lower-case letter or a digit follows ("e.g.this", "3.5", "nr.5"), in a
    few abbreviations that are written with a full stop inside ("v.Chr.", "M.Sc") and inside a web
    or e-mail address.

    A quotation mark between the full stop and the capital letter can close the old sentence or
    open the new one. It is given to the side that needs it: the paragraph before or after would
    otherwise hold an odd number of quotation marks. If that does not decide, the mark closes a
    quotation when one is open at that point (odd number of marks before it) and opens one otherwise.
    Two quotation marks in a row are split between the two sentences.
    """
    left_alone = Counter()
    cands = []                                     # [first mark, first char after the closers, closers, kind]
    for m in _GLUE_CANDIDATE.finditer(text):
        i0, j, closers = m.start(1), m.end(), m.group(2)
        if i0 == 0 or text[i0 - 1].isspace():
            continue
        before, n1 = text[i0 - 1], text[j]
        n2 = text[j + 1] if j + 1 < len(text) else " "
        clear_end = (i0 >= 2 and before.islower() and text[i0 - 2].islower()) or before.isdigit() or before in _CLOSERS
        if closers.endswith("'") and n1 in "stnkm" and n2.isspace() and clear_end:
            # Dutch sentence start with a shortened word: "... vergissing.'s Avonds volgde ...", "'t Is ..."
            cands.append([i0, j - 1, closers[:-1], "plain" if len(closers) == 1 else "after_closing_mark"])
            continue
        if n1 in "([":
            if not (before.isalnum() or before in _CLOSERS):
                continue
            kind = "before_opening_bracket"
        elif n1.isupper() and n2.islower():
            one_letter_before = before.isalpha() and (i0 < 2 or not text[i0 - 2].isalpha())
            if (one_letter_before and m.group(1) == "." and not closers
                    and _LETTERS.match(text, j).group().lower() in _DOTTED_ABBREVIATION_TAILS):
                left_alone["dotted_abbreviation"] += 1
                continue
            kind = "plain" if not closers else "after_closing_mark"
        elif n1.isupper() and (n2.isspace() or n2 in "'-." or n2.isupper()):
            if not clear_end:                      # "Ph.D", "U.S.A" and "J.K. Rowling" are not sentence ends
                continue
            kind = "one_letter_word_or_capitals" if not closers else "after_closing_mark"
        else:
            continue
        if _WEB_TOKEN.search(_token_around(text, i0)):
            left_alone["in_web_or_email_address"] += 1
            continue
        cands.append([i0, j, closers, kind])

    quotes = {q: _countable_quotes(text, q) for q in "\"'"}

    def n_between(q: str, lo: int, hi: int) -> int:           # countable marks q with lo <= position < hi
        return sum(lo <= p < hi for p in quotes[q])

    places, left_edge = [], 0
    for k, (i0, j, closers, kind) in enumerate(cands):
        split = j                                             # default: everything before j belongs to the old sentence
        q = closers[-1] if closers and closers[-1] in "\"'" else None
        if q is not None:
            p = j - 1                                         # position of the quotation mark in question
            if len(closers) >= 2 and closers[-2] == q:
                split, kind = p, "between_two_quotation_marks"
            else:
                if k + 1 < len(cands):                        # the next paragraph ends where the next place starts
                    nj, ncl = cands[k + 1][1], cands[k + 1][2]
                    right_edge = nj - 1 if ncl and ncl[-1] in "\"'" else nj
                else:
                    right_edge = len(text)
                a, b = n_between(q, left_edge, p), n_between(q, p + 1, right_edge)
                if a % 2 == 1 and b % 2 == 0:
                    closes, how = True, "balance"
                elif a % 2 == 0 and b % 2 == 1:
                    closes, how = False, "balance"
                else:
                    closes, how = n_between(q, 0, p) % 2 == 1, "count"
                split = j if closes else p
                kind = f"quotation_mark_{'closes' if closes else 'opens'}_by_{how}"
        places.append((split, kind))
        left_edge = split

    if commas:
        taken = {pos for pos, _ in places}
        for m in _COMMA_GLUE.finditer(text):
            i = m.start()
            if text[i] == ";" and _ENTITY_NAME.search(text[max(0, i - 9): i]):
                left_alone["semicolon_of_html_entity"] += 1
            elif _WEB_TOKEN.search(_token_around(text, i)):
                left_alone["in_web_or_email_address"] += 1
            elif i + 1 not in taken:
                places.append((i + 1, "after_comma_semicolon_colon"))
        places.sort()
    return places, left_alone


def insert_missing_spaces(text: str, commas: bool = True) -> tuple[str, Counter, Counter]:
    """Insert one space at every place found by ``find_missing_spaces``.
    Returns (text, spaces inserted by kind, places left alone by reason). Only spaces are added:
    without its spaces the result is identical to the input without its spaces."""
    places, left_alone = find_missing_spaces(text, commas)
    if not places:
        return text, Counter(), left_alone
    out, last = [], 0
    for pos, _ in places:
        out.append(text[last:pos])
        last = pos
    out.append(text[last:])
    repaired = " ".join(out)
    # safety net, checked on every text: the repair may add spaces and nothing else
    assert repaired.replace(" ", "") == text.replace(" ", ""), "insert_missing_spaces changed more than spaces"
    return repaired, Counter(kind for _, kind in places), left_alone


# An opening place and dash (decision D21 part b, 20 Nov 2026; code version 2026-11-20).
# News agencies open a report with the place it was filed from: "WASHINGTON - ", "Den Haag - ",
# "Velsen, 12 oktober 2023 - ". The generators write such an opening far more often than the human
# sources do (never in the NOS articles), and it is a label of the format, not a sentence. It is
# removed from every text of both classes, so that no class can be told by it.
OPENING_MAX_WORDS = 6         # words before the dash
OPENING_WINDOW = 8            # the dash is among the first 8 words (the cue counted in the dataset report)
_OPENING_SMALL_WORDS = frozenset("""de den der het aan van op in en ter te la le las los el al del di da do dos
of the and upon am an bei sur""".split())
_OPENING_MONTHS = frozenset("""januari februari maart april mei juni juli augustus september oktober november
december""".split())           # Dutch writes months in lower case; English and Turkish months have a capital
_OPENING_ABBREVIATION = re.compile(r"(?:[^\W\d_]\.){2,},?")            # D.C.   U.S.,


def find_opening(text: str) -> dict | None:
    """Describe the place-and-dash opening of a text, or return None if it has none.

    An opening is: at most six words, each a name (capital letter), a number, a month or a small
    word such as "aan den", none of them ending a sentence; then a free-standing dash; then a
    word that starts a sentence (capital letter, digit, quotation mark or bracket). The result
    holds numbers and flags only: {"n_words", "capitals", "digit", "bracket"}.
    """
    tokens = text.split(" ")
    k = next((i for i, t in enumerate(tokens[:OPENING_WINDOW]) if t == "-"), None)
    if k is None or k == 0 or k > OPENING_MAX_WORDS or k + 1 >= len(tokens):
        return None
    lead, nxt = tokens[:k], tokens[k + 1]
    has_name = False
    for t in lead:
        core = t.strip("(),\"'")
        if not core:
            return None
        if t[-1] in ".!?:;" and not _OPENING_ABBREVIATION.fullmatch(t):
            return None                                   # a sentence or a label ends here: not an opening
        if core[0].isupper() or t.startswith("'s-"):
            has_name = True
        elif not (core[0].isdigit() or core.lower() in _OPENING_SMALL_WORDS or core.lower() in _OPENING_MONTHS):
            return None                                   # an ordinary word: this is running text
    if not has_name or not (nxt[:1].isupper() or nxt[:1].isdigit() or nxt[:1] in "\"'("):
        return None
    letters = [c for c in "".join(lead) if c.isalpha()]
    return {"n_words": k, "capitals": bool(letters) and all(c.isupper() for c in letters),
            "digit": any(c.isdigit() for c in "".join(lead)), "bracket": "(" in "".join(lead)}


def remove_opening(text: str) -> tuple[str, dict | None]:
    """Remove a place-and-dash opening (see ``find_opening``). Returns (text, description or None)."""
    found = find_opening(text)
    if found is None:
        return text, None
    return " ".join(text.split(" ")[found["n_words"] + 1:]), found


# ---------------------------------------------------------------------------
# Four small unifications (confirmed on 21 Nov 2026 for dataset v1.2, D24; off unless asked for)
# ---------------------------------------------------------------------------
#
# The scan of dataset v1.1 found characters that only one class has, each in a few texts, and a few
# texts with a second opening behind the one that was removed:
#   1. characters that cannot be seen (a zero-width space, a soft hyphen, a control character): removed;
#   2. asterisks (markdown emphasis and list marks that the cleaning of AI texts had left): removed;
#   3. two or three hyphens in a row, written for a dash: one hyphen, as every long dash since 14 Nov (D8);
#   4. the opening rule is repeated until it finds nothing ("ANKARA - 6 Ağustos 2023 - ..."), see
#      ``repair_formatting``.
# All four run on every text of both classes. None changes a word.

_HYPHEN_RUN = re.compile(r"(?<!-)-{2,3}(?!-)")
MORE_OPENINGS_MAX = 3         # how often the opening rule is repeated at most


def unify_characters(text: str) -> tuple[str, dict]:
    """Unifications 1 to 3 of 21 Nov 2026. Returns (text, counts); counts holds numbers only."""
    counts = {"invisible_removed": 0, "asterisks_removed": 0, "hyphen_runs_replaced": 0}
    kept = []
    for ch in text:
        if unicodedata.category(ch) in ("Cf", "Cc"):       # format and control characters: none of them is visible
            counts["invisible_removed"] += 1
        else:
            kept.append(ch)
    out = "".join(kept)
    counts["asterisks_removed"] = out.count("*")
    out = out.replace("*", "")
    out, counts["hyphen_runs_replaced"] = _HYPHEN_RUN.subn("-", out)
    if any(counts.values()):
        out = normalize_text(out)                           # a removed character can leave two spaces or a space before a mark
    return out, counts


def repair_formatting(text: str, notes: bool = True, spacing: bool = True, commas: bool = True,
                      opening: bool = False, unify: bool = False) -> tuple[str, dict]:
    """The repairs of dataset building, in this order: (characters unified,) link notes out, (opening
    place and dash out,) missing spaces in. Returns (text, counts); counts holds numbers only.
    With opening=False the function is the one of code version 2026-11-17.
    unify (dataset v1.2, D24): the four small unifications above; with unify=False the function
    is the one of code version 2026-11-20."""
    counts = {"link_notes_removed": 0, "spaces_inserted": {}, "left_alone": {}}
    if unify:
        text, counts["unified"] = unify_characters(text)
    if notes:
        text, counts["link_notes_removed"] = remove_link_notes(text)
    if opening:
        text, counts["opening_removed"] = remove_opening(text)
        if unify:
            counts["more_openings_removed"] = []
            while counts["opening_removed"] and len(counts["more_openings_removed"]) < MORE_OPENINGS_MAX:
                text, again = remove_opening(text)
                if again is None:
                    break
                counts["more_openings_removed"].append(again)
    if spacing:
        text, inserted, left_alone = insert_missing_spaces(text, commas)
        counts["spaces_inserted"], counts["left_alone"] = dict(inserted), dict(left_alone)
    return text, counts


# The ways in which two sentences or two words can be stuck together, as patterns. They are only
# counted (dataset report, numbers per language and writer): before the repair they show what is in
# the source texts, after the repair what is left.
_LO, _UP = "a-zçğıöşü", "A-ZÇĞİÖŞÜ"
STUCK_FORMS = {
    "word.Word": rf"[{_LO}]{{2}}[.!?]+[{_UP}][{_LO}]",
    'word."Word': rf'[{_LO}]{{2}}[.!?]+"[{_UP}][{_LO}]',
    "word.'Word": rf"[{_LO}]{{2}}[.!?]+'[{_UP}][{_LO}]",
    "word.)Word": rf"[{_LO}]{{2}}[.!?]+[)\]][{_UP}][{_LO}]",
    "2015.Word": rf"\d[.!?]+[\"')\]]*[{_UP}][{_LO}]",
    "U.S.Word": rf"[{_UP}][.!?]+[\"')\]]*[{_UP}][{_LO}]",
    'word".Word': rf"[{_LO}][\"')\]][.!?]+[{_UP}][{_LO}]",
    "word.(Word": rf"[{_LO}]{{2}}[.!?]+[(\[]",
    "word.A or word.NATO": rf"[{_LO}]{{2}}[.!?]+[\"')\]]*[{_UP}](?:[ '\-]|[{_UP}])",
    "word.2015": rf"[{_LO}]{{2}}[.!?]+\d",
    "word,word": rf"[{_LO}],[{_LO}{_UP}]",
    "word;word": rf"[{_LO}];[{_LO}{_UP}]",
    "word:word": rf"[{_LO}]:[{_LO}{_UP}]",
    "wordWord": rf"[{_LO}]{{2}}[{_UP}][{_LO}]{{2}}",
    "&name; or &#number;": r"&(?:[A-Za-z]{2,8}|#\d{2,5});",
}
_STUCK_RE = {name: re.compile(pattern) for name, pattern in STUCK_FORMS.items()}


def count_stuck_forms(text: str) -> Counter:
    """How often each pattern of ``STUCK_FORMS`` occurs in ``text`` (counts only)."""
    return Counter({name: n for name, rx in _STUCK_RE.items() if (n := len(rx.findall(text)))})


# ---------------------------------------------------------------------------
# Human texts
# ---------------------------------------------------------------------------


def load_trnews(path: str) -> list[str]:
    """trnews-64 raw file: one article per block, blocks separated by empty lines."""
    with open(path, encoding="utf-8") as f:
        return [a.strip() for a in re.split(r"\n\s*\n", f.read()) if a.strip()]


def load_multitude_human(path: str, language: str,
                         exclude_sources: tuple[str, ...] = ("MassiveSumm_amerikaninsesi",)) -> tuple[list[str], list[int]]:
    """Human-written texts of one language from the MULTITuDE csv (label 0).
    Returns (texts, row_numbers); row numbers refer to the csv, for traceability.
    Rows whose source label points to another language edition are excluded."""
    import pandas as pd
    df = pd.read_csv(path)
    sub = df[(df["language"] == language) & (df["label"] == 0) & (~df["source"].isin(exclude_sources))]
    return sub["text"].astype(str).tolist(), sub.index.tolist()


def select_human(articles: list[str], language: str, source: str, n: int, n_reserve: int = 100,
                 min_words: int = 200, max_words: int = 600, seed: int = 42,
                 indices: list[int] | None = None) -> tuple[list[dict], dict]:
    """Filter, deduplicate and sample human-written articles.

    Returns (records, report). The first n records are the sample, the next
    n_reserve are replacements used only if a sampled article has to be dropped
    later. ``orig_index`` is the article's position in the source file, so the
    selection can be traced back and reproduced.
    """
    report = {"language": language, "source": source, "n_source": len(articles)}
    seen, cand = set(), []
    n_len = n_caps = n_dup = n_tags = 0
    for pos, raw in enumerate(articles):
        i = indices[pos] if indices is not None else pos
        n_tags += count_lang_tags(raw) > 0
        text = normalize_text(raw)
        wc = word_count(text)
        if not (min_words <= wc <= max_words):
            n_len += 1
            continue
        if has_caps_run(text):
            n_caps += 1
            continue
        key = text[:200].lower()
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        cand.append({"orig_index": i, "text": text, "n_words": wc})
    report.update(excluded_length=n_len, excluded_caps_subheadings=n_caps,
                  excluded_duplicates=n_dup, n_candidates=len(cand),
                  source_texts_with_language_tags=n_tags)
    if len(cand) < n:
        raise ValueError(f"only {len(cand)} candidates for {language}, need {n}")
    rng = random.Random(seed)
    picked = rng.sample(cand, min(n + n_reserve, len(cand)))
    generators = ["gpt-4o-mini", "llama-3-8b"]
    records = []
    for k, c in enumerate(picked):
        records.append({
            "id": f"{language}_{c['orig_index']:06d}", "language": language, "source": source,
            "orig_index": c["orig_index"], "role": "sample" if k < n else "reserve",
            # alternate generators over the shuffled order -> exactly n/2 each, random assignment
            "generator": generators[k % 2], "n_words": c["n_words"], "text": c["text"],
        })
    report.update(n_sample=min(n, len(records)), n_reserve=max(len(records) - n, 0), seed=seed,
                  min_words=min_words, max_words=max_words)
    return records, report


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]

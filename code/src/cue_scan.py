"""Scan a built dataset for surface differences between the human and the AI texts ("giveaways").

A detector should tell the classes apart by how a text is written. This module counts, per language
and class, things that need no detector at all: which characters occur, how a text starts and ends,
leftovers of markup or of a web page, sentences that repeat across texts, and how well single simple
numbers (words per sentence, digits, ...) separate the classes.

What `scan` returns holds numbers, Unicode code points and token *shapes* only ("Aa" for "Amsterdam",
"AA" for "NOS", "9" for "2023"): no word of any text, so the result may be shared where the texts may
not. Words are only in what `for_screen` returns, which is meant to be printed and not stored.

The scan reads a dataset and changes nothing in it. Descriptions (characters, shapes, leftovers) cover
every text, like the dataset report. Everything that measures how well the classes can be told apart
(`separation`) uses the training and validation parts only, so that the test part stays unopened.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from statistics import median

import textprep as tp

MODULE_VERSION = "2026-11-20"
CLASSES = ("human", "gpt-4o-mini", "llama-3-8b")
SEPARATION_SPLITS = ("train", "val")
OPENING_WINDOW = 8                 # "among the first 8 words", as in the dataset report

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_EDGE = ".,:;-\"'()[]"
_PUNCTUATION = ((",", "commas"), (".", "full stops"), (":", "colons"), (";", "semicolons"),
                ('"', "double quotation marks"), ("'", "apostrophes and single quotation marks"),
                ("-", "hyphens and dashes"), ("(", "round brackets"), ("?", "question marks"),
                ("!", "exclamation marks"), ("%", "percent signs"), ("/", "slashes"))


# ---------------------------------------------------------------------------
# Small tools
# ---------------------------------------------------------------------------

def auc(positive: list, negative: list) -> float:
    """Chance that a value drawn from ``positive`` is larger than one drawn from ``negative``.

    Ties count half. 0.5 = the number does not separate the two groups; 1.0 or 0.0 = it separates them
    completely. This is the area under the ROC curve of a "detector" that uses the number as its score.
    """
    if not positive or not negative:
        return float("nan")
    values = sorted([(v, 1) for v in positive] + [(v, 0) for v in negative], key=lambda x: x[0])
    rank_sum, i = 0.0, 0
    while i < len(values):
        j = i
        while j < len(values) and values[j][0] == values[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(label for _, label in values[i:j])       # mean rank of the tied block
        i = j
    return (rank_sum - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))


def token_shape(token: str) -> str:
    """The form of a token without its letters: "Amsterdam" -> "Aa", "NOS" -> "AA", "2023" -> "9", "(AP)" -> "(AA)".

    Capital letters become "A" (two or more in a row "AA"), small letters "a", letters of a script without
    capitals "x", digits "9"; a run of the same kind is written once. Every other character stays as it is.
    """
    out: list[str] = []
    for ch in token:
        if unicodedata.category(ch).startswith("M"):          # an accent stored on its own belongs to the letter before
            continue
        if ch.isupper():
            c = "A"
        elif ch.islower():
            c = "a"
        elif ch.isalpha():
            c = "x"
        elif ch.isdigit() or ch.isnumeric():
            c = "9"
        else:
            c = ch
        if c in "ax9" and out and out[-1] == c:
            continue
        if c == "A" and out[-2:] == ["A", "A"]:
            continue
        out.append(c)
    return "".join(out)


def _is_capitals(token: str) -> bool:
    return bool(tp._UPPER_WORD.match(token.strip(_EDGE)))


def _groups(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[(r["language"], r["generator"])].append(r)
    return out


def _languages(rows: list[dict]) -> list[str]:
    return sorted({r["language"] for r in rows})


def _share(n: int, total: int) -> float:
    return round(n / total, 4) if total else 0.0


# ---------------------------------------------------------------------------
# 1. Single numbers per text, and how well each separates the classes
# ---------------------------------------------------------------------------

def text_properties(text: str, n_tokens: int | None = None) -> dict[str, float]:
    """Simple numbers of one text. None of them needs a model."""
    tokens = text.split()
    sentences = tp.split_sentences(text) or [text]
    lengths = [len(s.split()) for s in sentences]
    mean = len(tokens) / len(sentences)
    letters = [c for c in text if c.isalpha()]
    years = [int(y) for y in _YEAR.findall(text)]
    p = {
        "words": len(tokens),
        "characters": len(text),
        "sentences": len(sentences),
        "words per sentence": mean,
        "longest sentence (words)": max(lengths),
        "shortest sentence (words)": min(lengths),
        "spread of sentence length (standard deviation)": (sum((x - mean) ** 2 for x in lengths) / len(lengths)) ** 0.5,
        "first sentence (words)": lengths[0],
        "last sentence (words)": lengths[-1],
        "characters per word": sum(map(len, tokens)) / len(tokens),
        "different words per word (type-token ratio)": len({w.lower() for w in tokens}) / len(tokens),
        "capital letters per 100 letters": 100 * sum(c.isupper() for c in letters) / max(len(letters), 1),
        "words in capitals": sum(_is_capitals(w) for w in tokens),
        "digits per 100 characters": 100 * sum(c.isdigit() for c in text) / len(text),
        "numbers": len(_NUMBER.findall(text)),
        "years": len(years),
        "characters outside ASCII per 100 characters": 100 * sum(not c.isascii() for c in text) / len(text),
    }
    for ch, name in _PUNCTUATION:
        p[f"{name} per 100 words"] = 100 * text.count(ch) / len(tokens)
    if n_tokens is not None:
        p["Falcon tokens"] = n_tokens
        p["Falcon tokens per word"] = n_tokens / len(tokens)
    return p


def separation(rows: list[dict], splits: tuple[str, ...] = SEPARATION_SPLITS) -> dict:
    """Per language and generator: for every number of `text_properties`, how well it separates the pairs.

    Uses the pairs of the given parts of the split only. ``auc`` above 0.5: the number is larger in the AI
    texts; below 0.5: larger in the human texts; the further from 0.5, the better it separates.
    """
    with_tokens = all("n_tokens_falcon" in r for r in rows)
    cells: dict = defaultdict(lambda: {0: {}, 1: {}})
    for r in rows:
        if r["split"] in splits:
            cells[(r["language"], r["pair_generator"])][r["label"]][r["pair_id"]] = text_properties(
                r["text"], r["n_tokens_falcon"] if with_tokens else None)
    out = {}
    for (lang, generator), sides in sorted(cells.items()):
        pair_ids = sorted(set(sides[0]) & set(sides[1]))
        properties = {}
        for name in (sides[0][pair_ids[0]] if pair_ids else {}):
            human = [sides[0][p][name] for p in pair_ids]
            ai = [sides[1][p][name] for p in pair_ids]
            properties[name] = {"auc": round(auc(ai, human), 3),
                                "median_human": round(median(human), 2), "median_ai": round(median(ai), 2),
                                "pairs_ai_higher": sum(a > h for a, h in zip(ai, human)),
                                "pairs_equal": sum(a == h for a, h in zip(ai, human))}
        out[f"{lang}|{generator}"] = {"n_pairs": len(pair_ids), "splits": list(splits), "properties": properties}
    return out


# ---------------------------------------------------------------------------
# 2. Characters
# ---------------------------------------------------------------------------

def _is_plain(ch: str) -> bool:
    return ch == " " or (ch.isascii() and ch.isalnum())


def characters(rows: list[dict]) -> dict:
    """Per language: every character other than a-z, A-Z, 0-9 and the space, with the texts per class that hold it."""
    groups = _groups(rows)
    out = {}
    for lang in _languages(rows):
        n = {c: len(groups.get((lang, c), [])) for c in CLASSES}
        counts = {c: Counter() for c in CLASSES}
        for c in CLASSES:
            for r in groups.get((lang, c), []):
                counts[c].update(ch for ch in set(r["text"]) if not _is_plain(ch))
        entries = []
        for ch in sorted(set().union(*counts.values())):
            share = {c: (counts[c][ch] / n[c] if n[c] else 0.0) for c in CLASSES}
            gap = max(abs(share["human"] - share[c]) for c in CLASSES[1:])
            entries.append({"code_point": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "UNNAMED"),
                            "category": unicodedata.category(ch), "texts": {c: counts[c][ch] for c in CLASSES},
                            "share": {c: round(share[c], 4) for c in CLASSES}, "largest_gap": round(gap, 4)})
        entries.sort(key=lambda e: (-e["largest_gap"], e["code_point"]))
        ai_texts = lambda e: sum(e["texts"][c] for c in CLASSES[1:])      # noqa: E731
        out[lang] = {
            "n": n, "different_characters": len(entries), "characters": entries,
            "only_in_human_texts": [{"code_point": e["code_point"], "name": e["name"], "texts": e["texts"]["human"]}
                                    for e in entries if e["texts"]["human"] and not ai_texts(e)],
            "only_in_ai_texts": [{"code_point": e["code_point"], "name": e["name"],
                                  "texts": {c: e["texts"][c] for c in CLASSES[1:]}}
                                 for e in entries if ai_texts(e) and not e["texts"]["human"]],
        }
    return out


def spacing_and_invisible(rows: list[dict]) -> dict:
    """Per language and class: texts with characters that cannot be seen, and with irregular spacing."""
    out = {}
    for (lang, writer), rs in sorted(_groups(rows).items()):
        d = Counter()
        by_code_point = Counter()
        for r in rs:
            t = r["text"]
            hidden = {ch for ch in set(t) if unicodedata.category(ch) in ("Cf", "Cc", "Co", "Cn", "Zl", "Zp")}
            other_space = {ch for ch in set(t) if unicodedata.category(ch) == "Zs" and ch != " "}
            d["invisible_or_control_character"] += bool(hidden)
            d["space_character_other_than_the_plain_space"] += bool(other_space)
            by_code_point.update(f"U+{ord(ch):04X}" for ch in hidden | other_space)
            d["two_spaces_in_a_row"] += "  " in t
            d["space_before_comma_or_final_mark"] += bool(re.search(r" [,.;:!?](?:\s|$)", t))
            d["space_at_start_or_end"] += t != t.strip()
        out[f"{lang}|{writer}"] = {"n": len(rs), **{k: d[k] for k in (
            "invisible_or_control_character", "space_character_other_than_the_plain_space", "two_spaces_in_a_row",
            "space_before_comma_or_final_mark", "space_at_start_or_end")}, "by_code_point": dict(sorted(by_code_point.items()))}
    return out


# ---------------------------------------------------------------------------
# 3. How texts start and end
# ---------------------------------------------------------------------------

def _position_keys(text: str) -> dict[str, str]:
    tokens = text.split()
    return {"first_token": token_shape(tokens[0]),
            "first_3_tokens": " ".join(token_shape(t) for t in tokens[:3]),
            "last_token": token_shape(tokens[-1]),
            "last_3_tokens": " ".join(token_shape(t) for t in tokens[-3:])}


def position_shapes(rows: list[dict], min_share: float = 0.02) -> dict:
    """Per language: the shapes of the first and of the last tokens, with their share per class.

    Lists every shape that at least ``min_share`` of one class has, the largest gap between the human
    texts and an AI class first. A shape that one class has and the other lacks is a format cue.
    """
    groups = _groups(rows)
    out = {}
    for lang in _languages(rows):
        out[lang] = {}
        keyed = {c: [_position_keys(r["text"]) for r in groups.get((lang, c), [])] for c in CLASSES}
        for position in ("first_token", "first_3_tokens", "last_token", "last_3_tokens"):
            counts = {c: Counter(k[position] for k in keyed[c]) for c in CLASSES}
            n = {c: len(keyed[c]) for c in CLASSES}
            listed = []
            for shape in sorted(set().union(*counts.values())):
                share = {c: (counts[c][shape] / n[c] if n[c] else 0.0) for c in CLASSES}
                if max(share.values()) >= min_share:
                    listed.append({"shape": shape, "share": {c: round(share[c], 4) for c in CLASSES},
                                   "largest_gap": round(max(abs(share["human"] - share[c]) for c in CLASSES[1:]), 4)})
            listed.sort(key=lambda e: (-e["largest_gap"], e["shape"]))
            out[lang][position] = {"different_shapes": {c: len(counts[c]) for c in CLASSES}, "shapes": listed}
    return out


_START_KINDS = ("first_word", "first_2_words", "last_sentence_first_2_words", "last_sentence_first_2_words_whole_texts_only")


def _start_key(row: dict, kind: str) -> str | None:
    text = row["text"]
    if kind == "first_word":
        return text.split()[0]
    if kind == "first_2_words":
        return " ".join(text.split()[:2])
    if kind.endswith("whole_texts_only") and row.get("was_cut"):
        return None
    return " ".join((tp.split_sentences(text) or [text])[-1].split()[:2])


def favourite_starts(rows: list[dict], top: int = 5) -> dict:
    """Per language and class: how many texts begin (or begin their last sentence) with the class's favourite words.

    Returns shares only. ``top1``: the share of the class that uses its single most frequent start;
    ``top5``: its five most frequent starts together; ``same_starts_in``: the share of each other class
    that uses those same starts. A class with a high ``top1`` and a low share in the human texts has a
    favourite opening or closing formula. The words themselves are only in `for_screen`.
    """
    groups = _groups(rows)
    out = {}
    for lang in _languages(rows):
        out[lang] = {}
        for kind in _START_KINDS:
            keys = {c: [k for k in (_start_key(r, kind) for r in groups.get((lang, c), [])) if k is not None] for c in CLASSES}
            out[lang][kind] = {}
            for c in CLASSES:
                if not keys[c]:
                    out[lang][kind][c] = {"n": 0}
                    continue
                ranked = [k for k, _ in Counter(keys[c]).most_common(top)]
                others = [o for o in CLASSES if o != c and keys[o]]
                out[lang][kind][c] = {
                    "n": len(keys[c]), "different_starts": len(set(keys[c])),
                    "top1": _share(keys[c].count(ranked[0]), len(keys[c])),
                    f"top{top}": _share(sum(k in ranked for k in keys[c]), len(keys[c])),
                    "same_starts_in": {o: {"top1": _share(keys[o].count(ranked[0]), len(keys[o])),
                                           f"top{top}": _share(sum(k in ranked for k in keys[o]), len(keys[o]))} for o in others}}
    return out


# ---------------------------------------------------------------------------
# 4. Sentences that occur in more than one text
# ---------------------------------------------------------------------------

def _sentence_keys(text: str, min_words: int) -> set[str]:
    return {s.lower() for s in tp.split_sentences(text) if len(s.split()) >= min_words}


def shared_sentences(rows: list[dict], min_words: int = 5) -> dict:
    """Per language and class: sentences of at least ``min_words`` words that stand in more than one text.

    A sentence that many texts of one class share is a fixed line of a website (a credit, a note on the
    sources) or a formula of a model. Also counts sentences that a human and an AI text have in common.
    """
    out = {}
    per_class: dict = {}
    for (lang, writer), rs in sorted(_groups(rows).items()):
        sets = [_sentence_keys(r["text"], min_words) for r in rs]
        counts = Counter(s for st in sets for s in st)
        shared = {s for s, k in counts.items() if k > 1}
        per_class[(lang, writer)] = sets
        out[f"{lang}|{writer}"] = {
            "n": len(rs),
            "sentences_in_2_or_more_texts": len(shared),
            "sentences_in_5_or_more_texts": sum(k >= 5 for k in counts.values()),
            "texts_with_such_a_sentence": sum(bool(st & shared) for st in sets),
            "most_texts_with_the_same_sentence": max(counts.values(), default=0)}
    for lang in _languages(rows):
        human = set().union(*per_class.get((lang, "human"), [set()]))
        for c in CLASSES[1:]:
            if (lang, c) in per_class:
                out[f"{lang}|{c}"]["texts_that_share_a_sentence_with_a_human_text"] = sum(bool(st & human) for st in per_class[(lang, c)])
    return out


# ---------------------------------------------------------------------------
# 5. Leftovers of markup and of web pages
# ---------------------------------------------------------------------------

# Patterns written for this scan (none is taken from the texts). Each counts texts.
LEFTOVER_PATTERNS = {
    "asterisk": r"\*",
    "asterisks_around_words": r"\*[^\s*][^*]{0,80}\*",
    "underscore_at_the_edge_of_a_word": r"(?<!\w)_\w|\w_(?!\w)",
    "hash_sign": r"#",
    "hash_sign_directly_before_a_word": r"#\w",
    "hash_sign_followed_by_a_space": r"#\s",
    "square_bracket": r"\[",
    "curly_bracket": r"[{}]",
    "tag_in_angle_brackets": r"</?[A-Za-z][^<>]{0,40}>",
    "html_entity": r"&(?:[A-Za-z]{2,8}|#\d{2,5});",
    "web_address_or_at_sign": r"https?:|www\.|@",
    "numbered_item_at_a_sentence_start": r"(?:^|[.!?:] )\d{1,2}[.)] [^\W\d_]",
    "bullet_character": r"[\u2022\u00b7\u25aa\u25a0\u25ba\u25cf\u25e6\u2023\u2043]",
    "vertical_bar": r"\|",
    "three_dots": r"\.\.\.",
    "two_hyphens_in_a_row": r"--",
    "repeated_question_or_exclamation_mark": r"[!?]{2,}",
    "first_token_ends_with_a_colon": r"^\S+:(?:\s|$)",
    "starts_with_a_quotation_mark": r"^[\"']",
    "starts_with_a_digit": r"^\d",
    "starts_with_a_bracket": r"^[(\[]",
    "ends_with_a_quotation_mark_or_bracket": r"[\"')\]]$",
}
_LEFTOVER_RE = {name: re.compile(pattern) for name, pattern in LEFTOVER_PATTERNS.items()}

# Fixed phrases per language (written for this scan): what a news site prints around an article, and
# what a model says about its task. Abbreviations are matched with their capitals, the rest in any case.
PHRASES = {
    "en": {
        "names_its_own_outlet": r"\bVOA\b|(?i:\bVoice of America\b)",
        "news_agency_name": r"\bReuters\b|\bAFP\b|\bAP\b|(?i:\bAssociated Press\b)",
        "credit_or_source_label": r"(?i:\breporting by\b|\bediting by\b|\bphoto(?: credit)?:|\bsource:|contributed to this report|all rights reserved|\bcopyright\b)",
        "pointer_to_the_page": r"(?i:\bclick here\b|\bread more\b|\bsee also\b|\bwatch the video\b|\bsign up\b|\bsubscribe\b|\bfollow us\b)",
        "remark_about_the_task": r"(?i:\bas an ai\b|\blanguage model\b|\[insert|\[name|\[city|\[date|\bfictional\b|\bplaceholder\b|\bnote:)",
    },
    "nl": {
        "names_its_own_outlet": r"\bNOS\b",
        "news_agency_name": r"\bANP\b|\bReuters\b|\bAFP\b|\bAP\b|\bDPA\b",
        "credit_or_source_label": r"(?i:\bfoto:|\bbron:|\bbeeld:|\bdoor onze\b|alle rechten voorbehouden)",
        "pointer_to_the_page": r"(?i:\bklik hier\b|\blees ook\b|\blees meer\b|\bbekijk ook\b|\bvolg ons\b)",
        "remark_about_the_task": r"(?i:\bals ai\b|\btaalmodel\b|\[naam|\[namen|\[plaats|\[datum|\bfictief\b|\bfictieve\b|\bopmerking:|\blet op:)",
    },
    "tr": {
        "names_its_own_outlet": r"(?!x)x",       # the Turkish corpus mixes many outlets; nothing to count
        "news_agency_name": r"\bAA\b|\bDHA\b|\bİHA\b|\bANKA\b|\bReuters\b|\bAFP\b|\bAP\b|(?i:\bAnadolu Ajansı\b)",
        "credit_or_source_label": r"(?i:\bfoto:|\bfotoğraf:|\bkaynak:|\bhaber:|\beditör:|tüm hakları saklıdır)",
        "pointer_to_the_page": r"(?i:\btıklayın\b|\bdevamı için\b|\bayrıntılar için\b|\bizlemek için\b|\babone ol)",
        "remark_about_the_task": r"(?i:\byapay zeka (?:modeli|olarak)\b|\bdil modeli\b|\[isim|\[şehir|\[tarih|\bkurgusal\b|\bhayal ürünü\b|\bnot:)",
    },
}
_PHRASE_RE = {lang: {name: re.compile(pattern) for name, pattern in d.items()} for lang, d in PHRASES.items()}


def _custom_leftovers(text: str) -> dict[str, bool]:
    tokens = text.split()
    head = tokens[:OPENING_WINDOW]
    first = tokens[0].strip(_EDGE)
    capitals = [_is_capitals(t) for t in tokens]
    years = [int(y) for y in _YEAR.findall(text)]
    return {
        "free_standing_dash_among_the_first_8_tokens": "-" in head,
        "other_token_of_marks_only_among_the_first_8_tokens": any(t != "-" and not any(ch.isalnum() for ch in t) for t in head),
        "colon_among_the_first_4_tokens": any(t.endswith(":") for t in tokens[:4]),
        "place_line_left_by_the_rule_of_20_nov": tp.find_opening(text) is not None,
        "first_token_in_capitals_2_to_4_letters": _is_capitals(tokens[0]) and len(first) <= 4,
        "first_token_in_capitals_5_or_more_letters": _is_capitals(tokens[0]) and len(first) >= 5,
        "three_words_in_capitals_in_a_row": any(all(capitals[i:i + 3]) for i in range(len(capitals) - 2)),
        "odd_number_of_double_quotation_marks": text.count('"') % 2 == 1,
        "a_year": bool(years),
        "a_year_of_2023_or_later": any(y >= 2023 for y in years),
    }


def leftovers(rows: list[dict]) -> dict:
    """Per language and class: the number of texts that match each fixed pattern or phrase list."""
    out = {}
    for (lang, writer), rs in sorted(_groups(rows).items()):
        counts = Counter()
        for r in rs:
            t = r["text"]
            counts.update(name for name, rx in _LEFTOVER_RE.items() if rx.search(t))
            counts.update(name for name, hit in _custom_leftovers(t).items() if hit)
            counts.update(name for name, rx in _PHRASE_RE.get(lang, {}).items() if rx.search(t))
        names = list(LEFTOVER_PATTERNS) + list(_custom_leftovers("x")) + list(PHRASES.get(lang, {}))
        out[f"{lang}|{writer}"] = {"n": len(rs), "texts": {name: counts[name] for name in names},
                                   "shortened": sum(bool(r.get("was_cut")) for r in rs)}
    return out


# ---------------------------------------------------------------------------
# The whole scan, and what may only be shown on the screen
# ---------------------------------------------------------------------------

def scan(rows: list[dict], splits: tuple[str, ...] = SEPARATION_SPLITS) -> dict:
    """Everything above in one dictionary: numbers, code points and shapes only."""
    counts = Counter((r["language"], r["generator"]) for r in rows)
    return {
        "scan": {"module_version": MODULE_VERSION, "n_texts": len(rows),
                 "texts": {f"{lang}|{writer}": n for (lang, writer), n in sorted(counts.items())},
                 "texts_per_split": dict(sorted(Counter(r["split"] for r in rows).items())),
                 "separation_uses_splits": list(splits),
                 "holds": "numbers, Unicode code points and token shapes; no word of any text"},
        "separation": separation(rows, splits),
        "characters": characters(rows),
        "spacing_and_invisible": spacing_and_invisible(rows),
        "position_shapes": position_shapes(rows),
        "favourite_starts": favourite_starts(rows),
        "shared_sentences": shared_sentences(rows),
        "leftovers": leftovers(rows),
    }


def strongest(result: dict, k: int = 8) -> dict:
    """Per language and generator: the ``k`` numbers that separate the pairs best (furthest from 0.5)."""
    out = {}
    for cell, d in result["separation"].items():
        ranked = sorted(d["properties"].items(), key=lambda kv: -abs(kv[1]["auc"] - 0.5))
        out[cell] = [(name, v["auc"], v["median_human"], v["median_ai"]) for name, v in ranked[:k]]
    return out


def for_screen(rows: list[dict], k: int = 8, context: int = 30) -> dict:
    """WORDS AND FRAGMENTS OF TEXTS: to be printed for the person who holds the data, not stored or sent.

    Per language and class: the most frequent first words, first two words, starts of the last sentence
    and first tokens in capitals; the sentences that most texts share; and up to three places per fixed
    pattern, each with a few characters around it.
    """
    out = {}
    for (lang, writer), rs in sorted(_groups(rows).items()):
        n = len(rs)
        d: dict = {"n": n}
        for kind in _START_KINDS:
            keys = [key for key in (_start_key(r, kind) for r in rs) if key is not None]
            d[kind] = [(key, round(100 * c / len(keys), 1)) for key, c in Counter(keys).most_common(k)]
        d["first_token_in_capitals"] = Counter(r["text"].split()[0] for r in rs if _is_capitals(r["text"].split()[0])).most_common(15)
        counts = Counter(s for r in rs for s in _sentence_keys(r["text"], 5))
        d["sentences_in_most_texts"] = [(s[:120], c) for s, c in counts.most_common(5) if c > 1]
        examples = defaultdict(list)
        for r in rs:
            t = r["text"]
            for name, rx in list(_LEFTOVER_RE.items()) + list(_PHRASE_RE.get(lang, {}).items()):
                m = rx.search(t)
                if m and len(examples[name]) < 3:
                    examples[name].append(t[max(0, m.start() - context): m.end() + context])
            for name, hit in _custom_leftovers(t).items():
                if name in ("a_year", "a_year_of_2023_or_later", "three_words_in_capitals_in_a_row", "odd_number_of_double_quotation_marks"):
                    continue                                  # nothing to show at the start of the text
                if hit and len(examples[name]) < 3:
                    examples[name].append(" ".join(t.split()[:OPENING_WINDOW + 2]))
        d["examples"] = dict(examples)
        out[f"{lang}|{writer}"] = d
    return out

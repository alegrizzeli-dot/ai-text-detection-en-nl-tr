"""Quality checks on generated texts (run after the pilot and after the full run)."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from statistics import median

from textprep import clean_generated, split_sentences, word_count

_REFUSAL = re.compile(r"\b(as an ai|i cannot|i can't|i'm sorry|i am sorry|üzgünüm|yapay zeka (modeli )?olarak|"
                      r"het spijt me|als (een )?ai)\b", re.I)
_detector = None


def count_foreign_script(text: str) -> int:
    """Letters outside the Latin alphabet plus undecodable characters.
    English, Dutch and Turkish are all written in Latin script, so any such
    character signals garbled output (the model drifting into other languages)."""
    n = 0
    for ch in text:
        if ch == "\ufffd" or (ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN")):
            n += 1
    return n


def detect_language(text: str) -> str:
    """ISO code of the most likely language (lingua, restricted to plausible candidates)."""
    global _detector
    if _detector is None:
        from lingua import Language, LanguageDetectorBuilder
        langs = [Language.ENGLISH, Language.DUTCH, Language.TURKISH, Language.GERMAN, Language.FRENCH,
                 Language.SPANISH, Language.AZERBAIJANI, Language.AFRIKAANS]
        _detector = LanguageDetectorBuilder.from_languages(*langs).build()
    lang = _detector.detect_language_of(text)
    return lang.iso_code_639_1.name.lower() if lang else "unknown"


def max_sentence_repeats(text: str) -> int:
    """How often the most frequent sentence (4+ words) occurs. 1 = no repetition."""
    counts = Counter(s.lower() for s in split_sentences(text) if word_count(s) >= 4)
    return max(counts.values()) if counts else 1


def check_generated(rows: list[dict], min_words: int = 100, drop_title: bool = False,
                    source_rule=None) -> tuple[list[dict], dict]:
    """Clean each raw generation and flag problems. Returns (checked_rows, summary).
    drop_title: the title line is always removed (decision D21 part a); False is code version 2026-11-17.
    source_rule: a function (language, cleaned text) -> name of a rule or None. A text that a rule of its
    human source catches gets the problem ``source_rule=<name>`` and is generated again like any other
    rejected text (proposed on 21 Nov 2026 for the Turkish run; None is every earlier code version)."""
    checked = []
    for r in rows:
        text, flags = clean_generated(r["text_raw"], r.get("finish_reason"), headline=r.get("headline"),
                                      drop_title=drop_title)
        lang = detect_language(text) if text else "unknown"
        problems = []
        if lang != r["language"]:
            problems.append(f"language={lang}")
        if count_foreign_script(r["text_raw"]) > 0:
            problems.append("foreign_script")
        if word_count(text) < min_words:
            problems.append("too_short")
        if _REFUSAL.search(r["text_raw"][:300]):
            problems.append("refusal_or_meta")
        if max_sentence_repeats(text) >= 2:
            problems.append("repeated_sentence")
        words = text.lower().split()
        if len(words) >= 50 and len(set(words)) / len(words) < 0.30:
            problems.append("repetitive")
        if source_rule is not None and text:
            why = source_rule(r["language"], text)
            if why:
                problems.append(f"source_rule={why}")
        checked.append({**r, "text": text, "n_words": word_count(text), "detected_language": lang,
                        "flags": flags, "problems": problems})
    n = len(checked)
    wc = [c["n_words"] for c in checked] or [0]
    summary = {
        "n": n,
        "ok": sum(not c["problems"] for c in checked),
        "problems": dict(Counter(p.split("=")[0] for c in checked for p in c["problems"])),
        "detected_languages": dict(Counter(c["detected_language"] for c in checked)),
        "finish_reasons": dict(Counter(str(c.get("finish_reason")) for c in checked)),
        "words_min_median_max": [min(wc), median(wc), max(wc)],
        "had_markdown": sum(c["flags"]["had_markdown"] for c in checked),
        "had_title_or_heading_lines": sum(c["flags"]["dropped_lines"] > 0 for c in checked),
    }
    if source_rule is not None:      # which rule of the source caught how many texts
        summary["source_rule_reasons"] = dict(Counter(p.split("=", 1)[1] for c in checked for p in c["problems"]
                                                      if p.startswith("source_rule=")))
    if drop_title:      # titles that only the rule of 20 Nov removes, by the reason it gives
        summary["titles_dropped_by_new_rule"] = dict(Counter(c["flags"]["title_dropped_as"] for c in checked
                                                              if "title_dropped_as" in c["flags"]))
    return checked, summary

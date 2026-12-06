"""Build the frozen evaluation dataset: pair, filter, length-match, split, describe.

A *pair* is one human-written article plus the AI article generated from its
derived headline. The pair is the unit for every step that could leak
information or unbalance the data: a pair is kept or dropped as a whole, both
texts are cut to one common length, and both land in the same split.
"""
from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter, defaultdict
from statistics import median

import quality as ql
import textprep as tp

CODE_VERSION = "2026-11-20"                # written into the report, so a dataset can be traced to its code
MIN_WORDS, MAX_WORDS = 100, 250            # every final text has between 100 and 250 words
MAX_GAP = 20                               # larger word gap inside a pair triggers a second cut
GENERATORS = ("gpt-4o-mini", "llama-3-8b")
PAIRS_PER_CELL = 350                       # per language and generator -> 700 pairs per language
SPLIT_FRACTIONS = (("train", 0.4), ("val", 0.2), ("test", 0.4))
# Repairs on every text of both classes before anything else happens (decisions D15 part 1 and D17, 16 Nov 2026):
# link notes in square brackets are removed; a missing space after a sentence end is put back; the same after a
# comma, semicolon or colon between two letters. See textprep.repair_formatting.
REPAIRS = {"notes": True, "spacing": True, "commas": True}
# Three rules decided on 20 Nov 2026 (D21 parts a and b, D22). All are off by default: with them off, this code
# builds exactly what code version 2026-11-17 built, so the frozen dataset v1.0 can be rebuilt and compared.
#   titles       : the title line at the start of an AI text is always removed (textprep.clean_generated)
#   opening      : an opening place and dash is removed from every text of both classes (textprep.remove_opening)
#   source_rules : the leave-out rules of a human source also apply to both final texts of a pair, so that a
#                  filter on the source cannot become a difference between the classes (Dutch: nos_source)
NO_NEW_RULES = {"titles": False, "opening": False, "source_rules": False}
RULES_V1_1 = {"titles": True, "opening": True, "source_rules": True}
# Proposed on 21 Nov 2026 for dataset v1.2: the Turkish human texts are drawn with leave-out rules as well
# (tr_source). The switch is a fourth, optional key, so that RULES_V1_1 still builds dataset v1.1 exactly.
#   source_rules_tr : the rules of the Turkish source also apply to both final texts of a Turkish pair; a Turkish
#                     AI text is checked as in the Turkish run of 21 Nov (quality check with the rules of the source)
#   unify           : the four small unifications of textprep (invisible characters, asterisks, runs of hyphens,
#                     the opening rule repeated). Confirmed by Alexandros on 21 Nov 2026 at 04:37 (D24) for dataset
#                     v1.2. RULES_V1_2 holds the rules of D23 only; the build notebook 04d adds this key.
# CODE_VERSION stays "2026-11-20": with the optional keys absent or off, this file builds what that version built.
# OPTIONS_VERSION names the code behind the optional keys and is written into the report when one of them is on.
OPTIONAL_RULES = ("source_rules_tr", "unify")
OPTIONS_VERSION = "2026-11-21b"
RULES_V1_2 = {**RULES_V1_1, "source_rules_tr": True}


def source_rule(language: str, text: str, turkish: bool = False) -> str | None:
    """The leave-out rule of the human source of this language that the text matches, or None.
    Dutch: the rules of the NOS articles (the rule on article titles does not apply to a text).
    Turkish: the rules of tr_source, only with turkish=True (dataset v1.2; False builds v1.0 and v1.1)."""
    if language == "nl":
        import nos_source
        return nos_source.leave_out_reason("", text)
    if language == "tr" and turkish:
        import tr_source
        return tr_source.leave_out_reason(text)
    return None


# ---------------------------------------------------------------------------
# Length matching
# ---------------------------------------------------------------------------

# A full stop does not always end a sentence. Cutting after "U.S.", "Dr." or the Turkish
# ordinal "19." would leave half a sentence, so these positions are not used as cut points.
# The rule lives in textprep, because trimming an unfinished tail needs it as well.
weak_sentence_end = tp.weak_sentence_end


def cut_near(text: str, target: int, lo: int = MIN_WORDS, hi: int = MAX_WORDS) -> str | None:
    """Cut ``text`` after the sentence whose end is closest to ``target`` words.

    Only sentence ends that leave between ``lo`` and ``hi`` words are allowed, and
    not those that look like an abbreviation (see ``weak_sentence_end``); the end
    of the whole text is always allowed. Returns None when the text has no such
    sentence end (too short, or one very long sentence). Cutting at the closest
    boundary, rather than the last one below the target, avoids making the cut
    text systematically shorter than its partner.
    """
    best, best_gap, kept, n = None, None, [], 0
    sentences = tp.split_sentences(text)
    for i, sent in enumerate(sentences):
        kept.append(sent)
        n += tp.word_count(sent)
        if n > hi:
            break
        if n >= lo and (i == len(sentences) - 1 or not weak_sentence_end(sent)):
            gap = abs(n - target)
            if best is None or gap < best_gap:
                best, best_gap = " ".join(kept), gap
    return best


def harmonize_pair(human_text: str, ai_text: str) -> tuple[str | None, str | None, int]:
    """Give both texts of a pair (nearly) the same length.

    1. Drop an unfinished last sentence from each text (human texts in the
       source corpus and AI texts that hit the token limit can end mid-sentence).
    2. Target = length of the shorter text, at most MAX_WORDS.
    3. Cut each text at the sentence end closest to the target.
    4. If the results still differ by more than MAX_GAP words (a text with very
       long sentences has few places to cut), cut the longer one again, now
       aiming at the length of the shorter one.
    Returns (human, ai, target); a text is None if it cannot be cut validly.
    """
    h0, a0 = tp.trim_incomplete_tail(human_text), tp.trim_incomplete_tail(ai_text)
    target = min(tp.word_count(h0), tp.word_count(a0), MAX_WORDS)
    h, a = cut_near(h0, target), cut_near(a0, target)
    if h is not None and a is not None and abs(tp.word_count(h) - tp.word_count(a)) > MAX_GAP:
        target = min(tp.word_count(h), tp.word_count(a))
        h, a = cut_near(h0, target), cut_near(a0, target)
    return h, a, target


def content_problems(text: str, language: str) -> list[str]:
    """Checks on a FINAL text. Applied identically to human and AI texts, so the
    quality filter cannot itself become a difference between the classes."""
    problems = []
    lang = ql.detect_language(text)
    if lang != language:
        problems.append(f"language={lang}")
    if ql.count_foreign_script(text) > 0:
        problems.append("foreign_script")
    if ql.max_sentence_repeats(text) >= 2:
        problems.append("repeated_sentence")
    words = text.lower().split()
    if words and len(set(words)) / len(words) < 0.30:
        problems.append("repetitive")
    return problems


# ---------------------------------------------------------------------------
# Pairing with reserve replacement
# ---------------------------------------------------------------------------


def _try_pair(rec: dict, ai_row: dict | None, headline: str | None,
              repairs: dict | None = None, rules: dict | None = None) -> tuple[dict | None, str]:
    """Return (pair, "") if the record yields a valid pair, else (None, reason)."""
    if ai_row is None:
        return None, "ai_missing"
    rules = NO_NEW_RULES if rules is None else rules
    if rules["titles"]:                                     # the title rule compares the first line with the headline
        ai_row = {**ai_row, "headline": ai_row.get("headline") or headline}
    generation_rule = None
    if rules.get("source_rules_tr"):                        # a text that the Turkish run rejected stays rejected here
        import tr_source
        generation_rule = tr_source.generation_rule
    checked = ql.check_generated([ai_row], drop_title=rules["titles"],             # generation checks on the full AI text
                                 source_rule=generation_rule)[0][0]
    if checked["problems"]:
        return None, "ai_generation:" + checked["problems"][0].split("=")[0]
    repairs = REPAIRS if repairs is None else repairs
    if rules["opening"]:
        repairs = {**repairs, "opening": True}
    if rules.get("unify"):
        repairs = {**repairs, "unify": True}
    human_full, human_repairs = tp.repair_formatting(rec["text"], **repairs)        # the same repairs for both classes
    ai_full, ai_repairs = tp.repair_formatting(checked["text"], **repairs)
    human, ai, target = harmonize_pair(human_full, ai_full)
    if human is None or ai is None:
        return None, "no_valid_cut"
    for side, text in (("human", human), ("ai", ai)):
        probs = content_problems(text, rec["language"])
        if probs:
            return None, f"{side}_final:" + probs[0].split("=")[0]
    if rules["source_rules"]:                               # the rules that filtered the human source, on both texts
        for side, text in (("human", human), ("ai", ai)):
            why = source_rule(rec["language"], text, turkish=rules.get("source_rules_tr", False))
            if why:
                return None, f"{side}_final:source_rule:{why}"
    extra = {}
    if rules["titles"]:                                     # numbers and flags only
        extra["ai_title_dropped_as"] = checked["flags"].get("title_dropped_as")
        extra["ai_title_words"] = checked["flags"].get("title_words", 0)
    return {
        "pair_id": rec["id"], "language": rec["language"], "generator": rec["generator"],
        "human_source": rec["source"], "headline": headline, "target_words": target,
        "human_text": human, "ai_text": ai,
        "human_words_before": tp.word_count(human_full), "ai_words_before": tp.word_count(ai_full),
        "human_cut": human != human_full, "ai_cut": ai != ai_full,       # cut = words were removed, not: was repaired
        "human_repairs": human_repairs, "ai_repairs": ai_repairs,       # numbers only, for the whole text before cutting
        "ai_model": ai_row["model"], "ai_attempt": ai_row.get("attempt", 0),
        "ai_finish_reason": ai_row.get("finish_reason"), "from_reserve": rec["role"] == "reserve",
        **extra,
    }, ""


def build_pairs(human: list[dict], ai: dict[str, dict[str, dict]], headlines: dict[str, dict],
                n_per_generator: int = PAIRS_PER_CELL, repairs: dict | None = None,
                rules: dict | None = None) -> tuple[list[dict], dict]:
    """Build valid pairs for one language.

    human     : records from human_<lang>.jsonl (sample first, then reserves)
    ai        : {generator: {id: newest generation row}}
    headlines : {id: headline row}
    Sample records are used in file order. A record whose pair is invalid is
    replaced by the next unused reserve of the same generator. The report
    lists every rejection reason, so nothing is dropped silently.
    """
    pairs, report = [], {}
    for g in GENERATORS:
        sample = [r for r in human if r["generator"] == g and r["role"] == "sample"][:n_per_generator]
        reserves = iter([r for r in human if r["generator"] == g and r["role"] == "reserve" and r["id"] in ai[g]])
        reasons, chosen, n_sample_dropped, n_reserve_used = Counter(), [], 0, 0
        for rec in sample:
            pair, why = _try_pair(rec, ai[g].get(rec["id"]), headlines.get(rec["id"], {}).get("headline"), repairs, rules)
            if pair is None:
                n_sample_dropped += 1
                reasons[why] += 1
                for res in reserves:                       # continues where the previous search stopped
                    pair, why = _try_pair(res, ai[g][res["id"]], headlines.get(res["id"], {}).get("headline"), repairs,
                                          rules)
                    if pair is not None:
                        n_reserve_used += 1
                        break
                    reasons[why] += 1
            if pair is not None:
                chosen.append(pair)
        pairs.extend(chosen)
        report[g] = {"pairs": len(chosen), "needed": n_per_generator, "sample_dropped": n_sample_dropped,
                     "reserves_used": n_reserve_used, "rejection_reasons": dict(reasons)}
    return pairs, report


# ---------------------------------------------------------------------------
# Splits and text-level rows
# ---------------------------------------------------------------------------


def assign_splits(pairs: list[dict], seed: int = 42) -> dict[str, str]:
    """{pair_id: split}. Stratified by language and generator; a pair is never divided.

    Because every pair holds one human and one AI text, stratifying pairs also
    balances the classes exactly. The seed is a parameter so that the
    repeated-split robustness analysis can redraw the split.
    """
    cells = defaultdict(list)
    for p in pairs:
        cells[(p["language"], p["generator"])].append(p["pair_id"])
    out = {}
    for (lang, g), ids in sorted(cells.items()):
        ids = sorted(ids)
        random.Random(f"{seed}|{lang}|{g}").shuffle(ids)
        n = len(ids)
        n_train, n_val = round(SPLIT_FRACTIONS[0][1] * n), round(SPLIT_FRACTIONS[1][1] * n)
        for k, pid in enumerate(ids):
            out[pid] = "train" if k < n_train else ("val" if k < n_train + n_val else "test")
    return out


def to_text_rows(pairs: list[dict], splits: dict[str, str]) -> list[dict]:
    """Two rows per pair: the human text (label 0) and the AI text (label 1)."""
    rows = []
    for p in pairs:
        common = {"pair_id": p["pair_id"], "language": p["language"], "pair_generator": p["generator"],
                  "split": splits[p["pair_id"]]}
        for side, suffix, label, writer, source in (("human", "_h", 0, "human", p["human_source"]),
                                                    ("ai", "_a", 1, p["generator"], p["ai_model"])):
            repairs = p.get(f"{side}_repairs", {})
            new = {}                 # two numbers of the rules of 20 Nov; absent when those rules are off
            if "opening_removed" in repairs:
                new["n_opening_words_removed"] = ((repairs["opening_removed"] or {}).get("n_words", 0)
                                                  + sum(o["n_words"] for o in repairs.get("more_openings_removed", [])))
            if "unified" in repairs:        # the unifications of 21 Nov; absent when they are off
                new["n_characters_unified"] = sum(repairs["unified"].values())
                new["n_openings_removed"] = bool(repairs.get("opening_removed")) + len(repairs.get("more_openings_removed", []))
            if "ai_title_words" in p:
                new["n_title_words_removed"] = p["ai_title_words"] if side == "ai" else 0
            rows.append({"text_id": p["pair_id"] + suffix, **common, "label": label, "generator": writer,
                         "source": source, "n_words": tp.word_count(p[f"{side}_text"]),
                         "n_words_before": p[f"{side}_words_before"], "was_cut": p[f"{side}_cut"],
                         "n_link_notes_removed": repairs.get("link_notes_removed", 0),
                         "n_spaces_inserted": sum(repairs.get("spaces_inserted", {}).values()),
                         **new, "text": p[f"{side}_text"]})
    return rows


def summarize_new_rules(pairs: list[dict]) -> dict:
    """What the rules of 20 Nov removed from the texts of the dataset, per language and writer. Numbers only.

    openings : texts that lost a place-and-dash opening, by the number of its words and by three properties
    titles   : AI texts that lost a title line which the rule of 14 Nov had let through, by the reason given
    """
    openings, titles, n = defaultdict(Counter), defaultdict(Counter), Counter()
    for p in pairs:
        for side, writer in (("human", "human"), ("ai", p["generator"])):
            key = f"{p['language']}|{writer}"
            n[key] += 1
            found = p.get(f"{side}_repairs", {}).get("opening_removed")
            if found:
                openings[key]["texts"] += 1
                openings[key][f"words_{min(found['n_words'], 4)}{'_or_more' if found['n_words'] >= 4 else ''}"] += 1
                for flag in ("capitals", "digit", "bracket"):
                    openings[key][f"with_{flag}"] += bool(found[flag])
        if p.get("ai_title_dropped_as"):
            key = f"{p['language']}|{p['generator']}"
            titles[key]["texts"] += 1
            titles[key][p["ai_title_dropped_as"]] += 1
    return {"openings_removed": {k: {"n": n[k], **dict(openings[k])} for k in sorted(n)},
            "titles_removed_by_new_rule": {k: {"n": n[k], **dict(titles[k])} for k in sorted(n) if not k.endswith("|human")}}


def summarize_unifications(pairs: list[dict]) -> dict:
    """What the four small unifications of 21 Nov changed in the texts of the dataset, per language and writer:
    the number of texts with each kind of change, and the number of characters. Numbers only."""
    out = {}
    for p in pairs:
        for side, writer in (("human", "human"), ("ai", p["generator"])):
            c = out.setdefault(f"{p['language']}|{writer}", Counter(n=0))
            c["n"] += 1
            repairs = p.get(f"{side}_repairs", {})
            unified = repairs.get("unified", {})
            for kind in ("invisible_removed", "asterisks_removed", "hyphen_runs_replaced"):
                c[f"texts_with_{kind}"] += unified.get(kind, 0) > 0
                c[kind] += unified.get(kind, 0)
            c["texts_with_a_second_opening_removed"] += len(repairs.get("more_openings_removed", [])) > 0
            c["texts_changed"] += any(unified.values()) or len(repairs.get("more_openings_removed", [])) > 0
    return {k: dict(out[k]) for k in sorted(out)}


_END_FINAL = re.compile(r"[.!?]$")
_END_FINAL_THEN_CLOSING = re.compile(r"[.!?][\"')\]]+$")
_END_CLOSING = re.compile(r"[\"')\]]$")


def count_ends(rows: list[dict]) -> dict:
    """How the texts of a dataset end, per language and writer (numbers only).

    ``closing_mark_without_final_mark`` are texts that end with a quotation mark or bracket that no full stop,
    question mark or exclamation mark precedes: the trimming of an unfinished last sentence accepts such an
    end, so a sentence that was cut off inside a quotation can stay (5 Turkish texts of dataset v1.1)."""
    out = {}
    for r in rows:
        c = out.setdefault(f"{r['language']}|{r['generator']}", Counter(n=0, final_mark=0, final_mark_then_closing_mark=0,
                                                                        closing_mark_without_final_mark=0, other=0))
        text = r["text"].rstrip()
        c["n"] += 1
        if _END_FINAL.search(text):
            c["final_mark"] += 1
        elif _END_FINAL_THEN_CLOSING.search(text):
            c["final_mark_then_closing_mark"] += 1
        elif _END_CLOSING.search(text):
            c["closing_mark_without_final_mark"] += 1
        else:
            c["other"] += 1
    return {k: dict(out[k]) for k in sorted(out)}


def summarize_repairs(pairs: list[dict]) -> dict:
    """What the repairs changed in the texts of the dataset, per language and writer (numbers only).

    The counts refer to each whole text before length matching. Every entry is
    [number of notes or spaces, number of texts that have at least one].
    """
    groups = defaultdict(list)
    for p in pairs:
        groups[(p["language"], "human")].append(p["human_repairs"])
        groups[(p["language"], p["generator"])].append(p["ai_repairs"])
    out = {}
    for (lang, writer), reps in sorted(groups.items()):
        notes = [r["link_notes_removed"] for r in reps]
        spaces = [sum(r["spaces_inserted"].values()) for r in reps]
        kinds, kinds_texts, alone, alone_texts = Counter(), Counter(), Counter(), Counter()
        for r in reps:
            kinds.update(r["spaces_inserted"])
            kinds_texts.update(r["spaces_inserted"].keys())
            alone.update(r["left_alone"])
            alone_texts.update(r["left_alone"].keys())
        out[f"{lang}|{writer}"] = {
            "n": len(reps),
            "texts_changed": sum(n > 0 or s > 0 for n, s in zip(notes, spaces)),
            "link_notes_removed": [sum(notes), sum(n > 0 for n in notes)],
            "spaces_inserted": [sum(spaces), sum(s > 0 for s in spaces)],
            "spaces_inserted_by_kind": {k: [kinds[k], kinds_texts[k]] for k in sorted(kinds)},
            "left_alone": {k: [alone[k], alone_texts[k]] for k in sorted(alone)},
        }
    return out


# ---------------------------------------------------------------------------
# Description (numbers only; no text leaves the notebook)
# ---------------------------------------------------------------------------


def _q(values: list, q: float):
    s = sorted(values)
    return s[min(int(q * len(s)), len(s) - 1)]


def _share(flags) -> float:
    flags = list(flags)
    return round(sum(bool(f) for f in flags) / max(len(flags), 1), 3)


_SQUARE_BRACKET = re.compile(r"\[([^\[\]]{0,80})\]")


def bracket_kinds(text: str) -> Counter:
    """Sort the content of every [...] in ``text`` by its shape and count the shapes.

    Only counts leave this function, never the content itself. The shapes tell what the
    brackets are without anyone having to read them: left-out words in a quotation
    ("[...]"), leftover link or format tags ("[EN]", "[eng]", "[en/fr]"), reference
    numbers ("[1]") or editorial insertions of one or more words.
    """
    kinds = Counter()
    for inner in _SQUARE_BRACKET.findall(text):
        s = inner.strip()
        n_tokens = len(s.split())
        if not s or set(s) <= set(". "):
            kinds["dots_or_empty"] += 1
        elif s.isdigit():
            kinds["number"] += 1
        elif n_tokens == 1 and s.isalpha() and len(s) <= 3:
            kinds["letters_1_to_3"] += 1
        elif n_tokens == 1 and s.isalpha():
            kinds["one_word"] += 1
        elif n_tokens == 1:
            kinds["one_token_other"] += 1
        elif n_tokens <= 5:
            kinds["words_2_to_5"] += 1
        else:
            kinds["words_6_or_more"] += 1
    return kinds


def describe(rows: list[dict], token_counts: dict[str, int] | None = None) -> dict:
    """Statistics per language and writer (human, gpt-4o-mini, llama-3-8b).

    Besides length, it reports simple surface properties. Large human-vs-AI
    gaps in these point to cues a detector could exploit for the wrong reason
    (for example a dateline at the start of human news texts).
    """
    groups = defaultdict(list)
    for r in rows:
        groups[(r["language"], r["generator"])].append(r)
    out = {}
    for (lang, writer), rs in sorted(groups.items()):
        texts = [r["text"] for r in rs]
        words = [r["n_words"] for r in rs]
        sents = [len(tp.split_sentences(t)) for t in texts]
        toks = [t.split() for t in texts]
        d = {
            "n": len(rs),
            "words_min_p5_median_p95_max": [min(words), _q(words, .05), median(words), _q(words, .95), max(words)],
            "sentences_median": median(sents),
            "words_per_sentence_median": round(median(w / max(s, 1) for w, s in zip(words, sents)), 1),
            "chars_per_word_median": round(median(sum(map(len, tk)) / len(tk) for tk in toks), 2),
            "type_token_ratio_median": round(median(len({w.lower() for w in tk}) / len(tk) for tk in toks), 3),
            "share_cut": _share(r["was_cut"] for r in rs),
            "share_first_word_all_caps": _share(tk[0].strip(".,:;-\"'()").isupper() and len(tk[0]) > 1 for tk in toks),
            "share_dash_in_first_8_words": _share("-" in tk[:8] for tk in toks),
            "share_with_digit": _share(any(c.isdigit() for c in t) for t in texts),
            "share_with_quote": _share('"' in t for t in texts),
            "share_with_parenthesis": _share("(" in t for t in texts),
            "share_with_square_bracket": _share("[" in t for t in texts),
            "share_with_url_or_at": _share("http" in t or "www." in t or "@" in t for t in texts),
            # checks on sentence ends and punctuation (added 16 Nov 2026)
            "share_glued_sentence_end": _share(tp.count_glued_sentence_ends(t) > 0 for t in texts),
            "glued_sentence_ends_per_text_median_max": [median(tp.count_glued_sentence_ends(t) for t in texts),
                                                        max(tp.count_glued_sentence_ends(t) for t in texts)],
            "share_end_without_final_mark": _share(t[-1:] not in ".!?\"')" for t in texts),
            "share_end_on_abbreviation_or_number": _share(tp.weak_sentence_end(t) for t in texts),
            "share_odd_number_of_double_quotes": _share(t.count('"') % 2 for t in texts),
            "n_not_unicode_nfc": sum(unicodedata.normalize("NFC", t) != t for t in texts),
            # leftovers that cleaning should have removed: markdown marks, and a text that starts mid-sentence
            "share_with_asterisk_hash_or_backtick": _share(any(c in t for c in "*#`") for t in texts),
            "share_first_letter_lower_case": _share(t[:1].islower() for t in texts),
            # added 17 Nov 2026: the three characters apart, and what is left of link notes in brackets
            "share_with_asterisk": _share("*" in t for t in texts),
            "share_with_hash": _share("#" in t for t in texts),
            "share_with_backtick": _share("`" in t for t in texts),
            "share_with_link_word_in_bracket": _share(any("link" in b.lower() for b in _SQUARE_BRACKET.findall(t))
                                                      for t in texts),
        }
        # sentences or words stuck together, by pattern -> [occurrences, texts]; after the repairs this is what is left
        stuck, stuck_texts = Counter(), Counter()
        for t in texts:
            c = tp.count_stuck_forms(t)
            stuck.update(c)
            stuck_texts.update(c.keys())
        d["stuck_forms"] = {name: [stuck[name], stuck_texts[name]] for name in tp.STUCK_FORMS if stuck[name]}
        kinds, kinds_texts = Counter(), Counter()
        for t in texts:
            k = bracket_kinds(t)
            kinds.update(k)
            kinds_texts.update(k.keys())
        # shape of the bracket content -> [number of brackets, number of texts that have one]
        d["square_bracket_kinds"] = {name: [kinds[name], kinds_texts[name]] for name in sorted(kinds)}
        if token_counts is not None:
            tc = [token_counts[r["text_id"]] for r in rs]
            d["falcon_tokens_median_p95_max"] = [median(tc), _q(tc, .95), max(tc)]
            d["falcon_tokens_per_word_median"] = round(median(t / w for t, w in zip(tc, words)), 2)
            d["share_over_512_tokens"] = _share(t > 512 for t in tc)
        out[f"{lang}|{writer}"] = d
    return out


def first_attempt_rejections(all_rows: list[dict], drop_title: bool = False, source_rule=None) -> dict:
    """Quality-check outcome of the FIRST generation attempt (before any regeneration).
    ``all_rows`` is the complete generation file, including superseded attempts.
    ``source_rule``: as in ``quality.check_generated`` (None in every build so far)."""
    first = {}
    for r in all_rows:
        if r.get("attempt", 0) == 0 and r["id"] not in first:
            first[r["id"]] = r
    checked, _ = ql.check_generated(list(first.values()), drop_title=drop_title, source_rule=source_rule)
    bad = [c for c in checked if c["problems"]]
    out = {"n": len(checked), "rejected": len(bad),
           "share_rejected": round(len(bad) / max(len(checked), 1), 3),
           "reasons": dict(Counter(p.split("=")[0] for c in bad for p in c["problems"]))}
    if source_rule is not None:          # which rule of the source caught how many first attempts
        out["source_rule_reasons"] = dict(Counter(p.split("=", 1)[1] for c in bad for p in c["problems"]
                                                  if p.startswith("source_rule=")))
    return out


# ---------------------------------------------------------------------------
# One call that runs every step (used by notebook 04)
# ---------------------------------------------------------------------------


def build_dataset(data_dir: str, languages=("en", "nl", "tr"), split_seed: int = 42,
                  count_tokens=None, version: str = "v1", pairs_per_cell: int = PAIRS_PER_CELL,
                  repairs: dict | None = None, rules: dict | None = None,
                  report_name: str = "dataset_report.json") -> dict:
    """Read the generation outputs in ``data_dir``, build the dataset, return a report of counts.

    Reads   human_<lang>.jsonl, headlines_<lang>.jsonl, ai_<lang>_<generator>.jsonl
    Writes  dataset_<version>.jsonl  (one row per text; this is the frozen dataset)
            pairs_<version>.jsonl    (one row per pair, without the texts)
            <report_name>            (counts and statistics; no text)
    count_tokens : optional function(list of texts) -> list of token counts for the detector tokenizer.
    repairs      : which repairs run on every text before pairing (default: all of REPAIRS).
    rules        : the rules of 20 Nov 2026 (default NO_NEW_RULES = the build of code version 2026-11-17;
                   dataset v1.1 uses RULES_V1_1; RULES_V1_2 adds the rules of the Turkish source).
    The dataset files are written only if every language-generator cell is complete.
    """
    import hashlib
    import json

    repairs = dict(REPAIRS if repairs is None else repairs)
    rules = dict(NO_NEW_RULES if rules is None else rules)
    assert set(rules) - set(OPTIONAL_RULES) == set(NO_NEW_RULES), (
        f"rules must have the keys {sorted(NO_NEW_RULES)} and may have {list(OPTIONAL_RULES)}")
    assert rules["source_rules"] or not rules.get("source_rules_tr"), "source_rules_tr needs source_rules"
    report = {"code_version": CODE_VERSION,
              "rules": {"min_words": MIN_WORDS, "max_words": MAX_WORDS, "pairs_per_cell": pairs_per_cell,
                        "max_gap_before_second_cut": MAX_GAP, "split_fractions": dict(SPLIT_FRACTIONS),
                        "split_seed": split_seed, "repairs": repairs, "rules_of_20_nov": rules},
              "first_attempt_qc": {}, "pairing": {}}
    pairs = []
    for lang in languages:
        human = tp.read_jsonl(f"{data_dir}/human_{lang}.jsonl")
        headlines = {r["id"]: r for r in tp.read_jsonl(f"{data_dir}/headlines_{lang}.jsonl")}
        ai = {}
        for g in GENERATORS:
            history = tp.read_jsonl(f"{data_dir}/ai_{lang}_{g}.jsonl")
            generation_rule = None
            if lang == "tr" and rules.get("source_rules_tr"):      # the Turkish run of 21 Nov checked its texts this way
                import tr_source
                generation_rule = tr_source.generation_rule
            report["first_attempt_qc"][f"{lang}|{g}"] = first_attempt_rejections(history, drop_title=rules["titles"],
                                                                                 source_rule=generation_rule)
            ai[g] = {r["id"]: r for r in history}          # later rows (regenerations) replace earlier ones
        lang_pairs, report["pairing"][lang] = build_pairs(human, ai, headlines, n_per_generator=pairs_per_cell,
                                                          repairs=repairs, rules=rules)
        pairs += lang_pairs

    report["complete"] = all(c["pairs"] == c["needed"] for rep in report["pairing"].values() for c in rep.values())
    splits = assign_splits(pairs, split_seed)
    rows = to_text_rows(pairs, splits)
    token_counts = None
    if count_tokens is not None:
        token_counts = dict(zip([r["text_id"] for r in rows], count_tokens([r["text"] for r in rows])))
        for r in rows:
            r["n_tokens_falcon"] = token_counts[r["text_id"]]

    counts = Counter((r["language"], r["split"], r["generator"]) for r in rows)
    report["counts"] = {f"{lang}|{split}|{writer}": n for (lang, split, writer), n in sorted(counts.items())}
    gaps, signed = defaultdict(list), defaultdict(list)
    for p in pairs:
        diff = tp.word_count(p["human_text"]) - tp.word_count(p["ai_text"])      # positive: the human text is longer
        gaps[f"{p['language']}|{p['generator']}"].append(abs(diff))
        signed[f"{p['language']}|{p['generator']}"].append(diff)
    report["pair_word_gap_median_p95_max"] = {k: [median(v), _q(v, .95), max(v)] for k, v in sorted(gaps.items())}
    # direction of the gap: is one class systematically the longer one? And how many pairs stay far apart?
    report["pair_word_gap_human_minus_ai"] = {
        k: {"median": median(v), "human_longer": sum(x > 0 for x in v), "equal": sum(x == 0 for x in v),
            "ai_longer": sum(x < 0 for x in v), "pairs_over_max_gap": sum(abs(x) > MAX_GAP for x in v)}
        for k, v in sorted(signed.items())}
    report["pairs_from_reserve"] = dict(Counter(f"{p['language']}|{p['generator']}" for p in pairs if p["from_reserve"]))
    report["ai_attempt_used"] = {k: dict(Counter(str(p["ai_attempt"]) for p in pairs
                                                 if f"{p['language']}|{p['generator']}" == k))
                                 for k in sorted(gaps)}
    report["formatting_repairs"] = summarize_repairs(pairs)
    if any(rules.values()):
        report["rules_of_20_nov"] = summarize_new_rules(pairs)
    if any(rules.get(name) for name in OPTIONAL_RULES):
        report["options_version"] = OPTIONS_VERSION
    if rules.get("unify"):
        report["unifications"] = summarize_unifications(pairs)
    report["description"] = describe(rows, token_counts)

    if report["complete"]:
        path = f"{data_dir}/dataset_{version}.jsonl"
        tp.write_jsonl(path, rows)
        tp.write_jsonl(f"{data_dir}/pairs_{version}.jsonl",
                       [{**{k: v for k, v in p.items() if k not in ("human_text", "ai_text")},
                         "split": splits[p["pair_id"]]} for p in pairs])
        with open(path, "rb") as f:
            report["dataset_sha256"] = hashlib.sha256(f.read()).hexdigest()
        report["n_texts"] = len(rows)
    with open(f"{data_dir}/{report_name}", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report

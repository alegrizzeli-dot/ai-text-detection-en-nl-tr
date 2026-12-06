"""Invented data for the evaluation code: texts whose style differs between the classes in a known way, and
detector scores with known properties. Nothing here comes from a real text or a real detector.

What is built in on purpose
    scores   In every language the AI texts score about two standard deviations above the human texts, so the
             ranking quality is the same everywhere. In Dutch every score is shifted by 0.3 and in Turkish by 1.0:
             a line or a probability map fitted on English is then wrong for them, although the ranking is as good.
    pairs    The two texts of a pair share a part of their score (as two texts on one topic would).
    style    AI texts tend to longer sentences and fewer commas than human texts, with an overlap; nothing else
             differs.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import dataset as ds  # noqa: E402

LANGUAGES = ("en", "nl", "tr")
GENERATORS = ("gpt-4o-mini", "llama-3-8b")
SHIFT = {"en": 0.0, "nl": 0.3, "tr": 1.0}
WORDS = {
    "en": ("the of and to in that it was for on with as his they at be this from had not but by one were all we "
           "river council report market school winter station garden bridge letter morning village harbour teacher "
           "meeting window engine farmer museum doctor planning building decision weather electricity government").split(),
    "nl": ("de en van het een in dat die niet is was op aan met als voor er maar om dan of wat ook tot uit naar "
           "rivier gemeente verslag markt school winter station tuin brug brief ochtend dorp haven leraar "
           "vergadering venster motor boer museum dokter planning gebouw besluit weer elektriciteit regering").split(),
    "tr": ("ve bu da de için ile gibi daha çok en her ne o ki ama ya hem bazı tüm ise "
           "nehir belediye rapor pazar okul kış istasyon bahçe köprü mektup sabah köy liman öğretmen "
           "toplantı pencere motor çiftçi müze doktor planlama bina karar hava elektrik hükümet değerlendirme").split(),
}


def invented_text(rng, language: str, kind: str, n_words: int, style: str = "both") -> str:
    """Sentences of invented word order. Human texts tend to shorter sentences (about 8 to 16 words) with a comma
    in most of them, AI texts to longer ones (about 12 to 22 words) with fewer commas. Every text has a habit of
    its own on top of that, so the two classes overlap.

    style "commas": the two classes write sentences of the same length and differ in their commas alone."""
    if style == "commas":
        low, high, comma = (10, 18, 0.8) if kind == "human" else (10, 18, 0.1)
    else:
        low, high, comma = (8, 16, 0.6) if kind == "human" else (12, 22, 0.3)
    habit = int(rng.integers(-4, 5))
    low, high = max(3, low + habit), max(6, high + habit)
    words, sentences, total = WORDS[language], [], 0
    while total < n_words:
        k = int(rng.integers(low, high + 1))
        s = [str(w) for w in rng.choice(words, size=k)]
        if rng.random() < comma and k > 4:
            cut = int(rng.integers(2, k - 1))
            s[cut] = s[cut] + ","
        s[0] = s[0][:1].upper() + s[0][1:]
        sentences.append(" ".join(s) + ".")
        total += k
    return " ".join(sentences)


def build(pairs_per_cell: int = 60, seed: int = 7, shift: dict = SHIFT, with_text: bool = True, style: str = "both"):
    """Returns (rows, scores): rows as the dataset file has them (one per text), scores as the scores file has them."""
    rng = np.random.default_rng(seed)
    pairs = [{"pair_id": f"{lang}_{g[:1]}{k:04d}", "language": lang, "generator": g}
             for lang in LANGUAGES for g in GENERATORS for k in range(pairs_per_cell)]
    part = ds.assign_splits(pairs, seed=42)
    rows, scores = [], []
    for p in pairs:
        lang, topic = p["language"], rng.normal(0, 0.5)
        n_words = int(rng.integers(100, 251))
        for label, suffix, writer in ((0, "_h", "human"), (1, "_a", p["generator"])):
            text = invented_text(rng, lang, "human" if label == 0 else "ai", n_words, style) if with_text else ""
            words = len(text.split()) if with_text else n_words
            row = {"text_id": p["pair_id"] + suffix, "pair_id": p["pair_id"], "language": lang, "pair_generator": p["generator"],
                   "split": part[p["pair_id"]], "label": label, "generator": writer, "source": "invented",
                   "n_words": words, "n_words_before": words + int(rng.integers(0, 40)), "was_cut": bool(rng.random() < 0.5),
                   "n_link_notes_removed": 0, "n_spaces_inserted": 0, "n_opening_words_removed": 0, "n_title_words_removed": 0,
                   "n_characters_unified": 0, "n_openings_removed": 0, "text": text, "n_tokens_falcon": int(words * 1.4)}
            rows.append(row)
            base = shift[lang] + topic + (2.0 if label else 0.0)
            s_bino = base + rng.normal(0, 0.87)                       # higher = more like AI
            s_fast = 1.4 * base + rng.normal(0, 1.2)
            n_tokens = row["n_tokens_falcon"]
            scores.append({
                "text_id": row["text_id"], "pair_id": row["pair_id"], "language": lang, "label": label, "generator": writer,
                "pair_generator": p["generator"], "split": row["split"], "n_words": words, "n_tokens": n_tokens,
                "tokens_512": min(n_tokens, 512), "tokens_100w": int(n_tokens * 100 / words),
                # the Binoculars columns of the real file have LOW = AI, and values near 0.9
                "binoculars_512": 0.9 - 0.08 * s_bino, "binoculars_full": 0.9 - 0.08 * s_bino,
                "binoculars_100w": 0.9 - 0.08 * (s_bino + rng.normal(0, 0.6)),
                "fastdetect_512": s_fast, "fastdetect_full": s_fast, "fastdetect_100w": s_fast + rng.normal(0, 0.8),
                "binoculars_official_512": round((0.9 - 0.08 * s_bino) * 256) / 256,      # coarse, like 16-bit rounding
                "binoculars_512_cut_pass": 0.9 - 0.08 * s_bino, "fastdetect_512_cut_pass": s_fast})
    return rows, pd.DataFrame(scores)


def table(pairs_per_cell: int = 60, seed: int = 7, shift: dict = SHIFT) -> pd.DataFrame:
    """The table the evaluation works on, without texts: one line per text with the turned score columns."""
    import evaluation as ev
    rows, scores = build(pairs_per_cell, seed, shift, with_text=False)
    info = pd.DataFrame([{k: r[k] for k in ("text_id", "pair_id", "language", "pair_generator", "split", "label", "generator", "n_words", "was_cut")}
                         for r in rows])
    return info.merge(ev.oriented(scores), on="text_id", validate="one_to_one")

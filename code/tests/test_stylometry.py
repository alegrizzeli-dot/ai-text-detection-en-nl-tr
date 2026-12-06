"""The stylometric measures and the Random Forest on invented texts whose style differs in a known way."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import make_eval_standins as standins  # noqa: E402
import stylometry as st  # noqa: E402

SMALL_GRID = ({"max_depth": 4, "min_samples_leaf": 5, "max_features": "sqrt"},
              {"max_depth": None, "min_samples_leaf": 1, "max_features": 0.5})


def _data(style):
    rows, _ = standins.build(pairs_per_cell=40, seed=11, style=style)
    X = st.table(rows)
    y = np.array([r["label"] for r in rows])
    lang = np.array([r["language"] for r in rows])
    part = np.array([r["split"] for r in rows])
    fold = st.folds_by_pair([r["pair_id"] for r in rows], [f"{r['language']}|{r['pair_generator']}" for r in rows])
    return rows, X, y, lang, part, fold


@pytest.fixture(scope="module")
def data():
    """Invented texts whose classes differ in sentence length and in commas."""
    return _data("both")


@pytest.fixture(scope="module")
def commas():
    """Invented texts whose classes write sentences of the same length and differ in their commas alone."""
    return _data("commas")


def test_the_measures_and_their_groups():
    assert len(st.FEATURES) == 24 == len(set(st.FEATURES))
    assert {g: len(v) for g, v in st.GROUPS.items()} == {"sentences": 5, "marks": 9, "characters": 4, "vocabulary": 4, "function_words": 2}
    assert len(st.columns("all")) == 24 and len(st.columns("without_sentences")) == 19
    assert len(st.columns("marks_and_characters")) == 13 and len(st.columns("sentences_only")) == 5
    # full stops per 100 words tells the sentence length, so it goes with the sentence group in every reduced version
    assert st.GROUP_OF["full stops per 100 words"] == "sentences"
    assert [st.FEATURES[i] for i in st.columns("sentences_only")] == list(st.GROUPS["sentences"])
    assert not any("year" in name or "number" in name for name in st.FEATURES)          # content is left out on purpose


def test_the_function_word_lists_are_the_copied_ones():
    assert {k: len(v) for k, v in st.STOP_WORDS.items()} == st.STOP_WORDS_SOURCE["words"] == {"en": 198, "nl": 101, "tr": 53}
    assert {"the", "of", "don't"} <= st.STOP_WORDS["en"] and {"de", "het", "een"} <= st.STOP_WORDS["nl"] and {"ve", "için", "çünkü"} <= st.STOP_WORDS["tr"]
    assert all(len(h) == 64 for h in st.STOP_WORDS_SOURCE["file_sha256"].values())


def test_lower_case_in_turkish():
    assert st.lower("İLE", "tr") == "ile" and st.lower("ISI", "tr") == "ısı" and st.lower("ISI", "en") == "isi"
    assert st.first_words("İçin, \"Ve\" - (O) 2021'de İstanbul’da", "tr") == ["için", "ve", "o", "2021'de", "istanbul'da"]


def test_measures_by_hand():
    text = "The cat sat, and the dog ran. It was not the end! Why not? " + "Sun rose. " * 44
    m = st.measures(text, "en")
    words = text.split()
    assert len(words) == 102
    assert m["words per sentence"] == pytest.approx(102 / 47)
    assert m["shortest sentence"] == 2 and m["longest sentence"] == 7
    assert m["commas per 100 words"] == pytest.approx(100 / 102)
    assert m["full stops per 100 words"] == pytest.approx(100 * 45 / 102)
    assert m["question marks per 100 words"] == pytest.approx(100 / 102) == m["exclamation marks per 100 words"]
    first = st.first_words(text, "en")
    assert len(first) == 100
    stop = sum(w in st.STOP_WORDS["en"] for w in first)
    assert m["function words in the first 100"] == pytest.approx(stop / 100) and stop == 9      # the and the it was not the why not
    assert m["different function words in the first 100"] == 6           # the, and, it, was, not, why
    assert m["different words in the first 100"] == pytest.approx(len(set(first)) / 100)
    assert m["long words in the first 100"] == 0.0
    assert all(np.isfinite(v) for v in m.values()) and list(m) == list(st.FEATURES)


def test_vocabulary_measures_do_not_grow_with_the_length_of_the_text():
    rng = np.random.default_rng(0)
    short = standins.invented_text(rng, "nl", "human", 110)
    long = short + " " + standins.invented_text(rng, "nl", "human", 130)
    a, b = st.measures(short, "nl"), st.measures(long, "nl")
    for name in st.GROUPS["vocabulary"] + st.GROUPS["function_words"]:
        assert a[name] == b[name], name


def test_the_two_texts_of_a_pair_share_a_fold(data):
    rows, _, _, _, _, fold = data
    by_pair = {}
    for r, f in zip(rows, fold):
        by_pair.setdefault(r["pair_id"], set()).add(int(f))
    assert all(len(v) == 1 for v in by_pair.values()) and set(fold) == {0, 1, 2, 3, 4}
    cells = {}
    for r, f in zip(rows, fold):
        cells.setdefault((r["language"], r["pair_generator"], int(f)), set()).add(r["pair_id"])
    assert {len(v) for v in cells.values()} == {8}                                    # 40 pairs of a cell over 5 folds
    again = st.folds_by_pair([r["pair_id"] for r in rows], [f"{r['language']}|{r['pair_generator']}" for r in rows])
    assert (again == fold).all()


def test_held_out_probabilities_come_from_forests_that_did_not_see_the_text(data):
    _, X, y, lang, part, fold = data
    train = part == "train"
    p = st.held_out_probabilities(X[train], y[train], fold[train], SMALL_GRID[0], n_trees=40)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    inside = st.forest({"max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"}, 40).fit(X[train], y[train]).predict_proba(X[train])[:, 1]
    assert st.mean_auroc(y[train], inside, lang[train]) == 1.0                         # a forest knows its own training texts by heart
    assert (np.abs(inside - y[train]) < np.abs(p - y[train])).mean() > 0.5            # the held-out ones are the honest ones


def test_tuning_keeps_the_best_setting_and_reports_all(data):
    _, X, y, lang, part, fold = data
    train = part == "train"
    out = st.tune(X[train], y[train], fold[train], lang[train], grid=SMALL_GRID, n_trees=40)
    assert len(out["table"]) == 2 and out["best"] in [dict(g) for g in SMALL_GRID]
    assert out["auroc_cross_validation"] == pytest.approx(max(r["auroc_cross_validation"] for r in out["table"]), abs=1e-6)
    assert out["auroc_cross_validation"] > 0.85                                        # the invented classes differ in sentence length
    assert out["auroc_cross_validation"] == pytest.approx(st.mean_auroc(y[train], out["held_out"], lang[train]))
    assert len(st.GRID) == 18 and st.N_FOLDS == 5


def _reduced(bundle):
    _, X, y, lang, part, _ = bundle
    train, val = part == "train", part == "val"
    scores = {}
    for version in st.VERSIONS:
        cols = st.columns(version)
        model = st.forest(SMALL_GRID[0], 60).fit(X[train][:, cols], y[train])
        scores[version] = st.mean_auroc(y[val], model.predict_proba(X[val][:, cols])[:, 1], lang[val])
    return scores


def test_a_reduced_version_sees_its_own_groups_and_nothing_else(data, commas):
    scores = _reduced(commas)                   # the classes differ in commas alone
    assert scores["sentences_only"] < 0.68      # the sentence group cannot see commas: near 0.5, a coin toss
    assert min(scores["marks_and_characters"], scores["without_sentences"], scores["all"]) > 0.9
    scores = _reduced(data)                     # the classes differ in sentence length and in commas
    assert scores["sentences_only"] > 0.85 and scores["all"] > 0.85
    # here the versions without the sentence group stay high as well: commas differ, and the share of capital letters
    # follows the number of sentences. A reduced version removes the direct measures of a group, not every trace of it.
    assert scores["marks_and_characters"] > 0.8


def test_importance_names_the_group_that_matters(commas):
    _, X, y, lang, part, _ = commas
    train, val = part == "train", part == "val"
    cols = st.columns("sentences_only") + st.columns("marks_and_characters")
    names = [st.FEATURES[i] for i in cols]
    model = st.forest(SMALL_GRID[0], 60).fit(X[train][:, cols], y[train])
    out = st.importance(model, X[val][:, cols], y[val], lang[val], names, n_repeats=5)
    assert set(out["by_measure"]) == set(names) and set(out["by_group"]) == {"sentences", "marks", "characters"}
    assert out["by_group"]["marks"] > 0.2 and out["by_measure"]["commas per 100 words"] > 0.2      # the commas carry it
    assert abs(out["by_group"]["sentences"]) < 0.03 and abs(out["by_group"]["characters"]) < 0.03
    assert out["auroc"] > 0.9


def test_the_model_for_all_languages_is_told_the_language(data):
    _, X, _, lang, _, _ = data
    Z = st.with_language(X, lang)
    assert Z.shape == (len(X), 27) and (Z[:, 24:].sum(axis=1) == 1).all()
    assert (Z[lang == "tr", 26] == 1).all() and (Z[lang == "en", 24] == 1).all()

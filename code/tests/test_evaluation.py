"""The evaluation code on invented scores with known properties. Each test checks something the thesis relies on."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import dataset as ds  # noqa: E402
import detectors as D  # noqa: E402
import evalkit as ek  # noqa: E402
import evaluation as ev  # noqa: E402
import make_eval_standins as standins  # noqa: E402

ZERO_SHOT = ("binoculars", "fastdetect")
FAST = {**ev.PLAN, "n_resamples": 300, "n_other_splits": 6}


@pytest.fixture(scope="module")
def frame():
    return standins.table(pairs_per_cell=150, seed=7)


@pytest.fixture(scope="module")
def prepared(frame):
    return ev.prepare(frame, ZERO_SHOT, FAST)


@pytest.fixture(scope="module")
def validation(prepared):
    return ev.evaluate(prepared[0], "val", ZERO_SHOT, FAST)


# ------------------------------------------------------------------------------------------- the measures

def test_auroc_from_two_sets_equals_the_library_also_with_ties():
    rng = np.random.default_rng(0)
    h, a = rng.integers(0, 6, 80).astype(float), rng.integers(2, 9, 70).astype(float)
    y = np.r_[np.zeros(80), np.ones(70)]
    assert ev.auroc_ha(h, a) == pytest.approx(roc_auc_score(y, np.r_[h, a]), abs=1e-12)
    assert ev.auroc_ha(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1.0
    assert ev.auroc_ha(np.array([1.0]), np.array([1.0])) == 0.5


def test_macro_f1_equals_the_library():
    rng = np.random.default_rng(1)
    y, pred = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    tp, fp = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 1)).sum())
    tn, fn = int(((y == 0) & (pred == 0)).sum()), int(((y == 1) & (pred == 0)).sum())
    assert float(ev.macro_f1(tp, fp, tn, fn)) == pytest.approx(f1_score(y, pred, average="macro"), abs=1e-12)


def test_fast_calibration_error_equals_the_toolbox():
    rng = np.random.default_rng(2)
    for n in (37, 560):
        p = rng.random(n)
        y = (rng.random(n) < p ** 2).astype(int)
        assert ev.ece_fast(y, p, 10) == pytest.approx(ek.ece(y, p, 10), abs=1e-12)
    assert ev.ece_fast(np.array([0, 1, 1]), np.array([0.7, 0.7, 0.7]), 10) == pytest.approx(ek.ece([0, 1, 1], [0.7, 0.7, 0.7], 10))


def test_best_f1_threshold_is_the_best_and_the_highest_among_equals():
    rng = np.random.default_rng(3)
    h, a = rng.normal(0, 1, 120), rng.normal(1.5, 1, 120)
    t = ev.best_f1_threshold(h, a)
    y, s = np.r_[np.zeros(120), np.ones(120)], np.r_[h, a]

    def f1(threshold):
        return f1_score(y, (s >= threshold).astype(int), average="macro")
    grid = np.linspace(s.min() - 1, s.max() + 1, 4001)
    assert f1(t) >= max(f1(g) for g in grid) - 1e-12
    assert t not in set(s)                                   # halfway between two scores, never on one
    assert ev.best_f1_threshold([0.0, 1.0], [2.0, 3.0]) == 1.5


def test_threshold_for_a_rate_keeps_the_rate_on_the_texts_it_was_set_on():
    rng = np.random.default_rng(4)
    h = rng.normal(0, 1, 280)
    t = ev.threshold_for_rate(h, 0.05)
    assert (h >= t).mean() <= 0.05 and (h >= t).sum() == 14


# ------------------------------------------------------------------------------------------- resampling

def test_draws_keep_the_generators_in_balance_and_repeat_with_the_seed():
    strata = np.array(["g"] * 30 + ["l"] * 50)
    idx = ev.draws(strata, 200, seed=5)
    assert idx.shape == (200, 80)
    assert ((strata[idx] == "g").sum(axis=1) == 30).all()
    assert (idx == ev.draws(strata, 200, seed=5)).all() and not (idx == ev.draws(strata, 200, seed=6)).all()
    assert len(set(idx[0])) < 80                             # with replacement


def test_a_cell_puts_the_two_texts_of_a_pair_side_by_side(frame):
    cell = ev.Cell(frame, "nl", "val", FAST)
    assert len(cell) == 60 and list(cell.h["pair_id"]) == list(cell.a["pair_id"])
    assert set(cell.h["label"]) == {0} and set(cell.a["label"]) == {1}
    broken = frame[frame["text_id"] != cell.h["text_id"][0]]
    with pytest.raises(ValueError):
        ev.Cell(broken, "nl", "val", FAST)


def test_languages_are_resampled_on_separate_draws_and_detectors_on_the_same(frame):
    en, tr = ev.Cell(frame, "en", "val", FAST), ev.Cell(frame, "tr", "val", FAST)
    assert not (en.idx == tr.idx).all()
    est, rep = en.stat(lambda h1, a1, h2, a2: ev.auroc_ha(h1, a1) - ev.auroc_ha(h1, a1), "binoculars", "binoculars")
    assert est == 0 and (rep == 0).all()                     # a detector against itself on the same pairs: no difference, ever


# ------------------------------------------------------------------------------------------- fitting

def test_everything_is_fitted_on_the_training_part_alone(frame):
    _, fitted = ev.prepare(frame, ZERO_SHOT, FAST)
    other = frame.copy()
    rest = other["split"] != "train"
    other.loc[rest, ["binoculars", "fastdetect"]] += 5.0                      # the other parts change ...
    assert ev.prepare(other, ZERO_SHOT, FAST)[1] == fitted                   # ... and nothing that was fitted does
    other = frame.copy()
    other.loc[other["split"] == "train", "binoculars"] += 1.0
    assert ev.prepare(other, ZERO_SHOT, FAST)[1]["binoculars"] != fitted["binoculars"]


def test_a_probability_map_that_has_arrived_gives_the_share_of_ai_texts_on_average(frame, prepared):
    df, fitted = prepared
    train = df[(df["split"] == "train") & (df["language"] == "tr")]
    assert train["binoculars~own_map"].mean() == pytest.approx(0.5, abs=0.002)      # half of the fitting texts are AI texts
    record = fitted["binoculars"]["maps"]["own_map"]["tr"]
    by_hand = 1 / (1 + np.exp(-(record["slope"] * train["binoculars"] + record["intercept"])))
    assert np.allclose(by_hand, train["binoculars~own_map"], atol=1e-9)             # the map is the two numbers in the record
    assert record["slope"] > 0                                                      # a higher score, a higher probability
    # the same curve as a plain logistic fit on the score itself, and on any scale of the score
    plain_fit = ek.ScoreCalibrator("platt").fit(train["fastdetect"], train["label"]).predict(train["fastdetect"])
    assert np.allclose(plain_fit, train["fastdetect~own_map"], atol=2e-3)
    wide = ev._platt(train["binoculars"] * 1000 + 5000, train["label"], "a score on another scale")
    assert np.allclose(wide.predict(train["binoculars"] * 1000 + 5000), train["binoculars~own_map"], atol=1e-4)
    with pytest.raises(RuntimeError):
        ev._platt(np.ones(10), np.r_[np.zeros(5), np.ones(5)], "a score that never varies")


def test_lines_are_what_the_plan_says(frame, prepared):
    df, fitted = prepared
    train = frame[frame["split"] == "train"]
    en_h = train[(train["language"] == "en") & (train["label"] == 0)]["binoculars"]
    t = fitted["binoculars"]["thresholds"]["english_5"]
    assert (en_h >= t).mean() <= 0.05 < (en_h >= t - 0.05).mean() + 0.02
    assert (df["binoculars@english_5"] == (df["binoculars"] >= t)).all()               # one line for all three languages
    for lang in ev.LANGUAGES:
        rows = df["language"] == lang
        own = fitted["binoculars"]["thresholds"]["own_5"][lang]
        assert (df.loc[rows, "binoculars@own_5"] == (df.loc[rows, "binoculars"] >= own)).all()
        h = train[(train["language"] == lang) & (train["label"] == 0)]["binoculars"]
        assert (h >= own).mean() <= 0.05
    # the invented Turkish scores are shifted by 1.0, which is 0.08 on the scale of this column
    assert fitted["binoculars"]["thresholds"]["own_5"]["tr"] > fitted["binoculars"]["thresholds"]["own_5"]["en"] + 0.05


def test_published_lines_are_applied_as_published(prepared):
    df, fitted = prepared
    assert (df["binoculars@as_shipped"] == (df["binoculars_official_512"] < D.BINOCULARS_THRESHOLD_F1)).all()
    assert (df["binoculars@as_shipped_low_fpr"] == (df["binoculars_official_512"] < D.BINOCULARS_THRESHOLD_LOW_FPR)).all()
    x = df["fastdetect"].to_numpy()
    assert (df["fastdetect@as_shipped"] == (D.fast_detect_probability(x) >= 0.5)).all()
    inside = (x > -3.4) & ((x < 1.30) | (x > 1.32))
    assert (df["fastdetect@as_shipped"][inside] == (x[inside] > 1.31)).all()            # one of its two cut-offs is 1.31
    assert bool(D.fast_detect_probability(-3.6) >= 0.5) and not bool(D.fast_detect_probability(-3.3) >= 0.5)   # the other
    assert (df["fastdetect@as_shipped_lowered"] == (D.fast_detect_probability(x - 0.08) >= 0.5)).all()
    assert fitted["binoculars"]["thresholds"]["as_shipped"]["called AI below"] == D.BINOCULARS_THRESHOLD_F1


def test_turning_binoculars_round():
    scores = standins.build(pairs_per_cell=4, with_text=False)[1]
    o = ev.oriented(scores)
    assert (o["binoculars"] == -scores["binoculars_full"]).all() and (o["fastdetect"] == scores["fastdetect_full"]).all()
    assert (o["binoculars_official_512"] == scores["binoculars_official_512"]).all()   # not turned: published line, published value


# ------------------------------------------------------------------------------------------- what the plan is for

def test_a_shifted_language_shows_in_the_false_positive_rate_and_not_in_the_ranking(validation):
    v = validation
    auroc = {lang: v["auroc"]["binoculars"][lang]["estimate"] for lang in ev.LANGUAGES}
    assert max(auroc.values()) - min(auroc.values()) < 0.06 and min(auroc.values()) > 0.85
    fpr = {lang: v["lines"]["binoculars"]["english_5"][lang]["fpr"]["estimate"] for lang in ev.LANGUAGES}
    assert fpr["en"] < 0.10 and fpr["tr"] > fpr["en"] + 0.12
    own = {lang: v["lines"]["binoculars"]["own_5"][lang]["fpr"]["estimate"] for lang in ev.LANGUAGES}
    assert max(own.values()) < 0.11                                                    # a line per language repairs it
    gap = v["difference_to_english"]["binoculars"]["fpr_english_5"]
    assert gap["tr"]["low"] > 0 and gap["tr"]["estimate"] == pytest.approx(fpr["tr"] - fpr["en"])
    assert gap["turkish_gap_minus_dutch_gap"]["estimate"] > 0
    assert v["largest_difference_in_false_positive_rate"]["binoculars"]["estimate"] == pytest.approx(max(fpr.values()) - min(fpr.values()))


def test_a_map_fitted_on_english_is_wrong_for_a_shifted_language(validation):
    cal = validation["calibration"]["binoculars"]
    assert cal["english_map"]["tr"]["ece"]["estimate"] > cal["own_map"]["tr"]["ece"]["estimate"] + 0.05
    assert cal["english_map"]["en"]["ece"]["estimate"] < 0.12
    assert cal["english_map"]["tr"]["mean_probability_minus_share_of_ai"] > 0.05        # too many texts look like AI
    rel = cal["own_map"]["en"]["reliability"]
    assert sum(r["n"] for r in rel) == 120 and all(0 <= r["mean_probability"] <= 1 for r in rel)
    assert "as_is" in validation["calibration"]["fastdetect"]                           # the published probability, as it is


def test_the_brier_score_equals_the_toolbox_and_has_an_interval(validation, prepared):
    df, _ = prepared
    val = df[(df["split"] == "val") & (df["language"] == "nl")]
    b = validation["calibration"]["binoculars"]["own_map"]["nl"]["brier"]
    assert b["estimate"] == pytest.approx(ek.brier(val["label"], val["binoculars~own_map"]), abs=1e-12)
    assert b["low"] < b["estimate"] < b["high"]
    assert ev.brier_ha([0.0, 0.5], [1.0, 0.5]) == pytest.approx(0.125)


def test_a_calibration_error_is_read_against_what_chance_alone_gives(validation):
    """The error cannot be negative, so it is above 0 even when every probability is exactly right."""
    rng = np.random.default_rng(5)
    small, large = rng.random(60), rng.random(6000)
    few, many = ev.ece_if_calibrated(small, 10, 300, seed=1), ev.ece_if_calibrated(large, 10, 300, seed=1)
    assert few["mean"] > 0.05 and many["mean"] < 0.02 and few["p95"] > few["mean"]         # fewer texts, more chance
    assert ev.ece_if_calibrated(small, 10, 300, seed=1) == few                              # the same draws every time
    cal = validation["calibration"]["binoculars"]
    for lang in ev.LANGUAGES:
        chance = cal["own_map"][lang]["ece_if_perfectly_calibrated"]
        assert 0 < chance["mean"] < chance["p95"] < 0.2
    # a map fitted on the language itself is within reach of chance; the English map on the shifted Turkish scores is not
    assert cal["own_map"]["tr"]["ece"]["estimate"] < 2.5 * cal["own_map"]["tr"]["ece_if_perfectly_calibrated"]["p95"]
    assert cal["english_map"]["tr"]["ece"]["estimate"] > cal["english_map"]["tr"]["ece_if_perfectly_calibrated"]["p95"]


def test_the_two_maps_are_compared_on_the_same_texts(validation):
    d = validation["calibration_english_map_minus_own_map"]["binoculars"]
    cal = validation["calibration"]["binoculars"]
    assert d["en"] == {"estimate": 0.0, "low": 0.0, "high": 0.0}                             # for English the two maps are one map
    assert d["tr"]["estimate"] == pytest.approx(cal["english_map"]["tr"]["ece"]["estimate"] - cal["own_map"]["tr"]["ece"]["estimate"])
    assert d["tr"]["low"] > 0


def test_scores_inside_one_class_against_a_property_of_the_text(frame):
    rng = np.random.default_rng(6)
    df = frame.copy()
    df["words_per_sentence"] = df["binoculars"] * 50 + rng.normal(0, 1.0, len(df))          # invented: follows the score closely
    out = ev.evaluate(ev.prepare(df, ZERO_SHOT, FAST)[0], "val", ZERO_SHOT, FAST)["correlation_within_class"]
    assert set(out["binoculars"]) == {"n_words", "words_per_sentence"}
    close, none = out["binoculars"]["words_per_sentence"]["nl"], out["binoculars"]["n_words"]["nl"]
    for kind in ("human", "ai"):
        assert close[kind]["low"] > 0.7 and none[kind]["low"] < 0 < none[kind]["high"]      # the invented lengths follow nothing
    assert ev.spearman([1, 2, 3, 4], [10, 20, 40, 30]) == pytest.approx(stats.spearmanr([1, 2, 3, 4], [10, 20, 40, 30]).statistic)
    assert ev.spearman([1, 1, 1], [1, 2, 3]) == 0.0


def test_intervals_hold_their_estimate_and_have_a_width(validation):
    for det in ZERO_SHOT:
        for lang in ev.LANGUAGES:
            x = validation["auroc"][det][lang]
            assert x["low"] <= x["estimate"] <= x["high"] and x["high"] - x["low"] > 0.005
    d = validation["auroc_difference_between_detectors"]["en"]["binoculars minus fastdetect"]
    assert d["low"] <= d["estimate"] <= d["high"]


def test_per_generator_numbers_use_the_human_texts_of_the_same_pairs(validation, frame):
    block = validation["per_generator"]["binoculars"]["en"]
    assert set(block) == {"gpt-4o-mini", "llama-3-8b"} and all(b["pairs"] == 30 for b in block.values())
    val = frame[(frame["split"] == "val") & (frame["language"] == "en") & (frame["pair_generator"] == "llama-3-8b")]
    expected = roc_auc_score(val["label"], val["binoculars"])
    assert block["llama-3-8b"]["estimate"] == pytest.approx(expected, abs=1e-12)


def test_windows_and_error_tables(validation):
    assert set(validation["windows"]["binoculars"]) == {"binoculars", "binoculars_512", "binoculars_100w"}
    assert validation["windows"]["fastdetect"]["fastdetect"]["nl"]["estimate"] == validation["auroc"]["fastdetect"]["nl"]["estimate"]
    e = validation["errors"]["binoculars"]["by_language"]["tr"]
    c = e["confusion"]
    assert c["human_called_human"] + c["human_called_ai"] == 60 == c["ai_called_human"] + c["ai_called_ai"]
    assert c["human_called_ai"] / 60 == pytest.approx(validation["lines"]["binoculars"]["english_5"]["tr"]["fpr"]["estimate"])
    assert sum(b["human_texts"] for b in e["by_length_in_words"].values()) == 60
    assert set(e["by_shortened"]) == {"shortened", "not shortened"} and set(e["by_generator_of_the_pair"]) == {"gpt-4o-mini", "llama-3-8b"}
    h = validation["distributions"]["fastdetect"]["by_language"]["en"]["human"]
    assert sum(h["histogram"]) == h["n"] == 60 and len(validation["distributions"]["fastdetect"]["edges"]) == 31


def test_the_lowered_line_of_fast_detect_is_reported(validation, prepared):
    low = validation["fastdetect_lowered"]["en"]
    usual = validation["lines"]["fastdetect"]["as_shipped"]["en"]
    assert low["fpr"]["estimate"] <= usual["fpr"]["estimate"] + 1e-12 and low["tp"] <= usual["tp"]


# ------------------------------------------------------------------------------------------- the parts

def test_the_test_part_is_closed_until_it_is_opened(prepared):
    df, _ = prepared
    with pytest.raises(PermissionError):
        ev.evaluate(df, "test", ZERO_SHOT, FAST)
    with pytest.raises(ValueError):
        ev.evaluate(df, "train", ZERO_SHOT, FAST)
    opened = ev.evaluate(df, "test", ZERO_SHOT, FAST, open_test=True)
    assert opened["pairs"] == {"en": 120, "nl": 120, "tr": 120}
    with pytest.raises(PermissionError):
        ev.other_splits_check(df, ZERO_SHOT, FAST)


def test_without_the_test_rows_the_validation_numbers_are_the_same(frame, validation):
    closed = frame[frame["split"] != "test"]
    again = ev.evaluate(ev.prepare(closed, ZERO_SHOT, FAST)[0], "val", ZERO_SHOT, FAST)
    assert ev.plain(again) == ev.plain(validation)


# ------------------------------------------------------------------------------------------- other divisions

def test_another_division_follows_the_rule_of_the_dataset_build(frame):
    pairs = [{"pair_id": r.pair_id, "language": r.language, "generator": r.pair_generator}
             for r in frame.drop_duplicates("pair_id").itertuples()]
    for seed in (42, 3):
        new = ev.other_split(frame, seed)
        assert dict(zip(frame["pair_id"], new)) == ds.assign_splits(pairs, seed=seed)
    assert (ev.other_split(frame, 42) == frame["split"]).all()                          # seed 42 is the frozen division
    new = ev.other_split(frame, 3)
    assert (new != frame["split"]).any()
    assert frame.assign(split=new).groupby("pair_id")["split"].nunique().max() == 1     # pairs stay whole
    shares = frame.assign(split=new).groupby(["language", "pair_generator", "split"]).size().unstack()
    assert (shares["train"] == 120).all() and (shares["val"] == 60).all() and (shares["test"] == 120).all()


def test_corrected_t_test_by_hand():
    d = np.array([0.02, 0.01, 0.03, 0.00, 0.02, 0.015])
    out = ev.corrected_t_test(d, n_test=280, n_train=280)
    variance = d.var(ddof=1) * (1 / 6 + 1.0)
    t = d.mean() / np.sqrt(variance)
    assert out["t"] == pytest.approx(t) and out["p"] == pytest.approx(2 * stats.t.sf(abs(t), 5))
    usual = stats.ttest_1samp(d, 0.0)
    assert abs(out["t"]) < abs(usual.statistic) and out["p"] > usual.pvalue           # the correction makes the test more careful
    assert ev.corrected_t_test([0.1, 0.1, 0.1], 10, 10)["p"] is None


def test_other_divisions_check(prepared):
    df, _ = prepared
    out = ev.other_splits_check(df, ("binoculars", "fastdetect", "stylometric"), FAST, open_test=True)
    assert out["divisions"] == 6 and out["test_pairs"] == out["train_pairs"] == 360
    assert set(out["auroc"]) == {"binoculars", "fastdetect"}                            # no model given: the forest is left out
    assert out["number_of_tests"] == 3
    test = out["tests"]["tr"]["binoculars minus fastdetect"]
    assert test["p_bonferroni"] == pytest.approx(min(1.0, test["p"] * 3))
    spread = out["auroc"]["binoculars"]["en"]
    assert spread["lowest"] <= spread["mean"] <= spread["highest"] and spread["sd"] > 0

    def model(table):                                                                  # a stand-in for the forest
        return table["binoculars"] * 0.5 + 0.1
    out = ev.other_splits_check(df, ("binoculars", "stylometric"), FAST, stylometric=model, open_test=True)
    assert out["auroc"]["stylometric"]["nl"]["mean"] == pytest.approx(out["auroc"]["binoculars"]["nl"]["mean"])


# ------------------------------------------------------------------------------------------- what leaves the session

def test_results_hold_numbers_and_names_only(validation, prepared):
    text = json.dumps(ev.plain({"results": validation, "fitted": prepared[1]}))
    back = json.loads(text)

    def strings(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield k
                yield from strings(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from strings(v)
        elif isinstance(obj, str):
            yield obj
    assert max(len(s) for s in strings(back)) < 60
    assert "NaN" not in text and "Infinity" not in text
    assert ev.plain({"a": np.float64(0.123456789), "b": np.int64(3), "c": float("nan"), "d": np.bool_(True)}) == {"a": 0.123457, "b": 3, "c": None, "d": True}

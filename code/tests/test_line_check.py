"""The check of the 5% line (src/line_check.py), made after the test results were seen (D27, 21 Nov 2026).
Everything here runs on invented scores; each test checks something the sentence in the thesis relies on."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
import evaluation as ev  # noqa: E402
import line_check as lc  # noqa: E402
import make_eval_standins as standins  # noqa: E402

SMALL = {"n_divisions": 60, "first_seed": 1, "frozen_seed": 42}
PAIRS = 60                                              # pairs per language and generator in the invented data


@pytest.fixture(scope="module")
def scores():
    return standins.build(pairs_per_cell=PAIRS, seed=7, with_text=False)[1]


@pytest.fixture(scope="module")
def result(scores):
    return lc.check(scores, SMALL)


def _cells(result):
    for det, by in result["by_detector_and_language"].items():
        for lang, cell in by.items():
            yield det, lang, cell


def test_the_other_divisions_leave_out_the_frozen_one():
    s = lc.seeds()
    assert len(s) == 1000 and len(set(s)) == 1000 and s[0] == 1 and s[-1] == 1001 and 42 not in s
    assert lc.seeds({"n_divisions": 5, "first_seed": 40, "frozen_seed": 42}) == [40, 41, 43, 44, 45]
    assert lc.SETTINGS == {"n_divisions": 1000, "first_seed": 1, "frozen_seed": 42}


def test_counts_on_a_case_small_enough_to_do_by_hand():
    """20 training texts with the scores 1 to 20 and a target of 10%: two texts may lie on or above the line, so the
    line is 19. Of the validation scores 5, 19, 18.9 and 30 two are on or above it, of the six test scores three."""
    part = ["train"] * 20 + ["val"] * 4 + ["test"] * 6
    one = list(range(1, 21)) + [5, 19, 18.9, 30] + [19, 19.5, 1, 2, 3, 100]
    human = pd.DataFrame({"pair_id": [f"p{k}" for k in range(30)], "language": "en", "pair_generator": "gpt-4o-mini",
                          "split": part, "binoculars": one, "fastdetect": [7.0] * 30})
    c = lc.counts(human, part, 0.10)
    assert set(c) == {"binoculars", "fastdetect"} and set(c["binoculars"]) == {"en"}
    assert c["binoculars"]["en"] == {"line": 19.0, "texts": {"train": 20, "val": 4, "test": 6}, "above": {"train": 2, "val": 2, "test": 3}}
    # every text has the same score: no line can leave only two texts above it, so the line lies above all of them
    assert c["fastdetect"]["en"]["line"] > 7.0 and c["fastdetect"]["en"]["above"] == {"train": 0, "val": 0, "test": 0}


def test_the_frozen_lines_and_counts_are_those_of_the_evaluation(scores, result):
    """The check sets its line by the rule of the evaluation: for the frozen division it must find the lines "own_5"
    of evaluation.prepare and the false positives that evaluation.evaluate reports at them."""
    plan = {**ev.PLAN, "n_resamples": 50, "calibration_chance_draws": 20}
    prepared, fitted = ev.prepare(standins.table(PAIRS, 7), lc.DETECTORS, plan)
    by_part = {"val": ev.evaluate(prepared, "val", lc.DETECTORS, plan), "test": ev.evaluate(prepared, "test", lc.DETECTORS, plan, open_test=True)}
    seen = 0
    for det, lang, cell in _cells(result):
        assert cell["line_in_the_frozen_division"] == pytest.approx(fitted[det]["thresholds"]["own_5"][lang], abs=1e-12)
        for part in lc.PARTS:
            own = by_part[part]["lines"][det]["own_5"][lang]
            assert cell[part]["frozen_division"]["above"] == own["fp"]
            assert cell[part]["texts"] == own["fp"] + own["tn"]
            assert cell[part]["frozen_division"]["rate"] == pytest.approx(own["fpr"]["estimate"])
            seen += 1
    assert seen == 12


def test_the_rule_with_seed_42_gives_the_frozen_division_and_the_check_says_when_it_does_not(scores, result):
    assert result["the_rule_with_the_frozen_seed_gives_the_frozen_division"] is True
    assert result["the_frozen_seed_is_among_the_other_divisions"] is False
    assert result["n_divisions"] == 60 and result["first_seed"] == 1 and result["last_seed"] == 61
    other = scores.copy()
    other["split"] = ev.other_split(scores, 5)
    assert lc.check(other, SMALL)["the_rule_with_the_frozen_seed_gives_the_frozen_division"] is False


def test_every_division_has_parts_of_the_same_size_and_the_division_keeps_pairs_whole(scores, result):
    per_language = {"train": round(0.4 * PAIRS) * 2, "val": round(0.2 * PAIRS) * 2, "test": round(0.4 * PAIRS) * 2}
    assert result["human_texts"] == {lang: per_language for lang in ev.LANGUAGES}
    # the division of the human texts alone is the division of the whole table, read off at its human texts
    human = lc.human_texts(scores)
    for seed in (1, 42, 777):
        whole = ev.other_split(scores, seed)[scores["label"] == 0].to_numpy()
        assert (ev.other_split(human, seed).to_numpy() == whole).all()


def test_on_average_the_rule_gives_what_it_promises(scores):
    """With 48 human training texts and a target of 5%, two texts may lie on or above the line. A text that was not
    used for the line then lies on or above it with probability 2/49 (its rank among the 49 texts is as likely to be
    any), so 48 test texts give 1.96 on average, in every random division. Over 400 divisions the mean must be near."""
    r = lc.check(scores, {"n_divisions": 400, "first_seed": 1, "frozen_seed": 42})
    n_train = r["human_texts"]["en"]["train"]
    allowed = int(np.floor(0.05 * n_train + 1e-9))
    assert (n_train, allowed) == (48, 2)
    for det, lang, cell in _cells(r):
        for part in lc.PARTS:
            expected = cell[part]["texts"] * allowed / (n_train + 1)
            got = cell[part]["other_divisions"]
            assert abs(got["mean_above"] - expected) < 0.25, (det, lang, part, got["mean_above"], expected)
            assert got["mean_rate"] == pytest.approx(got["mean_above"] / cell[part]["texts"])
            assert got["lowest_above"] <= got["low_above"] <= got["mean_above"] <= got["high_above"] <= got["highest_above"]
            assert cell[part]["expected_above"] == pytest.approx(0.05 * cell[part]["texts"])
        assert cell["training_texts_above_in_the_frozen_division"] == allowed


def _moved(scores, by):
    """The same scores, with the human TEST texts of the frozen division moved towards the AI side (by > 0) or away."""
    out = scores.copy()
    rows = (out["label"] == 0) & (out["split"] == "test")
    out.loc[rows, "binoculars_full"] -= 0.08 * by            # the Binoculars column has low = AI
    out.loc[rows, "fastdetect_full"] += by
    return out


def test_an_unlucky_division_is_seen_as_unlucky_and_a_lucky_one_as_lucky(scores):
    settings = {"n_divisions": 200, "first_seed": 1, "frozen_seed": 42}
    # a move of 4 is about three standard deviations of the invented human scores: with only 48 training texts a
    # smaller move can be hidden by one or two high training scores, which is the uncertainty this check is about
    unlucky, lucky = lc.check(_moved(scores, 4.0), settings), lc.check(_moved(scores, -4.0), settings)
    for det in lc.DETECTORS:
        for lang in ev.LANGUAGES:
            high = unlucky["by_detector_and_language"][det][lang]["test"]
            low = lucky["by_detector_and_language"][det][lang]["test"]
            assert high["frozen_division"]["above"] > high["other_divisions"]["high_above"], (det, lang)
            assert high["other_divisions"]["share_at_least_as_high_as_frozen"] < 0.05, (det, lang)
            assert low["other_divisions"]["share_at_least_as_high_as_frozen"] > 0.9, (det, lang)
        together = unlucky["three_languages_together"][det]["test"]["other_divisions"]
        assert together["divisions_at_least_as_high_as_frozen"] == 0 and together["share_at_least_as_high_as_frozen"] == 0.0


def test_three_languages_together_are_the_sum_of_the_three(result):
    for det in lc.DETECTORS:
        for part in lc.PARTS:
            cells = [result["by_detector_and_language"][det][lang][part] for lang in ev.LANGUAGES]
            together = result["three_languages_together"][det][part]
            assert together["texts"] == sum(c["texts"] for c in cells)
            assert together["frozen_division"]["above"] == sum(c["frozen_division"]["above"] for c in cells)
            assert together["other_divisions"]["mean_above"] == pytest.approx(sum(c["other_divisions"]["mean_above"] for c in cells))
            share = together["other_divisions"]["share_at_least_as_high_as_frozen"]
            assert share == together["other_divisions"]["divisions_at_least_as_high_as_frozen"] / result["n_divisions"]


def test_only_the_whole_text_scores_of_human_texts_are_read(scores, result):
    changed = scores.copy()
    ai = changed["label"] == 1
    changed.loc[ai, ["binoculars_full", "fastdetect_full"]] += 7.0                     # the AI texts
    changed[["binoculars_512", "fastdetect_512", "binoculars_100w", "fastdetect_100w", "binoculars_official_512"]] += 3.0    # other windows
    changed["n_words"] = 1
    assert lc.check(changed, SMALL) == result


def test_the_result_is_the_same_every_time_and_holds_numbers_and_names_only(scores, result):
    assert lc.check(scores.sample(frac=1.0, random_state=3).reset_index(drop=True), SMALL) == result        # the order of the lines does not matter
    text = json.dumps(ev.plain(result))
    for value in set(scores["text_id"]) | set(scores["pair_id"]):
        assert value not in text
    assert json.loads(text)["by_detector_and_language"].keys() == {"binoculars", "fastdetect"}
    parts = result["frozen_division_scores_of_human_texts"]["fastdetect"]["tr"]
    assert set(parts) == {"train", "val", "test"} and all(set(v) == {"median", "percentile_95"} for v in parts.values())


def test_a_scores_file_that_is_not_made_of_whole_pairs_is_refused(scores):
    first_human = scores.index[scores["label"] == 0][0]
    with pytest.raises(ValueError, match="exactly one human text"):
        lc.check(scores.drop(index=first_human), SMALL)
    broken = scores.copy()
    broken.loc[first_human, "fastdetect_full"] = np.nan
    with pytest.raises(ValueError, match="not a finite number"):
        lc.check(broken, SMALL)


def test_the_lines_for_reading_show_every_cell(result):
    lines = lc.as_lines(result)
    text = "\n".join(lines)
    assert text.count("TEST part") == 1 and text.count("VALIDATION part") == 1
    assert sum("Binoculars" in ln for ln in lines) == 8 and sum("Fast-DetectGPT" in ln for ln in lines) == 8      # 3 languages + all three, twice
    cell = result["by_detector_and_language"]["binoculars"]["tr"]["test"]
    assert f"{cell['frozen_division']['above']} of {cell['texts']}" in text and "of 60 (" in text


def test_the_code_that_made_the_results_of_21_nov_is_untouched():
    """The six files whose checksums stand in the results files of 21 Nov 2026 (validation and test). The check of the
    5% line is a new file beside them; whoever changes one of the six changes the code behind the thesis numbers."""
    as_run = {"evaluation.py": "d0d18d0612c60d9ce2aaa8615648be9693993301255c2711cf494d3c3a7590eb",
              "stylometry.py": "ba07d450b9b0804618a1bb0e3690f2c79baf12187f84d0fda6d86d6e24955461",
              "evalkit.py": "f0a572eb43cb8547c5d81286270a9578e4807c043f585121fffce3b25ffb5b6a",
              "detectors.py": "c9d01d57899e304f084ab240b7447f77e37a52f761cc190a939fb31617d067c3",
              "cue_scan.py": "7ec10980994b8f9e39769b497da6b7e9db68f8a7362003eae962070dd4e6a675",
              "textprep.py": "32dd2852290cb00a4b5f5685d2fc07f2e4a59f6912716da3081ccd9c067ec8b5"}
    for name, wanted in as_run.items():
        with open(os.path.join(SRC, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == wanted, name

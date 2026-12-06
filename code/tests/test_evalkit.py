"""Unit tests for evalkit: each test checks a property we rely on in the thesis."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evalkit as ek  # noqa: E402


def test_auroc_extremes():
    y = np.array([0, 0, 1, 1])
    assert ek.auroc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert ek.auroc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_rates_counts_by_hand():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.6, 0.7, 0.3, 0.8, 0.9, 0.95])
    r = ek.rates(y, s, threshold=0.5)
    assert (r["tp"], r["tn"], r["fp"], r["fn"]) == (3, 2, 2, 1)
    assert r["fpr"] == 0.5 and r["fnr"] == 0.25


def test_threshold_at_fpr_respects_target():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    s = np.r_[rng.normal(0, 1, 1000), rng.normal(2, 1, 1000)]
    for target in (0.01, 0.05, 0.10):
        thr = ek.threshold_at_fpr(y, s, target)
        fpr = ek.rates(y, s, thr)["fpr"]
        assert fpr <= target + 1e-12          # never above the target ...
        assert fpr >= target - 0.002          # ... and as close to it as the data allow


def test_threshold_at_fpr_zero_flags_no_human():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.5, 0.9, 0.95, 0.4])
    thr = ek.threshold_at_fpr(y, s, target_fpr=0.0)
    assert ek.rates(y, s, thr)["fp"] == 0


def test_threshold_at_fpr_handles_tied_scores():
    # Classifier probabilities often tie (e.g. many texts at exactly 1.0).
    y = np.zeros(10, dtype=int)
    s = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 1.0, 1.0, 1.0])
    # Target 20% = 2 humans allowed, but 4 share the top score -> must flag none of them.
    thr = ek.threshold_at_fpr(y, s, target_fpr=0.20)
    assert ek.rates(y, s, thr)["fpr"] <= 0.20
    # Target 40% = 4 allowed -> the tied block may be flagged, nothing more.
    thr = ek.threshold_at_fpr(y, s, target_fpr=0.40)
    assert ek.rates(y, s, thr)["fp"] == 4


def test_youden_threshold_separable_case():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    r = ek.rates(y, s, ek.threshold_youden(y, s))
    assert r["fpr"] == 0 and r["fnr"] == 0


def test_ece_zero_for_perfect_probabilities_and_known_value():
    # 10 texts predicted 0.8 of which 8 are AI; 10 predicted 0.2 of which 2 are AI.
    p = np.r_[np.full(10, 0.8), np.full(10, 0.2)]
    y = np.r_[np.ones(8), np.zeros(2), np.ones(2), np.zeros(8)]
    assert ek.ece(y, p, n_bins=2) == pytest.approx(0.0, abs=1e-12)
    # Same labels, but the detector claims 0.99 / 0.01 -> off by 0.19 in each bin.
    p2 = np.r_[np.full(10, 0.99), np.full(10, 0.01)]
    assert ek.ece(y, p2, n_bins=2) == pytest.approx(0.19, abs=1e-12)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibrator_is_monotone_and_calibrated_on_fresh_data(method):
    rng = np.random.default_rng(0)

    def draw(n):
        y = rng.integers(0, 2, n)
        return y, rng.normal(2.0 * y, 1.0)

    y_fit, s_fit = draw(4000)
    y_new, s_new = draw(4000)
    cal = ek.ScoreCalibrator(method).fit(s_fit, y_fit)
    grid = np.linspace(-4, 6, 200)
    assert np.all(np.diff(cal.predict(grid)) >= -1e-12)   # higher score -> higher P(AI)
    assert ek.ece(y_new, cal.predict(s_new)) < 0.03        # calibrated out of sample


def test_bootstrap_ci_contains_estimate_and_is_reproducible():
    rng = np.random.default_rng(3)
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    s = np.r_[rng.normal(0, 1, 200), rng.normal(1.5, 1, 200)]
    est, lo, hi = ek.bootstrap_ci(ek.auroc, y, s, n_boot=500, strata=y, seed=7)
    assert lo < est < hi and 0.02 < hi - lo < 0.15
    assert ek.bootstrap_ci(ek.auroc, y, s, n_boot=500, strata=y, seed=7) == (est, lo, hi)


def test_paired_bootstrap_detects_a_better_detector():
    rng = np.random.default_rng(5)
    y = np.r_[np.zeros(300), np.ones(300)].astype(int)
    good = np.r_[rng.normal(0, 1, 300), rng.normal(2.5, 1, 300)]
    poor = np.r_[rng.normal(0, 1, 300), rng.normal(1.0, 1, 300)]
    diff, lo, hi = ek.paired_bootstrap_diff(ek.auroc, y, good, poor, n_boot=500)
    assert diff > 0 and lo > 0                              # CI excludes zero
    d0, lo0, hi0 = ek.paired_bootstrap_diff(ek.auroc, y, good, good, n_boot=200)
    assert d0 == 0 and lo0 == 0 and hi0 == 0                # identical detectors -> no difference


def test_per_language_report_shared_vs_language_specific_thresholds():
    df = pd.DataFrame({
        "language": ["en"] * 4 + ["tr"] * 4,
        "label": [0, 0, 1, 1] * 2,
        "score": [0.0, 0.1, 0.9, 1.0, 0.5, 0.6, 1.4, 1.5],   # tr = en shifted by +0.5
    })
    shared = ek.per_language_report(df, "score", threshold=0.45).set_index("language")
    assert shared.loc["en", "fpr"] == 0.0 and shared.loc["tr", "fpr"] == 1.0
    assert shared.loc["en", "auroc"] == shared.loc["tr", "auroc"] == 1.0   # ranking is identical
    own = ek.per_language_report(df, "score", threshold={"en": 0.45, "tr": 0.95}).set_index("language")
    assert own.loc["tr", "fpr"] == 0.0

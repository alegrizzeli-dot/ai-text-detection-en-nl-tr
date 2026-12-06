"""Evaluation toolkit for the cross-language AI-text detection thesis.

Conventions used everywhere in this project
-------------------------------------------
* ``y``      : true label, 1 = AI-generated, 0 = human-written.
* ``score``  : detector output where HIGHER means "more likely AI-generated".
               Binoculars is the exception in its original form (LOWER = AI),
               so its scores are multiplied by -1 before they reach this module.
* threshold  : a text is flagged as AI when ``score >= threshold``.
* A *false positive* is a human-written text flagged as AI. This is the error
  the thesis cares most about (a student or journalist wrongly accused).

Everything here works on plain NumPy arrays, so the same functions serve the
zero-shot detectors (raw scores) and the stylometric classifier (probabilities).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

# --------------------------------------------------------------------------
# 1. Ranking quality (threshold-free)
# --------------------------------------------------------------------------


def auroc(y, score) -> float:
    """Area under the ROC curve: P(random AI text scores above random human text)."""
    return float(roc_auc_score(y, score))


# --------------------------------------------------------------------------
# 2. Choosing a decision threshold (always on VALIDATION data, never on test)
# --------------------------------------------------------------------------


def threshold_youden(y, score) -> float:
    """Threshold that maximises Youden's J = TPR - FPR (balanced operating point)."""
    fpr, tpr, thr = roc_curve(y, score)
    return float(thr[np.argmax(tpr - fpr)])


def threshold_at_fpr(y, score, target_fpr: float = 0.05) -> float:
    """Lowest threshold whose false-positive rate on the given data is <= target_fpr.

    Only the human-written texts (y == 0) matter: the threshold is placed just
    above the (1 - target_fpr) quantile of their scores.
    """
    human = np.sort(np.asarray(score, dtype=float)[np.asarray(y) == 0])
    n_allowed = int(np.floor(target_fpr * len(human) + 1e-9))  # humans we may flag
    candidates = np.unique(human)                             # ascending
    # number of human texts flagged if the threshold sits at each candidate
    n_flagged = len(human) - np.searchsorted(human, candidates, side="left")
    ok = candidates[n_flagged <= n_allowed]
    if len(ok) == 0:  # even the top score is shared by too many humans: flag none
        return float(np.nextafter(human[-1], np.inf))
    return float(ok[0])  # smallest threshold that keeps FPR within the target


# --------------------------------------------------------------------------
# 3. Error rates at one operating point
# --------------------------------------------------------------------------


def rates(y, score, threshold: float) -> dict:
    """Confusion-matrix rates when flagging ``score >= threshold`` as AI."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return {
        "n": len(y), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "fpr": fp / max(fp + tn, 1),          # humans wrongly flagged
        "fnr": fn / max(fn + tp, 1),          # AI texts missed
        "accuracy": (tp + tn) / max(len(y), 1),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


# --------------------------------------------------------------------------
# 4. Calibration: do the scores MEAN the same thing in every language?
# --------------------------------------------------------------------------


class ScoreCalibrator:
    """Maps a raw detector score to P(AI | score), fitted on validation data.

    method="platt"    : logistic regression on the score (2 parameters; stable
                        with a few hundred validation texts). Default.
    method="isotonic" : free-form monotone step function (more flexible, needs
                        more data). Used as a sensitivity check.
    """

    def __init__(self, method: str = "platt"):
        if method not in {"platt", "isotonic"}:
            raise ValueError("method must be 'platt' or 'isotonic'")
        self.method = method
        self._model = None

    def fit(self, score, y) -> "ScoreCalibrator":
        s = np.asarray(score, dtype=float)
        y = np.asarray(y).astype(int)
        if self.method == "platt":
            # C is large on purpose: we want a plain (unregularised) logistic fit.
            self._model = LogisticRegression(C=1e6, max_iter=1000).fit(s.reshape(-1, 1), y)
        else:
            self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, y)
        return self

    def predict(self, score) -> np.ndarray:
        s = np.asarray(score, dtype=float)
        if self.method == "platt":
            return self._model.predict_proba(s.reshape(-1, 1))[:, 1]
        return self._model.predict(s)


def reliability_table(y, prob, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """Data behind a reliability curve.

    Texts are grouped into bins by predicted probability. For a calibrated
    detector, the share of AI texts in a bin (``frac_ai``) equals the mean
    predicted probability in that bin (``mean_prob``).
    strategy="quantile" gives equal-sized bins (robust when probabilities pile
    up near 0 and 1); "uniform" gives equal-width bins.
    """
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    elif strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        raise ValueError("strategy must be 'quantile' or 'uniform'")
    if len(edges) < 2:  # all predictions identical
        edges = np.array([p.min(), p.max() + 1e-12])
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "n": int(m.sum()), "mean_prob": float(p[m].mean()),
                         "frac_ai": float(y[m].mean())})
    return pd.DataFrame(rows)


def ece(y, prob, n_bins: int = 10, strategy: str = "quantile") -> float:
    """Expected calibration error: bin-size-weighted mean |frac_ai - mean_prob|.

    0 = perfectly calibrated. An ECE of 0.10 means predicted probabilities are
    off by ten percentage points on average.
    """
    t = reliability_table(y, prob, n_bins, strategy)
    return float((t["n"] * (t["frac_ai"] - t["mean_prob"]).abs()).sum() / t["n"].sum())


def brier(y, prob) -> float:
    """Mean squared error of the probabilities (lower is better)."""
    return float(np.mean((np.asarray(prob, dtype=float) - np.asarray(y)) ** 2))


def calibration_in_the_large(y, prob) -> float:
    """Mean predicted P(AI) minus the true share of AI texts.

    Positive = the detector systematically OVER-estimates AI probability for
    this group (the signature of a score distribution shifted towards "AI").
    """
    return float(np.mean(prob) - np.mean(y))


# --------------------------------------------------------------------------
# 5. Uncertainty: bootstrap confidence intervals on held-out predictions
# --------------------------------------------------------------------------


def bootstrap_ci(metric_fn, *arrays, n_boot: int = 2000, alpha: float = 0.05,
                 strata=None, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI for ``metric_fn(*arrays)``.

    Texts are resampled with replacement. If ``strata`` is given (e.g. the
    class label), resampling happens within each stratum so every replicate
    keeps the original class balance and a metric such as AUROC is always
    defined. Returns (point_estimate, lower, upper).
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    groups = [np.arange(n)] if strata is None else [
        np.flatnonzero(np.asarray(strata) == g) for g in np.unique(strata)]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        stats[b] = metric_fn(*[a[idx] for a in arrays])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(metric_fn(*arrays)), float(lo), float(hi)


def paired_bootstrap_diff(metric_fn, y, score_a, score_b, n_boot: int = 2000,
                          alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """CI for metric(A) - metric(B) when both detectors scored the SAME texts.

    Resampling the same texts for both detectors removes the shared "this test
    set happened to be easy/hard" noise, so differences are estimated more
    precisely than by comparing two separate intervals.
    """
    y, a, b = np.asarray(y), np.asarray(score_a), np.asarray(score_b)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs[i] = metric_fn(y[idx], a[idx]) - metric_fn(y[idx], b[idx])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(metric_fn(y, a) - metric_fn(y, b)), float(lo), float(hi)


# --------------------------------------------------------------------------
# 6. Per-language report (the core table for RQ1a / RQ1b)
# --------------------------------------------------------------------------


def per_language_report(df: pd.DataFrame, score_col: str, threshold,
                        prob_col: str | None = None, lang_col: str = "language",
                        y_col: str = "label") -> pd.DataFrame:
    """One row per language: AUROC, error rates at the threshold, calibration.

    ``threshold`` is either one number (shared across languages) or a dict
    {language: threshold} (language-specific thresholds).
    """
    rows = []
    for lang, d in df.groupby(lang_col, sort=False):
        thr = threshold[lang] if isinstance(threshold, dict) else threshold
        r = rates(d[y_col], d[score_col], thr)
        row = {"language": lang, "n": r["n"], "auroc": auroc(d[y_col], d[score_col]),
               "threshold": thr, "fpr": r["fpr"], "fnr": r["fnr"], "macro_f1": r["macro_f1"]}
        if prob_col is not None:
            row["ece"] = ece(d[y_col], d[prob_col])
            row["brier"] = brier(d[y_col], d[prob_col])
            row["calib_in_large"] = calibration_in_the_large(d[y_col], d[prob_col])
        rows.append(row)
    return pd.DataFrame(rows)

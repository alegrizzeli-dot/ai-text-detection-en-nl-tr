"""How the results of the thesis are computed: the evaluation plan as code. Alexandros confirmed the plan (its
nine choices, decision D25) on 21 Nov 2026 at 15:31.

Everything this module returns is numbers: no text, no token.

Conventions (those of evalkit)
    label     1 = AI text, 0 = human text
    score     every score column that reaches this module is turned so that HIGHER means "more like AI"
    line      a text is called AI when its score is at least the threshold
    pair      one human text and the AI text written from its headline; the two are always in the same part
    part      "train", "val" or "test"

The three parts have three jobs (choice 1 of the plan):
    train     everything that is fitted: thresholds and probability maps (prepare)
    val       a first honest look (evaluate with part="val")
    test      the final numbers, once (evaluate with part="test" and open_test=True)

Every choice of the plan is a named entry of PLAN, so that a decision changes one line.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import special, stats

import detectors as D
import evalkit as ek

MODULE_VERSION = "2026-11-21b"
LANGUAGES = ("en", "nl", "tr")
REFERENCE = "en"                     # the language on which "one line for all" and "one map for all" are fitted
DETECTORS = ("binoculars", "fastdetect", "stylometric")

PLAN = {
    "target_false_positive_rate": 0.05,      # choice 3
    "calibration_bins": 10,                  # choice 4: groups of equal size
    "calibration_chance_draws": 500,         # choice 4: how often labels are drawn to see what chance alone gives
    "n_resamples": 2000,                     # choice 6
    "interval": 0.95,
    "seed": 20261121,
    "n_other_splits": 20,                    # choice 6, robustness check
    "split_fractions": (("train", 0.4), ("val", 0.2), ("test", 0.4)),
    "fastdetect_lowered_by": 0.08,           # choice 5: the largest gap to the official float16 way (check B)
    "length_bands": ((100, 149), (150, 199), (200, 250)),      # choice 8, words
    "properties_for_correlation": ("n_words", "words_per_sentence"),      # choice 8 (optional), where the table has them
}
LINES = ("as_shipped", "english_5", "own_5", "best_f1")
MAPS = ("english_map", "own_map")
WINDOWS = {"binoculars": ("binoculars", "binoculars_512", "binoculars_100w"),
           "fastdetect": ("fastdetect", "fastdetect_512", "fastdetect_100w")}


# ---------------------------------------------------------------------------------------------------
# 1. From the scores file to columns where higher means "more like AI"
# ---------------------------------------------------------------------------------------------------

def oriented(scores: pd.DataFrame) -> pd.DataFrame:
    """The columns of the scores file that the evaluation uses. Binoculars is turned round (its low values mean AI);
    the official Binoculars value stays as it is, because the published thresholds are applied to it as published."""
    out = scores[["text_id"]].copy()
    for window, suffix in (("full", ""), ("512", "_512"), ("100w", "_100w")):
        out["binoculars" + suffix] = -scores[f"binoculars_{window}"].astype(float)
        out["fastdetect" + suffix] = scores[f"fastdetect_{window}"].astype(float)
    out["binoculars_official_512"] = scores["binoculars_official_512"].astype(float)
    return out


# ---------------------------------------------------------------------------------------------------
# 2. Measures on a set of human scores and a set of AI scores
# ---------------------------------------------------------------------------------------------------

def auroc_ha(h, a) -> float:
    """The chance that a random AI text has a higher score than a random human text (ties count half)."""
    ranks = stats.rankdata(np.concatenate([h, a]))
    return float((ranks[len(h):].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(h)))


def macro_f1(tp, fp, tn, fn):
    """F1 of the AI class and F1 of the human class, averaged. Works on numbers and on arrays."""
    f_ai = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f_human = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return (f_ai + f_human) / 2


def best_f1_threshold(h, a) -> float:
    """The threshold with the best macro-F1 on these texts. Candidates lie halfway between neighbouring scores;
    among equally good ones the highest is taken (fewer human texts called AI)."""
    h, a = np.sort(np.asarray(h, dtype=float)), np.sort(np.asarray(a, dtype=float))
    values = np.unique(np.concatenate([h, a]))
    candidates = np.concatenate([[values[0] - 1.0], (values[:-1] + values[1:]) / 2, [values[-1] + 1.0]])
    fp = len(h) - np.searchsorted(h, candidates, side="left")
    tp = len(a) - np.searchsorted(a, candidates, side="left")
    f1 = macro_f1(tp, fp, len(h) - fp, len(a) - tp)
    return float(candidates[np.flatnonzero(f1 >= f1.max() - 1e-12)[-1]])


def threshold_for_rate(h, target: float) -> float:
    """The lowest threshold that calls at most the target share of these human texts AI."""
    h = np.asarray(h, dtype=float)
    return ek.threshold_at_fpr(np.zeros(len(h), dtype=int), h, target)


def ece_fast(y, p, n_bins: int = 10) -> float:
    """Expected calibration error with groups of equal size; the same number as evalkit.ece, without a table."""
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([p.min(), p.max() + 1e-12])
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n = np.bincount(idx, minlength=len(edges) - 1)
    gap = np.abs(np.bincount(idx, weights=y, minlength=len(edges) - 1) - np.bincount(idx, weights=p, minlength=len(edges) - 1))
    return float(gap.sum() / n.sum())


def brier_ha(h, a) -> float:
    """Brier score: the mean squared distance between the probability and what the text is (0 human, 1 AI)."""
    h, a = np.asarray(h, dtype=float), np.asarray(a, dtype=float)
    return float((np.square(h).sum() + np.square(1.0 - a).sum()) / (len(h) + len(a)))


def spearman(x, y) -> float:
    """Rank correlation of two columns (ties share a rank); 0 where one of the two does not vary."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def ece_if_calibrated(p, n_bins: int = 10, n_sim: int = 500, seed: int = 0) -> dict:
    """What the calibration error would be if these probabilities were exactly right.

    The error is never zero on a finite number of texts: even a perfect detector shows some, by chance, and the
    fewer the texts the more. Here every text gets a label drawn with its own probability, the error is computed,
    and this is repeated; the mean and the 95th percentile say what chance alone produces. An error near this value
    is no sign of miscalibration."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    values = np.array([ece_fast((rng.random(len(p)) < p).astype(float), p, n_bins) for _ in range(n_sim)])
    return {"mean": float(values.mean()), "p95": float(np.quantile(values, 0.95))}


# ---------------------------------------------------------------------------------------------------
# 3. Intervals: pairs are drawn again with replacement (choice 6)
# ---------------------------------------------------------------------------------------------------

def draws(strata, n: int, seed: int) -> np.ndarray:
    """n new samples of the pairs, as positions; inside each stratum (the generator of the pair) as many pairs are
    drawn as it has, so every sample keeps the balance between the generators."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == g) for g in sorted(set(strata.tolist()))]
    return np.concatenate([rng.choice(g, size=(n, len(g)), replace=True) for g in groups], axis=1)


def interval(estimate: float, replicates, level: float = 0.95) -> dict:
    lo, hi = np.quantile(np.asarray(replicates, dtype=float), [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"estimate": float(estimate), "low": float(lo), "high": float(hi)}


class Cell:
    """The pairs of one language in one part, human and AI side by side, with their resamples."""

    def __init__(self, df: pd.DataFrame, language: str, part: str, plan: dict, generator: str | None = None):
        sub = df[(df["language"] == language) & (df["split"] == part)]
        if generator is not None:
            sub = sub[sub["pair_generator"] == generator]
        self.h = sub[sub["label"] == 0].sort_values("pair_id").reset_index(drop=True)
        self.a = sub[sub["label"] == 1].sort_values("pair_id").reset_index(drop=True)
        if list(self.h["pair_id"]) != list(self.a["pair_id"]) or self.h["pair_id"].duplicated().any():
            raise ValueError(f"{language} {part}: the human and the AI texts do not form pairs")
        if len(self.h) == 0:
            raise ValueError(f"{language} {part}: no pairs")
        self.language, self.part, self.level = language, part, plan["interval"]
        # a seed of its own per language: two languages are compared on separate draws
        seed = plan["seed"] + 1000 * LANGUAGES.index(language) + (0 if generator is None else 1 + sorted(set(df["pair_generator"])).index(generator))
        self.idx = draws(self.h["pair_generator"].to_numpy(), plan["n_resamples"], seed)

    def __len__(self):
        return len(self.h)

    def arrays(self, column: str):
        return self.h[column].to_numpy(), self.a[column].to_numpy()

    def stat(self, fn, *columns):
        """fn(h, a) on the pairs and on every resample; with two columns fn(h1, a1, h2, a2): the same pairs for both."""
        arrays = [x for c in columns for x in self.arrays(c)]
        estimate = fn(*arrays)
        return estimate, np.array([fn(*[x[i] for x in arrays]) for i in self.idx])

    def rates(self, flag_column: str) -> dict:
        """Share of human texts called AI, share of AI texts found, macro-F1, on the pairs and on every resample."""
        fh, fa = (x.astype(bool) for x in self.arrays(flag_column))
        n = len(fh)

        def pack(fp, tp):
            return {"fpr": fp / n, "tpr": tp / n, "macro_f1": macro_f1(tp, fp, n - fp, n - tp)}
        return pack(fh.sum(), fa.sum()), pack(fh[self.idx].sum(axis=1), fa[self.idx].sum(axis=1)), \
            {"tp": int(fa.sum()), "fp": int(fh.sum()), "tn": int(n - fh.sum()), "fn": int(n - fa.sum())}


# ---------------------------------------------------------------------------------------------------
# 4. Fitting on the training part: lines and probability maps (choices 1, 3, 4, 5)
# ---------------------------------------------------------------------------------------------------

def prepare(df: pd.DataFrame, detectors=DETECTORS, plan: dict = PLAN, fit_part: str = "train"):
    """Adds to every text: for each detector and line whether the text is called AI (column "detector@line"), and
    for each detector and map its probability (column "detector~map"). Thresholds and maps come from the training
    part alone. Returns the table and a record of what was fitted."""
    df = df.copy()
    train = df[df["split"] == fit_part]
    target, fitted = plan["target_false_positive_rate"], {}
    for det in detectors:
        if det not in df.columns:
            raise KeyError(f"no score column '{det}'")
        record = {"thresholds": {"english_5": None, "own_5": {}, "best_f1": {}}, "maps": {"english_map": None, "own_map": {}}}
        for name in ("english_5", "own_5", "best_f1"):
            df[f"{det}@{name}"] = False
        for name in MAPS:
            df[f"{det}~{name}"] = np.nan
        reference = train[train["language"] == REFERENCE]
        t_en = threshold_for_rate(reference.loc[reference["label"] == 0, det], target)
        record["thresholds"]["english_5"] = t_en
        df[f"{det}@english_5"] = df[det] >= t_en
        cal = _platt(reference[det], reference["label"], f"{det}, English")
        record["maps"]["english_map"] = _platt_record(cal)
        df[f"{det}~english_map"] = cal.predict(df[det])
        for lang in LANGUAGES:
            tl, rows = train[train["language"] == lang], df["language"] == lang
            if len(tl) == 0:
                continue
            h, a = tl.loc[tl["label"] == 0, det], tl.loc[tl["label"] == 1, det]
            t_own, t_f1 = threshold_for_rate(h, target), best_f1_threshold(h, a)
            record["thresholds"]["own_5"][lang], record["thresholds"]["best_f1"][lang] = t_own, t_f1
            df.loc[rows, f"{det}@own_5"] = df.loc[rows, det] >= t_own
            df.loc[rows, f"{det}@best_f1"] = df.loc[rows, det] >= t_f1
            cal = _platt(tl[det], tl["label"], f"{det}, {lang}")
            record["maps"]["own_map"][lang] = _platt_record(cal)
            df.loc[rows, f"{det}~own_map"] = cal.predict(df.loc[rows, det])
        fitted[det] = record
    if "binoculars" in detectors:            # choice 5: the published thresholds go with the officially rounded value
        official = df["binoculars_official_512"]
        df["binoculars@as_shipped"] = official < D.BINOCULARS_THRESHOLD_F1
        df["binoculars@as_shipped_low_fpr"] = official < D.BINOCULARS_THRESHOLD_LOW_FPR
        fitted["binoculars"]["thresholds"]["as_shipped"] = {"called AI below": D.BINOCULARS_THRESHOLD_F1, "on": "official value, first 512 tokens"}
        fitted["binoculars"]["thresholds"]["as_shipped_low_fpr"] = {"called AI below": D.BINOCULARS_THRESHOLD_LOW_FPR, "on": "official value, first 512 tokens"}
    if "fastdetect" in detectors:            # the published probability, as published (two cut-offs)
        shift = plan["fastdetect_lowered_by"]
        df["fastdetect~as_is"] = D.fast_detect_probability(df["fastdetect"].to_numpy())
        df["fastdetect@as_shipped"] = df["fastdetect~as_is"] >= 0.5
        df["fastdetect@as_shipped_lowered"] = D.fast_detect_probability(df["fastdetect"].to_numpy() - shift) >= 0.5
        fitted["fastdetect"]["thresholds"]["as_shipped"] = {"called AI when": "published probability at least 0.5", "on": "whole text"}
    if "stylometric" in detectors:           # no published line: its own probability of 0.5
        df["stylometric~as_is"] = df["stylometric"]
        df["stylometric@as_shipped"] = df["stylometric"] >= 0.5
        fitted["stylometric"]["thresholds"]["as_shipped"] = {"called AI when": "its own probability at least 0.5"}
    return df, fitted


class PlattMap:
    """A logistic curve from score to probability: p = 1 / (1 + exp(-(slope * score + intercept)))."""

    def __init__(self, slope: float, intercept: float):
        self.slope, self.intercept = float(slope), float(intercept)

    def predict(self, score) -> np.ndarray:
        return special.expit(self.slope * np.asarray(score, dtype=float) + self.intercept)


def _platt(score, label, what: str) -> PlattMap:
    """Fits a Platt map. The score is brought to mean 0 and spread 1 for the fitting only (the scores of the
    detectors live on very different scales, and the fit is steadier that way); slope and intercept are given back
    on the scale of the score itself, so the map is the same curve. A check makes sure the fit has arrived: at the
    best fit the mean probability on the fitting texts equals their share of AI texts."""
    s, y = np.asarray(score, dtype=float), np.asarray(label, dtype=float)
    mean, spread = s.mean(), s.std()
    if not spread > 0:
        raise RuntimeError(f"The scores for {what} are all the same: no probability map can be fitted.")
    model = ek.ScoreCalibrator("platt").fit((s - mean) / spread, y)._model
    a, b = float(model.coef_[0][0]), float(model.intercept_[0])
    cal = PlattMap(a / spread, b - a * mean / spread)
    gap = float(cal.predict(s).mean() - y.mean())
    if abs(gap) > 0.002:
        raise RuntimeError(f"The probability map for {what} did not settle (mean probability minus share of AI texts: {gap:+.4f}).")
    return cal


def _platt_record(cal: PlattMap) -> dict:
    return {"slope": cal.slope, "intercept": cal.intercept}


# ---------------------------------------------------------------------------------------------------
# 5. The results of one part
# ---------------------------------------------------------------------------------------------------

def evaluate(df: pd.DataFrame, part: str, detectors=DETECTORS, plan: dict = PLAN, open_test: bool = False) -> dict:
    """Every number of the plan for one part of a prepared table (see prepare)."""
    if part == "test" and not open_test:
        raise PermissionError("The test part is closed. It is opened once, after the validation results have been looked at.")
    if part == "train":
        raise ValueError("The training part is where thresholds and maps are fitted; results on it would flatter.")
    languages = [lang for lang in LANGUAGES if ((df["language"] == lang) & (df["split"] == part)).any()]
    cells = {lang: Cell(df, lang, part, plan) for lang in languages}
    level, bins = plan["interval"], plan["calibration_bins"]
    out = {"part": part, "pairs": {lang: len(c) for lang, c in cells.items()},
           "auroc": {}, "auroc_difference_between_detectors": {}, "lines": {}, "calibration": {},
           "calibration_english_map_minus_own_map": {},
           "difference_to_english": {}, "per_generator": {}, "windows": {}, "distributions": {}, "errors": {},
           "largest_difference_in_false_positive_rate": {}, "fastdetect_lowered": {}, "correlation_within_class": {}}
    reps = defaultdict(dict)                 # (detector, measure) -> language -> (estimate, resamples)

    for det in detectors:
        # choice 2: ranking quality
        out["auroc"][det] = {}
        for lang, cell in cells.items():
            reps[(det, "auroc")][lang] = cell.stat(auroc_ha, det)
            out["auroc"][det][lang] = interval(*reps[(det, "auroc")][lang], level)
        # choices 3 and 5: the lines
        out["lines"][det] = {}
        lines = [l for l in LINES + ("as_shipped_low_fpr",) if f"{det}@{l}" in df.columns]
        for line in lines:
            out["lines"][det][line] = {}
            for lang, cell in cells.items():
                est, rep, counts = cell.rates(f"{det}@{line}")
                out["lines"][det][line][lang] = {m: interval(est[m], rep[m], level) for m in est} | counts
                if line == "english_5":
                    reps[(det, "fpr_english_5")][lang] = (est["fpr"], rep["fpr"])
        # choice 4: calibration
        out["calibration"][det] = {}
        for name in [m for m in MAPS + ("as_is",) if f"{det}~{m}" in df.columns]:
            out["calibration"][det][name] = {}
            for lang, cell in cells.items():
                ph, pa = cell.arrays(f"{det}~{name}")
                y, p = np.r_[np.zeros(len(ph)), np.ones(len(pa))], np.r_[ph, pa]
                est, rep = cell.stat(lambda h, a: ece_fast(np.r_[np.zeros(len(h)), np.ones(len(a))], np.r_[h, a], bins), f"{det}~{name}")
                if name == "english_map":
                    reps[(det, "ece_english_map")][lang] = (est, rep)
                table = ek.reliability_table(y, p, bins)
                out["calibration"][det][name][lang] = {
                    "ece": interval(est, rep, level),
                    "ece_if_perfectly_calibrated": ece_if_calibrated(p, bins, plan["calibration_chance_draws"], plan["seed"]),
                    "brier": interval(*cell.stat(brier_ha, f"{det}~{name}"), level),
                    "mean_probability_minus_share_of_ai": ek.calibration_in_the_large(y, p),
                    "reliability": [{"n": int(r.n), "mean_probability": float(r.mean_prob), "share_of_ai": float(r.frac_ai)}
                                    for r in table.itertuples()]}
        # the two maps on the same texts: is the map fitted on English worse for this language than its own map?
        out["calibration_english_map_minus_own_map"][det] = {
            lang: interval(*cell.stat(lambda h1, a1, h2, a2: ece_fast(np.r_[np.zeros(len(h1)), np.ones(len(a1))], np.r_[h1, a1], bins)
                                      - ece_fast(np.r_[np.zeros(len(h2)), np.ones(len(a2))], np.r_[h2, a2], bins),
                                      f"{det}~english_map", f"{det}~own_map"), level)
            for lang, cell in cells.items()}
        # choice 2, RQ1c: each language against English, on separate draws
        out["difference_to_english"][det] = {}
        for measure in ("auroc", "fpr_english_5", "ece_english_map"):
            got = reps.get((det, measure), {})
            if REFERENCE not in got:
                continue
            e0, r0 = got[REFERENCE]
            block = {lang: interval(e - e0, r - r0, level) for lang, (e, r) in got.items() if lang != REFERENCE}
            if "nl" in got and "tr" in got:
                (en_, rn), (et, rt) = got["nl"], got["tr"]
                block["turkish_gap_minus_dutch_gap"] = interval(abs(et - e0) - abs(en_ - e0), np.abs(rt - r0) - np.abs(rn - r0), level)
            out["difference_to_english"][det][measure] = block
        # choice 2: per generator, with the human texts of the same pairs
        out["per_generator"][det] = {}
        for lang in languages:
            out["per_generator"][det][lang] = {}
            for gen in sorted(set(cells[lang].h["pair_generator"])):
                sub = Cell(df, lang, part, plan, generator=gen)
                out["per_generator"][det][lang][gen] = interval(*sub.stat(auroc_ha, det), level) | {"pairs": len(sub)}
        # choice 8: the largest difference in false-positive rate between two languages, at the line set on English
        got = reps.get((det, "fpr_english_5"), {})
        if len(got) > 1:
            est = np.array([got[lang][0] for lang in got])
            rep = np.vstack([got[lang][1] for lang in got])
            out["largest_difference_in_false_positive_rate"][det] = interval(est.max() - est.min(), rep.max(axis=0) - rep.min(axis=0), level)
        out["distributions"][det] = _distributions(df, part, det, languages)
        out["errors"][det] = _errors(df, part, det, languages, plan)
        # choice 8 (optional): among texts of one class, does the score follow a property of the text?
        out["correlation_within_class"][det] = {
            prop: {lang: {"human": interval(*cell.stat(lambda h1, a1, h2, a2: spearman(h1, h2), det, prop), level),
                          "ai": interval(*cell.stat(lambda h1, a1, h2, a2: spearman(a1, a2), det, prop), level)}
                   for lang, cell in cells.items()}
            for prop in plan["properties_for_correlation"] if prop in df.columns}

    # the same two detectors on the same pairs
    for lang, cell in cells.items():
        out["auroc_difference_between_detectors"][lang] = {}
        for i, first in enumerate(detectors):
            for second in detectors[i + 1:]:
                est, rep = cell.stat(lambda h1, a1, h2, a2: auroc_ha(h1, a1) - auroc_ha(h2, a2), first, second)
                out["auroc_difference_between_detectors"][lang][f"{first} minus {second}"] = interval(est, rep, level)
    # choice 8: the three windows
    for det, columns in WINDOWS.items():
        if det in detectors and all(c in df.columns for c in columns):
            out["windows"][det] = {c: {lang: interval(*cell.stat(auroc_ha, c), level) for lang, cell in cells.items()} for c in columns}
    # choice 5: the published line of Fast-DetectGPT with every score lowered
    if "fastdetect@as_shipped_lowered" in df.columns and "fastdetect" in detectors:
        for lang, cell in cells.items():
            est, rep, counts = cell.rates("fastdetect@as_shipped_lowered")
            out["fastdetect_lowered"][lang] = {m: interval(est[m], rep[m], level) for m in est} | counts
    return out


def _distributions(df, part, det, languages, bins: int = 30) -> dict:
    """What a figure of the scores needs: a histogram per language and class on a common scale, and quantiles."""
    sub = df[df["split"] == part]
    lo, hi = np.quantile(sub[det], [0.005, 0.995])
    edges = np.linspace(lo, hi, bins + 1)
    out = {"edges": [float(e) for e in edges], "by_language": {}}
    for lang in languages:
        out["by_language"][lang] = {}
        for label, name in ((0, "human"), (1, "ai")):
            x = sub.loc[(sub["language"] == lang) & (sub["label"] == label), det].to_numpy()
            out["by_language"][lang][name] = {
                "n": int(len(x)), "histogram": [int(c) for c in np.histogram(np.clip(x, lo, hi), edges)[0]],
                "quantiles": {str(q): float(np.quantile(x, q / 100)) for q in (5, 25, 50, 75, 95)}}
    return out


def _errors(df, part, det, languages, plan, line: str = "english_5") -> dict:
    """Confusion counts per language at the line set on English, and error rates by group (choice 8)."""
    sub = df[df["split"] == part]
    flag = sub[f"{det}@{line}"].astype(bool)

    def rates(mask):
        h, a = mask & (sub["label"] == 0), mask & (sub["label"] == 1)
        return {"human_texts": int(h.sum()), "false_positive_rate": float(flag[h].mean()) if h.any() else None,
                "ai_texts": int(a.sum()), "false_negative_rate": float((~flag[a]).mean()) if a.any() else None}
    out = {"line": line, "by_language": {}}
    for lang in languages:
        m = sub["language"] == lang
        h, a = m & (sub["label"] == 0), m & (sub["label"] == 1)
        block = {"confusion": {"human_called_human": int((~flag[h]).sum()), "human_called_ai": int(flag[h].sum()),
                               "ai_called_human": int((~flag[a]).sum()), "ai_called_ai": int(flag[a].sum())},
                 "by_generator_of_the_pair": {g: rates(m & (sub["pair_generator"] == g)) for g in sorted(set(sub.loc[m, "pair_generator"]))},
                 "by_length_in_words": {f"{lo}-{hi}": rates(m & sub["n_words"].between(lo, hi)) for lo, hi in plan["length_bands"]}}
        if "was_cut" in sub.columns:
            block["by_shortened"] = {("shortened" if cut else "not shortened"): rates(m & (sub["was_cut"].astype(bool) == cut)) for cut in (True, False)}
        out["by_language"][lang] = block
    return out


# ---------------------------------------------------------------------------------------------------
# 6. Robustness: the same recipe on other random divisions of the pairs (choice 6; Lecture 2)
# ---------------------------------------------------------------------------------------------------

def other_split(df: pd.DataFrame, seed: int, plan: dict = PLAN) -> pd.Series:
    """A new division of the pairs into train, val and test, made by the rule of the dataset build with another
    seed: pairs stay whole, and each language and generator keeps its shares."""
    pairs = df.drop_duplicates("pair_id")[["pair_id", "language", "pair_generator"]]
    fractions = dict(plan["split_fractions"])
    part_of = {}
    for (lang, gen), block in sorted(pairs.groupby(["language", "pair_generator"]), key=lambda kv: kv[0]):
        ids = sorted(block["pair_id"])
        random.Random(f"{seed}|{lang}|{gen}").shuffle(ids)
        n_train, n_val = round(fractions["train"] * len(ids)), round(fractions["val"] * len(ids))
        for k, pid in enumerate(ids):
            part_of[pid] = "train" if k < n_train else ("val" if k < n_train + n_val else "test")
    return df["pair_id"].map(part_of)


def corrected_t_test(differences, n_test: int, n_train: int) -> dict:
    """The corrected resampled t-test of Nadeau and Bengio: the differences of two detectors over m divisions are
    not independent, because the divisions overlap, so their variance is enlarged by n_test / n_train."""
    d = np.asarray(differences, dtype=float)
    m = len(d)
    variance = d.var(ddof=1) * (1.0 / m + n_test / n_train)
    if d.std(ddof=1) <= 1e-12 * max(1.0, abs(d.mean())):       # the same difference in every division: no test possible
        return {"mean_difference": float(d.mean()), "t": None, "p": None, "divisions": m}
    t = d.mean() / math.sqrt(variance)
    return {"mean_difference": float(d.mean()), "t": float(t), "p": float(2 * stats.t.sf(abs(t), m - 1)), "divisions": m}


def other_splits_check(df: pd.DataFrame, detectors=DETECTORS, plan: dict = PLAN, stylometric=None, open_test: bool = False) -> dict:
    """AUROC per detector and language on the test part of n other divisions, and the corrected t-test for every
    two detectors in every language, with Bonferroni correction over all tests.

    stylometric: a function (table with a new "split" column) -> probabilities for all its texts, fitted on the new
    training part; without it the stylometric detector is left out (its scores belong to the frozen split)."""
    if not open_test:
        raise PermissionError("This check uses every text, also those of the test part. It runs after the test part has been opened.")
    used = [d for d in detectors if d != "stylometric" or stylometric is not None]
    languages = [lang for lang in LANGUAGES if (df["language"] == lang).any()]
    values = {d: {lang: [] for lang in languages} for d in used}
    sizes = None
    for k in range(1, plan["n_other_splits"] + 1):
        new = df.copy()
        new["split"] = other_split(df, k, plan)
        if "stylometric" in used:
            new["stylometric"] = stylometric(new)
        test = new[new["split"] == "test"]
        sizes = sizes or {"test_pairs": int((test["label"] == 0).sum()), "train_pairs": int(((new["split"] == "train") & (new["label"] == 0)).sum())}
        for d in used:
            for lang in languages:
                t = test[test["language"] == lang]
                values[d][lang].append(auroc_ha(t.loc[t["label"] == 0, d].to_numpy(), t.loc[t["label"] == 1, d].to_numpy()))
    out = {"divisions": plan["n_other_splits"], **sizes,
           "auroc": {d: {lang: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "lowest": float(min(v)), "highest": float(max(v))}
                         for lang, v in by.items()} for d, by in values.items()}, "tests": {}}
    n_tests = len(languages) * len(used) * (len(used) - 1) // 2
    for lang in languages:
        out["tests"][lang] = {}
        for i, first in enumerate(used):
            for second in used[i + 1:]:
                diff = np.array(values[first][lang]) - np.array(values[second][lang])
                test = corrected_t_test(diff, sizes["test_pairs"], sizes["train_pairs"])
                test["p_bonferroni"] = None if test["p"] is None else min(1.0, test["p"] * n_tests)
                out["tests"][lang][f"{first} minus {second}"] = test
    out["number_of_tests"] = n_tests
    return out


# ---------------------------------------------------------------------------------------------------
# 7. Writing
# ---------------------------------------------------------------------------------------------------

def plain(obj, digits: int = 6):
    """Numbers and names only, in a form that JSON can hold."""
    if isinstance(obj, dict):
        return {str(k): plain(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [plain(v, digits) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(float(obj)) else round(float(obj), digits)
    return obj

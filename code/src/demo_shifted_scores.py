"""Simulation: why a detector can rank equally well in every language and still
be unfair to one of them (the point of the supervisor's comment on RQ1b).

No real data is used. We invent a detector whose scores separate human from AI
text equally well in English, Dutch and Turkish (same AUROC), but whose whole
score distribution sits higher for Dutch (slightly) and Turkish (clearly).
Then we apply exactly the analysis planned for the thesis.

Run:  python src/demo_shifted_scores.py
"""
import numpy as np
import pandas as pd

import evalkit as ek

SHIFT = {"en": 0.0, "nl": 0.3, "tr": 1.0}   # how far the scores are shifted per language
SEPARATION = 2.0                            # AI mean minus human mean (same everywhere)
N_PER_CLASS = 700                           # as in the thesis proposal
SPLIT = {"train": 0.4, "val": 0.2, "test": 0.4}


def simulate(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for lang, shift in SHIFT.items():
        for label in (0, 1):
            score = rng.normal(shift + SEPARATION * label, 1.0, N_PER_CLASS)
            split = rng.choice(list(SPLIT), size=N_PER_CLASS, p=list(SPLIT.values()))
            parts.append(pd.DataFrame({"language": lang, "label": label,
                                       "score": score, "split": split}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    df = simulate()
    val, test = df[df.split == "val"], df[df.split == "test"].copy()

    # (1) One shared threshold, chosen on pooled validation data for 5% FPR.
    shared_thr = ek.threshold_at_fpr(val.label, val.score, target_fpr=0.05)
    # (2) One threshold per language, same 5% FPR target.
    own_thr = {lang: ek.threshold_at_fpr(d.label, d.score, 0.05) for lang, d in val.groupby("language")}

    # (3) Score -> probability map fitted on pooled validation data ...
    pooled = ek.ScoreCalibrator("platt").fit(val.score, val.label)
    test["p_pooled"] = pooled.predict(test.score)
    # (4) ... versus one map per language.
    test["p_own"] = np.nan
    for lang, d in val.groupby("language"):
        m = test.language == lang
        test.loc[m, "p_own"] = ek.ScoreCalibrator("platt").fit(d.score, d.label).predict(test.loc[m, "score"])

    a = ek.per_language_report(test, "score", shared_thr, prob_col="p_pooled").set_index("language")
    b = ek.per_language_report(test, "score", own_thr, prob_col="p_own").set_index("language")
    # (0) What off-the-shelf detectors do: a threshold tuned on English only.
    e = ek.per_language_report(test, "score", own_thr["en"]).set_index("language")
    out = pd.DataFrame({
        "AUROC": a.auroc,
        "FPR English thr": e.fpr, "FNR English thr": e.fnr,
        "FPR shared thr": a.fpr, "FNR shared thr": a.fnr,
        "FPR own thr": b.fpr, "FNR own thr": b.fnr,
        "ECE pooled map": a.ece, "ECE own map": b.ece,
        "mean P(AI) - truth (pooled)": a.calib_in_large,
    })
    pd.set_option("display.width", 200)
    print(f"shared threshold = {shared_thr:.2f}; per-language thresholds = "
          + ", ".join(f"{k}: {v:.2f}" for k, v in own_thr.items()))
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()

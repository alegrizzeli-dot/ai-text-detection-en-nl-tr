"""A check made AFTER the test results were seen (decided on 21 Nov 2026 at 17:07, D27). It is not part of the
evaluation plan and changes no planned number.

The question
    A threshold ("line") that leaves 5% of the human TRAINING texts of a language on or above it left 6.4% to 10.0%
    of the human TEST texts on or above it (results file of 21 Nov, lines "own_5"). Is that what a random division
    of the pairs into training, validation and test part does by chance?

What is done
    The division rule of the dataset build is repeated with other seeds (evaluation.other_split, the function behind
    the 20 other divisions of the plan). In every division the line of a detector and a language is set on the human
    training texts of THAT division, by the rule of the evaluation (evaluation.threshold_for_rate), and the human
    texts of its validation part and of its test part that lie on or above the line are counted. The frozen division
    is the rule with seed 42; that seed is left out of the other divisions.

What is read
    The scores of the two zero-shot detectors on HUMAN texts. A score does not depend on the division, so nothing is
    computed again. The stylometric baseline is left out: its forest would have to be fitted again for every division.

What comes out
    Counts and rates only: no text, no id of a text, no id of a pair.
"""
import numpy as np
import pandas as pd

import evaluation as ev

MODULE_VERSION = "2026-11-21"
DETECTORS = ("binoculars", "fastdetect")          # the detectors whose scores do not depend on the division
PARTS = ("val", "test")                           # the parts on which texts above the line are counted
SETTINGS = {
    "n_divisions": 1000,                          # how many other divisions
    "first_seed": 1,                              # their seeds: whole numbers from here upwards ...
    "frozen_seed": 42,                            # ... without the seed of the frozen division
}


def seeds(settings: dict = SETTINGS) -> list:
    """The seeds of the other divisions: whole numbers from first_seed upwards, without the seed of the frozen one."""
    out, seed = [], int(settings["first_seed"])
    while len(out) < int(settings["n_divisions"]):
        if seed != settings["frozen_seed"]:
            out.append(seed)
        seed += 1
    return out


def human_texts(scores: pd.DataFrame) -> pd.DataFrame:
    """One line per human text: its pair, language, the generator of its pair, its part in the frozen division and the
    two scores, turned so that a higher score means "more like AI" (evaluation.oriented)."""
    table = scores[["text_id", "pair_id", "language", "label", "pair_generator", "split"]].merge(
        ev.oriented(scores)[["text_id", *DETECTORS]], on="text_id", validate="one_to_one")
    human = table[table["label"] == 0].reset_index(drop=True)
    if not human["pair_id"].is_unique or set(human["pair_id"]) != set(table["pair_id"]):
        raise ValueError("Every pair must hold exactly one human text; this scores file does not.")
    if not np.isfinite(human[list(DETECTORS)].to_numpy()).all():
        raise ValueError("A score of a human text is not a finite number.")
    return human.drop(columns=["text_id", "label"])


def counts(human: pd.DataFrame, part, target: float) -> dict:
    """{detector: {language: {"line", "texts": {part: n}, "above": {part: k}}}} for one division.

    part: for every line of the table "train", "val" or "test". The line is the lowest threshold that leaves at most
    the target share of the human training texts on or above it; a text counts as "above" when its score is on or
    above the line, as in the evaluation (score >= threshold means "called AI")."""
    part = np.asarray(part)
    out = {}
    for det in DETECTORS:
        out[det] = {}
        for lang in ev.LANGUAGES:
            rows = (human["language"] == lang).to_numpy()
            if not rows.any():
                continue
            score, where = human.loc[rows, det].to_numpy(), part[rows]
            line = ev.threshold_for_rate(score[where == "train"], target)
            out[det][lang] = {"line": float(line),
                              "texts": {p: int((where == p).sum()) for p in ("train",) + PARTS},
                              "above": {p: int((score[where == p] >= line).sum()) for p in ("train",) + PARTS}}
    return out


def _spread(values, frozen: int, of: int) -> dict:
    """Where the counts of the other divisions lie, and how many of them are at least as high as the frozen one."""
    v = np.asarray(values, dtype=float)
    at_least = int((v >= frozen).sum())
    return {"mean_above": float(v.mean()), "mean_rate": float(v.mean() / of),
            "low_above": float(np.quantile(v, 0.025)), "high_above": float(np.quantile(v, 0.975)),
            "low_rate": float(np.quantile(v, 0.025) / of), "high_rate": float(np.quantile(v, 0.975) / of),
            "lowest_above": int(v.min()), "highest_above": int(v.max()),
            "divisions_at_least_as_high_as_frozen": at_least, "share_at_least_as_high_as_frozen": at_least / len(v)}


def check(scores: pd.DataFrame, settings: dict = SETTINGS, plan: dict = ev.PLAN) -> dict:
    """The whole check on a scores file of the detector run. Returns numbers and names only."""
    human = human_texts(scores)
    target = plan["target_false_positive_rate"]
    frozen_part = human["split"].to_numpy()
    rule_gives_frozen = bool((ev.other_split(human, settings["frozen_seed"], plan).to_numpy() == frozen_part).all())
    frozen = counts(human, frozen_part, target)
    languages = list(frozen[DETECTORS[0]])
    used = seeds(settings)
    others = []
    for seed in used:
        new = ev.other_split(human, seed, plan).to_numpy()
        c = counts(human, new, target)
        for det in DETECTORS:
            for lang in languages:
                if c[det][lang]["texts"] != frozen[det][lang]["texts"]:
                    raise ValueError("Another division has parts of another size than the frozen one; the counts could not be compared.")
        others.append(c)

    out = {"target_false_positive_rate": target, "n_divisions": len(used), "first_seed": used[0], "last_seed": used[-1],
           "frozen_seed": settings["frozen_seed"], "the_frozen_seed_is_among_the_other_divisions": settings["frozen_seed"] in used,
           "the_rule_with_the_frozen_seed_gives_the_frozen_division": rule_gives_frozen,
           "human_texts": {lang: frozen[DETECTORS[0]][lang]["texts"] for lang in languages},
           "by_detector_and_language": {}, "three_languages_together": {}, "frozen_division_scores_of_human_texts": {}}
    for det in DETECTORS:
        out["by_detector_and_language"][det], out["three_languages_together"][det] = {}, {}
        out["frozen_division_scores_of_human_texts"][det] = {}
        for lang in languages:
            f = frozen[det][lang]
            cell = {"line_in_the_frozen_division": f["line"],
                    "training_texts_above_in_the_frozen_division": f["above"]["train"]}
            for p in PARTS:
                n = f["texts"][p]
                cell[p] = {"texts": n, "expected_above": target * n,
                           "frozen_division": {"above": f["above"][p], "rate": f["above"][p] / n},
                           "other_divisions": _spread([c[det][lang]["above"][p] for c in others], f["above"][p], n)}
            out["by_detector_and_language"][det][lang] = cell
            rows = (human["language"] == lang).to_numpy()
            score = human.loc[rows, det].to_numpy()
            out["frozen_division_scores_of_human_texts"][det][lang] = {
                p: {"median": float(np.median(score[frozen_part[rows] == p])),
                    "percentile_95": float(np.quantile(score[frozen_part[rows] == p], 0.95))} for p in ("train",) + PARTS}
        for p in PARTS:
            n = sum(frozen[det][lang]["texts"][p] for lang in languages)
            total_frozen = sum(frozen[det][lang]["above"][p] for lang in languages)
            totals = [sum(c[det][lang]["above"][p] for lang in languages) for c in others]
            out["three_languages_together"][det][p] = {"texts": n, "expected_above": target * n,
                                                       "frozen_division": {"above": total_frozen, "rate": total_frozen / n},
                                                       "other_divisions": _spread(totals, total_frozen, n)}
    return out


def as_lines(result: dict) -> list:
    """The result as lines of text for reading (the test part first, then the validation part)."""
    names = {"binoculars": "Binoculars", "fastdetect": "Fast-DetectGPT", "en": "English", "nl": "Dutch", "tr": "Turkish"}
    n_div = result["n_divisions"]
    lines = []
    for p, title in (("test", "TEST part"), ("val", "VALIDATION part")):
        lines.append(f"{title}: human texts on or above a line set for {result['target_false_positive_rate']:.0%} on the human training texts")
        lines.append(f"  {'detector':<15}{'language':<10}{'frozen division':<20}{f'{n_div} other divisions':<44}as high as the frozen one, or higher")
        lines.append(f"  {'':<25}{'':<20}{'mean':<9}{'middle 95%':<17}{'lowest to highest':<18}")
        for det, by in result["by_detector_and_language"].items():
            cells = [(names[lang], c[p]) for lang, c in by.items()] + [("all three", result["three_languages_together"][det][p])]
            for label, c in cells:
                f, o = c["frozen_division"], c["other_divisions"]
                lines.append(f"  {names[det]:<15}{label:<10}"
                             + f"{f['above']} of {c['texts']} ({f['rate']:.1%})".ljust(20)
                             + f"{o['mean_above']:.1f}".ljust(9)
                             + f"{o['low_above']:.0f} to {o['high_above']:.0f}".ljust(17)
                             + f"{o['lowest_above']} to {o['highest_above']}".ljust(18)
                             + f"{o['divisions_at_least_as_high_as_frozen']} of {n_div} ({o['share_at_least_as_high_as_frozen']:.1%})")
        lines.append("")
    return lines

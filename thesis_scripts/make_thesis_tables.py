"""The tables of the thesis, written from the results files of notebook 06 (and of notebook 07, when it is there).

Usage: python3 make_thesis_tables.py <validation results json> <test results json> <output folder>
                                     [--line-check <line check json>] [--no-leading-zero]

Every number in a table is looked up in one of the files. This script computes nothing except
  - a rate times 100 (a share shown as a percentage, or a difference shown in percentage points), and
  - a change of sign for Binoculars scores (the files hold them turned, so that higher means "more like AI";
    the tables show the score as the detector gives it, where a LOW score means AI).
It writes each table as LaTeX (booktabs; made to fit a text block of about 12.7 cm) and all of them as one Markdown
file, and a file "tables_sources.json" that names, for every cell, the place in the results file it was read from.
check_thesis_tables.py reads that file and looks every number up again by a second route.

--no-leading-zero   APA style drops the zero before the decimal point for numbers that cannot exceed 1 (.935).
                    The default keeps it (0.935), as most machine-learning papers do.
"""
import hashlib
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

SCRIPT_VERSION = "2026-11-21b"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = [a for a in sys.argv[1:] if a.startswith("--")]
LINE_CHECK_PATH = None
if "--line-check" in sys.argv:
    LINE_CHECK_PATH = sys.argv[sys.argv.index("--line-check") + 1]
    args.remove(LINE_CHECK_PATH)
VALIDATION_PATH, TEST_PATH, OUT = args[:3]
LEADING_ZERO = "--no-leading-zero" not in flags

MINUS, DASH, TIMES = chr(0x2212), chr(0x2013), chr(0xD7)
L = ("en", "nl", "tr")
LANG = {"en": "English", "nl": "Dutch", "tr": "Turkish"}
LANGS = [LANG[l] for l in L]
DETS = ("binoculars", "fastdetect", "stylometric")
DET = {"binoculars": "Binoculars", "fastdetect": "Fast-DetectGPT", "stylometric": "Stylometric baseline"}
GEN = {"gpt-4o-mini": "GPT-4o-mini", "llama-3-8b": "Llama-3-8B"}


# ----------------------------------------------------------------------------------------------- the files
class Source:
    def __init__(self, tag, path):
        self.tag, self.path = tag, path
        with open(path, "rb") as f:
            raw = f.read()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.data = json.loads(raw.decode("utf-8"))

    def get(self, path):
        node = self.data
        for key in path.split("/"):
            node = node[int(key)] if isinstance(node, list) else node[key]
        return node


V = Source("validation", VALIDATION_PATH)
R = Source("test", TEST_PATH)
LC = Source("line_check", LINE_CHECK_PATH) if LINE_CHECK_PATH else None
if V.get("stage") != "validation" or R.get("stage") != "test" or not R.get("test_part_open"):
    raise SystemExit("The first file must be the results file of the validation stage, the second the one of the test stage.")
for key in ("validation", "fitted_on_training", "plan", "dataset/sha256", "scores/sha256", "code/sha256"):
    if V.get(key) != R.get(key):
        raise SystemExit(f"The two results files differ in '{key}': they are not two stages of one evaluation.")
if LC and (LC.get("scores/sha256") != R.get("scores/sha256") or not LC.get("made_after_the_test_results_were_seen")):
    raise SystemExit("The line-check file does not belong to the scores file of these results.")


# ----------------------------------------------------------------------------------------------- cells
class Cell:
    def __init__(self, text, sources=()):
        self.text, self.sources = text, list(sources)

    def __add__(self, other):
        other = other if isinstance(other, Cell) else Cell(str(other))
        return Cell(self.text + other.text, self.sources + other.sources)

    def __radd__(self, other):
        return Cell(str(other)) + self


def fmt(x, d=3, sign=False, scale=1, unit=False):
    """A number as text: rounded half up at d decimals; scale 100 for percentages, -1 for a turned score."""
    q = (Decimal(str(x)) * Decimal(scale)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    text = f"{abs(q):.{d}f}"
    if unit and not LEADING_ZERO and text.startswith("0."):
        text = text[1:]
    if q < 0:
        return MINUS + text
    return ("+" if sign and q > 0 else "") + text


def num(src, path, d=3, sign=False, scale=1, unit=False):
    value = src.get(path)
    place = {"file": src.tag, "path": path, "value": value, "scale": scale, "decimals": d}
    if value is None:                               # the file holds no number here (a group without texts): a dash, and the place is still named
        return Cell(DASH, [place])
    return Cell(fmt(value, d, sign, scale, unit), [place])


def iv(src, path, d=3, sign=False, scale=1, unit=False):
    """Estimate [low, high] from a place that holds the three. A plus sign is shown on the estimate only."""
    low, high = ("/high", "/low") if scale < 0 else ("/low", "/high")        # a turned score: the low end becomes the high end
    return num(src, path + "/estimate", d, sign, scale, unit) + " [" + num(src, path + low, d, False, scale, unit) + ", " + num(src, path + high, d, False, scale, unit) + "]"


def whole(src, path):
    value = src.get(path)
    return Cell(f"{value:,}" if isinstance(value, int) else str(value), [{"file": src.tag, "path": path, "value": value, "scale": 1, "decimals": 0}])


def p_value(src, path):
    value = src.get(path)
    text = "<0.001" if value < 0.001 else fmt(value, 3)
    if not LEADING_ZERO:
        text = text.replace("0.", ".", 1)
    return Cell(text, [{"file": src.tag, "path": path, "value": value, "scale": 1, "decimals": 3, "p": True}])


def literal(src, path):
    value = src.get(path)
    return Cell(str(value), [{"file": src.tag, "path": path, "value": value, "literal": True}])


class Table:
    """columns: the headings; a line break in a heading is kept in LaTeX and becomes a space in Markdown.
    stub: how many columns at the left are labels. group: in LaTeX the first label column is written as a line of
    its own above its rows. spanners: [(heading, number of columns)] for a first heading line over the columns
    after the group column. widths: {number of a LaTeX column: a fixed width}, so that long texts wrap."""

    def __init__(self, key, title, columns, where="appendix", stub=1, group=False, spanners=None, size="footnotesize", widths=None, colsep=4.0):
        self.key, self.title, self.columns, self.where, self.stub, self.group = key, title, columns, where, stub, group
        self.spanners, self.size, self.widths, self.colsep = spanners, size, widths or {}, colsep
        self.panels, self.rounds_to_one, self.note = [], [], ""

    def heading(self, j):
        """The heading of column j as one line, with its spanner in front (the name under which the cell is recorded)."""
        name = self.columns[j].replace("\n", " ")
        if self.spanners:
            k = j - (1 if self.group else 0)
            for label, n in self.spanners:
                if 0 <= k < n:
                    return f"{label}: {name}" if label else name
                k -= n
        return name

    def panel(self, label=None):
        self.panels.append([label, []])

    def row(self, *cells):
        if not self.panels:
            self.panel()
        cells = [c if isinstance(c, Cell) else Cell(str(c)) for c in cells]
        assert len(cells) == len(self.columns), (self.key, len(cells), len(self.columns))
        self.panels[-1][1].append(cells)


TABLES = []


def table(*a, **k):
    t = Table(*a, **k)
    TABLES.append(t)
    return t


def auroc(src, path, t=None, what=""):
    """An AUROC with its interval; a value below 1 that is shown as 1.000 is remembered for the note of the table."""
    cell = iv(src, path, 3, unit=True)
    est = src.get(path + "/estimate")
    if t is not None and est < 1 and fmt(est, 3) == "1.000":
        t.rounds_to_one.append(f"{what} {fmt(est, 4)}")
    return cell


N_VAL, N_TEST = V.get("validation/pairs/en"), R.get("test/pairs/en")
assert all(V.get(f"validation/pairs/{l}") == N_VAL and R.get(f"test/pairs/{l}") == N_TEST for l in L)
CI = f"Square brackets: 95% interval from {R.get('plan/n_resamples'):,} resamples of the pairs of a language."
PARTS = ((V, "validation", "Validation"), (R, "test", "Test"))

# =============================================================================================== for the Results section
t = table("table_4_auroc_and_macro_f1", "AUROC and Macro-F1 per Detector and Language, Validation and Test Part",
          ["Detector", "Part"] + LANGS, where="main", stub=2, colsep=3.5)
t.panel("Panel A: AUROC on the whole text")
for d in DETS:
    for src, part, label in PARTS:
        t.row(DET[d], label, *[auroc(src, f"{part}/auroc/{d}/{l}", t, f"{DET[d]}, {LANG[l]}, {label.lower()} part:") for l in L])
t.panel("Panel B: Macro-F1 at the threshold with the best macro-F1 on training")
for d in DETS:
    for src, part, label in PARTS:
        t.row(DET[d], label, *[iv(src, f"{part}/lines/{d}/best_f1/{l}/macro_f1", 3, unit=True) for l in L])
t.note = (f"{CI} Validation part: {N_VAL} pairs per language; test part: {N_TEST} pairs per language (one human and one AI text per pair). "
          "Panel B: the threshold is the one with the best macro-F1 on the training part of the same language. "
          "The stylometric baseline is a Random Forest trained on the training part of this dataset; the two zero-shot detectors are not trained on it.")

LINE_ROWS = {"binoculars": (("as_shipped", "As published"), ("english_5", "Fitted on English"), ("own_5", "Fitted per language")),
             "fastdetect": (("as_shipped", "As published"), ("english_5", "Fitted on English"), ("own_5", "Fitted per language")),
             "stylometric": (("as_shipped", "Own probability of 0.5"), ("english_5", "Fitted on English"), ("own_5", "Fitted per language"))}
MAP_ROWS = {"binoculars": (("english_map", "Fitted on English"), ("own_map", "Fitted per language")),
            "fastdetect": (("as_is", "As published"), ("english_map", "Fitted on English"), ("own_map", "Fitted per language")),
            "stylometric": (("as_is", "Own probability"), ("english_map", "Fitted on English"), ("own_map", "Fitted per language"))}


def lines_and_calibration(key, title, src, part, n, where):
    t = table(key, title, ["Detector", "Threshold or map"] + LANGS, where=where, stub=2, group=True, colsep=3.0)
    t.panel("Panel A: Human texts called AI (false-positive rate, %)")
    for d in DETS:
        for line, label in LINE_ROWS[d]:
            t.row(DET[d], label, *[iv(src, f"{part}/lines/{d}/{line}/{l}/fpr", 1, scale=100) for l in L])
    t.panel("Panel B: AI texts found (true-positive rate, %)")
    for d in DETS:
        for line, label in LINE_ROWS[d]:
            t.row(DET[d], label, *[iv(src, f"{part}/lines/{d}/{line}/{l}/tpr", 1, scale=100) for l in L])
    t.panel("Panel C: Expected calibration error (chance value in round brackets)")
    for d in DETS:
        for m, label in MAP_ROWS[d]:
            t.row(DET[d], label, *[num(src, f"{part}/calibration/{d}/{m}/{l}/ece/estimate", 3, unit=True) + " ("
                                   + num(src, f"{part}/calibration/{d}/{m}/{l}/ece_if_perfectly_calibrated/p95", 3, unit=True) + ")" for l in L])
    t.note = (f"{part.capitalize()} part, {n} human and {n} AI texts per language. {CI} "
              "Panels A and B, thresholds. As published: the published threshold for Binoculars (applied to the value computed as in the official code, first 512 tokens) "
              "and a published probability of at least 0.5 for Fast-DetectGPT. Fitted on English: the threshold that leaves 5% of the English human training texts on its AI side, "
              "used in all three languages. Fitted per language: the same for the human training texts of each language. "
              "Panel C, maps from a score to a probability (Platt scaling), fitted on the training part of English or of each language; in English the two are the same map. "
              "As published: the probability that Fast-DetectGPT reports. Chance value: the error that a perfectly calibrated map on the same probabilities stays under 19 times in 20.")
    return t


# The guidelines ask for tables of more than about 10 to 15 lines to stand in the appendix. The Results section therefore
# gets two short tables (thresholds; calibration error); the long one with every interval is an appendix table.
t = table("table_5_false_positive_rates_and_ai_texts_found", "Human Texts Called AI and AI Texts Found at Three Thresholds, Test Part (%)",
          ["Detector", "Threshold"] + ["Human\ncalled AI", "AI\nfound"] * 3, where="main", stub=2, group=True,
          spanners=[("", 1)] + [(name, 2) for name in LANGS], colsep=3.0)
for d in DETS:
    for line, label in LINE_ROWS[d]:
        cells = []
        for l in L:
            cells += [iv(R, f"test/lines/{d}/{line}/{l}/fpr", 1, scale=100), num(R, f"test/lines/{d}/{line}/{l}/tpr/estimate", 1, scale=100)]
        t.row(DET[d], label, *cells)
t.note = (f"{N_TEST} human and {N_TEST} AI texts per language. Human called AI: false-positive rate, with its 95% interval from {R.get('plan/n_resamples'):,} resamples of the pairs in square brackets. "
          "AI found: true-positive rate (intervals in the appendix). As published: the published threshold for Binoculars and a published probability of at least 0.5 for Fast-DetectGPT. "
          "Fitted on English: the threshold that leaves 5% of the English human training texts on its AI side, used in all three languages. "
          "Fitted per language: the same for the human training texts of each language.")

t = table("table_6_calibration_error", "Expected Calibration Error Under the Probability Maps, Test Part",
          ["Detector", "Probability map"] + LANGS, where="main", stub=2, group=True)
for d in DETS:
    for m, label in MAP_ROWS[d]:
        t.row(DET[d], label, *[num(R, f"test/calibration/{d}/{m}/{l}/ece/estimate", 3, unit=True) + " ("
                               + num(R, f"test/calibration/{d}/{m}/{l}/ece_if_perfectly_calibrated/p95", 3, unit=True) + ")" for l in L])
t.note = (f"{N_TEST} human and {N_TEST} AI texts per language. A map turns a score into a probability of AI (Platt scaling) and is fitted on the training part of English or of each language; "
          "in English the two are the same map. As published: the probability that Fast-DetectGPT reports. Round brackets: the error that a perfectly calibrated map on the same "
          "probabilities stays under 19 times in 20; an error above it is more than chance.")

GAP_COLUMNS = [f"Dutch {MINUS} English", f"Turkish {MINUS} English", f"Turkish gap {MINUS} Dutch gap"]
t = table("table_7_gaps_to_english", "Differences to English, and the Turkish Gap Against the Dutch Gap, Test Part",
          ["Detector"] + GAP_COLUMNS, where="main", colsep=3.0)
for measure, label, d_, scale in (("auroc", "AUROC", 3, 1), ("fpr_english_5", "False-positive rate at the threshold fitted on English (percentage points)", 1, 100),
                                  ("ece_english_map", "Calibration error under the map fitted on English", 3, 1)):
    t.panel(label)
    for d in DETS:
        t.row(DET[d], *[iv(R, f"test/difference_to_english/{d}/{measure}/{k}", d_, sign=True, scale=scale, unit=(scale == 1))
                        for k in ("nl", "tr", "turkish_gap_minus_dutch_gap")])
t.note = f"{CI} A gap is the size of the difference to English, whatever its sign; the last column is positive when the Turkish gap is the larger one."

# =============================================================================================== for the appendix
PAIR = {"binoculars minus fastdetect": f"Binoculars\n{MINUS} Fast-DetectGPT", "binoculars minus stylometric": f"Binoculars\n{MINUS} baseline",
        "fastdetect minus stylometric": f"Fast-DetectGPT\n{MINUS} baseline"}
t = table("appendix_auroc_differences_between_detectors", "Differences in AUROC Between Detectors on the Same Pairs",
          ["Part", "Language"] + list(PAIR.values()), stub=2, group=True, colsep=3.0)
for src, part, label in PARTS:
    for l in L:
        t.row(label, LANG[l], *[iv(src, f"{part}/auroc_difference_between_detectors/{l}/{k}", 3, sign=True, unit=True) for k in PAIR])
t.note = CI + " Baseline: the stylometric baseline."

t = table("appendix_auroc_per_generator", "AUROC per Generator of the AI Texts", ["Detector", "Generator"] + LANGS, stub=2, group=True)
for src, part, label in ((R, "test", "Test"), (V, "validation", "Validation")):
    n = src.get(f"{part}/per_generator/binoculars/en/gpt-4o-mini/pairs")
    assert all(src.get(f"{part}/per_generator/{d}/{l}/{g}/pairs") == n for d in DETS for l in L for g in GEN)
    t.panel(f"{label} part ({n} pairs per generator and language)")
    for d in DETS:
        for g, name in GEN.items():
            t.row(DET[d], name, *[auroc(src, f"{part}/per_generator/{d}/{l}/{g}", t, f"{DET[d]}, {name}, {LANG[l]}, {label.lower()} part:") for l in L])
t.note = f"The AI texts of one generator against the human texts of the same pairs. {CI}"

t = table("appendix_auroc_by_window", "AUROC by How Much of the Text Is Read, Test Part", ["Detector", "Window"] + LANGS, stub=2, group=True)
WINDOW = {"": "Whole text", "_512": "First 512 tokens", "_100w": "First 100 words"}
for d in ("binoculars", "fastdetect"):
    for suffix, name in WINDOW.items():
        t.row(DET[d], name, *[auroc(R, f"test/windows/{d}/{d}{suffix}/{l}", t, f"{DET[d]}, {name.lower()}, {LANG[l]}:") for l in L])
t.note = CI

lines_and_calibration("appendix_false_positive_rates_and_calibration_test", "False-Positive Rates, AI Texts Found and Calibration Error With Intervals, Test Part",
                      R, "test", N_TEST, "appendix")
lines_and_calibration("appendix_false_positive_rates_and_calibration_validation", "False-Positive Rates, AI Texts Found and Calibration Error With Intervals, Validation Part",
                      V, "validation", N_VAL, "appendix")

PUBLISHED = {k: fmt(R.get(f"fitted_on_training/binoculars/thresholds/{k}/called AI below"), 4) for k in ("as_shipped", "as_shipped_low_fpr")}
LOWERED = fmt(R.get("plan/fastdetect_lowered_by"), 2)
t = table("appendix_counts_at_the_thresholds", "Counts at the Thresholds, Test Part: Human Texts Called AI and AI Texts Found",
          ["Detector", "Threshold"] + LANGS, stub=2, group=True)
EXTRA = {"binoculars": (("as_shipped", f"Published threshold ({PUBLISHED['as_shipped']})"), ("as_shipped_low_fpr", f"Published low-false-positive threshold ({PUBLISHED['as_shipped_low_fpr']})"),
                        ("english_5", "Fitted on English"), ("own_5", "Fitted per language"), ("best_f1", "Best macro-F1 on training")),
         "fastdetect": (("as_shipped", "Published probability of at least 0.5"), (None, f"The same, every score lowered by {LOWERED}"),
                        ("english_5", "Fitted on English"), ("own_5", "Fitted per language"), ("best_f1", "Best macro-F1 on training")),
         "stylometric": (("as_shipped", "Own probability of at least 0.5"), ("english_5", "Fitted on English"),
                         ("own_5", "Fitted per language"), ("best_f1", "Best macro-F1 on training"))}
for d in DETS:
    for line, label in EXTRA[d]:
        base = "test/fastdetect_lowered/{l}" if line is None else f"test/lines/{d}/{line}" + "/{l}"
        t.row(DET[d], label, *[whole(R, base.format(l=l) + "/fp") + " / " + whole(R, base.format(l=l) + "/tp") for l in L])
t.note = (f"Each cell: human texts called AI / AI texts found, of {N_TEST} each. The published Binoculars thresholds are applied to the value computed as in the official code. "
          f"Lowering every Fast-DetectGPT score by {LOWERED} is the sensitivity check for the half-precision arithmetic of the detector run.")

t = table("appendix_fitted_thresholds", "Thresholds Fitted on the Training Part", ["Detector", "Threshold"] + LANGS, stub=2, group=True)
for d in DETS:
    scale = -1 if d == "binoculars" else 1
    t.row(DET[d], "Fitted on English", *[num(R, f"fitted_on_training/{d}/thresholds/english_5", 3, scale=scale) for l in L])
    t.row(DET[d], "Fitted per language", *[num(R, f"fitted_on_training/{d}/thresholds/own_5/{l}", 3, scale=scale) for l in L])
    t.row(DET[d], "Best macro-F1 on training", *[num(R, f"fitted_on_training/{d}/thresholds/best_f1/{l}", 3, scale=scale) for l in L])
t.note = ("Fitted on English: 5% of the English human training texts lie on its AI side; one value, used in all three languages. Fitted per language: 5% of the human training texts "
          "of the language lie on its AI side. Binoculars calls a text AI when its score is at most the threshold; Fast-DetectGPT and the baseline when the score "
          "(for the baseline: its probability) is at least the threshold.")

t = table("appendix_fitted_maps", "Probability Maps (Platt Scaling) Fitted on the Training Part", ["Detector", "Fitted on", "Slope", "Intercept"], stub=2, group=True)
for d in DETS:
    for l in L:
        where_ = f"fitted_on_training/{d}/maps/own_map/{l}"
        t.row(DET[d], LANG[l], num(R, where_ + "/slope", 3), num(R, where_ + "/intercept", 3))
        if l == "en":
            assert R.get(where_) == R.get(f"fitted_on_training/{d}/maps/english_map")
t.note = (f"Probability of AI = 1 / (1 + exp({MINUS}(slope {TIMES} score + intercept))). The score is turned so that higher means more like AI: for Binoculars it is minus the "
          "Binoculars score. The map fitted on English is the one that is also applied to Dutch and Turkish as \"the map fitted on English\".")

MAP_NAME = {"english_map": "map fitted on English", "own_map": "map fitted per language", "as_is": None}
t = table("appendix_calibration_detail", "Calibration in Detail, Test Part",
          ["Detector and map", "Language", "ECE", "Chance:\nmean", "Chance:\n95th pct.", "Brier\nscore", f"Mean prob.\n{MINUS} share AI", "Groups"],
          stub=2, group=True)
for d in DETS:
    for m, label in MAP_ROWS[d]:
        name = MAP_NAME[m] or {"fastdetect": "published probability", "stylometric": "its own probability"}[d]
        for l in L:
            c = f"test/calibration/{d}/{m}/{l}"
            groups = len(R.get(c + "/reliability"))
            t.row(f"{DET[d]}: {name}", LANG[l], iv(R, c + "/ece", 3, unit=True), num(R, c + "/ece_if_perfectly_calibrated/mean", 3, unit=True),
                  num(R, c + "/ece_if_perfectly_calibrated/p95", 3, unit=True), num(R, c + "/brier/estimate", 3, unit=True),
                  num(R, c + "/mean_probability_minus_share_of_ai", 3, sign=True, unit=True),
                  Cell(str(groups), [{"file": "test", "path": c + "/reliability", "value": groups, "scale": 1, "decimals": 0, "length": True}]))
t.note = (f"ECE: expected calibration error with {R.get('plan/calibration_bins')} groups of equal size (fewer when many texts share one probability). {CI} "
          f"The error cannot be negative, so its interval leans upwards. Chance: the error of a perfectly calibrated map on the same probabilities, from {R.get('plan/calibration_chance_draws')} draws "
          "(mean and 95th percentile). Mean prob. " + MINUS + " share AI: the mean probability minus the share of AI texts.")

t = table("appendix_calibration_english_map_against_own_map", "Calibration Error Under the Map Fitted on English Minus Under the Map Fitted per Language, Same Texts",
          ["Part", "Detector", "Dutch", "Turkish"], stub=2, group=True)
for src, part, label in ((R, "test", "Test"), (V, "validation", "Validation")):
    for d in DETS:
        t.row(label, DET[d], *[iv(src, f"{part}/calibration_english_map_minus_own_map/{d}/{l}", 3, sign=True, unit=True) for l in ("nl", "tr")])
t.note = CI

t = table("appendix_largest_difference_in_false_positive_rate", "Largest Difference in False-Positive Rate Between Two Languages at the Threshold Fitted on English (Percentage Points)",
          ["Part", "Binoculars", "Fast-DetectGPT", "Stylometric baseline"])
for src, part, label in ((R, "test", "Test"), (V, "validation", "Validation")):
    t.row(label, *[iv(src, f"{part}/largest_difference_in_false_positive_rate/{d}", 1, scale=100) for d in DETS])
t.note = CI

t = table("appendix_errors_by_group", "Error Rates by Group at the Threshold Fitted on English, Test Part (%)",
          ["Group"] + ["Human\ncalled AI", "AI\nmissed"] * 3, spanners=[("", 1)] + [(name, 2) for name in LANGS])
GROUPS = (("by_generator_of_the_pair", (("gpt-4o-mini", "Pairs with a GPT-4o-mini text"), ("llama-3-8b", "Pairs with a Llama-3-8B text"))),
          ("by_length_in_words", (("100-149", f"100{DASH}149 words"), ("150-199", f"150{DASH}199 words"), ("200-250", f"200{DASH}250 words"))),
          ("by_shortened", (("shortened", "Shortened to match its pair"), ("not shortened", "Not shortened"))))
for d in DETS:
    assert R.get(f"test/errors/{d}/line") == "english_5"
    t.panel(DET[d])
    for group, members in GROUPS:
        for k, name in members:
            cells = []
            for l in L:
                c = f"test/errors/{d}/by_language/{l}/{group}/{k}"
                assert all(R.get(f"test/errors/{o}/by_language/{l}/{group}/{k}/{n}") == R.get(c + "/" + n) for o in DETS for n in ("human_texts", "ai_texts"))
                cells += [num(R, c + "/false_positive_rate", 1, scale=100), num(R, c + "/false_negative_rate", 1, scale=100)]
            t.row(name, *cells)
t.panel("Number of texts in the group (the same for every detector)")
for group, members in GROUPS:
    for k, name in members:
        cells = []
        for l in L:
            c = f"test/errors/binoculars/by_language/{l}/{group}/{k}"
            cells += [whole(R, c + "/human_texts"), whole(R, c + "/ai_texts")]
        t.row(name, *cells)
t.note = ("Human called AI: false-positive rate among the human texts of the group. AI missed: false-negative rate among its AI texts. A dash: no text in the group. "
          "Length is the length of the text itself; in the last panel the columns hold the number of human texts and of AI texts.")

t = table("appendix_correlation_within_class", "Rank Correlation Inside One Class Between the Score and Two Properties of the Text, Test Part",
          ["Detector", "Class"] + LANGS, stub=2, group=True)
for prop, label in (("words_per_sentence", "Panel A: Words per sentence"), ("n_words", "Panel B: Length of the text in words")):
    t.panel(label)
    for d in DETS:
        for kind, name in (("human", "Human"), ("ai", "AI")):
            t.row(DET[d], name, *[iv(R, f"test/correlation_within_class/{d}/{prop}/{l}/{kind}", 2, sign=True, unit=True) for l in L])
t.note = f"Spearman rank correlation; scores turned so that higher means more like AI. {CI}"

t = table("appendix_score_quantiles", "Where the Scores Lie, Test Part", ["Detector", "Language", "Class", "5%", "25%", "Median", "75%", "95%"], stub=3, group=True)
for d in DETS:
    for l in L:
        for kind, name in (("human", "Human"), ("ai", "AI")):
            c = f"test/distributions/{d}/by_language/{l}/{kind}/quantiles"
            order = ("95", "75", "50", "25", "5") if d == "binoculars" else ("5", "25", "50", "75", "95")
            t.row(DET[d], LANG[l], name, *[num(R, f"{c}/{q}", 3, scale=-1 if d == "binoculars" else 1) for q in order])
t.note = ("Percentiles of the score. Binoculars: the score as the detector gives it (a low score means AI). Fast-DetectGPT: its score (a high score means AI). "
          "Stylometric baseline: its probability of AI.")

t = table("appendix_stylometric_versions", "The Stylometric Baseline and Its Reduced Versions: AUROC", ["Version", "Part"] + LANGS, stub=2, group=True)
SIZE = {v: sum(len(R.get(f"stylometry/groups/{g}")) for g in groups) for v, groups in R.get("stylometry/versions").items()}
assert R.get("stylometry/chosen/variant") == "per_language", "the labels below assume that one model per language was chosen"
VERSION_ROWS = ((None, f"All {SIZE['all']} measures, one model per language (the baseline)"),
                ("stylometric:without_sentences", f"Without the sentence measures ({SIZE['without_sentences']} measures)"),
                ("stylometric:marks_and_characters", f"Punctuation marks and characters only ({SIZE['marks_and_characters']} measures)"),
                ("stylometric:sentences_only", f"Sentence measures only ({SIZE['sentences_only']} measures)"),
                ("stylometric_other_variant", f"All {SIZE['all']} measures, one model for the three languages (not used)"))
for k, name in VERSION_ROWS:
    for src, part, label in PARTS:
        path = (lambda l: f"{part}/auroc/stylometric/{l}") if k is None else (lambda l: f"stylometry/{part}/{k}/{l}")
        t.row(name, label, *[auroc(src, path(l), t, f"{name}, {LANG[l]}, {label.lower()} part:") for l in L])
t.note = (f"Random Forest with {R.get('stylometry/trees')} trees, tuned on the training part by {R.get('stylometry/folds')}-fold cross-validation that keeps the two texts of a pair together. "
          f"One model per language was chosen over one model for all three on the validation part (mean AUROC {fmt(V.get('stylometry/chosen/mean_auroc_on_validation/per_language'), 4)} "
          f"against {fmt(V.get('stylometry/chosen/mean_auroc_on_validation/one_model'), 4)}). {CI}")

t = table("appendix_stylometric_parameter_grid", "Random Forest Settings Tried: AUROC in Cross-Validation on the Training Part",
          ["Maximum\ndepth", "Minimum texts\nper leaf", "Measures tried\nper split", "One model"] + LANGS, stub=3)
grid = R.get("stylometry/variants/one_model/table")
assert len(grid) == R.get("stylometry/settings_tried")


def setting(row):
    return ("none" if row["max_depth"] is None else row["max_depth"], row["min_samples_leaf"], row["max_features"])


for i, row in enumerate(grid):
    cells = []
    for where_ in ["stylometry/variants/one_model"] + [f"stylometry/variants/per_language/{l}" for l in L]:
        assert setting(R.get(f"{where_}/table")[i]) == setting(row)
        star = "*" if setting(R.get(f"{where_}/best")) == setting(row) else ""
        cells.append(num(R, f"{where_}/table/{i}/auroc_cross_validation", 4, unit=True) + star)
    assert row["max_features"] in ("sqrt", 0.5)
    t.row("no limit" if row["max_depth"] == "none" else str(row["max_depth"]), str(row["min_samples_leaf"]),
          "square root" if row["max_features"] == "sqrt" else "half", *cells)
t.note = ("* the setting used (the highest value of its column). One model: one forest for the three languages; English, Dutch, Turkish: one forest per language. "
          "Measures tried per split: the square root of the number of measures, or half of them.")

GROUP = {"sentences": "Sentences", "marks": "Punctuation marks", "characters": "Characters", "vocabulary": "Vocabulary", "function_words": "Function words"}
t = table("appendix_stylometric_importance", "Permutation Importance of the Groups of Measures, Validation Part", ["Group of measures"] + LANGS)
for g, name in GROUP.items():
    t.row(f"{name} ({len(V.get('stylometry/groups/' + g))} measures)", *[num(V, f"stylometry/importance_on_validation/{l}/by_group/{g}", 3, unit=True) for l in L])
t.note = (f"Drop in AUROC on the validation part when all measures of the group are shuffled together, mean of {V.get('settings/IMPORTANCE_REPEATS')} shuffles. "
          "Measures that carry the same information can stand in for each other, so a small drop does not show that a group is unimportant.")

t = table("appendix_stylometric_top_measures", "The Five Measures With the Largest Permutation Importance per Language, Validation Part",
          ["Language", "Rank", "Measure", "Drop in AUROC"], stub=3, group=True)
for l in L:
    by = V.get(f"stylometry/importance_on_validation/{l}/by_measure")
    for rank, name in enumerate(sorted(by, key=lambda k: -by[k])[:5]):
        t.row(LANG[l], str(rank + 1), name[0].upper() + name[1:], num(V, f"stylometry/importance_on_validation/{l}/by_measure/{name}", 3, unit=True))
t.note = f"Drop in AUROC on the validation part when the measure is shuffled, mean of {V.get('settings/IMPORTANCE_REPEATS')} shuffles."

t = table("appendix_stylometric_medians", "Medians of the 24 Measures by Language and Class, Training and Validation Part",
          ["Measure"] + ["Human", "AI"] * 3, spanners=[("", 1)] + [(name, 2) for name in LANGS], widths={0: "5.2cm"})
for g, name in GROUP.items():
    t.panel(name)
    for measure in V.get(f"stylometry/groups/{g}"):
        t.row(measure[0].upper() + measure[1:], *[num(V, f"stylometry/medians_training_and_validation/{l}|{kind}/{measure}", 2) for l in L for kind in ("human", "AI")])
t.note = ("Spread: standard deviation. The measures of vocabulary and function words use the first 100 words of a text, so that they do not depend on its length; "
          "different words, words used once, long words and function words are shares of those words, and different function words is a count.")

o = "other_divisions"
t = table("appendix_other_divisions_auroc", f"AUROC on the Test Parts of {R.get(o + '/divisions')} Other Divisions of the Pairs",
          ["Detector", "Language", "Mean", "Standard\ndeviation", "Lowest", "Highest", "Division of\nthe thesis"], stub=2, group=True)
for d in DETS:
    for l in L:
        t.row(DET[d], LANG[l], *[num(R, f"{o}/auroc/{d}/{l}/{k}", 4, unit=True) for k in ("mean", "sd", "lowest", "highest")], num(R, f"test/auroc/{d}/{l}/estimate", 4, unit=True))
t.note = ("The pairs are divided again by the rule of the dataset build with other seeds. The Random Forest is fitted again on each training part, with the settings "
          "chosen on the training part of the division of the thesis. "
          "Division of the thesis: the AUROC on the test part of the division that all other results use.")

PAIR_ROW = {"binoculars minus fastdetect": f"Binoculars {MINUS} Fast-DetectGPT", "binoculars minus stylometric": f"Binoculars {MINUS} baseline",
            "fastdetect minus stylometric": f"Fast-DetectGPT {MINUS} baseline"}
t = table("appendix_other_divisions_tests", "Corrected Resampled t-Test for the Difference in AUROC Between Two Detectors Over the Other Divisions",
          ["Language", "Difference", "Mean\ndifference", "t", "p", "p,\nBonferroni"], stub=2, group=True)
for l in L:
    for k, name in PAIR_ROW.items():
        c = f"{o}/tests/{l}/{k}"
        assert R.get(c + "/divisions") == R.get(o + "/divisions")
        t.row(LANG[l], name, num(R, c + "/mean_difference", 4, sign=True, unit=True), num(R, c + "/t", 2, sign=True), p_value(R, c + "/p"), p_value(R, c + "/p_bonferroni"))
t.note = (f"Corrected resampled t-test (Nadeau & Bengio) over {R.get(o + '/divisions')} divisions, {R.get(o + '/divisions') - 1} degrees of freedom; "
          f"Bonferroni correction over {R.get(o + '/number_of_tests')} tests. Baseline: the stylometric baseline.")

if LC:
    n_div = LC.get("check/n_divisions")
    t = table("appendix_check_of_the_five_percent_threshold",
              f"Human Texts on or Above a Threshold Fitted for 5% on the Human Training Texts: the Division of the Thesis and {n_div:,} Other Divisions",
              ["Detector", "Language", "Division of\nthe thesis", "Other divisions:\nmean", "2.5th to 97.5th\npercentile", "Lowest to\nhighest", "At least\nas high"],
              stub=2, group=True)
    for part, label in (("test", "Test part"), ("val", "Validation part")):
        t.panel(label)
        for d in ("binoculars", "fastdetect"):
            for l, name in list(LANG.items()) + [(None, "All three")]:
                c = f"check/three_languages_together/{d}/{part}" if l is None else f"check/by_detector_and_language/{d}/{l}/{part}"
                od = c + "/other_divisions"
                t.row(DET[d], name,
                      whole(LC, c + "/frozen_division/above") + " of " + whole(LC, c + "/texts") + " (" + num(LC, c + "/frozen_division/rate", 1, scale=100) + "%)",
                      num(LC, od + "/mean_above", 1) + " (" + num(LC, od + "/mean_rate", 1, scale=100) + "%)",
                      num(LC, od + "/low_above", 0) + " to " + num(LC, od + "/high_above", 0),
                      whole(LC, od + "/lowest_above") + " to " + whole(LC, od + "/highest_above"),
                      whole(LC, od + "/divisions_at_least_as_high_as_frozen") + " (" + num(LC, od + "/share_at_least_as_high_as_frozen", 1, scale=100) + "%)")
    t.note = ("This check was added after the test results had been seen; it is not part of the evaluation plan. The same pairs are divided again by the rule of the dataset build "
              f"(seeds {LC.get('check/first_seed')} to {LC.get('check/last_seed')} without {LC.get('check/frozen_seed')}, the seed of the division of the thesis); in each division the threshold "
              "is fitted on its human training texts. Cells: number of human texts on or above the threshold. At least as high: other divisions whose number is at least that of the division of the thesis.")

t = table("appendix_files_code_and_settings", "Files, Code and Settings Behind the Results", ["What", "Value"], widths={0: "6.0cm", 1: "5.8cm"})
for label, src, path in (("Dataset version", R, "dataset/version"), ("Texts in the dataset", R, "dataset/texts_in_the_file"), ("Dataset file, SHA-256", R, "dataset/sha256"),
                         ("Scores file of the detector run, SHA-256", R, "scores/sha256"), ("Code package", R, "code/package"),
                         ("Evaluation code, version", R, "code/evaluation"), ("Stylometry code, version", R, "code/stylometry"), ("Detector code, version", R, "code/detectors"),
                         ("Evaluation plan decided on", R, "plan_decided_on"), ("Validation run started (UTC)", V, "started_utc"), ("Test run started (UTC)", R, "started_utc"),
                         ("Python", R, "versions/python"), ("NumPy", R, "versions/numpy"), ("pandas", R, "versions/pandas"), ("scikit-learn", R, "versions/scikit-learn"), ("SciPy", R, "versions/scipy"),
                         ("Target false-positive rate of the fitted thresholds", R, "plan/target_false_positive_rate"), ("Resamples of the pairs for intervals", R, "plan/n_resamples"),
                         ("Seed of the resampling", R, "plan/seed"), ("Groups for the calibration error", R, "plan/calibration_bins"),
                         ("Other divisions of the pairs", R, "plan/n_other_splits"), ("Trees per Random Forest", R, "settings/RF_TREES"),
                         ("Folds of the cross-validation", R, "stylometry/folds"), ("Random Forest settings tried", R, "stylometry/settings_tried"),
                         ("Shuffles per measure for the permutation importance", R, "settings/IMPORTANCE_REPEATS")):
    t.row(label, literal(src, path))
t.note = "Both results files name the same dataset, scores file, code and plan."

# ----------------------------------------------------------------------------------------------- writing
for t in TABLES:
    if t.rounds_to_one:
        t.note = (t.note + " " if t.note else "") + "Shown as 1.000 but below 1 before rounding: " + "; ".join(t.rounds_to_one) + "."


def tex(text):
    text = text.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("<", r"$<$"), (MINUS, "$-$"), (DASH, "--"), (TIMES, r"$\times$"), ('"', "''")):
        text = text.replace(a, b)
    return text


def tex_heading(text):
    return r"\shortstack{" + r"\\".join(tex(part) for part in text.split("\n")) + "}" if "\n" in text else tex(text)


def tex_cell(text):
    if len(text) >= 40 and " " not in text:                 # a checksum: allow it to break
        return r"\texttt{" + r"\allowbreak{}".join(tex(text[i:i + 16]) for i in range(0, len(text), 16)) + "}"
    return tex(text)


def write_latex(t, folder):
    first = 1 if t.group else 0                              # the group column is not a column in LaTeX
    n = len(t.columns) - first
    stub = t.stub - first
    spec = ["l"] * stub + ["c"] * (n - stub)
    for column, width in t.widths.items():
        spec[column] = r">{\raggedright\arraybackslash}p{" + width + "}"
    out = ["% " + t.key + " | written by make_thesis_tables.py " + SCRIPT_VERSION + r" | needs \usepackage{booktabs}" + (r" and \usepackage{array}" if t.widths else ""),
           r"\begin{table}[htbp]", r"\centering", "\\" + t.size, r"\setlength{\tabcolsep}{" + f"{t.colsep:g}" + "pt}",
           r"\caption{" + tex(t.title) + "}", r"\label{tab:" + t.key.replace("_", "-") + "}",
           r"\begin{tabular}{@{}" + "".join(spec) + "@{}}", r"\toprule"]
    if t.spanners:
        cells, rules, at = [], [], 1
        for label, k in t.spanners:
            cells.append(r"\multicolumn{" + str(k) + "}{c}{" + tex(label) + "}" if label else " & ".join([""] * k))
            if label:
                rules.append(r"\cmidrule(lr){" + f"{at}-{at + k - 1}" + "}")
            at += k
        out += [" & ".join(cells) + r" \\", "".join(rules)]
    out += [" & ".join(tex_heading(c) for c in t.columns[first:]) + r" \\", r"\midrule"]
    for k, (label, rows) in enumerate(t.panels):
        if label:
            if k:
                out.append(r"\addlinespace")
            out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + tex(label) + r"}} \\")
        previous = None
        for cells in rows:
            if t.group and cells[0].text != previous:
                previous = cells[0].text
                out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{" + tex(previous) + r"} \\")
            shown = [tex_cell(c.text) for c in cells[first:]]
            if t.group:
                shown[0] = r"\quad " + shown[0]
            elif t.stub >= 2:                                 # a label that repeats the line above is written once
                if cells[0].text == previous:
                    shown[0] = ""
                previous = cells[0].text
            out.append(" & ".join(shown) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if t.note:
        out += [r"\par\vspace{4pt}", r"\begin{minipage}{\linewidth}\footnotesize", r"\textit{Note.} " + tex(t.note), r"\end{minipage}"]
    out.append(r"\end{table}")
    with open(os.path.join(folder, t.key + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def markdown(t):
    out = [f"### {t.title}", "", f"`{t.key}`", ""]
    for label, rows in t.panels:
        if label:
            out += [f"**{label}**", ""]
        out.append("| " + " | ".join(t.heading(j) for j in range(len(t.columns))) + " |")
        out.append("|" + "|".join(["---"] * len(t.columns)) + "|")
        for cells in rows:
            out.append("| " + " | ".join(c.text.replace("|", "\\|") for c in cells) + " |")
        out.append("")
    if t.note:
        out += [f"*Note.* {t.note}", ""]
    return out


os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
manifest = {"written_by": "make_thesis_tables.py " + SCRIPT_VERSION, "leading_zero": LEADING_ZERO,
            "files": {s.tag: {"name": os.path.basename(s.path), "sha256": s.sha256} for s in (V, R, LC) if s}, "cells": []}
md = ["# Tables of the thesis, written from the results files", "",
      f"Written by `make_thesis_tables.py` ({SCRIPT_VERSION}). Every number is looked up in one of these files:", ""]
md += [f"- {s.tag}: `{os.path.basename(s.path)}` (SHA-256 `{s.sha256}`)" for s in (V, R, LC) if s]
md += ["", "Titles and notes are drafts to rewrite. Each table is also a LaTeX file of the same name in the folder `tables`.", ""]
for where_, heading in (("main", "## For the Results section"), ("appendix", "## For the appendix")):
    md += [heading, ""]
    for t in TABLES:
        if t.where != where_:
            continue
        write_latex(t, os.path.join(OUT, "tables"))
        md += markdown(t)
        for label, rows in t.panels:
            for cells in rows:
                for j, c in enumerate(cells):
                    if c.sources:
                        manifest["cells"].append({"table": t.key, "panel": label, "row": [x.text for x in cells[:t.stub]], "column": t.heading(j), "text": c.text, "sources": c.sources})
with open(os.path.join(OUT, "tables_all.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md).rstrip("\n") + "\n")
with open(os.path.join(OUT, "tables_sources.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=1)
print(f"{len(TABLES)} tables ({sum(t.where == 'main' for t in TABLES)} for the Results section), {len(manifest['cells'])} cells with numbers -> {OUT}")

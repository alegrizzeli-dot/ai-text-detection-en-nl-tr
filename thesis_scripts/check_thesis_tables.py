"""A second look at the tables that make_thesis_tables.py wrote: is every number the number of the results file, and
does every cell stand under the right heading?

Usage: python3 check_thesis_tables.py <output folder of make_thesis_tables.py> <validation json> <test json> [<line check json>]

Written apart from the table script, with its own way of reading the files:
  1. every cell names the places it was read from (tables_sources.json); each place is looked up again here and
     must hold the value that the table script recorded;
  2. the numbers that stand in the cell must be those values, rounded (within half a unit of the last digit shown,
     with the right sign), in the same order, and the cell must hold no other number;
  3. the headings of the cell (table, panel, row, column) must fit the place: a cell in the column "Dutch" must come
     from a Dutch place, a cell in a row "Fast-DetectGPT" from a Fast-DetectGPT place, a cell of the test part from
     the test block of the test file, and so on. The rules are written out below, table by table, independently of
     the table script;
  4. the Markdown file and the LaTeX files show the same cells.
Ends with "ALL CHECKS PASSED" or stops at the first cell that fails.
"""
import json
import os
import re
import sys

folder = sys.argv[1]
FILES = dict(zip(("validation", "test", "line_check"), sys.argv[2:5]))
DATA = {}
for tag, path in FILES.items():
    with open(path, encoding="utf-8") as f:
        DATA[tag] = json.load(f)
with open(os.path.join(folder, "tables_sources.json"), encoding="utf-8") as f:
    manifest = json.load(f)
MINUS, DASH = chr(0x2212), chr(0x2013)


def look_up(tag, path):
    node = DATA[tag]
    for step in path.split("/"):
        node = node[int(step)] if isinstance(node, list) else node[step]
    return node


NUMBER = re.compile("[" + MINUS + r"+<]?\d[\d,]*(?:\.\d+)?")
LANGUAGE = {"English": "en", "Dutch": "nl", "Turkish": "tr"}
DETECTOR = {"Binoculars": "binoculars", "Fast-DetectGPT": "fastdetect", "Stylometric baseline": "stylometric"}
PAIRS = {f"Binoculars {MINUS} Fast-DetectGPT": "binoculars minus fastdetect", f"Binoculars {MINUS} baseline": "binoculars minus stylometric",
         f"Fast-DetectGPT {MINUS} baseline": "fastdetect minus stylometric"}
THRESHOLD = {"As published": "as_shipped", "Own probability of 0.5": "as_shipped", "Fitted on English": "english_5", "Fitted per language": "own_5",
             "Best macro-F1 on training": "best_f1", "Published probability of at least 0.5": "as_shipped", "Own probability of at least 0.5": "as_shipped"}
MAP = {"As published": "as_is", "Own probability": "as_is", "Fitted on English": "english_map", "Fitted per language": "own_map"}
MAP_LONG = {"map fitted on English": "english_map", "map fitted per language": "own_map", "published probability": "as_is", "its own probability": "as_is"}
GENERATOR = {"GPT-4o-mini": "gpt-4o-mini", "Llama-3-8B": "llama-3-8b"}
WINDOW = {"Whole text": "", "First 512 tokens": "_512", "First 100 words": "_100w"}
GROUP = {"Pairs with a GPT-4o-mini text": "by_generator_of_the_pair/gpt-4o-mini", "Pairs with a Llama-3-8B text": "by_generator_of_the_pair/llama-3-8b",
         f"100{DASH}149 words": "by_length_in_words/100-149", f"150{DASH}199 words": "by_length_in_words/150-199", f"200{DASH}250 words": "by_length_in_words/200-250",
         "Shortened to match its pair": "by_shortened/shortened", "Not shortened": "by_shortened/not shortened"}
GAP = {f"Dutch {MINUS} English": "nl", f"Turkish {MINUS} English": "tr", f"Turkish gap {MINUS} Dutch gap": "turkish_gap_minus_dutch_gap"}
MEASURE = {"AUROC": "auroc", "False-positive rate at the threshold fitted on English (percentage points)": "fpr_english_5",
           "Calibration error under the map fitted on English": "ece_english_map"}
STAT = {"Mean": "mean", "Standard deviation": "sd", "Lowest": "lowest", "Highest": "highest"}
TEST = {"Mean difference": "mean_difference", "t": "t", "p": "p", "p, Bonferroni": "p_bonferroni"}
CALIBRATION = {"ECE": ["ece/estimate", "ece/low", "ece/high"], "Chance: mean": ["ece_if_perfectly_calibrated/mean"], "Chance: 95th pct.": ["ece_if_perfectly_calibrated/p95"],
               "Brier score": ["brier/estimate"], f"Mean prob. {MINUS} share AI": ["mean_probability_minus_share_of_ai"], "Groups": ["reliability"]}
INTERVAL = ["estimate", "low", "high"]
VERSION = {"All 24 measures, one model per language (the baseline)": None, "Without the sentence measures (19 measures)": "stylometric:without_sentences",
           "Punctuation marks and characters only (13 measures)": "stylometric:marks_and_characters", "Sentence measures only (5 measures)": "stylometric:sentences_only",
           "All 24 measures, one model for the three languages (not used)": "stylometric_other_variant"}
IMPORTANCE = {"Sentences (5 measures)": "sentences", "Punctuation marks (9 measures)": "marks", "Characters (4 measures)": "characters", "Vocabulary (4 measures)": "vocabulary",
              "Function words (2 measures)": "function_words"}
counts = {"cells": 0, "places": 0, "numbers": 0, "cells_with_expected_places": 0}


def fail(cell, why):
    raise SystemExit(f"FAILED: {why}\n   table {cell['table']} | panel {cell['panel']} | row {cell['row']} | column {cell['column']} | shown: {cell['text']}\n   places: {cell['sources']}")


def expected_places(cell):
    """The places a cell must have been read from, worked out from its headings alone: (file, [paths]) or None when
    this table has no rule (then the cell is checked by value only, and the table is named at the end)."""
    key, panel, row, column = cell["table"], cell["panel"] or "", cell["row"], cell["column"]

    def interval(prefix):
        return [prefix + "/" + k for k in INTERVAL]

    if key == "table_4_auroc_and_macro_f1":
        part = row[1].lower()
        middle = "auroc/{d}/{l}" if panel.startswith("Panel A") else "lines/{d}/best_f1/{l}/macro_f1"
        return part, interval(f"{part}/" + middle.format(d=DETECTOR[row[0]], l=LANGUAGE[column]))
    if key == "table_5_false_positive_rates_and_ai_texts_found":
        language, kind = column.split(": ")
        base = f"test/lines/{DETECTOR[row[0]]}/{THRESHOLD[row[1]]}/{LANGUAGE[language]}"
        return "test", {"Human called AI": interval(base + "/fpr"), "AI found": [base + "/tpr/estimate"]}[kind]
    if key == "table_6_calibration_error":
        base = f"test/calibration/{DETECTOR[row[0]]}/{MAP[row[1]]}/{LANGUAGE[column]}"
        return "test", [base + "/ece/estimate", base + "/ece_if_perfectly_calibrated/p95"]
    if key in ("appendix_false_positive_rates_and_calibration_test", "appendix_false_positive_rates_and_calibration_validation"):
        part = "validation" if key.endswith("validation") else "test"
        d, l = DETECTOR[row[0]], LANGUAGE[column]
        if panel.startswith("Panel C"):
            base = f"{part}/calibration/{d}/{MAP[row[1]]}/{l}"
            return part, [base + "/ece/estimate", base + "/ece_if_perfectly_calibrated/p95"]
        rate = "fpr" if panel.startswith("Panel A: Human texts called AI") else "tpr"
        assert panel.startswith(("Panel A: Human texts called AI (false-positive rate", "Panel B: AI texts found (true-positive rate"))
        return part, interval(f"{part}/lines/{d}/{THRESHOLD[row[1]]}/{l}/{rate}")
    if key == "table_7_gaps_to_english":
        return "test", interval(f"test/difference_to_english/{DETECTOR[row[0]]}/{MEASURE[panel]}/{GAP[column]}")
    if key == "appendix_auroc_differences_between_detectors":
        part = row[0].lower()
        return part, interval(f"{part}/auroc_difference_between_detectors/{LANGUAGE[row[1]]}/{PAIRS[column]}")
    if key == "appendix_auroc_per_generator":
        part = "test" if panel.startswith("Test part") else "validation"
        assert panel.startswith(("Test part", "Validation part"))
        return part, interval(f"{part}/per_generator/{DETECTOR[row[0]]}/{LANGUAGE[column]}/{GENERATOR[row[1]]}")
    if key == "appendix_auroc_by_window":
        d = DETECTOR[row[0]]
        return "test", interval(f"test/windows/{d}/{d}{WINDOW[row[1]]}/{LANGUAGE[column]}")
    if key == "appendix_counts_at_the_thresholds":
        d, l = DETECTOR[row[0]], LANGUAGE[column]
        if row[1].startswith("The same, every score lowered by "):
            base = f"test/fastdetect_lowered/{l}"
        elif row[1].startswith("Published low-false-positive threshold ("):
            base = f"test/lines/{d}/as_shipped_low_fpr/{l}"
        elif row[1].startswith("Published threshold ("):
            base = f"test/lines/{d}/as_shipped/{l}"
        else:
            base = f"test/lines/{d}/{THRESHOLD[row[1]]}/{l}"
        return "test", [base + "/fp", base + "/tp"]
    if key == "appendix_fitted_thresholds":
        d, kind = DETECTOR[row[0]], THRESHOLD[row[1]]
        return "test", [f"fitted_on_training/{d}/thresholds/{kind}" + ("" if kind == "english_5" else "/" + LANGUAGE[column])]
    if key == "appendix_fitted_maps":
        return "test", [f"fitted_on_training/{DETECTOR[row[0]]}/maps/own_map/{LANGUAGE[row[1]]}/{column.lower()}"]
    if key == "appendix_calibration_detail":
        name, kind = row[0].split(": ")
        base = f"test/calibration/{DETECTOR[name]}/{MAP_LONG[kind]}/{LANGUAGE[row[1]]}"
        return "test", [base + "/" + k for k in CALIBRATION[column]]
    if key == "appendix_calibration_english_map_against_own_map":
        part = row[0].lower()
        return part, interval(f"{part}/calibration_english_map_minus_own_map/{DETECTOR[row[1]]}/{LANGUAGE[column]}")
    if key == "appendix_largest_difference_in_false_positive_rate":
        part = row[0].lower()
        return part, interval(f"{part}/largest_difference_in_false_positive_rate/{DETECTOR[column]}")
    if key == "appendix_errors_by_group":
        language, kind = column.split(": ")
        if panel.startswith("Number of texts in the group"):
            return "test", [f"test/errors/binoculars/by_language/{LANGUAGE[language]}/{GROUP[row[0]]}/" + {"Human called AI": "human_texts", "AI missed": "ai_texts"}[kind]]
        return "test", [f"test/errors/{DETECTOR[panel]}/by_language/{LANGUAGE[language]}/{GROUP[row[0]]}/" + {"Human called AI": "false_positive_rate", "AI missed": "false_negative_rate"}[kind]]
    if key == "appendix_correlation_within_class":
        prop = {"Panel A: Words per sentence": "words_per_sentence", "Panel B: Length of the text in words": "n_words"}[panel]
        return "test", interval(f"test/correlation_within_class/{DETECTOR[row[0]]}/{prop}/{LANGUAGE[column]}/{row[1].lower()}")
    if key == "appendix_score_quantiles":
        turned = row[0] == "Binoculars"                     # the file holds minus the Binoculars score, so its percentiles are mirrored
        q = {"5%": "95" if turned else "5", "25%": "75" if turned else "25", "Median": "50", "75%": "25" if turned else "75", "95%": "5" if turned else "95"}[column]
        return "test", [f"test/distributions/{DETECTOR[row[0]]}/by_language/{LANGUAGE[row[1]]}/{row[2].lower()}/quantiles/{q}"]
    if key == "appendix_stylometric_versions":
        part = row[1].lower()
        version = VERSION[row[0]]
        return part, interval(f"{part}/auroc/stylometric/{LANGUAGE[column]}" if version is None else f"stylometry/{part}/{version}/{LANGUAGE[column]}")
    if key == "appendix_stylometric_importance":
        return "validation", [f"stylometry/importance_on_validation/{LANGUAGE[column]}/by_group/{IMPORTANCE[row[0]]}"]
    if key == "appendix_stylometric_top_measures":
        by = look_up("validation", f"stylometry/importance_on_validation/{LANGUAGE[row[0]]}/by_measure")
        name = sorted(by, key=lambda k: by[k], reverse=True)[int(row[1]) - 1]
        if row[2] != name[0].upper() + name[1:]:
            fail(cell, f"rank {row[1]} in {row[0]} is '{name}'")
        return "validation", [f"stylometry/importance_on_validation/{LANGUAGE[row[0]]}/by_measure/{name}"]
    if key == "appendix_stylometric_medians":
        language, kind = column.split(": ")
        measure = row[0][0].lower() + row[0][1:]
        group = {"Sentences": "sentences", "Punctuation marks": "marks", "Characters": "characters", "Vocabulary": "vocabulary", "Function words": "function_words"}[panel]
        if measure not in look_up("validation", f"stylometry/groups/{group}"):
            fail(cell, f"'{measure}' is not a measure of the group '{group}'")
        return "validation", [f"stylometry/medians_training_and_validation/{LANGUAGE[language]}|{ {'Human': 'human', 'AI': 'AI'}[kind]}/{measure}"]
    if key == "appendix_stylometric_parameter_grid":
        where = "stylometry/variants/one_model" if column == "One model" else f"stylometry/variants/per_language/{LANGUAGE[column]}"
        wanted = ("none" if row[0] == "no limit" else int(row[0]), int(row[1]), {"square root": "sqrt", "half": 0.5}[row[2]])
        grid = look_up("test", where + "/table")
        index = [i for i, g in enumerate(grid) if (g["max_depth"], g["min_samples_leaf"], g["max_features"]) == wanted]
        if len(index) != 1:
            fail(cell, "the setting of the row is not exactly one line of the tuning table")
        best = look_up("test", where + "/best")
        is_best = ("none" if best["max_depth"] is None else best["max_depth"], best["min_samples_leaf"], best["max_features"]) == wanted
        if cell["text"].endswith("*") != is_best:
            fail(cell, "the star must mark the setting that was used, and only that one")
        if is_best and grid[index[0]]["auroc_cross_validation"] != max(g["auroc_cross_validation"] for g in grid):
            fail(cell, "the setting used is not the best of its column")
        return "test", [f"{where}/table/{index[0]}/auroc_cross_validation"]
    if key == "appendix_other_divisions_auroc":
        d, l = DETECTOR[row[0]], LANGUAGE[row[1]]
        return "test", [f"test/auroc/{d}/{l}/estimate" if column == "Division of the thesis" else f"other_divisions/auroc/{d}/{l}/{STAT[column]}"]
    if key == "appendix_other_divisions_tests":
        return "test", [f"other_divisions/tests/{LANGUAGE[row[0]]}/{PAIRS[row[1]]}/{TEST[column]}"]
    if key == "appendix_check_of_the_five_percent_threshold":
        part = {"Test part": "test", "Validation part": "val"}[panel]
        d = DETECTOR[row[0]]
        base = f"check/three_languages_together/{d}/{part}" if row[1] == "All three" else f"check/by_detector_and_language/{d}/{LANGUAGE[row[1]]}/{part}"
        od = base + "/other_divisions/"
        return "line_check", {"Division of the thesis": [base + "/frozen_division/above", base + "/texts", base + "/frozen_division/rate"],
                              "Other divisions: mean": [od + "mean_above", od + "mean_rate"], "2.5th to 97.5th percentile": [od + "low_above", od + "high_above"],
                              "Lowest to highest": [od + "lowest_above", od + "highest_above"],
                              "At least as high": [od + "divisions_at_least_as_high_as_frozen", od + "share_at_least_as_high_as_frozen"]}[column]
    return None


unruled = set()
for cell in manifest["cells"]:
    counts["cells"] += 1
    key, text = cell["table"], cell["text"]
    # ---- 1. the places hold the recorded values
    for s in cell["sources"]:
        found = look_up(s["file"], s["path"])
        found = len(found) if s.get("length") else found
        if found != s["value"] or isinstance(found, bool) or (found is None) != (s["value"] is None):
            fail(cell, f"{s['file']}:{s['path']} holds {found!r}, the table script recorded {s['value']!r}")
        counts["places"] += 1
    # ---- 2. the numbers shown are those values, rounded, in order, and nothing else
    if all(s.get("literal") for s in cell["sources"]):
        if text != str(cell["sources"][0]["value"]) or len(cell["sources"]) != 1:
            fail(cell, "the text is not the value of the file")
    else:
        empty = [s for s in cell["sources"] if s["value"] is None]              # a place without a number is shown as a dash
        if text.count(DASH) != len(empty):
            fail(cell, f"{text.count(DASH)} dashes shown, {len(empty)} places without a number")
        with_number = [s for s in cell["sources"] if s["value"] is not None]
        shown = NUMBER.findall(text)
        if len(shown) != len(with_number):
            fail(cell, f"{len(shown)} numbers shown, {len(with_number)} places with a number")
        for token, s in zip(shown, with_number):
            value = s["value"]
            if s.get("p") and value < 0.001:
                if token != "<0.001":
                    fail(cell, "a p-value under 0.001 must be shown as <0.001")
                continue
            if token.startswith("<"):
                fail(cell, "'<' on a value that is not under 0.001")
            number = float(token.replace(MINUS, "-").replace(",", ""))
            target = value * s.get("scale", 1)
            digits = len(token.split(".")[1]) if "." in token else 0
            if digits != s.get("decimals", digits):
                fail(cell, f"{token} has {digits} decimals, {s.get('decimals')} were meant")
            if abs(number - target) > 0.5 * 10 ** (-digits) + 1e-9:
                fail(cell, f"{token} is not {target!r} rounded to {digits} decimals")
            if number != 0 and (number < 0) != (target < 0):
                fail(cell, f"{token} has the wrong sign for {target!r}")
            counts["numbers"] += 1
    # ---- 3. the headings fit the places
    expected = expected_places(cell)
    if expected is None:
        unruled.add(key)
    else:
        tag, paths = expected
        got = [(s["file"], s["path"]) for s in cell["sources"]]
        if got != [(tag, p) for p in paths]:
            fail(cell, f"by its headings the cell belongs to {tag}: {paths}")
        turned = key in ("appendix_score_quantiles", "appendix_fitted_thresholds") and cell["row"][0] == "Binoculars"
        if any((s.get("scale", 1) == -1) != turned for s in cell["sources"]):
            fail(cell, "only Binoculars scores and thresholds are shown with their sign turned back")
        counts["cells_with_expected_places"] += 1

# ---- 4. the Markdown file and the LaTeX files show the same cells
with open(os.path.join(folder, "tables_all.md"), encoding="utf-8") as f:
    markdown = f.read()
latex = {}
for name in sorted(os.listdir(os.path.join(folder, "tables"))):
    with open(os.path.join(folder, "tables", name), encoding="utf-8") as f:
        latex[name[:-4]] = f.read()
tables = sorted({c["table"] for c in manifest["cells"]})
if sorted(latex) != tables:
    raise SystemExit(f"FAILED: LaTeX files {sorted(set(latex) ^ set(tables))} do not match the tables with numbers")
for cell in manifest["cells"]:
    if "| " + cell["text"].replace("|", "\\|") + " |" not in markdown:
        fail(cell, "the cell is not in the Markdown file")
    as_latex = cell["text"].replace("%", r"\%").replace("<", "$<$").replace(MINUS, "$-$").replace(DASH, "--")
    if len(cell["text"]) >= 40 and " " not in cell["text"]:
        as_latex = r"\allowbreak{}".join(cell["text"][i:i + 16] for i in range(0, len(cell["text"]), 16))
    if as_latex not in latex[cell["table"]]:
        fail(cell, "the cell is not in its LaTeX file")
for name, source in latex.items():
    if source.count(r"\begin{tabular}") != 1 or source.count(r"\end{tabular}") != 1 or source.count(r"\toprule") != 1 or source.count(r"\bottomrule") != 1:
        raise SystemExit(f"FAILED: {name}.tex is not one complete table")
    body = source.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
    spec = source.split(r"\begin{tabular}{@{}", 1)[1].split("@{}}")[0]
    n_columns = len(re.sub(r">\{[^}]*\}|\{[^}]*\}", "", spec))
    for line in body.split("\n"):
        if line.endswith(r"\\") and not line.startswith(r"\multicolumn"):
            if line.count(" & ") != n_columns - 1:
                raise SystemExit(f"FAILED: {name}.tex has a row with {line.count(' & ') + 1} cells, the table has {n_columns} columns: {line[:80]}")

print(f"{len(tables)} tables | {counts['cells']} cells | {counts['places']} places looked up again | {counts['numbers']} numbers compared | "
      f"{counts['cells_with_expected_places']} cells whose places follow from their headings")
print("tables whose cells were checked by value only (no heading rule):", sorted(unruled) or "none")
print("ALL CHECKS PASSED")

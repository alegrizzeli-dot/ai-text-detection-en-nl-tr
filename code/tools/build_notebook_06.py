"""Writes notebook 06 (the evaluation of dataset v1.2 by the evaluation plan), cell by cell.

Usage: python3 build_notebook_06.py <notebook file to write> <name of the code zip that the intro tells him to upload>
                                    [draft | <when the plan was decided>] [<what the intro says about the run time>]

"draft" (the default): the evaluation plan is not decided, so the notebook stops in its second code cell.
With a date and time in its place (for example "21 Nov 2026, 16:05"), the notebook is unlocked and carries that
date in its settings and in its results file. tests/test_notebook_06.py checks that the notebook in the package is
what this script writes.

The notebook is written here cell by cell. It computes results in two stages with one switch (OPEN_TEST): with the
switch off, the test part is dropped right after the files are read and nothing later can reach it.
"""
import ast
import json
import os
import sys

OUT, code_zip = sys.argv[1], sys.argv[2]
DECIDED = sys.argv[3] if len(sys.argv) > 3 else "draft"
RUN_TIME_NOTE = sys.argv[4] if len(sys.argv) > 4 else "about five to ten minutes"
cells = []


def md(text):
    cells.append(("markdown", text.strip("\n"), None))


def code(text, tags=None):
    cells.append(("code", text.strip("\n"), tags))


md(r"""
# 06 — Results for dataset v1.2 (the evaluation plan, step by step)
DRAFT_NOTE
**What this notebook does.** It takes the frozen dataset v1.2 and the detector scores of 21 Nov and computes the
results the way the evaluation plan says. This is the notebook that produces performance numbers. It runs on a
CPU: no GPU and no key is needed.

**Two stages, one switch.** In the settings cell, `OPEN_TEST = False` means: thresholds, probability maps and the
Random Forest are fitted on the **training part**, and results are shown for the **validation part**. The test
part is dropped as soon as the files are read, so nothing in this run can look at it. Only after the validation
results have been looked at is the switch set to `True`, once, for the final numbers.

**Before you start**
1. Upload three files in the Files pane on the left and wait until all uploads have finished:
   - `CODE_ZIP_NAME` (the code package);
   - `dataset_v1_2_outputs.zip` (the frozen dataset; the texts are needed for the stylometric measures);
   - `detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip`, the zip you kept from the detector
     run (or the scores file `detector_scores__v1_2__….csv` alone).
   The notebook checks the dataset and the scores file by their SHA-256 and stops if either is another file.
2. `Runtime → Run all`. The Random Forest takes most of the time (RUN_TIME_NOTE).

**What it writes** (numbers and names of measures only; no text of the dataset, no id of a text)
- `results__v1_2__validation__….json` (or `…__test__…` in the second stage): every number of the plan;
- two pictures per stage: the score distributions and the reliability curves.

**What to send to the chat afterwards:** the `results__….json` file. Not `dataset_v1_2_outputs.zip`.

Never paste a token or key anywhere; this notebook asks for none.
""".replace("CODE_ZIP_NAME", code_zip))

md("## 1. Settings (the only cell to edit; for the first stage nothing has to be changed)")
code(r'''
USE_DRIVE = False        # False: use files uploaded to this session (Files pane). True: use Google Drive.
WORK_DIR = "/content"
DRIVE_DIR = "/content/drive/MyDrive/thesis"      # only used when USE_DRIVE is True

PLAN_DECIDED_ON = PLAN_DECIDED_VALUE
OPEN_TEST = False        # False: training and validation only; the test part is dropped right after reading.
                         # True: also the final numbers on the test part. Set it ONCE, after the validation
                         # results have been looked at and nothing in the plan is to change any more.

DATASET_VERSION = "v1.2"                         # frozen on 21 Nov 2026
DATASET_FILE = "dataset_v1_2.jsonl"              # it is inside dataset_v1_2_outputs.zip
DATASET_SHA256 = "6e520fe3b489868b1248bafbb535c1364c3e4495160af229fe4e3fce30d0d506"
SCORES_SHA256 = "0e44c494366933bbb40f409f4432ecbf29a9829104e7a8c6ebfb56870060abfa"      # detector run of 21 Nov 2026 (12:26 UTC)
REQUIRED_EVALUATION_CODE = "2026-11-21b"
REQUIRED_STYLOMETRY_CODE = "2026-11-21b"

RF_TREES = 300                                   # trees in every Random Forest
IMPORTANCE_REPEATS = 20                          # how often each measure is shuffled for the permutation importance
STYLOMETRIC_MODEL = "better on validation"       # the plan (choice 7): one model for all three languages or one per
                                                 # language, whichever does better on the validation part.
                                                 # "one_model" or "per_language" fixes it by hand.
PLAN_CHANGES = {}                                # empty: every choice as written in the evaluation plan (evaluation.PLAN)
''', tags=["settings"])

md("## 2. Session")
code(r'''
import datetime, glob, hashlib, io, json, os, platform, re, sys, time, zipfile

import numpy as np
import pandas as pd

START = datetime.datetime.now(datetime.timezone.utc)
T0 = time.time()
DATASET_TAG = DATASET_VERSION.replace(".", "_")
STAGE = "test" if OPEN_TEST else "validation"
RUN_TAG = f"{DATASET_TAG}__{STAGE}__{START:%Y%m%d-%H%M}"
if not PLAN_DECIDED_ON:
    raise RuntimeError("The evaluation plan (the nine choices) is not decided yet, so this notebook is a draft: no file was read and "
                       "nothing was computed. Answer the nine choices in the chat first; Claude then sends the notebook to run.")
if STYLOMETRIC_MODEL not in ("better on validation", "one_model", "per_language"):
    raise RuntimeError('STYLOMETRIC_MODEL must be "better on validation", "one_model" or "per_language".')
print("run:", RUN_TAG, "| evaluation plan decided on", PLAN_DECIDED_ON)
print("The test part is OPEN: this run also computes the final numbers." if OPEN_TEST
      else "The test part is closed: this run fits on the training part and reports the validation part.")
''')

md(r"""
## 3. Files

The code package, the frozen dataset and the scores file are looked for among the uploaded files, inside uploaded
zips, and inside zips that lie in such a zip (a folder downloaded from Drive is a zip of zips). The dataset and
the scores file are accepted only with the SHA-256 written in the settings cell.
""")
code(r'''
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    SEARCH = [(DRIVE_DIR, True), (WORK_DIR, False)]      # (folder, also look into its sub-folders)
    OUT_DIR = os.path.join(DRIVE_DIR, "results", DATASET_TAG)
else:
    SEARCH = [(WORK_DIR, False)]
    OUT_DIR = os.path.join(WORK_DIR, "evaluation_outputs")
os.makedirs(OUT_DIR, exist_ok=True)
UNPACK_DIR = os.path.join(WORK_DIR, "_unpacked")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def loose_files():
    for folder, deep in SEARCH:
        pattern = os.path.join(folder, "**", "*") if deep else os.path.join(folder, "*")
        for path in sorted(glob.glob(pattern, recursive=deep)):
            if os.path.isfile(path) and not path.startswith((UNPACK_DIR + os.sep, OUT_DIR + os.sep)):
                yield path


def zips():
    """Every zip among the files and every zip that lies inside one of them: (where, the opened zip)."""
    for path in loose_files():
        if not path.lower().endswith(".zip"):
            continue
        try:
            outer = zipfile.ZipFile(path)
        except zipfile.BadZipFile:
            print("not a readable zip, skipped:", os.path.basename(path))
            continue
        with outer:
            yield os.path.basename(path), outer
            for member in outer.namelist():
                if member.lower().endswith(".zip"):
                    try:
                        inner = zipfile.ZipFile(io.BytesIO(outer.read(member)))
                    except zipfile.BadZipFile:
                        continue
                    with inner:
                        yield os.path.basename(path) + " > " + member.replace("\\", "/").rsplit("/", 1)[-1], inner


def every_file():
    """Every loose file and every file inside a zip: (where, its name, a function that reads it)."""
    for path in loose_files():
        if not path.lower().endswith(".zip"):
            yield "the uploaded files", os.path.basename(path), (lambda p=path: open(p, "rb").read())
    for where, z in zips():
        for member in z.namelist():
            if not member.endswith("/") and not member.lower().endswith(".zip"):
                yield where, member.replace("\\", "/").rsplit("/", 1)[-1], (lambda z=z, m=member: z.read(m))


def find(is_wanted, wanted_sha, what, advice):
    """The bytes of the file with this SHA-256, among the files whose name passes the test."""
    seen = []
    for where, name, read in every_file():
        if is_wanted(name):
            data = read()
            if sha256(data) == wanted_sha:
                return data, where, name
            seen.append(f"  {name} (in {where}): SHA-256 starts with {sha256(data)[:8]}")
    raise RuntimeError(f"{what} was not found (its SHA-256 starts with {wanted_sha[:8]}). Found instead:\n"
                       + ("\n".join(seen) or "  no file of that name") + "\n" + advice)


def unpack_code():
    """The code package: a zip that holds src/evaluation.py in the version asked for. Its src folder is unpacked."""
    seen = []
    for where, z in zips():
        tidy = {m.replace("\\", "/"): m for m in z.namelist()}
        for name in sorted(n for n in tidy if n == "src/evaluation.py" or n.endswith("/src/evaluation.py")):
            prefix = name[: -len("evaluation.py")]
            found = re.search(r'^MODULE_VERSION = "([^"]+)"', z.read(tidy[name]).decode("utf-8"), re.M)
            version = found.group(1) if found else None
            if version != REQUIRED_EVALUATION_CODE:
                seen.append(f"{where}: evaluation code of version {version}")
                continue
            target = os.path.join(UNPACK_DIR, "code_" + sha256((where + "|" + prefix).encode())[:10])
            os.makedirs(target, exist_ok=True)
            hashes = {}
            for n, member in sorted(tidy.items()):
                if n.startswith(prefix) and n.endswith(".py") and "/" not in n[len(prefix):]:
                    data = z.read(member)
                    hashes[n[len(prefix):]] = sha256(data)
                    with open(os.path.join(target, n[len(prefix):]), "wb") as out:
                        out.write(data)
            version_file = prefix[: -len("src/")] + "VERSION"
            package = z.read(tidy[version_file]).decode("utf-8").strip() if version_file in tidy else "unknown"
            return target, where, package, hashes
    raise RuntimeError(f"The code package with the evaluation code (version {REQUIRED_EVALUATION_CODE}) was not found; found: "
                       + ("; ".join(seen) or "no zip with src/evaluation.py")
                       + ". Upload the code zip named at the top of this notebook, then run all again.")


CODE_DIR, CODE_ZIP, PACKAGE, CODE_FILES = unpack_code()
MODULES = ("detectors", "evalkit", "evaluation", "stylometry", "cue_scan", "textprep")
for name in MODULES:                                     # after a new upload in the same session: the new files, not the old ones
    sys.modules.pop(name, None)
sys.path.insert(0, CODE_DIR)
import detectors as D
import evaluation as ev
import stylometry as st
if st.MODULE_VERSION != REQUIRED_STYLOMETRY_CODE:
    raise RuntimeError(f"stylometry.py has version {st.MODULE_VERSION}, not {REQUIRED_STYLOMETRY_CODE}. Upload the code zip named at the top.")
if set(PLAN_CHANGES) - set(ev.PLAN):
    raise RuntimeError(f"PLAN_CHANGES names something the plan does not have: {sorted(set(PLAN_CHANGES) - set(ev.PLAN))}")
PLAN = {**ev.PLAN, **PLAN_CHANGES}
print("code package", PACKAGE, "from", CODE_ZIP, "| evaluation", ev.MODULE_VERSION, "| stylometry", st.MODULE_VERSION)

dataset_bytes, dataset_from, _ = find(
    lambda name: name == DATASET_FILE, DATASET_SHA256, f"The frozen dataset {DATASET_VERSION}",
    "Upload dataset_v1_2_outputs.zip, the file that notebook 04d gave you on 21 Nov, then run all again.")
scores_bytes, scores_from, SCORES_NAME = find(
    lambda name: name.startswith("detector_scores__") and name.endswith(".csv"), SCORES_SHA256,
    "The scores file of the detector run of 21 Nov",
    "Upload the zip you kept from that run (detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip) "
    "or its scores file, then run all again.")
print(f"dataset {DATASET_VERSION} found in {dataset_from}; scores file {SCORES_NAME} found in {scores_from}; both by their SHA-256")
print("results go to:", OUT_DIR)
''')

md(r"""
## 4. One table: every text with its scores

The scores are joined to the texts by their ids. Binoculars is turned round, so that for every detector a
higher score means "more like AI". **With `OPEN_TEST = False` the test part is dropped here**, texts and scores
alike; the cells below never see it.
""")
code(r'''
rows = [json.loads(line) for line in dataset_bytes.decode("utf-8").splitlines() if line.strip()]
scores = pd.read_csv(io.BytesIO(scores_bytes))
info = pd.DataFrame([{k: r[k] for k in ("text_id", "pair_id", "language", "pair_generator", "split", "label", "generator", "n_words", "was_cut")}
                     for r in rows])
if len(info) != len(scores) or set(info["text_id"]) != set(scores["text_id"]) or info["text_id"].duplicated().any():
    raise RuntimeError("The scores file does not belong to this dataset: the text ids differ. Do not go on; send Claude this line.")
check = info.merge(scores[["text_id", "pair_id", "language", "label", "split"]], on="text_id", suffixes=("", "_in_scores"), validate="one_to_one")
for column in ("pair_id", "language", "label", "split"):
    if (check[column] != check[column + "_in_scores"]).any():
        raise RuntimeError(f"Dataset and scores file disagree on '{column}' of some texts. Do not go on; send Claude this line.")
frame = info.merge(ev.oriented(scores), on="text_id", validate="one_to_one")
score_columns = [c for c in frame.columns if c.startswith(("binoculars", "fastdetect"))]
if not np.isfinite(frame[score_columns].to_numpy()).all():
    raise RuntimeError("A score is not a finite number. Do not go on; send Claude this line.")
texts = {r["text_id"]: r["text"] for r in rows}
N_TEXTS_IN_FILE = len(frame)
del rows, scores, info, check, dataset_bytes, scores_bytes

if not OPEN_TEST:
    frame = frame[frame["split"] != "test"].reset_index(drop=True)
    texts = {t: texts[t] for t in frame["text_id"]}
    assert "test" not in set(frame["split"])
COUNTS = frame.groupby(["language", "split", "label"]).size().unstack("label").rename(columns={0: "human", 1: "AI"})
print(f"{N_TEXTS_IN_FILE} texts in the files; {len(frame)} in this run:")
print(COUNTS.to_string())
''')

md(r"""
## 5. The stylometric baseline (choice 7)

For every text 24 simple measures are taken (sentences, marks, characters, vocabulary, function words). A Random
Forest is tuned on the training part by 5-fold cross-validation that keeps the two texts of a pair together,
once as **one model for all three languages** and once as **one model per language**; the better one on the
validation part is used. A training text gets the score it received while it was held out, because a forest
knows the texts it was fitted on by heart. Three reduced versions show how far one kind of measure alone goes.
""")
code(r'''
t0 = time.time()
lang, y, part = frame["language"].to_numpy(), frame["label"].to_numpy(), frame["split"].to_numpy()
X = st.table([{"text": texts[t], "language": l} for t, l in zip(frame["text_id"], lang)])
del texts                                               # from here on the notebook holds numbers only
if not np.isfinite(X).all():
    raise RuntimeError("A stylometric measure is not a finite number for some text. Do not go on; send Claude this line.")
frame["words_per_sentence"] = X[:, st.FEATURES.index("words per sentence")]
XP = st.with_language(X, lang, ev.LANGUAGES)            # the measures plus three columns that name the language
FLAGS = list(range(len(st.FEATURES), XP.shape[1]))
train, val = part == "train", part == "val"
fold = np.full(len(frame), -1)
fold[train] = st.folds_by_pair(frame.loc[train, "pair_id"].tolist(),
                               (frame.loc[train, "language"] + "|" + frame.loc[train, "pair_generator"]).tolist())

STYLO = {"measures": list(st.FEATURES), "groups": {g: list(v) for g, v in st.GROUPS.items()},
         "versions": {v: list(g) for v, g in st.VERSIONS.items()}, "trees": RF_TREES, "folds": st.N_FOLDS,
         "settings_tried": len(st.GRID), "function_words": st.STOP_WORDS_SOURCE, "variants": {}}
prob, BEST, MODELS = {}, {}, {}

tuned = st.tune(XP[train], y[train], fold[train], lang[train], n_trees=RF_TREES)            # one model for all three languages
MODELS["one_model"] = st.forest(tuned["best"], RF_TREES).fit(XP[train], y[train])
p = MODELS["one_model"].predict_proba(XP)[:, 1]
p[train] = tuned["held_out"]
prob["one_model"], BEST["one_model"] = p, tuned["best"]
STYLO["variants"]["one_model"] = {"best": tuned["best"], "auroc_cross_validation": tuned["auroc_cross_validation"], "table": tuned["table"]}

p, BEST["per_language"], MODELS["per_language"] = np.full(len(frame), np.nan), {}, {}
STYLO["variants"]["per_language"] = {}
for l in ev.LANGUAGES:                                                                        # one model per language
    here = lang == l
    tuned = st.tune(X[here & train], y[here & train], fold[here & train], lang[here & train], n_trees=RF_TREES)
    MODELS["per_language"][l] = st.forest(tuned["best"], RF_TREES).fit(X[here & train], y[here & train])
    p[here] = MODELS["per_language"][l].predict_proba(X[here])[:, 1]
    p[here & train] = tuned["held_out"]
    BEST["per_language"][l] = tuned["best"]
    STYLO["variants"]["per_language"][l] = {"best": tuned["best"], "auroc_cross_validation": tuned["auroc_cross_validation"], "table": tuned["table"]}
prob["per_language"] = p

on_validation = {v: {l: ev.auroc_ha(prob[v][val & (lang == l) & (y == 0)], prob[v][val & (lang == l) & (y == 1)]) for l in ev.LANGUAGES} for v in prob}
mean_validation = {v: float(np.mean(list(on_validation[v].values()))) for v in prob}
if STYLOMETRIC_MODEL == "better on validation":
    CHOSEN = "one_model" if mean_validation["one_model"] >= mean_validation["per_language"] else "per_language"
else:
    CHOSEN = STYLOMETRIC_MODEL
OTHER = "per_language" if CHOSEN == "one_model" else "one_model"
frame["stylometric"] = prob[CHOSEN]
frame["stylometric_other_variant"] = prob[OTHER]
STYLO["chosen"] = {"variant": CHOSEN, "how": STYLOMETRIC_MODEL, "mean_auroc_on_validation": mean_validation, "auroc_on_validation": on_validation}


def fit_and_score(columns, fit_rows):
    """The chosen variant with its settings, fitted on some rows with some of the measures; its probability for every text."""
    out = np.full(len(X), np.nan)
    if CHOSEN == "one_model":
        Z = XP[:, list(columns) + FLAGS]
        out = st.forest(BEST["one_model"], RF_TREES).fit(Z[fit_rows], y[fit_rows]).predict_proba(Z)[:, 1]
    else:
        for l in ev.LANGUAGES:
            here = lang == l
            model = st.forest(BEST["per_language"][l], RF_TREES).fit(X[here & fit_rows][:, columns], y[here & fit_rows])
            out[here] = model.predict_proba(X[here][:, columns])[:, 1]
    return out


for version in st.VERSIONS:                              # the three reduced versions, with the settings of the full model
    if version != "all":
        p = fit_and_score(st.columns(version), train)
        p[train] = np.nan                                # a forest knows its training texts by heart: never used
        frame["stylometric:" + version] = p

if CHOSEN == "one_model":
    STYLO["importance_on_validation"] = st.importance(MODELS["one_model"], XP[val], y[val], lang[val],
                                                      list(st.FEATURES) + ["language is " + l for l in ev.LANGUAGES], IMPORTANCE_REPEATS)
else:
    STYLO["importance_on_validation"] = {l: st.importance(MODELS["per_language"][l], X[val & (lang == l)], y[val & (lang == l)],
                                                           lang[val & (lang == l)], list(st.FEATURES), IMPORTANCE_REPEATS) for l in ev.LANGUAGES}
medians = pd.DataFrame(X[train | val], columns=list(st.FEATURES)).assign(
    language=lang[train | val], writer=np.where(y[train | val] == 1, "AI", "human")).groupby(["language", "writer"]).median()
STYLO["medians_training_and_validation"] = {f"{l}|{w}": {k: float(v) for k, v in row.items()} for (l, w), row in medians.iterrows()}

print(f"stylometric models fitted in {time.time() - t0:.0f} s")
print("AUROC on validation, one model for all:", {l: round(v, 3) for l, v in on_validation["one_model"].items()},
      "| one model per language:", {l: round(v, 3) for l, v in on_validation["per_language"].items()})
print("used from here on:", "one model for all three languages" if CHOSEN == "one_model" else "one model per language",
      "(the better one on validation)" if STYLOMETRIC_MODEL == "better on validation" else "(fixed in the settings cell)")
print("words per sentence, median (training and validation parts):")
print(medians["words per sentence"].unstack("writer").round(1).to_string())
''')

md(r"""
## 6. Fit on the training part, look at the validation part

Thresholds and probability maps come from the training part (choices 1, 3 and 4). The tables show the
validation part. Square brackets hold the 95% interval from resampling the pairs (choice 6).

**How to read the calibration error.** It cannot be negative, so chance always adds to it: a detector whose
probabilities are exactly right still shows an error above 0 on a few hundred texts. Each error is therefore
printed next to the value that chance alone would give for the same probabilities. For the same reason its
resampling interval leans upwards; the comparison of the two maps on the same texts is the cleaner number.
""")
code(r'''
prepared, FITTED = ev.prepare(frame, ev.DETECTORS, PLAN)
EXTRA = [c for c in prepared.columns if c.startswith("stylometric:")] + ["stylometric_other_variant"]
WINDOW = {"": "whole text", "_512": "first 512 tokens", "_100w": "first 100 words"}


def auroc_of_extra_columns(part_name):
    return {c: {l: ev.interval(*ev.Cell(prepared, l, part_name, PLAN).stat(ev.auroc_ha, c), PLAN["interval"]) for l in ev.LANGUAGES} for c in EXTRA}


def cell_text(x, digits=3):
    return f"{x['estimate']:.{digits}f} [{x['low']:.{digits}f}, {x['high']:.{digits}f}]"


def table(title, block):
    """block: {row name: {language: text}}"""
    print("\n" + title)
    print(pd.DataFrame(block).T.to_string())


def show(results, extra):
    name = {"val": "VALIDATION", "test": "TEST"}[results["part"]]
    print(f"===== {name} part: pairs per language {results['pairs']} =====")
    table("AUROC, whole text (choice 2)", {d: {l: cell_text(x) for l, x in by.items()} for d, by in results["auroc"].items()})
    table("AUROC by generator, each with the human texts of its own pairs (choice 2)",
          {(d, g): {l: cell_text(results["per_generator"][d][l][g]) for l in results["per_generator"][d]}
           for d in results["per_generator"] for g in sorted({g for by in results["per_generator"][d].values() for g in by})})
    table("AUROC by how much of the text is read (choice 8)",
          {(d, WINDOW[c[len(d):]]): {l: cell_text(x) for l, x in by.items()} for d, columns in results["windows"].items() for c, by in columns.items()})
    table("Share of human texts called AI (false-positive rate), by line (choice 3)",
          {(d, line): {l: cell_text(x["fpr"]) for l, x in by.items()} for d, lines in results["lines"].items() for line, by in lines.items()})
    table("Share of AI texts found, at the same lines",
          {(d, line): {l: cell_text(x["tpr"]) for l, x in by.items()} for d, lines in results["lines"].items() for line, by in lines.items()})
    table("Macro-F1 at the line with the best macro-F1 on the training part (choice 2)",
          {d: {l: cell_text(x["macro_f1"]) for l, x in lines["best_f1"].items()} for d, lines in results["lines"].items()})
    table("Calibration error by probability map (choice 4); in brackets what chance alone gives: its mean, and the value it stays under 19 times in 20",
          {(d, m): {l: f"{x['ece']['estimate']:.3f} (chance {x['ece_if_perfectly_calibrated']['mean']:.3f}, under {x['ece_if_perfectly_calibrated']['p95']:.3f})"
                    for l, x in by.items()} for d, maps in results["calibration"].items() for m, by in maps.items()})
    table("Calibration error of the map fitted on English minus that of the language's own map, same texts",
          {d: {l: cell_text(x) for l, x in by.items()} for d, by in results["calibration_english_map_minus_own_map"].items()})
    table("Brier score by probability map (lower is better)",
          {(d, m): {l: cell_text(x["brier"]) for l, x in by.items()} for d, maps in results["calibration"].items() for m, by in maps.items()})
    table("Dutch and Turkish minus English, and whether the Turkish gap is the larger one (RQ1c)",
          {(d, m): {k: cell_text(x) for k, x in by.items()} for d, measures in results["difference_to_english"].items() for m, by in measures.items()})
    table("AUROC of the reduced stylometric models and of the variant that was not chosen (choice 7)",
          {c: {l: cell_text(x) for l, x in by.items()} for c, by in extra.items()})
    table("Inside one class: rank correlation of the score with a property of the text (choice 8, optional)",
          {(d, prop, kind): {l: cell_text(by[l][kind], 2) for l in by} for d, props in results["correlation_within_class"].items()
           for prop, by in props.items() for kind in ("human", "ai")})


t0 = time.time()
VALIDATION = ev.evaluate(prepared, "val", ev.DETECTORS, PLAN)
STYLO["validation"] = auroc_of_extra_columns("val")
show(VALIDATION, STYLO["validation"])
print(f"\n(validation numbers computed in {time.time() - t0:.0f} s)")
''')

md(r"""
## 7. Pictures: score distributions and reliability curves

Working pictures for a first look; the numbers behind them are in the results file.
""")
code(r'''
PICTURES = []
INK, INK_SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2dd", "#fcfcfb"
CLASS_COLOUR = {"human": "#2a78d6", "ai": "#eb6834"}
MAP_STYLE = {"english_map": ("#2a78d6", "o", "map fitted on English texts"), "own_map": ("#eb6834", "s", "map fitted on the language itself"),
             "as_is": ("#1baf7a", "^", "probability as the detector gives it")}
DETECTOR_NAME = {"binoculars": "Binoculars", "fastdetect": "Fast-DetectGPT", "stylometric": "Stylometric baseline"}
SCORE_NAME = {"binoculars": "minus the Binoculars score", "fastdetect": "Fast-DetectGPT score", "stylometric": "probability from the Random Forest"}
LANGUAGE_NAME = {"en": "English", "nl": "Dutch", "tr": "Turkish"}


def pictures(results):
    """Two pictures from the numbers of one part. They show counts and shares only."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
    except Exception as e:
        print("no pictures (matplotlib is not available):", e)
        return
    stage = {"val": "validation", "test": "test"}[results["part"]]
    dets, langs = list(results["auroc"]), list(results["pairs"])

    def tidy(ax):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_SOFT, labelsize=8, length=0)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    def finish(fig, title, handles, name):
        fig.suptitle(title, fontsize=11, color=INK, y=0.995)
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(handles), frameon=False, fontsize=8.5, labelcolor=INK_SOFT)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        path = os.path.join(OUT_DIR, f"{name}__{DATASET_TAG}__{stage}__{START:%Y%m%d-%H%M}.png")
        fig.savefig(path, dpi=150, facecolor=SURFACE)
        plt.close(fig)
        PICTURES.append(path)
        try:
            from IPython.display import Image, display
            display(Image(filename=path, width=900))
        except Exception:
            pass

    # 1. how the scores of human and AI texts lie, with the line set on English texts
    fig, axes = plt.subplots(len(dets), len(langs), figsize=(3.6 * len(langs), 2.3 * len(dets) + 0.8), squeeze=False, sharex="row", sharey="row")
    for i, d in enumerate(dets):
        edges = np.array(results["distributions"][d]["edges"])
        line = FITTED[d]["thresholds"]["english_5"]
        for j, l in enumerate(langs):
            ax, block = axes[i][j], results["distributions"][d]["by_language"][l]
            tidy(ax)
            for kind in ("human", "ai"):
                ax.stairs(block[kind]["histogram"], edges, fill=True, color=CLASS_COLOUR[kind], alpha=0.12, linewidth=0)
                ax.stairs(block[kind]["histogram"], edges, color=CLASS_COLOUR[kind], linewidth=1.4)
            if edges[0] <= line <= edges[-1]:
                ax.axvline(line, color=INK, linewidth=0.9)
            ax.set_title(f"{DETECTOR_NAME[d]} · {LANGUAGE_NAME[l]}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("texts", fontsize=8, color=INK_SOFT)
            ax.set_xlabel(SCORE_NAME[d], fontsize=8, color=INK_SOFT)
    finish(fig, f"Scores of human and AI texts, {stage} part (to the right = more like AI)",
           [Patch(facecolor=CLASS_COLOUR["human"], alpha=0.5, label="human texts"), Patch(facecolor=CLASS_COLOUR["ai"], alpha=0.5, label="AI texts"),
            Line2D([0], [0], color=INK, linewidth=0.9,
                   label=f"line set on English texts ({PLAN['target_false_positive_rate']:.0%} of the human training texts lie right of it)")],
           "score_distributions")

    # 2. predicted probability against what was found
    fig, axes = plt.subplots(len(dets), len(langs), figsize=(3.3 * len(langs), 3.2 * len(dets) + 0.8), squeeze=False, sharex=True, sharey=True)
    used = []
    for i, d in enumerate(dets):
        for j, l in enumerate(langs):
            ax = axes[i][j]
            tidy(ax)
            ax.plot([0, 1], [0, 1], color=INK_SOFT, linewidth=0.7)                      # where a right probability lies
            for m, by in results["calibration"][d].items():
                colour, marker, _ = MAP_STYLE[m]
                curve = by[l]["reliability"]
                ax.plot([r["mean_probability"] for r in curve], [r["share_of_ai"] for r in curve], color=colour, marker=marker,
                        markersize=4.5, linewidth=1.3, markeredgecolor=SURFACE, markeredgewidth=0.6)
                if m not in used:
                    used.append(m)
            ax.set_title(f"{DETECTOR_NAME[d]} · {LANGUAGE_NAME[l]}", fontsize=9, color=INK)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_aspect("equal")
            if j == 0:
                ax.set_ylabel("share of AI texts", fontsize=8, color=INK_SOFT)
            if i == len(dets) - 1:
                ax.set_xlabel("predicted probability of AI", fontsize=8, color=INK_SOFT)
    finish(fig, f"Predicted probability against the share of AI texts found, {stage} part (on the grey line a probability is right)",
           [Line2D([0], [0], color=MAP_STYLE[m][0], marker=MAP_STYLE[m][1], markersize=5, linewidth=1.3, label=MAP_STYLE[m][2])
            for m in MAP_STYLE if m in used], "reliability_curves")
    print("pictures saved:", [os.path.basename(p) for p in PICTURES[-2:]])


pictures(VALIDATION)
''')

md(r"""
## 8. The test part (only with `OPEN_TEST = True`)

With the switch off, this cell only says so. With the switch on, it computes the final numbers once, and then the
robustness check of choice 6: the same recipe on other random divisions of the pairs.
""")
code(r'''
TEST, OTHER_DIVISIONS = None, None
if not OPEN_TEST:
    print("The test part is closed. Nothing was computed on it, and it was not loaded.")
    print("Send the results file of this run to the chat. The switch is set after the validation results have been looked at.")
else:
    t0 = time.time()
    TEST = ev.evaluate(prepared, "test", ev.DETECTORS, PLAN, open_test=True)
    STYLO["test"] = auroc_of_extra_columns("test")
    show(TEST, STYLO["test"])
    pictures(TEST)
    print(f"\n(test numbers computed in {time.time() - t0:.0f} s)")

    def stylometric_on(other):
        """The chosen variant with its settings, fitted on the training part of another division of the pairs."""
        assert list(other["text_id"]) == list(frame["text_id"])
        return fit_and_score(list(range(len(st.FEATURES))), (other["split"] == "train").to_numpy())

    t0 = time.time()
    OTHER_DIVISIONS = ev.other_splits_check(prepared, ev.DETECTORS, PLAN, stylometric=stylometric_on, open_test=True)
    OTHER_DIVISIONS["the_rule_with_seed_42_gives_the_frozen_division"] = bool((ev.other_split(prepared, 42, PLAN) == prepared["split"]).all())
    print(f"\n===== {OTHER_DIVISIONS['divisions']} other divisions of the pairs ({time.time() - t0:.0f} s) =====")
    table("AUROC on their test parts, mean ± standard deviation",
          {d: {l: f"{x['mean']:.3f} ± {x['sd']:.3f}" for l, x in by.items()} for d, by in OTHER_DIVISIONS["auroc"].items()})
    print(f"\nCorrected t-test for every two detectors (difference in AUROC; p with Bonferroni correction over {OTHER_DIVISIONS['number_of_tests']} tests)")
    print(pd.DataFrame({l: {pair: ("no test" if t["p_bonferroni"] is None else f"{t['mean_difference']:+.3f}, "
                                   + ("p < 0.001" if t["p_bonferroni"] < 0.0005 else f"p = {t['p_bonferroni']:.3f}"))
                            for pair, t in by.items()} for l, by in OTHER_DIVISIONS["tests"].items()}).to_string())
''')

md(r"""
## 9. Save, and what to send

- **Send to the chat:** `results__….json`. It holds numbers and the names of measures: no text, no id of a text.
- **Keep:** the zip with the results file and the pictures.
- **Do not send** the dataset or any file with texts.
""")
code(r'''
import scipy, sklearn

report = {
    "what": f"Results for dataset {DATASET_VERSION} by the evaluation plan: thresholds, probability maps and the Random Forest fitted on the "
            "training part; results for the validation part" + (" and, once, for the test part." if OPEN_TEST else ". The test part was not loaded."),
    "run_tag": RUN_TAG, "stage": STAGE, "test_part_open": bool(OPEN_TEST), "notebook": "06_evaluate_v1_2.ipynb",
    "plan_decided_on": PLAN_DECIDED_ON,
    "started_utc": START.isoformat(timespec="seconds"), "seconds": round(time.time() - T0, 1),
    "dataset": {"version": DATASET_VERSION, "sha256": DATASET_SHA256, "texts_in_the_file": N_TEXTS_IN_FILE, "texts_in_this_run": len(frame),
                "counts": {f"{l}|{s}": {k: int(v) for k, v in row.items()} for (l, s), row in COUNTS.iterrows()}},
    "scores": {"file": SCORES_NAME, "sha256": SCORES_SHA256},
    "code": {"package": PACKAGE, "zip": CODE_ZIP, "evaluation": ev.MODULE_VERSION, "stylometry": st.MODULE_VERSION, "detectors": D.DETECTORS_VERSION,
             "sha256": {name + ".py": CODE_FILES.get(name + ".py") for name in MODULES}},
    "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__},
    "settings": {"RF_TREES": RF_TREES, "IMPORTANCE_REPEATS": IMPORTANCE_REPEATS, "STYLOMETRIC_MODEL": STYLOMETRIC_MODEL},
    "plan": PLAN, "plan_changes": PLAN_CHANGES,
    "how_to_read": {
        "scores": "Every score is turned so that higher means more like AI; Binoculars is shown as minus its score.",
        "intervals": "low and high are the 2.5th and 97.5th percentile over resamples of the pairs (see plan: n_resamples).",
        "calibration_error": "It cannot be negative, so chance adds to it: read each one against ece_if_perfectly_calibrated (what chance alone "
                             "gives for the same probabilities). Its resampling interval leans upwards for the same reason and can lie above "
                             "the estimate; calibration_english_map_minus_own_map compares the two maps on the same texts.",
        "training_part": "Thresholds, maps and forests are fitted on it; no result is reported for it. A training text carries the forest "
                         "probability it got while held out.",
    },
    "fitted_on_training": FITTED, "stylometry": STYLO,
    "validation": VALIDATION, "test": TEST, "other_divisions": OTHER_DIVISIONS,
}
RESULTS_PATH = os.path.join(OUT_DIR, f"results__{RUN_TAG}.json")
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(ev.plain(report), f, ensure_ascii=False, indent=1)
ZIP_PATH = os.path.join(OUT_DIR, f"results_and_pictures__{RUN_TAG}.zip")
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for path in [RESULTS_PATH] + PICTURES:
        z.write(path, os.path.basename(path))
print("=" * 96)
print(f"DONE ({STAGE} stage, {time.time() - T0:.0f} s). Files, in {OUT_DIR}:")
print(f"1. {os.path.basename(RESULTS_PATH)}")
print("      -> SEND this one to the chat (numbers and names of measures only, no text)")
print(f"2. {os.path.basename(ZIP_PATH)}")
print("      -> KEEP this one (the results file and the pictures)")
print("Do NOT send dataset_v1_2_outputs.zip or any file with texts.")
if not OPEN_TEST:
    print("The test part is still closed. Leave OPEN_TEST = False until the validation results have been looked at together.")
if not USE_DRIVE:
    print("These files are in the session only: download them before you close this tab.")
    print("Your browser may ask once whether this page may download several files: allow it.")
    print("If no download starts: Files pane (folder icon) -> evaluation_outputs -> right-click the file -> Download.")
print("=" * 96)
if not USE_DRIVE:
    try:
        from google.colab import files
        for path in (RESULTS_PATH, ZIP_PATH):
            files.download(path)
    except Exception:
        pass
''')

# ------------------------------------------------------------------------------------------------ write
if DECIDED == "draft":
    DRAFT_NOTE = ("\n**DRAFT: do not run yet.** The evaluation plan (nine choices) is not decided. Until it is, this notebook stops in "
                  "its second code cell and computes nothing. Claude sends the notebook to run after your answer.\n")
    DECIDED_LINE = ("None   # None: the evaluation plan (nine choices) is not decided yet. This notebook is a draft and stops in the\n"
                    "                         # next cell. Claude writes the date here once Alexandros has answered the nine choices.")
else:
    assert '"' not in DECIDED and "\n" not in DECIDED
    DRAFT_NOTE = ""
    DECIDED_LINE = f'"{DECIDED}"   # when Alexandros answered the nine choices of the evaluation plan'
nb_cells = []
for k, (kind, text, tags) in enumerate(cells):
    text = text.replace("RUN_TIME_NOTE", RUN_TIME_NOTE).replace("DRAFT_NOTE", DRAFT_NOTE).replace("PLAN_DECIDED_VALUE", DECIDED_LINE)
    lines = text.split("\n")
    source = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
    cell = {"cell_type": kind, "metadata": {"tags": tags} if tags else {}, "source": source, "id": f"cell-{k:02d}"}
    if kind == "code":
        ast.parse(text)
        cell.update(execution_count=None, outputs=[])
    nb_cells.append(cell)
nb = {"cells": nb_cells,
      "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")
print("written:", OUT, "| cells:", len(nb_cells), "| code cells:", sum(c["cell_type"] == "code" for c in nb_cells))

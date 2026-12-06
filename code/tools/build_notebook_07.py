"""Writes notebook 07 (the check of the 5% line, made after the test results were seen), cell by cell.

Usage: python3 build_notebook_07.py <notebook file to write> <name of the code zip that the intro tells him to upload>

Alexandros said yes to this check on 21 Nov 2026 at 17:07 (D27), after he had sent the test results at 16:49. The
notebook carries that date and says in its first lines, and in the file it writes, that it is an addition made after
the test results were seen. tests/test_notebook_07.py checks that the notebook in the package is what this script
writes.

The notebook computes nothing by itself: it finds the code package and the scores file, hands the scores to
line_check.check and writes down what comes back.
"""
import ast
import json
import sys

OUT, code_zip = sys.argv[1], sys.argv[2]
DECIDED = "21 Nov 2026, 17:07"
cells = []


def md(text):
    cells.append(("markdown", text.strip("\n"), None))


def code(text, tags=None):
    cells.append(("code", text.strip("\n"), tags))


md(r"""
# 07 — A check of the 5% line (made after the test results were seen)

**What this notebook is.** An addition, decided on 21 Nov 2026 at 17:07 after the test results had been seen. It is
**not part of the evaluation plan and changes none of its numbers**. The thesis names it as an addition.

**The question.** In the results, a threshold (a "line") that leaves 5% of the human *training* texts of a language
on or above it leaves 6.4% to 10.0% of the human *test* texts on or above it. Is that more than the random division
of the pairs into a training, a validation and a test part produces by chance?

**What it does.** It divides the same pairs again, 1,000 times, by the rule that made the division of the thesis
(a pair is never divided; every language and generator keeps its shares), each time with another seed. In every
division it sets the line on the human training texts of *that* division and counts the human validation and test
texts on or above it. Then it shows where the counts of the thesis's division lie among the 1,000.

**What it reads.** Only the scores file of the detector run, and of it only the scores of the two zero-shot detectors
on human texts. A score does not depend on the division, so no model runs and nothing is fitted. No text is read.
The stylometric baseline is left out: its Random Forest would have to be fitted again for every division.

**Before you start**
1. Upload two files in the Files pane on the left and wait until both uploads have finished:
   - `CODE_ZIP_NAME` (the code package);
   - `detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip`, the zip you kept from the detector
     run (or the scores file `detector_scores__v1_2__….csv` alone).
   The notebook checks the scores file by its SHA-256 and stops if it is another file.
2. `Runtime → Run all`. It runs on a CPU and takes under a minute.

**What it writes** (counts and rates only; no text, no id of a text or of a pair)
- `line_check__v1_2__….json`

**What to send to the chat afterwards:** that file.

Never paste a token or key anywhere; this notebook asks for none.
""".replace("CODE_ZIP_NAME", code_zip))

md("## 1. Settings (nothing has to be changed)")
code(r'''
USE_DRIVE = False        # False: use files uploaded to this session (Files pane). True: use Google Drive.
WORK_DIR = "/content"
DRIVE_DIR = "/content/drive/MyDrive/thesis"      # only used when USE_DRIVE is True

DECIDED_ON = "DECIDED_VALUE"                # when Alexandros said yes to this check; the test results had been seen at 16:49
DATASET_VERSION = "v1.2"                         # frozen on 21 Nov 2026
SCORES_SHA256 = "0e44c494366933bbb40f409f4432ecbf29a9829104e7a8c6ebfb56870060abfa"      # detector run of 21 Nov 2026 (12:26 UTC)
REQUIRED_EVALUATION_CODE = "2026-11-21b"         # the evaluation code that made the results of 21 Nov ...
EVALUATION_SHA256 = "d0d18d0612c60d9ce2aaa8615648be9693993301255c2711cf494d3c3a7590eb"   # ... as named in both results files
EVALKIT_SHA256 = "f0a572eb43cb8547c5d81286270a9578e4807c043f585121fffce3b25ffb5b6a"
REQUIRED_LINE_CHECK_CODE = "2026-11-21"

N_DIVISIONS = 1000       # how many other divisions of the pairs
FIRST_SEED = 1           # their seeds: 1, 2, 3, ... without 42, the seed of the division of the thesis
''', tags=["settings"])

md("## 2. Session")
code(r'''
import datetime, glob, hashlib, io, json, os, platform, re, sys, time, zipfile

import numpy as np
import pandas as pd

START = datetime.datetime.now(datetime.timezone.utc)
T0 = time.time()
DATASET_TAG = DATASET_VERSION.replace(".", "_")
RUN_TAG = f"{DATASET_TAG}__{START:%Y%m%d-%H%M}"
print("run:", RUN_TAG, "| a check made after the test results were seen; decided on", DECIDED_ON)
''')

md(r"""
## 3. Files

The code package and the scores file are looked for among the uploaded files, inside uploaded zips, and inside zips
that lie in such a zip (a folder downloaded from Drive is a zip of zips). The scores file is accepted only with the
SHA-256 written in the settings cell. The two code files that hold the division rule and the rule for the line must
be, byte for byte, the files that made the results of 21 Nov.
""")
code(r'''
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    SEARCH = [(DRIVE_DIR, True), (WORK_DIR, False)]      # (folder, also look into its sub-folders)
    OUT_DIR = os.path.join(DRIVE_DIR, "results", DATASET_TAG)
else:
    SEARCH = [(WORK_DIR, False)]
    OUT_DIR = os.path.join(WORK_DIR, "line_check_outputs")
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


def version_in(source):
    found = re.search(r'^MODULE_VERSION = "([^"]+)"', source.decode("utf-8"), re.M)
    return found.group(1) if found else None


def unpack_code():
    """The code package: a zip that holds src/line_check.py and src/evaluation.py in the versions asked for."""
    seen = []
    for where, z in zips():
        tidy = {m.replace("\\", "/"): m for m in z.namelist()}
        for name in sorted(n for n in tidy if n == "src/evaluation.py" or n.endswith("/src/evaluation.py")):
            prefix = name[: -len("evaluation.py")]
            if prefix + "line_check.py" not in tidy:
                seen.append(f"{where}: a code package without line_check.py (a package from before this check)")
                continue
            versions = (version_in(z.read(tidy[name])), version_in(z.read(tidy[prefix + "line_check.py"])))
            if versions != (REQUIRED_EVALUATION_CODE, REQUIRED_LINE_CHECK_CODE):
                seen.append(f"{where}: evaluation code of version {versions[0]}, line check of version {versions[1]}")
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
    raise RuntimeError(f"The code package with the check of the 5% line (version {REQUIRED_LINE_CHECK_CODE}) and the evaluation code "
                       f"(version {REQUIRED_EVALUATION_CODE}) was not found; found: " + ("; ".join(seen) or "no zip with src/evaluation.py")
                       + ". Upload the code zip named at the top of this notebook, then run all again.")


CODE_DIR, CODE_ZIP, PACKAGE, CODE_FILES = unpack_code()
for name, wanted in (("evaluation.py", EVALUATION_SHA256), ("evalkit.py", EVALKIT_SHA256)):
    if CODE_FILES.get(name) != wanted:
        raise RuntimeError(f"{name} in {CODE_ZIP} is not the file that made the results of 21 Nov (its SHA-256 starts with "
                           f"{str(CODE_FILES.get(name))[:8]}, not {wanted[:8]}). Do not go on; send Claude this line.")
MODULES = ("detectors", "evalkit", "evaluation", "line_check")
for name in MODULES:                                     # after a new upload in the same session: the new files, not the old ones
    sys.modules.pop(name, None)
sys.path.insert(0, CODE_DIR)
import evaluation as ev
import line_check as lc
print("code package", PACKAGE, "from", CODE_ZIP, "| evaluation", ev.MODULE_VERSION, "| line check", lc.MODULE_VERSION)

scores_bytes, scores_from, SCORES_NAME = find(
    lambda name: name.startswith("detector_scores__") and name.endswith(".csv"), SCORES_SHA256,
    "The scores file of the detector run of 21 Nov",
    "Upload the zip you kept from that run (detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip) "
    "or its scores file, then run all again.")
print(f"scores file {SCORES_NAME} found in {scores_from}, by its SHA-256")
print("the result goes to:", OUT_DIR)
''')

md(r"""
## 4. The scores

One line per text. The check uses the human texts: 700 per language, of which 280 are in the training part, 140 in
the validation part and 280 in the test part of the division of the thesis.
""")
code(r'''
scores = pd.read_csv(io.BytesIO(scores_bytes))
del scores_bytes
needed = ["text_id", "pair_id", "language", "label", "pair_generator", "split", "binoculars_full", "fastdetect_full"]
missing = [c for c in needed if c not in scores.columns]
if missing:
    raise RuntimeError(f"The scores file has no column {missing}. Do not go on; send Claude this line.")
if scores["text_id"].duplicated().any() or not set(scores["label"]) <= {0, 1} or not set(scores["split"]) <= {"train", "val", "test"}:
    raise RuntimeError("The scores file is not as expected (a text twice, or an unknown class or part). Do not go on; send Claude this line.")
if not (scores.groupby("pair_id")["label"].apply(lambda s: sorted(s) == [0, 1])).all():
    raise RuntimeError("A pair in the scores file is not one human and one AI text. Do not go on; send Claude this line.")
N_TEXTS = len(scores)
COUNTS = scores[scores["label"] == 0].groupby(["language", "split"]).size().unstack("split")[["train", "val", "test"]]
print(f"{N_TEXTS} texts in the scores file; human texts by language and part of the division of the thesis:")
print(COUNTS.to_string())
''')

md(r"""
## 5. The check

**How to read the table.**
- *frozen division*: the division of the thesis. "28 of 280 (10.0%)" means that 28 of the 280 human test texts lie on
  or above the line that was set on the human training texts.
- *mean*: the average count over the other divisions. The rule aims at 5%, which is 14 of 280 and 7 of 140.
- *middle 95%*: in 95 of 100 other divisions the count lies in this range. It shows how much a line set on 280 texts
  can be off on new texts, by chance alone.
- *as high as the frozen one, or higher*: in how many of the other divisions the count is at least as high as in the
  division of the thesis. A small share means that the division of the thesis is at the unlucky end.
- *all three*: the three languages added up.
""")
code(r'''
SETTINGS = {"n_divisions": N_DIVISIONS, "first_seed": FIRST_SEED, "frozen_seed": lc.SETTINGS["frozen_seed"]}
t0 = time.time()
RESULT = lc.check(scores, SETTINGS, ev.PLAN)
if not RESULT["the_rule_with_the_frozen_seed_gives_the_frozen_division"]:
    raise RuntimeError("The division rule with seed 42 does not give the division that stands in the scores file, so the other "
                       "divisions would not be comparable with it. Do not go on; send Claude this line.")
if RESULT["the_frozen_seed_is_among_the_other_divisions"]:
    raise RuntimeError("The division of the thesis is among the other divisions. Do not go on; send Claude this line.")
print(f"{RESULT['n_divisions']} other divisions (seeds {RESULT['first_seed']} to {RESULT['last_seed']} without {RESULT['frozen_seed']}), "
      f"{time.time() - t0:.0f} s. The rule with seed {RESULT['frozen_seed']} gives the division of the thesis: yes.\n")
print("\n".join(lc.as_lines(RESULT)))
''')

md(r"""
## 6. Save, and what to send

- **Send to the chat:** `line_check__….json`. It holds counts and rates: no text, no id of a text or of a pair.
- **Do not send** the dataset or any file with texts.
""")
code(r'''
report = {
    "what": "A check made after the test results were seen. It is not part of the evaluation plan and changes no planned number. "
            "Question: is the number of human test texts on or above a line set for 5% on the human training texts, in the division of "
            "the thesis, what other random divisions of the same pairs give? Only scores of the two zero-shot detectors on human texts are used.",
    "made_after_the_test_results_were_seen": True, "decided_on": DECIDED_ON,
    "run_tag": RUN_TAG, "notebook": "07_check_five_percent_line.ipynb",
    "started_utc": START.isoformat(timespec="seconds"), "seconds": round(time.time() - T0, 1),
    "dataset": {"version": DATASET_VERSION, "texts_in_the_scores_file": N_TEXTS,
                "human_texts": {lang: {part: int(n) for part, n in row.items()} for lang, row in COUNTS.iterrows()}},
    "scores": {"file": SCORES_NAME, "sha256": SCORES_SHA256},
    "code": {"package": PACKAGE, "zip": CODE_ZIP, "evaluation": ev.MODULE_VERSION, "line_check": lc.MODULE_VERSION,
             "sha256": {name + ".py": CODE_FILES.get(name + ".py") for name in MODULES}},
    "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    "settings": {"N_DIVISIONS": N_DIVISIONS, "FIRST_SEED": FIRST_SEED},
    "how_to_read": {
        "line": "The lowest threshold that leaves at most 5% of the human training texts of a language on or above it (the rule of the "
                "evaluation, lines 'own_5'). Scores are turned so that higher means more like AI; Binoculars is minus its score.",
        "above": "Human texts of a part whose score is on or above the line: texts the detector would call AI.",
        "other_divisions": "The same pairs divided again by the rule of the dataset build with other seeds; in each one the line is set "
                           "on the human training texts of that division. low and high are the 2.5th and 97.5th percentile of the counts.",
        "share_at_least_as_high_as_frozen": "The share of the other divisions whose count is at least as high as in the division of the thesis.",
        "not_included": "The stylometric baseline: its forest would have to be fitted again for every division.",
    },
    "check": RESULT,
}
RESULTS_PATH = os.path.join(OUT_DIR, f"line_check__{RUN_TAG}.json")
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(ev.plain(report), f, ensure_ascii=False, indent=1)
print("=" * 96)
print(f"DONE ({time.time() - T0:.0f} s). File, in {OUT_DIR}:")
print(f"   {os.path.basename(RESULTS_PATH)}")
print("      -> SEND this one to the chat (counts and rates only, no text and no id)")
print("Do NOT send the dataset or any file with texts.")
if not USE_DRIVE:
    print("The file is in the session only: download it before you close this tab.")
    print("If no download starts: Files pane (folder icon) -> line_check_outputs -> right-click the file -> Download.")
print("=" * 96)
if not USE_DRIVE:
    try:
        from google.colab import files
        files.download(RESULTS_PATH)
    except Exception:
        pass
''')

# ------------------------------------------------------------------------------------------------ write
assert '"' not in DECIDED and "\n" not in DECIDED
nb_cells = []
for k, (kind, text, tags) in enumerate(cells):
    text = text.replace("DECIDED_VALUE", DECIDED)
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

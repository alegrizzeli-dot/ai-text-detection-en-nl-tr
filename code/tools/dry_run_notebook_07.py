"""Dry run of notebook 07 (the check of the 5% line) on invented scores.

Usage: python3 dry_run_notebook_07.py <package folder> <scratch folder> <mode> [<delivered code zip>]
mode: upload | scores_loose | nested | drive | two_packages | wrong_scores | no_code | old_code | changed_evaluation
      | other_division | full_size

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end (the checksum of the
invented scores file and, in the small modes, fewer divisions), the way a user would edit that cell.

upload              the code zip and the zip of the detector run, uploaded; the usual way
scores_loose        the scores file alone, with the zip of another run beside it
nested              everything inside one zip of zips, as a folder downloaded from Drive
drive               files in Drive folders
two_packages        the package of 21 Nov 15:40 (without the check) lies next to the right one: the right one is used
wrong_scores        the scores of another run: the notebook must stop and say what it found
no_code             no code package; old_code: only the package without line_check.py: it must stop and say so
changed_evaluation  evaluation.py differs by one comment from the file that made the results: it must stop
other_division      the parts in the scores file are not what the rule gives with seed 42: it must stop
full_size           350 pairs per language and generator, as the real dataset has, with the settings as delivered

Every mode ends with "CHECKS PASSED" or stops with an AssertionError.
"""
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

pkg, scratch, mode = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
delivered_zip = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
MODES = ("upload", "scores_loose", "nested", "drive", "two_packages", "wrong_scores", "no_code", "old_code", "changed_evaluation",
         "other_division", "full_size")
if mode not in MODES:
    raise SystemExit(f"unknown mode; one of {MODES}")
sys.path.insert(0, os.path.join(pkg, "tests"))
sys.path.insert(0, os.path.join(pkg, "src"))
import evaluation as ev  # noqa: E402
import line_check as lc  # noqa: E402
import make_eval_standins as standins  # noqa: E402

NOTEBOOK = os.path.join(pkg, "notebooks", "07_check_five_percent_line.ipynb")
CODE_ZIP = "thesis_code_dry_run.zip"
OLD_ZIP = "thesis_code_2026-11-21e.zip"
RUN_ZIP = "detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip"
SCORES_NAME = "detector_scores__v1_2__bfloat16__code2026-11-17__20261121-1226.csv"
FULL = mode == "full_size"
PAIRS = 350 if FULL else 60                                  # pairs per language and generator
N_SMALL = 40                                                 # other divisions in the small modes

shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def invented(pairs_per_cell, seed):
    frame = standins.build(pairs_per_cell=pairs_per_cell, seed=seed, with_text=False)[1]
    return frame, frame.to_csv(index=False).encode("utf-8")


FRAME, SCORES = invented(PAIRS, 7)
if not FULL:
    _, OTHER_SCORES = invented(PAIRS, 99)                    # another run
if mode == "other_division":                                 # the same scores, the pairs divided with another seed
    FRAME = FRAME.copy()
    FRAME["split"] = ev.other_split(FRAME, 5)
    SCORES = FRAME.to_csv(index=False).encode("utf-8")


def code_zip_bytes(without=(), changed=False):
    """The code package as a zip. changed: evaluation.py gets one more comment line (same version, other bytes)."""
    if delivered_zip and not without and not changed:
        with open(delivered_zip, "rb") as f:
            return f.read()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "tests", "notebooks", "tools"):
            for name in sorted(os.listdir(os.path.join(pkg, folder))):
                full = os.path.join(pkg, folder, name)
                if not os.path.isfile(full) or f"{folder}/{name}" in without:
                    continue
                if changed and f"{folder}/{name}" == "src/evaluation.py":
                    with open(full, encoding="utf-8") as f:
                        z.writestr("src/evaluation.py", f.read() + "\n# one more line\n")
                else:
                    z.write(full, f"{folder}/{name}")
        for name in ("VERSION", "README.md", "requirements.txt"):
            if os.path.exists(os.path.join(pkg, name)):
                z.write(os.path.join(pkg, name), name)
    return buffer.getvalue()


def run_zip_bytes(scores):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(SCORES_NAME, scores)
        z.writestr(SCORES_NAME.replace("detector_scores", "detector_run_report").replace(".csv", ".json"), "{}\n")
        z.writestr(SCORES_NAME.replace("detector_scores", "detector_token_values").replace(".csv", ".npz"), b"not a real file")
    return buffer.getvalue()


def put(folder, name, data):
    with open(os.path.join(folder, name), "wb") as f:
        f.write(data)


WITHOUT_CHECK = ("src/line_check.py", "tests/test_line_check.py", "tests/test_notebook_07.py", "tools/build_notebook_07.py",
                 "tools/dry_run_notebook_07.py", "notebooks/07_check_five_percent_line.ipynb")
overrides = [f"WORK_DIR = {content!r}", f"SCORES_SHA256 = {sha(SCORES)!r}"]
if not FULL:
    overrides.append(f"N_DIVISIONS = {N_SMALL}")
env, expect_stop = {}, None
out_dir = os.path.join(content, "line_check_outputs")

if mode == "drive":
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    for sub in ("scores/v1_2", "code", "scores/old"):
        os.makedirs(os.path.join(drive, sub))
    put(os.path.join(drive, "scores", "v1_2"), RUN_ZIP, run_zip_bytes(SCORES))
    put(os.path.join(drive, "scores", "old"), "detector_outputs__another_run.zip", run_zip_bytes(OTHER_SCORES))
    put(os.path.join(drive, "code"), CODE_ZIP, code_zip_bytes())
    overrides += ["USE_DRIVE = True", f"DRIVE_DIR = {drive!r}"]
    stub = os.path.join(scratch, "stub", "google", "colab")
    os.makedirs(stub)
    open(os.path.join(scratch, "stub", "google", "__init__.py"), "w").close()
    open(os.path.join(stub, "__init__.py"), "w").close()
    with open(os.path.join(stub, "drive.py"), "w") as f:
        f.write("def mount(path, **kwargs):\n    print('stand-in: Drive mounted at', path)\n")
    env["PYTHONPATH"] = os.path.join(scratch, "stub") + os.pathsep + os.environ.get("PYTHONPATH", "")
    out_dir = os.path.join(drive, "results", "v1_2")
elif mode == "nested":                                          # one zip that holds the two zips, as a Drive folder download
    with zipfile.ZipFile(os.path.join(content, "thesis-20261121T170000Z-001.zip"), "w", zipfile.ZIP_STORED) as z:
        z.writestr("thesis/code/" + CODE_ZIP, code_zip_bytes())
        z.writestr("thesis/code/" + OLD_ZIP, code_zip_bytes(without=WITHOUT_CHECK))
        z.writestr("thesis/scores/v1_2/" + RUN_ZIP, run_zip_bytes(SCORES))
        z.writestr("thesis/scores/old/" + RUN_ZIP, run_zip_bytes(OTHER_SCORES))
        z.writestr("thesis/notes.txt", "nothing")
else:
    if mode == "no_code":
        expect_stop = "The code package with the check of the 5% line (version"
    elif mode == "old_code":                                    # only the package of 21 Nov 15:40, from before this check
        put(content, OLD_ZIP, code_zip_bytes(without=WITHOUT_CHECK))
        expect_stop = f"{OLD_ZIP}: a code package without line_check.py"
    elif mode == "changed_evaluation":
        put(content, CODE_ZIP, code_zip_bytes(changed=True))
        expect_stop = "evaluation.py in thesis_code_dry_run.zip is not the file that made the results of 21 Nov"
    else:
        put(content, CODE_ZIP, code_zip_bytes())
        if mode == "two_packages":
            put(content, OLD_ZIP, code_zip_bytes(without=WITHOUT_CHECK))
    if mode == "wrong_scores":
        put(content, RUN_ZIP, run_zip_bytes(OTHER_SCORES))
        expect_stop = "The scores file of the detector run of 21 Nov was not found"
    elif mode == "scores_loose":
        put(content, SCORES_NAME, SCORES)
        put(content, "detector_outputs__v1_2__another_run.zip", run_zip_bytes(OTHER_SCORES))
    else:
        put(content, RUN_ZIP, run_zip_bytes(SCORES))
    if mode == "other_division":
        expect_stop = "The division rule with seed 42 does not give the division that stands in the scores file"
os.environ.update(env)

nb = nbformat.read(NOTEBOOK, as_version=4)
settings = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
assert len(settings) == 1 and "N_DIVISIONS = 1000" in settings[0].source and "added for the dry run" not in settings[0].source
settings[0].source += "\n\n# --- added for the dry run only ---\n" + "\n".join(overrides)
client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": scratch}})
error, t0 = None, time.time()
try:
    client.execute()
except CellExecutionError as e:
    error = e
seconds = time.time() - t0
printed = []
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    print(f"\n----- code cell {i} -----")
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            if out.name == "stderr":
                print("[stderr]", out.text[:600])
            else:
                print(out.text.rstrip())
                printed.append(out.text)
        elif out.output_type == "error":
            print(f"[{out.ename}] {out.evalue}")
            printed.append(f"[{out.ename}] {out.evalue}")
text = "\n".join(printed)

print("\n" + "=" * 96)
written = sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []
if expect_stop:
    assert error is not None, "the notebook should have stopped"
    assert expect_stop in text, (expect_stop, text[-800:])
    assert not written, written                                 # a run that stops writes no result
    assert "Traceback" not in expect_stop
    print(f"mode {mode}: the notebook stopped as it should, with: {expect_stop!r}")
    print("CHECKS PASSED")
    raise SystemExit(0)
assert error is None, error

assert len(written) == 1 and written[0].startswith("line_check__v1_2__") and written[0].endswith(".json"), written
raw = open(os.path.join(out_dir, written[0]), encoding="utf-8").read()
r = json.loads(raw)
n_div = 1000 if FULL else N_SMALL
assert r["made_after_the_test_results_were_seen"] is True and r["decided_on"] == "21 Nov 2026, 17:07"
assert r["notebook"] == "07_check_five_percent_line.ipynb" and "not part of the evaluation plan" in r["what"]
assert r["scores"] == {"file": SCORES_NAME, "sha256": sha(SCORES)}
assert r["dataset"]["texts_in_the_scores_file"] == 12 * PAIRS
per_part = {"train": round(0.4 * PAIRS) * 2, "val": round(0.2 * PAIRS) * 2, "test": round(0.4 * PAIRS) * 2}
assert r["dataset"]["human_texts"] == {lang: per_part for lang in ("en", "nl", "tr")}
assert r["settings"] == {"N_DIVISIONS": n_div, "FIRST_SEED": 1}
assert r["code"]["evaluation"] == ev.MODULE_VERSION and r["code"]["line_check"] == lc.MODULE_VERSION
assert r["code"]["zip"] != OLD_ZIP and OLD_ZIP not in r["code"]["zip"]
for name in ("evaluation.py", "evalkit.py", "line_check.py", "detectors.py"):
    with open(os.path.join(pkg, "src", name), "rb") as f:
        assert r["code"]["sha256"][name] == sha(f.read()), name
# the notebook adds nothing and changes nothing: its numbers are those of the function, called here directly
direct = ev.plain(lc.check(FRAME, {"n_divisions": n_div, "first_seed": 1, "frozen_seed": 42}))
assert r["check"] == json.loads(json.dumps(direct)), "the file differs from line_check.check on the same scores"
c = r["check"]
assert c["the_rule_with_the_frozen_seed_gives_the_frozen_division"] is True and c["the_frozen_seed_is_among_the_other_divisions"] is False
assert c["n_divisions"] == n_div and c["last_seed"] == n_div + (1 if n_div >= 42 else 0)
allowed = int(0.05 * per_part["train"] + 1e-9)
for det in ("binoculars", "fastdetect"):
    for lang in ("en", "nl", "tr"):
        cell = c["by_detector_and_language"][det][lang]
        assert cell["training_texts_above_in_the_frozen_division"] == allowed
        for part in ("val", "test"):
            o = cell[part]["other_divisions"]
            expected = per_part[part] * allowed / (per_part["train"] + 1)       # what the rule gives on average
            assert abs(o["mean_above"] - expected) < (1.0 if FULL else 0.8), (det, lang, part, o["mean_above"], expected)
# numbers and names only: no id of a text or of a pair anywhere in the file or on the screen
for value in set(FRAME["text_id"]) | set(FRAME["pair_id"]):
    assert value not in raw and value not in text, value
assert "TEST part" in text and "VALIDATION part" in text and "SEND this one to the chat" in text
assert f"{n_div} other divisions (seeds 1 to" in text and "gives the division of the thesis: yes" in text
if mode in ("nested", "two_packages"):
    assert "thesis_code_dry_run.zip" in r["code"]["zip"]
if mode == "nested":
    assert "found in thesis-20261121T170000Z-001.zip > " + RUN_ZIP in text
if mode == "scores_loose":
    assert "found in the uploaded files" in text
if FULL:
    assert r["dataset"]["human_texts"]["tr"] == {"train": 280, "val": 140, "test": 280}
print(f"mode {mode}: {written[0]} | {len(raw)} bytes | {seconds:.0f} s for the whole notebook | {n_div} divisions")
print("CHECKS PASSED")

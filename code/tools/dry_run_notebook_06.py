"""Dry run of notebook 06 (the evaluation of dataset v1.2) on invented texts and invented scores.

Usage: python3 dry_run_notebook_06.py <package folder> <scratch folder> <mode> [<delivered code zip>]
mode: draft | closed | opened | both | per_language | drive | scores_loose | nested | two_packages | wrong_scores
      | wrong_dataset | scores_of_another_dataset | no_code | old_code | earlier_code | full_size | full_size_opened

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end (the checksums of
the invented files and, in the small modes, fewer trees and fewer resamples), the way a user would edit that cell.

draft         the notebook exactly as it lies in the package. While the evaluation plan is not decided, it must stop
              before a file is read. (Every other mode adds the line that says the plan is decided.)
closed        with OPEN_TEST = False, as delivered: fits on training, reports validation, never loads test
opened        with OPEN_TEST = True: also the test part and the check on other divisions of the pairs
both          closed, then opened: everything fitted and every validation number must be the same in both runs
per_language  opened, with the stylometric model fixed to one model per language (the other branch of the code)
drive         files in Drive folders; nested   everything inside one zip of zips, as a folder downloaded from Drive
two_packages  an earlier package (evaluation code of an earlier version) lies next to the right one: the right one is used
earlier_code  only that earlier package is there: the notebook must stop and name the version it found
full_size     350 pairs per language and generator, as the real dataset has, with the settings as delivered

The invented scores are shifted in Dutch and Turkish (tests/make_eval_standins.py); the checks look for that shift
in the results. Every mode ends with "CHECKS PASSED" or stops with an AssertionError.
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

pkg, scratch, mode = sys.argv[1:4]
delivered_zip = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
MODES = ("draft", "closed", "opened", "both", "per_language", "drive", "scores_loose", "nested", "two_packages", "wrong_scores",
         "wrong_dataset", "scores_of_another_dataset", "no_code", "old_code", "earlier_code", "full_size", "full_size_opened")
if mode not in MODES:
    raise SystemExit(f"unknown mode; one of {MODES}")
sys.path.insert(0, os.path.join(pkg, "tests"))
sys.path.insert(0, os.path.join(pkg, "src"))
import evaluation as evaluation_code  # noqa: E402
import make_eval_standins as standins  # noqa: E402
import stylometry as stylometry_code  # noqa: E402

EV_VERSION, ST_VERSION = evaluation_code.MODULE_VERSION, stylometry_code.MODULE_VERSION
EARLIER_VERSION = "2026-11-21"                               # the evaluation code of the draft package 2026-11-21d
EARLIER_ZIP = "thesis_code_2026-11-21d.zip"

NOTEBOOK = os.path.join(pkg, "notebooks", "06_evaluate_v1_2.ipynb")
CODE_ZIP = "thesis_code_dry_run.zip"
DATASET_ZIP = "dataset_v1_2_outputs.zip"
RUN_ZIP = "detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip"
SCORES_NAME = "detector_scores__v1_2__bfloat16__code2026-11-17__20261121-1226.csv"
FULL = mode.startswith("full_size")
PAIRS = 350 if FULL else 60                                  # pairs per language and generator

shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def invented(pairs_per_cell, seed):
    rows, scores = standins.build(pairs_per_cell=pairs_per_cell, seed=seed)
    dataset = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    return rows, dataset, scores.to_csv(index=False).encode("utf-8")


ROWS, DATASET, SCORES = invented(PAIRS, 7)
if not FULL:
    _, OTHER_DATASET, OTHER_SCORES = invented(PAIRS, 99)     # another build, another run
    _, _, SMALLER_SCORES = invented(PAIRS - 10, 7)           # the scores of a dataset with other texts


def code_zip_bytes(without=(), earlier=False):
    """The code package as a zip. earlier: its evaluation code carries the version of the draft package."""
    if delivered_zip and not without and not earlier:
        with open(delivered_zip, "rb") as f:
            return f.read()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "tests", "notebooks", "tools"):
            for name in sorted(os.listdir(os.path.join(pkg, folder))):
                full = os.path.join(pkg, folder, name)
                if not os.path.isfile(full) or f"{folder}/{name}" in without:
                    continue
                if earlier and f"{folder}/{name}" == "src/evaluation.py":
                    with open(full, encoding="utf-8") as f:
                        text = f.read()
                    assert text.count(f'MODULE_VERSION = "{EV_VERSION}"') == 1 and EV_VERSION != EARLIER_VERSION
                    z.writestr("src/evaluation.py", text.replace(f'MODULE_VERSION = "{EV_VERSION}"', f'MODULE_VERSION = "{EARLIER_VERSION}"'))
                else:
                    z.write(full, f"{folder}/{name}")
        for name in ("VERSION", "README.md", "requirements.txt"):
            if os.path.exists(os.path.join(pkg, name)):
                z.write(os.path.join(pkg, name), name)
    return buffer.getvalue()


def dataset_zip_bytes(data):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("dataset_v1_2.jsonl", data)
        for other in ("pairs_v1_2.jsonl", "dataset_report_v1_2.json", "cue_scan_v1_2.json"):
            z.writestr(other, "{}\n")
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


overrides = [f"WORK_DIR = {content!r}", f"DATASET_SHA256 = {sha(DATASET)!r}", f"SCORES_SHA256 = {sha(SCORES)!r}"]
with open(NOTEBOOK, encoding="utf-8") as f:
    IS_DRAFT = "PLAN_DECIDED_ON = None" in "".join("".join(c["source"]) for c in json.load(f)["cells"])
if mode != "draft" and IS_DRAFT:
    overrides.append('PLAN_DECIDED_ON = "dry run"')
if not FULL:
    overrides += ["RF_TREES = 30", "IMPORTANCE_REPEATS = 3", 'PLAN_CHANGES = {"n_resamples": 200, "n_other_splits": 3, "calibration_chance_draws": 100}']
if mode == "per_language":
    overrides.append('STYLOMETRIC_MODEL = "per_language"')
env, expect_stop = {}, None
out_dir = os.path.join(content, "evaluation_outputs")

if mode == "drive":
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    for sub in ("data/v1_2", "scores/v1_2", "code", "data/v1_1"):
        os.makedirs(os.path.join(drive, sub))
    put(os.path.join(drive, "data", "v1_2"), DATASET_ZIP, dataset_zip_bytes(DATASET))
    put(os.path.join(drive, "data", "v1_1"), "dataset_v1_2_outputs (older try).zip", dataset_zip_bytes(OTHER_DATASET))
    put(os.path.join(drive, "scores", "v1_2"), RUN_ZIP, run_zip_bytes(SCORES))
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
elif mode == "nested":                                          # one zip that holds the three zips, as a Drive folder download
    with zipfile.ZipFile(os.path.join(content, "thesis-20261121T140000Z-001.zip"), "w", zipfile.ZIP_STORED) as z:
        z.writestr("thesis/code/" + CODE_ZIP, code_zip_bytes())
        z.writestr("thesis/data/v1_2/" + DATASET_ZIP, dataset_zip_bytes(DATASET))
        z.writestr("thesis/data/v1_1/" + DATASET_ZIP, dataset_zip_bytes(OTHER_DATASET))
        z.writestr("thesis/scores/v1_2/" + RUN_ZIP, run_zip_bytes(SCORES))
        z.writestr("thesis/notes.txt", "nothing")
else:
    if mode == "draft":
        if not IS_DRAFT:
            raise SystemExit("mode draft: this notebook is not a draft any more (the plan is decided in its settings cell)")
        expect_stop = "The evaluation plan (the nine choices) is not decided yet"
    if mode == "no_code":
        expect_stop = f"The code package with the evaluation code (version {EV_VERSION}) was not found"
    elif mode == "earlier_code":                                # only the draft package was uploaded
        put(content, EARLIER_ZIP, code_zip_bytes(earlier=True))
        expect_stop = f"{EARLIER_ZIP}: evaluation code of version {EARLIER_VERSION}"
    elif mode == "old_code":                                    # a package from before the evaluation code existed
        put(content, "thesis_code_2026-11-21c.zip", code_zip_bytes(without=("src/evaluation.py", "src/stylometry.py")))
        expect_stop = "no zip with src/evaluation.py"
    else:
        put(content, CODE_ZIP, code_zip_bytes())
        if mode == "two_packages":                              # the draft package lies next to the right one
            put(content, EARLIER_ZIP, code_zip_bytes(earlier=True))
    if not FULL:
        put(content, "dataset_v1_2_outputs (1).zip", dataset_zip_bytes(OTHER_DATASET))      # another build lies next to the right one
    if mode == "wrong_dataset":
        expect_stop = "The frozen dataset v1.2 was not found"
    else:
        put(content, DATASET_ZIP, dataset_zip_bytes(DATASET))
    if mode == "wrong_scores":
        put(content, RUN_ZIP, run_zip_bytes(OTHER_SCORES))
        expect_stop = "The scores file of the detector run of 21 Nov was not found"
    elif mode == "scores_of_another_dataset":
        put(content, RUN_ZIP, run_zip_bytes(SMALLER_SCORES))
        overrides.append(f"SCORES_SHA256 = {sha(SMALLER_SCORES)!r}")
        expect_stop = "The scores file does not belong to this dataset"
    elif mode == "scores_loose":
        put(content, SCORES_NAME, SCORES)
        put(content, "detector_outputs__v1_2__another_run.zip", run_zip_bytes(OTHER_SCORES))
    else:
        put(content, RUN_ZIP, run_zip_bytes(SCORES))
os.environ.update(env)


def run(open_test):
    nb = nbformat.read(NOTEBOOK, as_version=4)
    settings = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
    assert len(settings) == 1 and "OPEN_TEST = False" in settings[0].source
    settings[0].source += "\n\n# --- added for the dry run only ---\n" + "\n".join(overrides + (["OPEN_TEST = True"] if open_test else []))
    client = NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": scratch}})
    error, t0 = None, time.time()
    try:
        client.execute()
    except CellExecutionError as e:
        error = e
    text = []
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
                    text.append(out.text)
            elif out.output_type == "error":
                print(f"[{out.ename}] {out.evalue}")
                text.append(f"[{out.ename}] {out.evalue}")
    return error, "\n".join(text), time.time() - t0


def results_of(stage):
    names = sorted(n for n in os.listdir(out_dir) if n.startswith(f"results__v1_2__{stage}__") and n.endswith(".json"))
    assert len(names) == 1, (stage, os.listdir(out_dir))
    raw = open(os.path.join(out_dir, names[0]), encoding="utf-8").read()
    return names[0], raw, json.loads(raw)


def check_run(stage, text):
    name, raw, r = results_of(stage)
    opened = stage == "test"
    assert r["stage"] == stage and r["test_part_open"] is opened and r["notebook"] == "06_evaluate_v1_2.ipynb"
    assert r["plan_decided_on"]
    assert r["dataset"]["sha256"] == sha(DATASET) and r["scores"]["sha256"] == sha(SCORES) and r["scores"]["file"] == SCORES_NAME
    n_all = len(ROWS)
    assert n_all == 12 * PAIRS and r["dataset"]["texts_in_the_file"] == n_all
    assert r["dataset"]["texts_in_this_run"] == (n_all if opened else round(0.6 * n_all))
    assert any(k.endswith("|test") for k in r["dataset"]["counts"]) is opened
    assert r["code"]["evaluation"] == EV_VERSION and r["code"]["stylometry"] == ST_VERSION and all(len(h) == 64 for h in r["code"]["sha256"].values())
    assert r["code"]["zip"] != EARLIER_ZIP
    with open(os.path.join(pkg, "src", "evaluation.py"), "rb") as f:
        assert r["code"]["sha256"]["evaluation.py"] == sha(f.read())
    v = r["validation"]
    assert v["part"] == "val" and set(v["auroc"]) == {"binoculars", "fastdetect", "stylometric"}
    assert v["pairs"] == {lang: round(0.4 * PAIRS) for lang in ("en", "nl", "tr")}
    fpr = {lang: v["lines"]["binoculars"]["english_5"][lang]["fpr"]["estimate"] for lang in ("en", "nl", "tr")}
    assert fpr["tr"] > fpr["en"], fpr                                  # the shift that was built into the invented Turkish scores
    cal = v["calibration"]["binoculars"]
    assert cal["english_map"]["tr"]["ece"]["estimate"] > cal["own_map"]["tr"]["ece"]["estimate"]
    assert v["calibration_english_map_minus_own_map"]["binoculars"]["tr"]["estimate"] > 0
    assert v["calibration_english_map_minus_own_map"]["binoculars"]["en"] == {"estimate": 0.0, "low": 0.0, "high": 0.0}
    assert 0 < cal["own_map"]["en"]["ece_if_perfectly_calibrated"]["mean"] < cal["own_map"]["en"]["ece_if_perfectly_calibrated"]["p95"]
    assert set(v["correlation_within_class"]["fastdetect"]) == {"n_words", "words_per_sentence"}
    assert set(v["windows"]) == {"binoculars", "fastdetect"} and set(v["per_generator"]["stylometric"]["nl"]) == {"gpt-4o-mini", "llama-3-8b"}
    s = r["stylometry"]
    assert len(s["measures"]) == 24 and s["chosen"]["variant"] in ("one_model", "per_language")
    if mode == "per_language":
        assert s["chosen"] == {**s["chosen"], "variant": "per_language", "how": "per_language"}
        assert set(s["importance_on_validation"]) == {"en", "nl", "tr"}
    else:
        assert s["chosen"]["how"] == "better on validation"
        better = max(s["chosen"]["mean_auroc_on_validation"], key=s["chosen"]["mean_auroc_on_validation"].get)
        assert s["chosen"]["mean_auroc_on_validation"][s["chosen"]["variant"]] == s["chosen"]["mean_auroc_on_validation"][better]
    assert set(s["validation"]) == {"stylometric:without_sentences", "stylometric:marks_and_characters", "stylometric:sentences_only", "stylometric_other_variant"}
    assert min(x["estimate"] for x in v["auroc"]["stylometric"].values()) > 0.8      # the invented classes differ in sentence length
    assert len(s["variants"]["one_model"]["table"]) == 18 and s["trees"] == (300 if FULL else 30)
    assert r["plan"]["n_resamples"] == (2000 if FULL else 200) and r["plan"]["target_false_positive_rate"] == 0.05
    assert "ece_if_perfectly_calibrated" in r["how_to_read"]["calibration_error"]
    if opened:
        assert r["test"]["part"] == "test" and r["test"]["pairs"] == {lang: round(0.8 * PAIRS) for lang in ("en", "nl", "tr")}
        o = r["other_divisions"]
        assert o["divisions"] == (20 if FULL else 3) and set(o["auroc"]) == {"binoculars", "fastdetect", "stylometric"} and o["number_of_tests"] == 9
        assert o["the_rule_with_seed_42_gives_the_frozen_division"] is True
        assert "TEST part" in text and "other divisions of the pairs" in text and set(s["test"]) == set(s["validation"])
    else:
        assert r["test"] is None and r["other_divisions"] is None and "test" not in s
        assert "The test part is closed. Nothing was computed on it, and it was not loaded." in text
        assert "TEST part" not in text
    # nothing of a text, and no id of a text, in what leaves the session
    for row in ROWS[:: max(1, len(ROWS) // 40)]:
        words = row["text"].split()
        assert " ".join(words[:4]) not in raw and row["text_id"] not in raw and row["pair_id"] not in raw
    pictures = sorted(n for n in os.listdir(out_dir) if n.endswith(".png"))
    assert len(pictures) == (4 if opened else 2), pictures
    assert sum(n.startswith("score_distributions__v1_2__validation__") for n in pictures) == 1
    assert sum(n.startswith("reliability_curves__v1_2__validation__") for n in pictures) == 1
    assert all(os.path.getsize(os.path.join(out_dir, n)) > 20000 for n in pictures)
    zips = [n for n in os.listdir(out_dir) if n.startswith(f"results_and_pictures__v1_2__{stage}__")]
    assert len(zips) == 1
    with zipfile.ZipFile(os.path.join(out_dir, zips[0])) as z:
        inside = sorted(z.namelist())
    assert inside == sorted([name] + pictures), inside
    for line in ("SEND this one to the chat", "KEEP this one", "Do NOT send dataset_v1_2_outputs.zip", "VALIDATION part",
                 "Calibration error by probability map", "AUROC by generator", "(chance "):
        assert line in text, line
    assert ("Leave OPEN_TEST = False" in text) is (not opened)
    return name, r, len(pictures)


if expect_stop:
    error, text, _ = run(False)
    assert error is not None and expect_stop in text, (expect_stop, text[-800:])
    assert not [n for n in os.listdir(out_dir) if n.startswith("results")] if os.path.isdir(out_dir) else True
    assert "stylometric models fitted" not in text
    if mode == "draft":
        assert "code package" not in text and not os.path.isdir(out_dir) and not os.path.isdir(os.path.join(content, "_unpacked"))
    print(f"\n===== result =====\nCHECKS PASSED: the notebook stopped before anything was computed, with: {expect_stop!r}")
    sys.exit(0)

message = ""
if mode in ("closed", "drive", "scores_loose", "nested", "two_packages", "both", "full_size"):
    error, text, seconds = run(False)
    assert error is None, str(error)[-3000:]
    name, closed, n_pictures = check_run("validation", text)
    message = (f"closed run: {name}, {n_pictures} pictures, {seconds:.0f} s for the whole notebook; "
               f"stylometric variant used: {closed['stylometry']['chosen']['variant']}")
    if mode == "both":
        for n in [n for n in os.listdir(out_dir) if n.endswith(".png")]:      # the opened run draws its own
            os.remove(os.path.join(out_dir, n))
if mode in ("opened", "both", "per_language", "full_size_opened"):
    error, text, seconds = run(True)
    assert error is None, str(error)[-3000:]
    name, opened, n_pictures = check_run("test", text)
    here = f"opened run: {name}, {n_pictures} pictures, {seconds:.0f} s for the whole notebook"
    if mode == "both":                                   # opening the test part changes nothing that was fitted or seen before
        for key in ("validation", "fitted_on_training"):
            assert opened[key] == closed[key], key
        for key in ("variants", "chosen", "validation", "importance_on_validation", "medians_training_and_validation"):
            assert opened["stylometry"][key] == closed["stylometry"][key], key
        here += "; everything fitted and every validation number is the same in both runs"
    message = (message + "; " if message else "") + here
print(f"\n===== result =====\nCHECKS PASSED: {message}")

"""Dry run of notebook 05b (the detector run on dataset v1.2) on a CPU with stand-in models and an invented dataset.

Usage: python3 dry_run_notebook_05b.py <package folder> <scratch folder> <mode> [<delivered code zip>]
mode: upload | drive | wrong_dataset | old_dataset | no_code | changed_code | resume
      | pinned | pinned_missing | unpinned | from_notebook_04d

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end (the checksum of the
invented dataset, CPU instead of GPU, fewer check texts), the way a user would edit that cell.

upload, drive, the four modes that must stop, and resume load the stand-in models from local folders.

pinned, pinned_missing and unpinned are the doubles of the real run: the stand-in models lie in a made-up download
folder under the real model names and the commit ids of the settings cell, the session is offline, and the settings
cell keeps its model names (pinned: also its commit ids). So the notebook loads "tiiuae/falcon-7b" in the version it
names, exactly as on Colab, and has to find out from the download folder which files it loaded.

from_notebook_04d takes its dataset from a dry run of notebook 04d (tools/dry_run_notebook_04d.py, mode unify), so
that notebook 05b reads exactly the zip that the build notebook writes.

Every mode ends with "CHECKS PASSED" or stops with an AssertionError.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

pkg, scratch, mode = sys.argv[1:4]
delivered_zip = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
MODES = ("upload", "drive", "wrong_dataset", "old_dataset", "no_code", "changed_code", "resume",
         "pinned", "pinned_missing", "unpinned", "from_notebook_04d")
if mode not in MODES:
    raise SystemExit(f"unknown mode; one of {MODES}")
sys.path.insert(0, os.path.join(pkg, "tests"))
sys.path.insert(0, os.path.join(pkg, "src"))
from make_tiny_models import build_all, build_dataset  # noqa: E402

NOTEBOOK = os.path.join(pkg, "notebooks", "05b_run_detectors_v1_2.ipynb")
CODE_ZIP = "thesis_code_dry_run.zip"
REAL = {"tiiuae/falcon-7b": "observer", "tiiuae/falcon-7b-instruct": "performer"}

shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)
tiny = build_all(os.path.join(scratch, "tiny"), pairs_per_cell=6)          # two small models and 72 invented texts


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def as_v1_2(source, target):
    """The invented dataset with the field names and values of dataset v1.2 (parts train/val/test, generator
    llama-3-8b, the counts that the build of 21 Nov writes). Returns (rows, checksum)."""
    rows = []
    with open(source, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r["split"] = {"validation": "val"}.get(r["split"], r["split"])
            for key in ("generator", "pair_generator"):
                r[key] = r[key].replace("llama-3-8b-instruct", "llama-3-8b")
            r.update(n_link_notes_removed=0, n_spaces_inserted=0, n_opening_words_removed=0, n_title_words_removed=0,
                     n_characters_unified=0, n_openings_removed=0)
            rows.append(r)
    with open(target, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows, sha(target)


from transformers import AutoTokenizer  # noqa: E402
tokenizer = AutoTokenizer.from_pretrained(tiny["observer"])
DATASET = os.path.join(scratch, "invented_v1_2.jsonl")
ROWS, DATASET_SHA = as_v1_2(tiny["dataset"], DATASET)
other_raw = os.path.join(scratch, "other_raw.jsonl")
build_dataset(other_raw, tokenizer, pairs_per_cell=6, seed=99)              # stands for another build
OTHER = os.path.join(scratch, "other_build.jsonl")
_, OTHER_SHA = as_v1_2(other_raw, OTHER)
assert OTHER_SHA != DATASET_SHA


def make_code_zip(path, patch=None):
    """The code package as a zip. patch: (file inside, old, new) plants a changed file."""
    if delivered_zip and not patch:
        shutil.copy(delivered_zip, path)
        return
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "tests", "notebooks", "tools"):
            for name in sorted(os.listdir(os.path.join(pkg, folder))):
                full, inside = os.path.join(pkg, folder, name), f"{folder}/{name}"
                if not os.path.isfile(full):
                    continue
                if patch and inside == patch[0]:
                    text = open(full, encoding="utf-8").read()
                    assert text.count(patch[1]) == 1, patch
                    z.writestr(inside, text.replace(patch[1], patch[2]))
                else:
                    z.write(full, inside)
        for name in ("VERSION", "README.md", "requirements.txt"):
            if os.path.exists(os.path.join(pkg, name)):
                z.write(os.path.join(pkg, name), name)


def make_outputs_zip(path, dataset_file, version="v1_2"):
    """The outputs zip as a build notebook writes it: the files at the top level, no folder."""
    report = {"v1": "dataset_report.json"}.get(version, f"dataset_report_{version}.json")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(dataset_file, f"dataset_{version}.jsonl")
        z.writestr(f"pairs_{version}.jsonl", "{}\n")
        z.writestr(report, "{}\n")
        if version == "v1_2":
            z.writestr("cue_scan_v1_2.json", "{}\n")


def make_download_folder(folder, commits, main=None):
    """A made-up download folder of Hugging Face: the stand-in models under the real names, each in one version."""
    for name, which in REAL.items():
        repo = os.path.join(folder, "models--" + name.replace("/", "--"))
        os.makedirs(os.path.join(repo, "refs"))
        shutil.copytree(tiny[which], os.path.join(repo, "snapshots", commits[name]))
        with open(os.path.join(repo, "refs", "main"), "w") as f:
            f.write((main or commits)[name])


def delivered_settings():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    cell = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
    assert len(cell) == 1
    values = {}
    exec(cell[0].source, values)
    return values


SETTINGS = delivered_settings()
PINS = dict(SETTINGS["REVISIONS"])
assert set(PINS) == set(REAL) and all(len(v) == 40 for v in PINS.values())

overrides = [
    f"WORK_DIR = {content!r}",
    f"EXPECTED_SHA256 = {DATASET_SHA!r}",
    'DEVICE = "cpu"',
    "MIN_GPU_GB = 0",
    "CHECK_TEXTS_PER_CELL = 1",
    "SAVE_EVERY = 10",
]
LOCAL_MODELS = [f"OBSERVER = {tiny['observer']!r}", f"PERFORMER = {tiny['performer']!r}",
                "REVISIONS = {OBSERVER: None, PERFORMER: None}"]
env = {}
expect_stop = None            # a piece of the message with which the notebook must stop
out_dir = os.path.join(content, "detector_outputs")
n_texts = len(ROWS)

if mode in ("upload", "wrong_dataset", "old_dataset", "no_code", "changed_code", "resume"):
    overrides += LOCAL_MODELS
    if mode == "changed_code":
        make_code_zip(os.path.join(content, CODE_ZIP), patch=("src/detectors.py", "def sha256_file(", "# a changed line\ndef sha256_file("))
        expect_stop = "detectors.py is not the file that scored dataset v1.0 on 17 Nov"
    elif mode != "no_code":
        make_code_zip(os.path.join(content, CODE_ZIP))
    else:
        expect_stop = "The detector code (version 2026-11-17) was not found"
    make_outputs_zip(os.path.join(content, "dataset_v1_1_outputs.zip"), OTHER, "v1_1")        # the dataset of 20 Nov, still lying there
    if mode == "old_dataset":
        make_outputs_zip(os.path.join(content, "dataset_v1_outputs.zip"), OTHER, "v1")
        expect_stop = "The frozen dataset v1.2 was not found"
    else:
        make_outputs_zip(os.path.join(content, "dataset_v1_2_outputs (1).zip"), OTHER)        # another build under the right name
        if mode != "wrong_dataset":
            make_outputs_zip(os.path.join(content, "dataset_v1_2_outputs.zip"), DATASET)
        else:
            expect_stop = "The frozen dataset v1.2 was not found"
    if mode == "resume":            # a run that broke off after 20 texts left its half-finished file behind
        import detectors as D
        rows, digest = D.load_dataset(DATASET)
        tok = D.load_tokenizer(tiny["observer"])
        prepared, _ = D.prepare_tokens(rows, tok, D.load_tokenizer(tiny["performer"]), 1024)
        obs, perf = D.load_model(tiny["observer"], "bfloat16", "cpu"), D.load_model(tiny["performer"], "bfloat16", "cpu")
        key = D.config_key(digest, "bfloat16", 1024, tiny["observer"], tiny["performer"], {tiny["observer"]: None, tiny["performer"]: None})
        D.score_all(rows, prepared, obs, perf, "cpu", tok.pad_token_id, out_dir, key, save_every=10, stop_after=20)
        print("left behind by the broken run:", os.listdir(out_dir))
elif mode == "drive":
    overrides += LOCAL_MODELS
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    for sub in ("data/v1", "data/v1_1", "data/v1_2/earlier_try", "code"):
        os.makedirs(os.path.join(drive, sub))
    shutil.copy(DATASET, os.path.join(drive, "data", "v1_2", "dataset_v1_2.jsonl"))
    shutil.copy(OTHER, os.path.join(drive, "data", "v1_2", "earlier_try", "dataset_v1_2.jsonl"))   # another build, same name
    shutil.copy(OTHER, os.path.join(drive, "data", "v1", "dataset_v1.jsonl"))
    shutil.copy(OTHER, os.path.join(drive, "data", "v1_1", "dataset_v1_1.jsonl"))
    make_code_zip(os.path.join(drive, "code", CODE_ZIP))
    overrides += ["USE_DRIVE = True", f"DRIVE_DIR = {drive!r}"]
    stub = os.path.join(scratch, "stub", "google", "colab")                        # stand-in for the Drive mount
    os.makedirs(stub)
    open(os.path.join(scratch, "stub", "google", "__init__.py"), "w").close()
    open(os.path.join(stub, "__init__.py"), "w").close()
    with open(os.path.join(stub, "drive.py"), "w") as f:
        f.write("def mount(path, **kwargs):\n    print('stand-in: Drive mounted at', path)\n")
    env["PYTHONPATH"] = os.path.join(scratch, "stub") + os.pathsep + os.environ.get("PYTHONPATH", "")
    out_dir = os.path.join(drive, "scores", "v1_2")
elif mode in ("pinned", "pinned_missing", "unpinned"):
    make_code_zip(os.path.join(content, CODE_ZIP))
    make_outputs_zip(os.path.join(content, "dataset_v1_2_outputs.zip"), DATASET)
    cache = os.path.join(scratch, "hf_cache")
    IN_FOLDER = PINS if mode != "pinned_missing" else {name: "1" * 40 for name in PINS}       # another version lies there
    make_download_folder(cache, IN_FOLDER)
    env.update(HF_HUB_CACHE=cache, HF_HOME=os.path.join(scratch, "hf_home"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if mode == "unpinned":
        overrides += ["REVISIONS = {OBSERVER: None, PERFORMER: None}"]
    if mode == "pinned_missing":
        expect_stop = "The tokenizer of the models could not be loaded in the version named in the settings cell"
elif mode == "from_notebook_04d":
    overrides += LOCAL_MODELS
    build = os.path.join(scratch, "build")
    done = subprocess.run([sys.executable, os.path.join(pkg, "tools", "dry_run_notebook_04d.py"), pkg, build, "unify"],
                          capture_output=True, text=True)
    assert done.returncode == 0 and "CHECKS PASSED" in done.stdout, done.stdout[-1500:] + done.stderr[-1500:]
    built_zip = os.path.join(build, "content", "dataset_v1_2_outputs.zip")
    with zipfile.ZipFile(built_zip) as z:
        assert sorted(z.namelist()) == ["cue_scan_v1_2.json", "dataset_report_v1_2.json", "dataset_v1_2.jsonl", "pairs_v1_2.jsonl"]
        raw = z.read("dataset_v1_2.jsonl")
    DATASET_SHA = hashlib.sha256(raw).hexdigest()
    ROWS = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    n_texts = len(ROWS)
    longest = max(len(tokenizer(r["text"])["input_ids"]) for r in ROWS)
    print(f"dataset of the build notebook: {n_texts} texts; with the stand-in tokenizer the longest has {longest} tokens")
    make_code_zip(os.path.join(content, CODE_ZIP))
    shutil.copy(built_zip, os.path.join(content, "dataset_v1_2_outputs.zip"))
    overrides = [o for o in overrides if not o.startswith("EXPECTED_SHA256")] + [
        f"EXPECTED_SHA256 = {DATASET_SHA!r}", f"MAX_TOKENS = {max(1024, longest + 8)}"]

nb = nbformat.read(NOTEBOOK, as_version=4)
settings = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
assert len(settings) == 1
settings[0].source += "\n\n# --- added for the dry run only ---\n" + "\n".join(overrides)

os.environ.update(env)
client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": scratch}})
error = None
try:
    client.execute()
except CellExecutionError as e:
    error = e

TEXT = []
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    print(f"\n----- code cell {i} -----")
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            text = out.text
            if out.name == "stderr":
                text = "\n".join(ln for ln in text.splitlines() if ln.strip() and "it/s]" not in ln and "Loading weights" not in ln)
                if text:
                    print("[stderr]", text[:600])
            else:
                print(text.rstrip())
                TEXT.append(text)
        elif out.output_type == "error":
            print(f"[{out.ename}] {out.evalue}")
            TEXT.append(f"[{out.ename}] {out.evalue}")
TEXT = "\n".join(TEXT)

print("\n===== result =====")
print("stopped with an error:" if error else "ran to the end", (str(error).splitlines()[-1][:300] if error else ""))
if os.path.isdir(out_dir):
    for name in sorted(os.listdir(out_dir)):
        print(f"  {name}  ({os.path.getsize(os.path.join(out_dir, name))} bytes)")

# ------------------------------------------------------------------------------------------------ checks
if expect_stop:
    assert error is not None and expect_stop in TEXT, (expect_stop, TEXT[-800:])
    assert "both models loaded" not in TEXT, "a model was loaded before the notebook stopped"
    names = os.listdir(out_dir) if os.path.isdir(out_dir) else []
    assert not [n for n in names if n.startswith(("detector_scores", "detector_token_values", "detector_outputs"))], names
    if mode == "old_dataset":
        assert "dataset_v1.jsonl: SHA-256 starts with" in TEXT and "dataset_v1_1.jsonl: SHA-256 starts with" in TEXT
        assert "Upload dataset_v1_2_outputs.zip" in TEXT
    if mode == "wrong_dataset":
        assert f"dataset_v1_2.jsonl: SHA-256 starts with {OTHER_SHA[:8]}" in TEXT
    print(f"CHECKS PASSED: the notebook stopped before any model was loaded, with: {expect_stop!r}")
    sys.exit(0)

assert error is None, str(error)[-1500:]
names = sorted(os.listdir(out_dir))
stems = ("detector_outputs__", "detector_run_report__", "detector_scores__", "detector_token_values__")
assert len(names) == 4 and all(n.startswith(s + "v1_2__bfloat16__code2026-11-17__") for n, s in zip(names, stems)), names
tags = {n.split("__", 1)[1].rsplit(".", 1)[0] for n in names}
assert len(tags) == 1, tags
report = json.load(open(os.path.join(out_dir, names[1]), encoding="utf-8"))
assert report["finished"] is True and report["notebook"] == "05b_run_detectors_v1_2.ipynb"
assert report["dataset"] == {**report["dataset"], "version": "v1.2", "file": "dataset_v1_2.jsonl", "sha256": DATASET_SHA, "n_texts": n_texts}
assert report["code"]["detectors_version"] == "2026-11-17" and report["code"]["detectors_py_sha256"] == SETTINGS["FIRST_RUN_DETECTORS_SHA256"]
assert report["run"]["n_texts"] == n_texts and not report["check_a_official_code"]["problems"]
assert sum(s["n_not_finite"] for s in report["score_sanity_all_texts_together"].values()) == 0
assert "check_b_float16" in report
with zipfile.ZipFile(os.path.join(out_dir, names[0])) as z:
    assert sorted(z.namelist()) == names[1:]
scores_text = open(os.path.join(out_dir, names[2]), encoding="utf-8").read()
assert len(scores_text.splitlines()) == n_texts + 1
assert report["outputs"][names[2]] == sha(os.path.join(out_dir, names[2]))
dumped = scores_text + json.dumps(report, ensure_ascii=False)
for r in ROWS[:: max(1, n_texts // 24)]:                       # no text in the two files that go to the chat
    words = r["text"].split()
    assert " ".join(words[:4]) not in dumped and " ".join(words[-4:]) not in dumped
for line in (f"DONE. All {n_texts} texts of dataset v1.2 are scored", "SEND this one to the chat", "KEEP this one",
             "Do NOT send dataset_v1_2_outputs.zip", "the scoring code is the file of the run of 17 Nov: yes", "Check A passed"):
    assert line in TEXT, line
assert ("may download several files" in TEXT) == (mode != "drive")

models = report["models"]
if mode in ("pinned", "unpinned"):
    assert report["settings"]["observer"] == "tiiuae/falcon-7b" and report["settings"]["performer"] == "tiiuae/falcon-7b-instruct"
    assert models["revisions_used"] == PINS, models["revisions_used"]
    assert models["versions_in_the_download_folder"] == {name: [PINS[name]] for name in PINS}
    how = ("asked for by its commit id; that version lies in the download folder" if mode == "pinned"
           else "the only version in the download folder")
    assert set(models["how_the_version_is_known"].values()) == {how}, models["how_the_version_is_known"]
    assert report["settings"]["revisions_asked_for"] == (PINS if mode == "pinned" else {name: None for name in PINS})
    for name, which in REAL.items():
        on_disk = {f: os.path.getsize(os.path.join(tiny[which], f)) for f in os.listdir(tiny[which])}
        assert models["files_and_bytes"][name] == on_disk, (models["files_and_bytes"][name], on_disk)
    assert "NOTE for Claude" not in TEXT
    extra = f"model versions {sorted(v[:8] for v in models['revisions_used'].values())}, known because: {how}"
else:
    assert set(models["revisions_used"].values()) == {None}
    assert set(models["how_the_version_is_known"].values()) == {"a local folder (dry run with stand-in models)"}
    extra = "stand-in models from local folders"
if mode == "resume":
    assert report["run"]["n_resumed_from_interrupted_run"] == 20 and "taken from an earlier, interrupted run" in TEXT
    extra += "; 20 texts taken from the broken-off run"
if mode == "from_notebook_04d":
    assert report["tokens"]["summary"]["n_word_count_differs_from_dataset"] == 0
    extra += f"; dataset read from the zip of notebook 04d; token counts differ from the stored stand-in counts in " \
             f"{report['tokens']['summary']['n_token_count_differs_from_dataset']} texts (expected: the build's dry run counts tokens with a stand-in)"
else:
    for key in ("n_token_count_differs_from_dataset", "n_word_count_differs_from_dataset", "n_fewer_than_window_words",
                "n_100w_cut_not_clean", "n_100w_cut_text_tokenises_differently", "n_special_tokens_added"):
        assert report["tokens"]["summary"][key] == 0, key
print(f"CHECKS PASSED: {n_texts} texts scored; files {names}; {extra}")

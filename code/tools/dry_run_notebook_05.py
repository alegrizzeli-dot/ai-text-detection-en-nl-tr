"""Dry run of notebook 05 on a CPU with stand-in models and an invented dataset.

Usage: python3 dry_run_notebook_05.py <package folder> <scratch folder> <mode>
mode: upload | drive | wrong_dataset | no_code | resume

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end
(paths of the stand-ins, CPU instead of GPU), the way a user would edit that cell.
"""
import json
import os
import shutil
import sys
import zipfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

pkg, scratch, mode = sys.argv[1:4]
delivered_zip = sys.argv[4] if len(sys.argv) > 4 else None      # use this code zip as it is, instead of making one
sys.path.insert(0, os.path.join(pkg, "tests"))
from make_tiny_models import build_all, build_dataset  # noqa: E402

shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)
tiny = build_all(os.path.join(scratch, "tiny"), pairs_per_cell=6)          # 72 invented texts


def make_code_zip(path):
    if delivered_zip:
        shutil.copy(delivered_zip, path)
        return
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "tests", "notebooks"):
            for name in sorted(os.listdir(os.path.join(pkg, folder))):
                full = os.path.join(pkg, folder, name)
                if os.path.isfile(full):
                    z.write(full, f"{folder}/{name}")


def make_data_zip(path, dataset_file):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(dataset_file, "v1/dataset_v1.jsonl")
        z.writestr("v1/pairs_v1.jsonl", "{}\n")
        z.writestr("v1/dataset_report.json", "{}\n")


# a second, different dataset file with the same name: stands for the build of another day
from transformers import AutoTokenizer  # noqa: E402
other = os.path.join(scratch, "other_build.jsonl")
build_dataset(other, AutoTokenizer.from_pretrained(tiny["observer"]), pairs_per_cell=6, seed=99)

overrides = [
    f'WORK_DIR = {content!r}',
    f'EXPECTED_SHA256 = {tiny["sha256"]!r}',
    f'OBSERVER = {tiny["observer"]!r}',
    f'PERFORMER = {tiny["performer"]!r}',
    'REVISIONS = {OBSERVER: None, PERFORMER: None}',
    'DEVICE = "cpu"',
    'MIN_GPU_GB = 0',
    'CHECK_TEXTS_PER_CELL = 1',
    'SAVE_EVERY = 10',
]
env_pythonpath = None

if mode in ("upload", "wrong_dataset", "no_code", "resume"):
    if mode != "no_code":
        make_code_zip(os.path.join(content, "detector_code_2026-11-17.zip"))
    make_data_zip(os.path.join(content, "dataset_v1_outputs (1).zip"), other)      # the wrong build, uploaded too
    if mode != "wrong_dataset":
        make_data_zip(os.path.join(content, "dataset_v1_outputs.zip"), tiny["dataset"])
    if mode == "resume":            # a run that broke off after 20 texts left its half-finished file behind
        sys.path.insert(0, os.path.join(pkg, "src"))
        import detectors as D
        rows, sha = D.load_dataset(tiny["dataset"])
        tok = D.load_tokenizer(tiny["observer"])
        prepared, _ = D.prepare_tokens(rows, tok, D.load_tokenizer(tiny["performer"]), 1024)
        obs, perf = D.load_model(tiny["observer"], "bfloat16", "cpu"), D.load_model(tiny["performer"], "bfloat16", "cpu")
        key = D.config_key(sha, "bfloat16", 1024, tiny["observer"], tiny["performer"], {tiny["observer"]: None, tiny["performer"]: None})
        D.score_all(rows, prepared, obs, perf, "cpu", tok.pad_token_id, os.path.join(content, "detector_outputs"), key, save_every=10, stop_after=20)
        print("left behind by the broken run:", os.listdir(os.path.join(content, "detector_outputs")))
elif mode == "drive":
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    os.makedirs(os.path.join(drive, "data", "v1", "before_16nov_fix"))
    os.makedirs(os.path.join(drive, "code"))
    shutil.copy(tiny["dataset"], os.path.join(drive, "data", "v1", "dataset_v1.jsonl"))
    shutil.copy(other, os.path.join(drive, "data", "v1", "before_16nov_fix", "dataset_v1.jsonl"))   # old build, same name
    make_code_zip(os.path.join(drive, "code", "detector_code_2026-11-17.zip"))
    overrides += ['USE_DRIVE = True', f'DRIVE_DIR = {drive!r}']
    stub = os.path.join(scratch, "stub", "google", "colab")                        # stand-in for the Drive mount
    os.makedirs(stub)
    open(os.path.join(scratch, "stub", "google", "__init__.py"), "w").close()
    open(os.path.join(stub, "__init__.py"), "w").close()
    with open(os.path.join(stub, "drive.py"), "w") as f:
        f.write("def mount(path, **kwargs):\n    print('stand-in: Drive mounted at', path)\n")
    env_pythonpath = os.path.join(scratch, "stub")
else:
    raise SystemExit("unknown mode")

nb = nbformat.read(os.path.join(pkg, "notebooks", "05_detector_scores.ipynb"), as_version=4)
settings = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
assert len(settings) == 1
settings[0].source += "\n\n# --- added for the dry run only ---\n" + "\n".join(overrides)

if env_pythonpath:
    os.environ["PYTHONPATH"] = env_pythonpath + os.pathsep + os.environ.get("PYTHONPATH", "")
client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": scratch}})
error = None
try:
    client.execute()
except CellExecutionError as e:
    error = e

for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    print(f"\n----- code cell {i} -----")
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            text = out.text
            if out.name == "stderr":
                text = "\n".join(l for l in text.splitlines() if l.strip() and "it/s]" not in l and "Loading weights" not in l)
                if text:
                    print("[stderr]", text[:600])
            else:
                print(text.rstrip())
        elif out.output_type == "error":
            print(f"[{out.ename}] {out.evalue}")

print("\n===== result =====")
print("stopped with an error:" if error else "ran to the end", (str(error).splitlines()[-1][:300] if error else ""))
out_dir = os.path.join(scratch, "drive", "MyDrive", "thesis", "scores", "v1") if mode == "drive" else os.path.join(content, "detector_outputs")
if os.path.isdir(out_dir):
    for name in sorted(os.listdir(out_dir)):
        print(f"  {name}  ({os.path.getsize(os.path.join(out_dir, name))} bytes)")
    reports = [n for n in os.listdir(out_dir) if n.startswith("detector_run_report")]
    if reports:
        rep = json.load(open(os.path.join(out_dir, reports[0]), encoding="utf-8"))
        print("report keys:", list(rep.keys()))
        print("finished:", rep.get("finished"))

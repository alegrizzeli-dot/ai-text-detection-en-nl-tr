"""Dry run of notebook 04c (the scan of dataset v1.1 for surface differences) on invented data.

Usage: python3 dry_run_notebook_04c.py <package folder> <scratch folder> <mode> [<delivered code zip>] [<a real dataset file>]
mode: upload | loose_file | after_04b | two_datasets | drive | colab | wrong_sha | no_dataset | no_code | old_code
      | other_scan_version | bad_zip | turkish_from_elsewhere | no_turkish_file | real_dataset

real_dataset takes the path of a real dataset file (jsonl) as a fifth argument (it is not part of this
package) and runs the notebook on it with that file's checksum; pass "-" as the fourth argument if there
is no delivered zip.

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end (the
folder to work in, the checksum of the invented dataset), the way a user would edit that cell. The
invented dataset is built by the package's own build from tests/make_build_standins.py: three languages,
with the three rules of 20 Nov switched on.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

pkg, scratch, mode = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]      # the notebook runs in another folder
delivered_zip = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
real_dataset = sys.argv[5] if len(sys.argv) > 5 else None
sys.path.insert(0, os.path.join(pkg, "src"))
sys.path.insert(0, os.path.join(pkg, "tests"))
import cue_scan as cs  # noqa: E402
import dataset as ds  # noqa: E402
import make_build_standins as mb  # noqa: E402
import textprep as tp  # noqa: E402

PER_CELL, N_RESERVE = 12, 4
CODE_NAME, OUTPUTS_NAME, DATASET = "thesis_code_2026-11-20c.zip", "dataset_v1_1_outputs.zip", "dataset_v1_1.jsonl"
shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)
LAST_TEXT = ""

DOUBLES = {
    "google/__init__.py": "",
    "google/colab/__init__.py": "",
    "google/colab/files.py": """
import os
def download(path):
    print('double: the browser is offered', os.path.basename(path), 'of', os.path.getsize(path), 'bytes')
""",
}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def make_code_zip(path, patches=None, leave_out=()):
    """The code package as a zip. patches: {file: (old, new)}; leave_out: files that an older package lacks."""
    patches = patches or {}
    if delivered_zip and not patches and not leave_out:
        shutil.copy(delivered_zip, path)
        return
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "tests", "notebooks", "tools"):
            for name in sorted(os.listdir(os.path.join(pkg, folder))):
                full, inside = os.path.join(pkg, folder, name), f"{folder}/{name}"
                if not os.path.isfile(full) or inside in leave_out:
                    continue
                if inside in patches:
                    text = open(full, encoding="utf-8").read()
                    old, new = patches[inside]
                    assert text.count(old) == 1
                    z.writestr(inside, text.replace(old, new))
                else:
                    z.write(full, inside)
        for name in ("VERSION", "README.md", "requirements.txt"):
            if os.path.exists(os.path.join(pkg, name)):
                z.write(os.path.join(pkg, name), name)


def make_dataset(name="make", turkish_source="trnews-64/test", seed0=0):
    """An invented dataset v1.1 in three languages, built by the package. Returns the folder with the three result files."""
    folder = os.path.join(scratch, name)
    mb.make_language_files(folder, "en", PER_CELL, N_RESERVE, "en_{:06d}", "MULTITuDEv3", seed0, human_openings=True)
    mb.make_language_files(folder, "nl", PER_CELL, N_RESERVE, "nl_nos{:06d}", "NOS/dutch-news-articles", seed0 + 3000)
    mb.make_language_files(folder, "tr", PER_CELL, N_RESERVE, "tr_{:06d}", turkish_source, seed0 + 2000)
    report = ds.build_dataset(folder, pairs_per_cell=PER_CELL, rules=ds.RULES_V1_1, version="v1_1", report_name="dataset_report_v1_1.json",
                              count_tokens=lambda texts: [2 * len(t.split()) for t in texts])
    assert report["complete"], report["pairing"]
    return folder


def outputs_zip(folder, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in (DATASET, "pairs_v1_1.jsonl", "dataset_report_v1_1.json"):
            z.write(os.path.join(folder, name), name)


def run(content_dir, extra=(), label="", doubles=False):
    global LAST_TEXT
    overrides = [f"WORK_DIR = {content_dir!r}", *extra]
    nb = nbformat.read(os.path.join(pkg, "notebooks", "04c_cue_scan_v1_1.ipynb"), as_version=4)
    settings = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
    assert len(settings) == 1
    settings[0].source += "\n\n# --- added for the dry run only ---\n" + "\n".join(overrides)
    env_before = os.environ.get("PYTHONPATH")
    if doubles:
        folder = os.path.join(scratch, "doubles")
        for name, source in DOUBLES.items():
            os.makedirs(os.path.dirname(os.path.join(folder, name)), exist_ok=True)
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(source)
        os.environ["PYTHONPATH"] = folder
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": scratch}})
    error = None
    try:
        client.execute()
    except CellExecutionError as e:
        error = e
    finally:
        if doubles:
            if env_before is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = env_before
    print(f"\n########## {label or mode} ##########")
    everything = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        shown = []
        for out in cell.get("outputs", []):
            if out.output_type == "stream" and out.name == "stdout":
                shown.append(out.text.rstrip())
            elif out.output_type == "error":
                shown.append(f"[{out.ename}] {out.evalue}")
        everything.append("\n".join(shown))
        if shown:
            print(f"----- code cell {i} -----")
            print("\n".join(shown)[:5000])
    LAST_TEXT = "\n".join(everything)
    print("===== ", "stopped:" if error else "ran to the end", (str(error).strip().splitlines()[-1][:400] if error else ""))
    return error


def _strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, path)
    elif isinstance(obj, str):
        yield path, obj


def check_outputs(content_dir, dataset_path, turkish_file=True, code_name=CODE_NAME):
    """What a finished scan must have left behind."""
    rows = tp.read_jsonl(dataset_path)
    result = json.load(open(os.path.join(content_dir, "cue_scan_v1_1.json"), encoding="utf-8"))
    info = result["scan"]
    assert info["dataset_sha256"] == sha(dataset_path) and info["n_texts"] == len(rows)
    assert info["module_version"] == cs.MODULE_VERSION and info["code"]["zip"] == code_name
    assert info["code"]["package_version"] == open(os.path.join(pkg, "VERSION")).read().strip()
    assert info["separation_uses_splits"] == ["train", "val"]
    # the file is the scan of these rows, plus what the notebook adds about itself
    expected = cs.scan(rows)
    for key in ("separation", "characters", "spacing_and_invisible", "position_shapes", "favourite_starts", "shared_sentences", "leftovers"):
        assert result[key] == json.loads(json.dumps(expected[key])), key
    # no word of any text: every string is a code point, a Unicode name, a category, a shape, or about the scan itself
    for path, value in _strings(result):
        if path.endswith("/code_point"):
            assert re.fullmatch(r"U\+[0-9A-F]{4,6}", value)
        elif path.endswith("/shape"):
            assert not [ch for ch in value if ch.isalnum() and ch not in "Aax9"], value
        elif path.endswith(("/name", "/category")):
            assert value == value.upper() or len(value) == 2
        else:
            assert path.startswith(("/scan/", "/separation/")), (path, value)
    dumped = json.dumps(result, ensure_ascii=False)
    for r in rows:
        words = r["text"].split()
        assert " ".join(words[:3]) not in dumped and " ".join(words[-3:]) not in dumped and " ".join(words[40:44]) not in dumped
    tr_path = os.path.join(content_dir, "turkish_part_of_dataset_v1_1.jsonl")
    tr_rows = [r for r in rows if r["language"] == "tr"]
    if turkish_file and tr_rows:
        written = tp.read_jsonl(tr_path)
        assert written == tr_rows and all(r["language"] == "tr" for r in written)
        assert info["turkish_part"] == {"written": True, "texts": len(tr_rows), "file": "turkish_part_of_dataset_v1_1.jsonl",
                                        "sha256": sha(tr_path), "sources_of_the_human_texts": sorted({r["source"] for r in tr_rows if r["label"] == 0})}
        assert "you MAY send this one" in LAST_TEXT
    else:
        assert not os.path.exists(tr_path) and info["turkish_part"] == {"written": False, "texts": len(tr_rows)}
        assert "(no Turkish file was written)" in LAST_TEXT
    assert "SEND this one to the chat" in LAST_TEXT and "KEEP it; do not upload it to a chat" in LAST_TEXT
    assert "checksum as expected" in LAST_TEXT and "AUC" in LAST_TEXT and "only in human texts" in LAST_TEXT
    cells = len(result["separation"])
    print(f"CHECKS PASSED: {len(rows)} texts, {cells} cells; the file is the scan of the dataset and holds no word of a text; "
          f"Turkish file {'written with ' + str(len(tr_rows)) + ' texts' if turkish_file and tr_rows else 'not written'}")
    return result


if mode == "upload":
    folder = make_dataset()
    make_code_zip(os.path.join(content, CODE_NAME))
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    before = {n: sha(os.path.join(content, n)) for n in os.listdir(content)}
    assert run(content, extra=[f"DATASET_SHA256 = {sha(os.path.join(folder, DATASET))!r}"]) is None
    result = check_outputs(content, os.path.join(folder, DATASET))
    assert all(sha(os.path.join(content, n)) == h for n, h in before.items()), "an uploaded file was changed"
    assert len(result["separation"]) == 6 and all(v["n_pairs"] == 7 for v in result["separation"].values())
    assert "WASHINGTON" not in json.dumps(result) and "================ en|human" in LAST_TEXT        # words are on the screen only

elif mode == "loose_file":
    folder = make_dataset()
    make_code_zip(os.path.join(content, CODE_NAME))
    shutil.copy(os.path.join(folder, DATASET), os.path.join(content, DATASET))
    assert run(content, extra=[f"DATASET_SHA256 = {sha(os.path.join(folder, DATASET))!r}"]) is None
    check_outputs(content, os.path.join(folder, DATASET))

elif mode == "after_04b":
    # the folder that notebook 04b leaves behind in the same session
    folder = make_dataset()
    make_code_zip(os.path.join(content, CODE_NAME))
    os.makedirs(os.path.join(content, "build_v1_1"))
    shutil.copytree(folder, os.path.join(content, "build_v1_1", "v1_1"))
    assert run(content, extra=[f"DATASET_SHA256 = {sha(os.path.join(folder, DATASET))!r}"]) is None
    check_outputs(content, os.path.join(folder, DATASET))
    assert "build_v1_1/v1_1/dataset_v1_1.jsonl" in LAST_TEXT

elif mode == "two_datasets":
    # an older file with the same name lies next to the zip: the one with the right checksum is taken
    folder, other = make_dataset(), make_dataset("make_other", seed0=500)
    assert sha(os.path.join(folder, DATASET)) != sha(os.path.join(other, DATASET))
    make_code_zip(os.path.join(content, CODE_NAME))
    shutil.copy(os.path.join(other, DATASET), os.path.join(content, DATASET))
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    assert run(content, extra=[f"DATASET_SHA256 = {sha(os.path.join(folder, DATASET))!r}"]) is None
    check_outputs(content, os.path.join(folder, DATASET))
    assert f"{OUTPUTS_NAME} : {DATASET}" in LAST_TEXT

elif mode == "drive":
    folder = make_dataset()
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    os.makedirs(os.path.join(drive, "data", "v1_1"))
    make_code_zip(os.path.join(drive, CODE_NAME))
    shutil.copy(os.path.join(folder, DATASET), os.path.join(drive, "data", "v1_1", DATASET))
    before = sha(os.path.join(drive, "data", "v1_1", DATASET))
    assert run(content, extra=["USE_DRIVE = True", f"DRIVE_ROOT = {drive!r}", f"DATASET_SHA256 = {before!r}"]) is None
    check_outputs(content, os.path.join(folder, DATASET))
    assert sha(os.path.join(drive, "data", "v1_1", DATASET)) == before and sorted(os.listdir(os.path.join(drive, "data", "v1_1"))) == [DATASET]
    print("CHECKS PASSED: Drive mode reads the dataset from the Drive folder and writes nothing into it")

elif mode == "colab":
    # the branch that only Colab takes: the two files are offered to the browser, and nothing else
    folder = make_dataset()
    make_code_zip(os.path.join(content, CODE_NAME))
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    assert run(content, extra=[f"DATASET_SHA256 = {sha(os.path.join(folder, DATASET))!r}"], doubles=True) is None
    check_outputs(content, os.path.join(folder, DATASET))
    offered = re.findall(r"double: the browser is offered (\S+)", LAST_TEXT)
    assert offered == ["cue_scan_v1_1.json", "turkish_part_of_dataset_v1_1.jsonl"], offered
    print("CHECKS PASSED: in Colab the browser is offered the scan and the Turkish part, and not the dataset")

elif mode == "wrong_sha":
    folder = make_dataset()
    make_code_zip(os.path.join(content, CODE_NAME))
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    error = run(content)                                    # the real checksum of v1.1 is asked for
    assert error is not None and "STOP. No file named dataset_v1_1.jsonl has the checksum of dataset v1.1 (5b6e7a75dbd5...)" in str(error)
    assert sha(os.path.join(folder, DATASET))[:12] in str(error)
    assert not os.path.exists(os.path.join(content, "cue_scan_v1_1.json"))
    print("CHECKS PASSED: a dataset file with another checksum is refused, and its checksum is shown")

elif mode == "no_dataset":
    make_code_zip(os.path.join(content, CODE_NAME))
    error = run(content)
    assert error is not None and "STOP. The dataset is missing. Upload dataset_v1_1_outputs.zip" in str(error)
    print("CHECKS PASSED: without the dataset the run stops with one instruction")

elif mode == "no_code":
    folder = make_dataset()
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    error = run(content)
    assert error is not None and "STOP. The code package with the scan is missing. Upload thesis_code_2026-11-20c.zip" in str(error)
    print("CHECKS PASSED: without the code package the run stops with one instruction")

elif mode == "old_code":
    # the package of the build (2026-11-20b) has no scan
    folder = make_dataset()
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20b.zip"), leave_out=("src/cue_scan.py", "tests/test_cue_scan.py"))
    error = run(content)
    assert error is not None and "STOP. The code package with the scan is missing" in str(error) and "has no scan" in str(error)
    print("CHECKS PASSED: the code package of the build is not taken for the one with the scan")

elif mode == "other_scan_version":
    folder = make_dataset()
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    make_code_zip(os.path.join(content, CODE_NAME), patches={"src/cue_scan.py": ('MODULE_VERSION = "2026-11-20"', 'MODULE_VERSION = "2026-12-01"')})
    error = run(content)
    assert error is not None and "STOP. The code package with the scan is missing" in str(error)
    print("CHECKS PASSED: a scan of another version is not used")

elif mode == "bad_zip":
    folder = make_dataset()
    make_code_zip(os.path.join(content, CODE_NAME))
    outputs_zip(folder, os.path.join(scratch, "whole.zip"))
    with open(os.path.join(scratch, "whole.zip"), "rb") as f, open(os.path.join(content, OUTPUTS_NAME), "wb") as g:
        g.write(f.read()[:2000])                           # an upload that has not finished
    error = run(content)
    assert error is not None and "STOP. dataset_v1_1_outputs.zip is not a complete zip file" in str(error)
    print("CHECKS PASSED: an unfinished upload is named")

elif mode == "turkish_from_elsewhere":
    # if the Turkish human texts did not come from trnews-64, no Turkish file is written
    folder = make_dataset(turkish_source="MULTITuDEv3")
    make_code_zip(os.path.join(content, CODE_NAME))
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    error = run(content, extra=[f"DATASET_SHA256 = {sha(os.path.join(folder, DATASET))!r}"])
    assert error is not None and "Turkish rows do not come from trnews-64" in str(error) and "The Turkish file was not written" in str(error)
    assert not os.path.exists(os.path.join(content, "turkish_part_of_dataset_v1_1.jsonl"))
    scan = json.load(open(os.path.join(content, "cue_scan_v1_1.json"), encoding="utf-8"))
    assert "turkish_part" not in scan["scan"] and len(scan["separation"]) == 6
    print("CHECKS PASSED: Turkish texts from another source are not written to a file; the scan itself is there")

elif mode == "no_turkish_file":
    folder = make_dataset()
    make_code_zip(os.path.join(content, CODE_NAME))
    outputs_zip(folder, os.path.join(content, OUTPUTS_NAME))
    assert run(content, extra=[f"DATASET_SHA256 = {sha(os.path.join(folder, DATASET))!r}", "WRITE_TURKISH_PART = False"]) is None
    check_outputs(content, os.path.join(folder, DATASET), turkish_file=False)

elif mode == "real_dataset":
    assert real_dataset, "give the path of a dataset file as the fifth argument"
    make_code_zip(os.path.join(content, CODE_NAME))
    with zipfile.ZipFile(os.path.join(content, OUTPUTS_NAME), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(real_dataset, DATASET)
    assert run(content, extra=[f"DATASET_SHA256 = {sha(real_dataset)!r}"]) is None
    rows = tp.read_jsonl(real_dataset)
    result = check_outputs(content, real_dataset, turkish_file=any(r["language"] == "tr" for r in rows))
    print("real dataset:", result["scan"]["texts"])

else:
    raise SystemExit(f"unknown mode {mode}")

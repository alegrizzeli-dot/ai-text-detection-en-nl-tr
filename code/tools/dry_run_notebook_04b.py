"""Dry run of notebook 04b (the build of dataset v1.1) on invented data.

Usage: python3 dry_run_notebook_04b.py <package folder> <scratch folder> <mode> [<delivered code zip>]
mode: upload | drive | sha_differs | frozen_file | no_code | old_code | no_dutch | no_v1 | v1_incomplete
      | dutch_unfinished | wrong_dutch | real_inputs_guard | several_zips | real_dutch_zip <outputs zip of a real Dutch run>

real_dutch_zip takes the path of a real outputs zip of notebook 03b as a fifth argument (the zip is not part
of this package) and runs with the real settings for the Dutch side; English and Turkish stay invented.

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end (small
cells, invented inputs, the checksum of the invented "v1.0"), the way a user would edit that cell.
The invented inputs come from tests/make_build_standins.py: three languages, long titles and place
lines in the AI texts, place lines in a third of the English human texts.
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

pkg, scratch, mode = sys.argv[1:4]
delivered_zip = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, os.path.join(pkg, "src"))
sys.path.insert(0, os.path.join(pkg, "tests"))
import dataset as ds  # noqa: E402
import make_build_standins as mb  # noqa: E402
import textprep as tp  # noqa: E402

PER_CELL, N_RESERVE = 12, 4
CODE_NAME, NL_NAME, V1_NAME = "thesis_code_2026-11-20b.zip", "dutch_run_outputs__nl-nos__invented.zip", "v1-20261117T120000Z-001.zip"
shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)
LAST_TEXT = ""
TOKENS = lambda texts: [2 * len(t.split()) for t in texts]      # noqa: E731   the token counter of a dry run


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def make_code_zip(path, patches=None):
    """The code package as a zip. patches: {file: (old, new)} to plant an older version."""
    patches = patches or {}
    if delivered_zip and not patches:
        shutil.copy(delivered_zip, path)
        return
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "tests", "notebooks", "tools"):
            for name in sorted(os.listdir(os.path.join(pkg, folder))):
                full, inside = os.path.join(pkg, folder, name), f"{folder}/{name}"
                if not os.path.isfile(full):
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


def expected_v1_0(v1_folder):
    """Build the invented v1.0 with the rules off, as the notebook will: (checksum, rows)."""
    work = os.path.join(scratch, "expected_v1_0")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(v1_folder, work, ignore=shutil.ignore_patterns("before_16nov_fix", "generation_report.json", "dataset_v1.jsonl"))
    report = ds.build_dataset(work, count_tokens=TOKENS, version="v1", pairs_per_cell=PER_CELL)
    assert report["complete"]
    return report["dataset_sha256"], tp.read_jsonl(f"{work}/dataset_v1.jsonl")


def run(content_dir, extra=(), label="", standin=True):
    global LAST_TEXT
    overrides = [f"WORK_DIR = {content_dir!r}", f"PAIRS_PER_CELL = {PER_CELL}", *(["STANDIN_INPUTS = True"] if standin else []), *extra]
    nb = nbformat.read(os.path.join(pkg, "notebooks", "04b_build_dataset_v1_1.ipynb"), as_version=4)
    settings = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
    assert len(settings) == 1
    settings[0].source += "\n\n# --- added for the dry run only ---\n" + "\n".join(overrides)
    client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": scratch}})
    error = None
    try:
        client.execute()
    except CellExecutionError as e:
        error = e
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
            print("\n".join(shown)[:6000])
    LAST_TEXT = "\n".join(everything)
    print("===== ", "stopped:" if error else "ran to the end", (str(error).strip().splitlines()[-1][:400] if error else ""))
    return error


def standard_inputs(folder, with_frozen=None, **dutch):
    """Put the three zips into ``folder``. Returns what the makers planted and the invented v1 folder."""
    make_code_zip(os.path.join(folder, CODE_NAME))
    planted = mb.make_v1_zip(os.path.join(folder, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE)
    planted["nl_new"] = mb.make_dutch_run_zip(os.path.join(folder, NL_NAME), os.path.join(scratch, "make_nl"), PER_CELL, N_RESERVE, **dutch)
    return planted, os.path.join(scratch, "make_v1", "v1")


def check_outputs(out_folder, content_dir, planted, old_rows, v1_0_equal=True):
    """What a finished build must have left behind."""
    names = ["dataset_v1_1.jsonl", "pairs_v1_1.jsonl", "dataset_report_v1_1.json"]
    rep = json.load(open(os.path.join(content_dir, "dataset_report_v1_1.json"), encoding="utf-8"))
    assert rep["complete"] and rep["dataset_version"] == "v1.1" and rep["code_version"] == ds.CODE_VERSION
    assert rep["rules"]["rules_of_20_nov"] == ds.RULES_V1_1 and rep["rules"]["pairs_per_cell"] == PER_CELL
    assert rep["v1_0_check"]["equal"] is v1_0_equal, rep["v1_0_check"]
    assert len(rep["inputs_sha256"]["v1_1"]) == 12 and len(rep["inputs_sha256"]["dutch_files_of_v1_0"]) == 4
    assert rep["dutch_run"]["finished"] is True and rep["dutch_selection"]["module_version"] == "2026-11-20"
    with zipfile.ZipFile(os.path.join(content_dir, "dataset_v1_1_outputs.zip")) as z:
        assert sorted(z.namelist()) == sorted(names)
        rows = [json.loads(line) for line in z.read("dataset_v1_1.jsonl").decode("utf-8").splitlines()]
        assert hashlib.sha256(z.read("dataset_v1_1.jsonl")).hexdigest() == rep["dataset_sha256"]
    assert sorted(os.listdir(out_folder)) == sorted(names + [n for lang in ("en", "nl", "tr") for n in
                                                              (f"human_{lang}.jsonl", f"headlines_{lang}.jsonl", f"ai_{lang}_gpt-4o-mini.jsonl", f"ai_{lang}_llama-3-8b.jsonl")])
    assert len(rows) == rep["n_texts"] == 3 * 2 * 2 * PER_CELL
    nl = [r for r in rows if r["language"] == "nl"]
    assert all(r["pair_id"].startswith("nl_nos") for r in nl) and len(nl) == 4 * PER_CELL           # the new Dutch texts, none of the old
    assert all(tp.find_opening(r["text"]) is None for r in rows), "a place line is left"
    title_starts = tuple(t.split("{k}")[0].strip() for t in mb.LONG_TITLES.values())
    assert not any(r["text"].startswith(title_starts) for r in rows), "a long title is left"
    assert all("n_opening_words_removed" in r and "n_title_words_removed" in r for r in rows)
    counts = rep["rules_of_20_nov"]
    no_replacements = all(c["sample_dropped"] == 0 for lang in rep["pairing"].values() for c in lang.values())
    if no_replacements:
        for lang, key in (("en", "en"), ("nl", "nl_new"), ("tr", "tr")):
            titles = sum(counts["titles_removed_by_new_rule"][f"{lang}|{g}"].get("texts", 0) for g in ds.GENERATORS)
            ai_open = sum(counts["openings_removed"][f"{lang}|{g}"].get("texts", 0) for g in ds.GENERATORS)
            assert titles == planted[key]["long_titles"] and ai_open == planted[key]["ai_openings"], (lang, titles, ai_open, planted[key])
            assert counts["openings_removed"][f"{lang}|human"].get("texts", 0) == planted[key]["human_openings"]
    cmp_ = rep["compared_with_v1_0"]
    assert set(cmp_) == {"en", "tr"}
    for lang in cmp_:
        c = cmp_[lang]
        assert c["texts_v1_0"] == len([r for r in old_rows if r["language"] == lang]) and c["in_both"] <= c["texts_v1_1"]
        for w in c["by_writer"].values():
            assert w["identical_text"] + w["changed"] == w["in_both"]
            assert w["changed_with_opening_removed"] + w["changed_with_title_removed"] + w["changed_only_by_the_cut"] >= w["changed"]
    if no_replacements:
        assert cmp_["en"]["by_writer"]["human"]["changed_with_opening_removed"] == planted["en"]["human_openings"]
        assert cmp_["tr"]["by_writer"]["human"]["changed_with_opening_removed"] == 0
    assert "=== 1. Openings that were removed" in LAST_TEXT and "WASHINGTON" in LAST_TEXT and "--- en human" in LAST_TEXT
    assert "=== 3. How AI texts begin now" in LAST_TEXT and "SEND this one" in LAST_TEXT and "DONE. Dataset v1.1 is built" in LAST_TEXT
    print(f"CHECKS PASSED: {len(rows)} texts; titles and openings removed as planted; v1.0 check equal = {rep['v1_0_check']['equal']}; "
          f"pairing reasons {[c['rejection_reasons'] for lang in rep['pairing'].values() for c in lang.values() if c['rejection_reasons']]}")
    return rep, rows


if mode == "upload":
    planted, v1_folder = standard_inputs(content)
    before = {n: sha(os.path.join(content, n)) for n in os.listdir(content)}
    frozen, old_rows = expected_v1_0(v1_folder)
    assert run(content, extra=[f"FROZEN_V1_0_SHA256 = {frozen!r}"]) is None
    check_outputs(os.path.join(content, "build_v1_1", "v1_1"), content, planted, old_rows)
    assert all(sha(os.path.join(content, n)) == h for n, h in before.items()), "an uploaded file was changed"
    assert "OK: the rebuilt file is the frozen dataset v1.0" in LAST_TEXT

elif mode == "drive":
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    os.makedirs(os.path.join(drive, "data"))
    make_code_zip(os.path.join(drive, CODE_NAME))
    planted = mb.make_v1_zip(os.path.join(scratch, "unused.zip"), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE)
    shutil.copytree(os.path.join(scratch, "make_v1", "v1"), os.path.join(drive, "data", "v1"))
    planted["nl_new"] = mb.make_dutch_run_zip(os.path.join(drive, NL_NAME), os.path.join(scratch, "make_nl"), PER_CELL, N_RESERVE)
    v1_before = {n: sha(os.path.join(drive, "data", "v1", n)) for n in os.listdir(os.path.join(drive, "data", "v1")) if n.endswith((".jsonl", ".json"))}
    frozen, old_rows = expected_v1_0(os.path.join(drive, "data", "v1"))
    assert run(content, extra=["USE_DRIVE = True", f"DRIVE_ROOT = {drive!r}", f"FROZEN_V1_0_SHA256 = {frozen!r}"]) is None
    check_outputs(os.path.join(content, "build_v1_1", "v1_1"), content, planted, old_rows)
    v1_after = {n: sha(os.path.join(drive, "data", "v1", n)) for n in os.listdir(os.path.join(drive, "data", "v1")) if n.endswith((".jsonl", ".json"))}
    assert v1_before == v1_after, "the folder of v1.0 was touched"
    target = os.listdir(os.path.join(drive, "data", "v1_1"))
    assert "dataset_v1_1.jsonl" in target and "human_nl.jsonl" in target and len(target) == 15
    print("CHECKS PASSED: Drive mode reads the folder v1 without touching it and writes v1.1 into a folder of its own")

elif mode == "sha_differs":
    planted, v1_folder = standard_inputs(content)
    _, old_rows = expected_v1_0(v1_folder)
    assert run(content, extra=[f"FROZEN_V1_0_SHA256 = {'f' * 64!r}"]) is None
    rep, _ = check_outputs(os.path.join(content, "build_v1_1", "v1_1"), content, planted, old_rows, v1_0_equal=False)
    assert "WARNING: the rebuilt file is NOT the frozen dataset v1.0" in LAST_TEXT and "v1.0 rebuilt exactly: NO" in LAST_TEXT
    assert "compared_with_frozen_file" not in rep["v1_0_check"]
    print("CHECKS PASSED: another checksum is reported loudly, in the output and in the report")

elif mode == "frozen_file":
    # the frozen file lies in the folder v1, and the token counts of today differ from those in it (another tokenizer version)
    planted, v1_folder = standard_inputs(content)
    _, old_rows = expected_v1_0(v1_folder)
    frozen_rows = [dict(r, n_tokens_falcon=r["n_tokens_falcon"] + (1 if k % 5 == 0 else 0)) for k, r in enumerate(old_rows)]
    tp.write_jsonl(os.path.join(scratch, "frozen.jsonl"), frozen_rows)
    frozen = sha(os.path.join(scratch, "frozen.jsonl"))
    with zipfile.ZipFile(os.path.join(content, V1_NAME), "a") as z:
        z.write(os.path.join(scratch, "frozen.jsonl"), "v1/dataset_v1.jsonl")
    assert run(content, extra=[f"FROZEN_V1_0_SHA256 = {frozen!r}"]) is None
    rep, _ = check_outputs(os.path.join(content, "build_v1_1", "v1_1"), content, planted, old_rows, v1_0_equal=False)
    check = rep["v1_0_check"]
    assert check["equal_apart_from_token_counts"] is True and check["compared_with_frozen_file"]["rows_that_differ_apart_from_token_counts"] == 0
    assert check["compared_with_frozen_file"]["rows_with_other_token_count"] == len([k for k in range(len(old_rows)) if k % 5 == 0])
    assert "only token counts differ" in LAST_TEXT and "apart from token counts: yes" in LAST_TEXT
    print("CHECKS PASSED: with the frozen file among the uploads, a difference in token counts alone is told apart from a difference in texts")

elif mode == "no_code":
    mb.make_v1_zip(os.path.join(content, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE)
    mb.make_dutch_run_zip(os.path.join(content, NL_NAME), os.path.join(scratch, "make_nl"), PER_CELL, N_RESERVE)
    error = run(content)
    assert error is not None and "STOP. The code package is missing" in str(error)
    print("CHECKS PASSED: without the code package the run stops with one instruction")

elif mode == "old_code":
    standard_inputs(content)
    os.remove(os.path.join(content, CODE_NAME))
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"), patches={"src/dataset.py": ('CODE_VERSION = "2026-11-20"', 'CODE_VERSION = "2026-11-17"')})
    error = run(content)
    assert error is not None and "STOP. The code package is not the one this notebook needs" in str(error)
    print("CHECKS PASSED: the code package of this afternoon is not taken for the new one")

elif mode == "no_dutch":
    standard_inputs(content)
    os.remove(os.path.join(content, NL_NAME))
    error = run(content)
    assert error is not None and "STOP. The outputs zip of the Dutch run is missing" in str(error)
    print("CHECKS PASSED: without the Dutch run the build stops with one instruction")

elif mode == "no_v1":
    standard_inputs(content)
    os.remove(os.path.join(content, V1_NAME))
    error = run(content)
    assert error is not None and "STOP. The generation files of 14-15 Nov are missing" in str(error)
    print("CHECKS PASSED: without the files of 14-15 Nov the build stops with one instruction")

elif mode == "v1_incomplete":
    standard_inputs(content)
    path = os.path.join(content, V1_NAME)
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if os.path.basename(item.filename) != "ai_tr_llama-3-8b.jsonl":
                zout.writestr(item, zin.read(item.filename))
    os.replace(path + ".tmp", path)
    error = run(content)
    assert error is not None and "STOP. These files are missing" in str(error) and "ai_tr_llama-3-8b.jsonl" in str(error)
    print("CHECKS PASSED: a zip of v1 that lacks a file stops the build and names the file")

elif mode == "dutch_unfinished":
    make_code_zip(os.path.join(content, CODE_NAME))
    mb.make_v1_zip(os.path.join(content, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE)
    mb.make_dutch_run_zip(os.path.join(content, NL_NAME), os.path.join(scratch, "make_nl"), PER_CELL, N_RESERVE, finished=False)
    error = run(content)
    assert error is not None and "STOP. The Dutch run in this zip is not finished" in str(error)
    print("CHECKS PASSED: an unfinished Dutch run is not built on")

elif mode == "wrong_dutch":
    # a zip that looks like a Dutch run but holds the old Dutch texts (ids without "nos")
    make_code_zip(os.path.join(content, CODE_NAME))
    mb.make_v1_zip(os.path.join(content, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE)
    mb.make_dutch_run_zip(os.path.join(scratch, "nl.zip"), os.path.join(scratch, "make_nl"), PER_CELL, N_RESERVE)
    with zipfile.ZipFile(os.path.join(scratch, "nl.zip")) as zin, zipfile.ZipFile(os.path.join(content, NL_NAME), "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "human_nl.jsonl":
                data = open(os.path.join(scratch, "make_v1", "v1", "human_nl.jsonl"), "rb").read()
            zout.writestr(item, data)
    error = run(content)
    assert error is not None and "STOP. The Dutch texts in this zip are not the NOS articles" in str(error)
    print("CHECKS PASSED: the old Dutch texts are not taken for the new ones")

elif mode == "real_inputs_guard":
    standard_inputs(content)
    error = run(content, extra=["STANDIN_INPUTS = False"])
    assert error is not None and "STOP. This Dutch run was not made from the examined NOS file" in str(error)
    print("CHECKS PASSED: with the real settings, a Dutch run from another file or from stand-in generators is refused")

elif mode == "several_zips":
    # what a Files pane can hold after a long day: the code package of the afternoon next to the new one, an unfinished
    # Dutch run next to the finished one, the folder v1 packed by Drive into two zips, and the outputs zip of 17 Nov
    planted, v1_folder = standard_inputs(content)
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"), patches={"src/dataset.py": ('CODE_VERSION = "2026-11-20"', 'CODE_VERSION = "2026-11-17"')})
    mb.make_dutch_run_zip(os.path.join(content, "dutch_run_outputs__nl-nos__zz_unfinished.zip"), os.path.join(scratch, "make_nl2"), PER_CELL, N_RESERVE, finished=False)
    whole = os.path.join(content, V1_NAME)
    with zipfile.ZipFile(whole) as zin:
        items = zin.infolist()
        for part, chosen in (("-001", items[::2]), ("-002", items[1::2])):
            with zipfile.ZipFile(whole.replace("-001.zip", "") + part + ".zip.part", "w", zipfile.ZIP_DEFLATED) as zout:
                for item in chosen:
                    zout.writestr(item, zin.read(item.filename))
    os.remove(whole)
    for part in ("-001", "-002"):
        os.replace(whole.replace("-001.zip", "") + part + ".zip.part", whole.replace("-001.zip", "") + part + ".zip")
    frozen, old_rows = expected_v1_0(v1_folder)
    with zipfile.ZipFile(os.path.join(content, "dataset_v1_outputs.zip"), "w") as z:
        z.write(os.path.join(scratch, "expected_v1_0", "dataset_v1.jsonl"), "dataset_v1.jsonl")
    assert run(content, extra=[f"FROZEN_V1_0_SHA256 = {frozen!r}"]) is None
    rep, _ = check_outputs(os.path.join(content, "build_v1_1", "v1_1"), content, planted, old_rows)
    assert rep["code"]["zip"] == CODE_NAME and rep["code"]["dataset_code_version"] == ds.CODE_VERSION
    assert "frozen file of v1.0 among the uploads: yes" in LAST_TEXT and f"Dutch run: {NL_NAME}" in LAST_TEXT
    print("CHECKS PASSED: with several zips of each kind, the right code package, the finished Dutch run and both halves of v1 are used")

elif mode == "real_dutch_zip":
    real_zip = sys.argv[5]
    make_code_zip(os.path.join(content, CODE_NAME))
    mb.make_v1_zip(os.path.join(content, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE)
    shutil.copy(real_zip, os.path.join(content, os.path.basename(real_zip)))
    assert run(content, standin=False) is None                    # the real guard for the Dutch run, the real tokenizer if it can be fetched
    rep = json.load(open(os.path.join(content, "dataset_report_v1_1.json"), encoding="utf-8"))
    assert rep["complete"] and rep["dutch_run"]["standin_generators"] is False and rep["dutch_run"]["finished"] is True
    assert rep["dutch_selection"]["nos_file"]["sha256"] == "1e75f482327a4cb48483ccdc679eadfc0e70b3f0f8700132e83221bfc1e016b0"
    assert rep["dutch_selection"]["rows"] == 237861 and rep["dutch_run"]["models"]["llama_snapshots"]
    assert rep["v1_0_check"]["equal"] in (None, False) and len(rep["inputs_sha256"]["v1_1"]) == 12
    with zipfile.ZipFile(os.path.join(content, "dataset_v1_1_outputs.zip")) as z:
        rows = [json.loads(line) for line in z.read("dataset_v1_1.jsonl").decode("utf-8").splitlines()]
    nl = [r for r in rows if r["language"] == "nl"]
    assert len(nl) == 4 * PER_CELL and all(r["pair_id"].startswith("nl_nos") for r in nl) and all(tp.find_opening(r["text"]) is None for r in nl)
    print(f"CHECKS PASSED: the notebook reads a real Dutch run with its real settings: {len(nl)} Dutch texts built; "
          f"v1.0 check: {rep['v1_0_check']['equal']} (token counts available: {rep['v1_0_check']['with_token_counts']})")

else:
    raise SystemExit("unknown mode")

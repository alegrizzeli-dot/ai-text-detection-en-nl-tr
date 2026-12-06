"""Dry run of notebook 04d (the build of dataset v1.2 and its scan) on invented data.

Usage: python3 dry_run_notebook_04d.py <package folder> <scratch folder> <mode> [<delivered code zip>] [...]
mode: upload | unify | drive | sha_differs | file_of_20_nov | no_code | old_code | no_turkish | turkish_unfinished
      | wrong_turkish | other_rules | no_dutch | no_v1 | old_turkish_as_v1 | real_inputs_guard | several_zips
      | from_notebook_03c | real_runs <outputs zip of the real Dutch run> <outputs zip of the real Turkish run>

from_notebook_03c makes its Turkish run by executing notebook 03c itself (through tools/dry_run_notebook_03c.py),
so that the build reads exactly what that notebook writes. real_runs takes the two real outputs zips as a fifth
and sixth argument (they are not part of this package) and runs with the real settings for both; English stays
invented, so the check against dataset v1.1 cannot match there.

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end (small cells,
invented inputs, the checksum of the invented "v1.1", the unifications on or off), the way a user would edit that
cell. real_runs is the exception for the unifications: it runs with the answer that the delivered cell carries. The invented inputs
come from tests/make_build_standins.py; in every mode they hold what the four small unifications act on
(a double hyphen, an invisible character, asterisks, a date behind a place line).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import zipfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

pkg, scratch, mode = sys.argv[1:4]
delivered_zip = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
sys.path.insert(0, os.path.join(pkg, "src"))
sys.path.insert(0, os.path.join(pkg, "tests"))
import cue_scan as cs  # noqa: E402
import dataset as ds  # noqa: E402
import make_build_standins as mb  # noqa: E402
import textprep as tp  # noqa: E402
import tr_source as trs  # noqa: E402

PER_CELL, N_RESERVE = 12, 4
CODE_NAME, V1_NAME = "thesis_code_2026-11-21b.zip", "v1-20261117T120000Z-001.zip"
NL_NAME, TR_NAME = "dutch_run_outputs__nl-nos__invented.zip", "turkish_run_outputs__tr-trnews64__invented.zip"
NOTEBOOK = "04d_build_dataset_v1_2.ipynb"
shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)
LAST_TEXT = ""
TOKENS = lambda texts: [2 * len(t.split()) for t in texts]      # noqa: E731   the token counter of a dry run
OUT = lambda c: os.path.join(c, "build_v1_2", "v1_2")           # noqa: E731


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def make_code_zip(path, patches=None):
    """The code package as a zip. patches: {file: (old, new)} to plant another version."""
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
                    assert text.count(old) == 1, (inside, old)
                    z.writestr(inside, text.replace(old, new))
                else:
                    z.write(full, inside)
        for name in ("VERSION", "README.md", "requirements.txt"):
            if os.path.exists(os.path.join(pkg, name)):
                z.write(os.path.join(pkg, name), name)


def expected_v1_1(v1_folder, nl_folder, work="expected_v1_1"):
    """Build the invented v1.1 as the notebook will: English and Turkish of "14-15 Nov", the Dutch run, the rules
    of 20 Nov. Returns (checksum, rows)."""
    work = os.path.join(scratch, work)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for lang, folder in (("en", v1_folder), ("tr", v1_folder), ("nl", nl_folder)):
        for name in [f"human_{lang}.jsonl", f"headlines_{lang}.jsonl"] + [f"ai_{lang}_{g}.jsonl" for g in ds.GENERATORS]:
            shutil.copy(os.path.join(folder, name), work)
    report = ds.build_dataset(work, count_tokens=TOKENS, version="v1_1", pairs_per_cell=PER_CELL, rules=ds.RULES_V1_1)
    assert report["complete"]
    return report["dataset_sha256"], tp.read_jsonl(f"{work}/dataset_v1_1.jsonl")


def run(content_dir, extra=(), label="", standin=True, unify=False):
    """Execute the delivered notebook. The unifications are set here in every mode, so that the tool tests the
    same things whichever answer the delivered settings cell carries."""
    global LAST_TEXT
    overrides = [f"WORK_DIR = {content_dir!r}", f"PAIRS_PER_CELL = {PER_CELL}", f"SMALL_UNIFICATIONS = {bool(unify)}",
                 *(["STANDIN_INPUTS = True"] if standin else []), *extra]
    nb = nbformat.read(os.path.join(pkg, "notebooks", NOTEBOOK), as_version=4)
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
            print("\n".join(shown)[:5000])
    LAST_TEXT = "\n".join(everything)
    print("===== ", "stopped:" if error else "ran to the end", (str(error).strip().splitlines()[-1][:400] if error else ""))
    return error


def standard_inputs(folder, with_code=True, **turkish):
    """Put the four zips into ``folder``. Returns what the makers planted, the invented v1 folder and the Dutch run folder."""
    if with_code:
        make_code_zip(os.path.join(folder, CODE_NAME))
    planted = mb.make_v1_zip(os.path.join(folder, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE, oddities=True)
    planted["nl_new"] = mb.make_dutch_run_zip(os.path.join(folder, NL_NAME), os.path.join(scratch, "make_nl"), PER_CELL, N_RESERVE, oddities=True)
    planted["tr_new"] = mb.make_turkish_run_zip(os.path.join(folder, TR_NAME), os.path.join(scratch, "make_tr"), PER_CELL, N_RESERVE,
                                                **{"oddities": True, **turkish})
    return planted, os.path.join(scratch, "make_v1", "v1"), os.path.join(scratch, "make_nl", "dutch_run")


def _strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, path)
    elif isinstance(obj, str):
        yield path, obj


def check_outputs(content_dir, planted, old_rows, unify=False, v1_1_equal=True, turkish_planted=True, out_folder=None):
    """What a finished build must have left behind."""
    out_folder = out_folder or OUT(content_dir)
    names = ["dataset_v1_2.jsonl", "pairs_v1_2.jsonl", "dataset_report_v1_2.json", "cue_scan_v1_2.json"]
    rep = json.load(open(os.path.join(content_dir, "dataset_report_v1_2.json"), encoding="utf-8"))
    rules = {**ds.RULES_V1_2, "unify": True} if unify else ds.RULES_V1_2
    assert rep["complete"] and rep["dataset_version"] == "v1.2" and rep["code_version"] == ds.CODE_VERSION == "2026-11-20"
    assert rep["options_version"] == ds.OPTIONS_VERSION and rep["small_unifications"] is unify
    assert rep["rules"]["rules_of_20_nov"] == rules and rep["rules"]["pairs_per_cell"] == PER_CELL
    assert rep["code"]["tr_source_version"] == trs.MODULE_VERSION and rep["code"]["options_version"] == ds.OPTIONS_VERSION
    assert rep["v1_1_check"]["equal"] is v1_1_equal, rep["v1_1_check"]
    assert len(rep["inputs_sha256"]["v1_2"]) == 12 and len(rep["inputs_sha256"]["turkish_files_of_v1_1"]) == 4
    assert rep["turkish_run"]["finished"] is True and rep["turkish_selection"]["module_version"] == trs.MODULE_VERSION
    assert rep["turkish_run"]["quality_check"]["rules_of_the_source_on_generated_texts"] is True
    with zipfile.ZipFile(os.path.join(content_dir, "dataset_v1_2_outputs.zip")) as z:
        assert sorted(z.namelist()) == sorted(names)
        rows = [json.loads(line) for line in z.read("dataset_v1_2.jsonl").decode("utf-8").splitlines()]
        assert hashlib.sha256(z.read("dataset_v1_2.jsonl")).hexdigest() == rep["dataset_sha256"]
        assert z.read("cue_scan_v1_2.json") == open(os.path.join(content_dir, "cue_scan_v1_2.json"), "rb").read()
    assert sorted(os.listdir(out_folder)) == sorted(names + [n for lang in ("en", "nl", "tr") for n in
                                                              (f"human_{lang}.jsonl", f"headlines_{lang}.jsonl", f"ai_{lang}_gpt-4o-mini.jsonl", f"ai_{lang}_llama-3-8b.jsonl")])
    assert len(rows) == rep["n_texts"] == 3 * 2 * 2 * PER_CELL
    # ---- the Turkish part is the new run, and the rules of the source hold for both classes
    tr = [r for r in rows if r["language"] == "tr"]
    assert len(tr) == 4 * PER_CELL and all(re.fullmatch(r"tr_[tv]\d{6}", r["pair_id"]) for r in tr)
    assert all(trs.leave_out_reason(r["text"]) is None for r in tr), "a Turkish text of the dataset breaks a rule of the source"
    assert set(rep["turkish_human_texts_per_part_of_the_corpus"]) <= {"trnews-64/test", "trnews-64/val"}
    assert sum(rep["turkish_human_texts_per_part_of_the_corpus"].values()) == 2 * PER_CELL
    assert all(c["closing_mark_without_final_mark"] == 0 and c["other"] == 0 for k, c in rep["ends"]["v1_2"].items() if k.startswith("tr|"))
    if turkish_planted:
        for g in ds.GENERATORS:
            cell = rep["pairing"]["tr"][g]
            assert cell["rejection_reasons"] == {"ai_generation:source_rule": 1, "ai_final:source_rule:no_final_mark_at_end": 1}, cell
            assert cell["reserves_used"] == 2 and cell["pairs"] == PER_CELL
            assert rep["first_attempt_qc"][f"tr|{g}"]["source_rule_reasons"] == {}          # planted in later attempts only
    # ---- English and Dutch against the rebuilt v1.1
    cmp_ = rep["compared_with_v1_1"]
    assert set(cmp_) == {"en", "nl"}
    old_en_nl = [r for r in old_rows if r["language"] in ("en", "nl")]
    new_en_nl = [r for r in rows if r["language"] in ("en", "nl")]
    invisible = lambda t: any(unicodedata.category(ch) in ("Cf", "Cc") for ch in t)       # noqa: E731
    if not unify:
        assert new_en_nl == old_en_nl, "English or Dutch rows differ from v1.1 although the unifications are off"
        for lang in cmp_:
            c = cmp_[lang]
            assert c["texts_v1_1"] == c["texts_v1_2"] == c["in_both"] == c["identical_in_every_field_of_v1_1"] == c["same_split"] == 4 * PER_CELL
        assert "unifications" not in rep and "WARNING: expected all of them" not in LAST_TEXT
        assert any("--" in r["text"] for r in rows) and any("*" in r["text"] for r in rows) and any(invisible(r["text"]) for r in rows)
        assert all("n_characters_unified" not in r for r in rows)
    else:
        assert not any("--" in r["text"] or "*" in r["text"] or invisible(r["text"]) for r in rows), "an oddity is left"
        assert all(tp.find_opening(r["text"]) is None for r in rows), "an opening is left"
        assert all("n_characters_unified" in r and "n_openings_removed" in r for r in rows)
        u = rep["unifications"]
        for lang, key in (("en", "en"), ("nl", "nl_new")):
            if all(c["sample_dropped"] == 0 for c in rep["pairing"][lang].values()):
                assert u[f"{lang}|human"]["texts_with_hyphen_runs_replaced"] == planted[key]["human_hyphen_runs"], (lang, u[f"{lang}|human"], planted[key])
                assert u[f"{lang}|human"]["texts_with_invisible_removed"] == planted[key]["human_invisible"]
                assert sum(u[f"{lang}|{g}"]["texts_with_asterisks_removed"] for g in ds.GENERATORS) == planted[key]["ai_asterisks"]
                assert sum(u[f"{lang}|{g}"]["texts_with_a_second_opening_removed"] for g in ds.GENERATORS) == planted[key]["ai_second_openings"]
        assert u["tr|human"]["texts_with_hyphen_runs_replaced"] > 0 and sum(u[f"tr|{g}"]["texts_with_asterisks_removed"] for g in ds.GENERATORS) == 0
        for lang in cmp_:
            c = cmp_[lang]
            assert c["in_both"] == 4 * PER_CELL and c["identical_text"] < c["in_both"] and c["identical_in_every_field_of_v1_1"] <= c["identical_text"]
            for w in c["by_writer"].values():
                assert w["identical_text"] + w["changed"] == w["in_both"]
                assert w["changed_with_characters_unified"] + w["changed_with_another_opening_removed"] + w["changed_only_by_the_cut"] >= w["changed"]
        assert "The four small unifications" in LAST_TEXT
    # ---- the scan is the scan of this dataset and holds no word of a text; neither does the report
    result = json.load(open(os.path.join(content_dir, "cue_scan_v1_2.json"), encoding="utf-8"))
    assert result["scan"]["dataset_sha256"] == rep["dataset_sha256"] and result["scan"]["n_texts"] == len(rows)
    expected = cs.scan(rows)
    for key in ("separation", "characters", "spacing_and_invisible", "position_shapes", "favourite_starts", "shared_sentences", "leftovers"):
        assert result[key] == json.loads(json.dumps(expected[key])), key
    for path, value in _strings(result):
        if path.endswith("/code_point"):
            assert re.fullmatch(r"U\+[0-9A-F]{4,6}", value)
        elif path.endswith("/shape"):
            assert not [ch for ch in value if ch.isalnum() and ch not in "Aax9"], value
        elif path.endswith(("/name", "/category")):
            assert value == value.upper() or len(value) == 2
        else:
            assert path.startswith(("/scan/", "/separation/")), (path, value)
    for dumped in (json.dumps(result, ensure_ascii=False), json.dumps(rep, ensure_ascii=False)):
        for r in rows:
            words = r["text"].split()
            assert " ".join(words[:3]) not in dumped and " ".join(words[-3:]) not in dumped and " ".join(words[40:44]) not in dumped
    tr_path = os.path.join(content_dir, "turkish_part_of_dataset_v1_2.jsonl")
    assert tp.read_jsonl(tr_path) == tr and result["scan"]["turkish_part"]["sha256"] == sha(tr_path)
    for line in ("DONE. Dataset v1.2 is built", "=== 1. Openings that were removed", "=== 3. How the Turkish texts begin now",
                 "=== 4. The words behind the counts of the scan", "SEND this one to the chat", "you MAY send this one",
                 "KEEP this one", "=== Single numbers", "The Turkish selection (notebook 03c)"):
        assert line in LAST_TEXT, line
    print(f"CHECKS PASSED: {len(rows)} texts; v1.1 check equal = {rep['v1_1_check']['equal']}; unifications {'on' if unify else 'off'}; "
          f"English and Dutch {'as in v1.1' if not unify else 'changed where an oddity was planted'}; "
          f"Turkish pairing reasons {[c['rejection_reasons'] for c in rep['pairing']['tr'].values()]}")
    return rep, rows


if mode in ("upload", "unify"):
    planted, v1_folder, nl_folder = standard_inputs(content)
    before = {n: sha(os.path.join(content, n)) for n in os.listdir(content)}
    built, old_rows = expected_v1_1(v1_folder, nl_folder)
    unify = mode == "unify"
    assert run(content, extra=[f"BUILT_V1_1_SHA256 = {built!r}"], unify=unify) is None
    rep, rows = check_outputs(content, planted, old_rows, unify=unify)
    assert all(sha(os.path.join(content, n)) == h for n, h in before.items()), "an uploaded file was changed"
    assert "OK: the rebuilt file is dataset v1.1 as built on 20 Nov" in LAST_TEXT and "v1.1 rebuilt exactly: yes" in LAST_TEXT
    if unify:
        assert "ANKARA (AA) - 6 Ağustos 2023" in LAST_TEXT or "İstanbul - 6 Ağustos 2023" in LAST_TEXT or "6 Ağustos 2023" in LAST_TEXT

elif mode == "drive":
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    os.makedirs(os.path.join(drive, "data"))
    planted, v1_folder, nl_folder = standard_inputs(drive)
    os.remove(os.path.join(drive, V1_NAME))
    shutil.copytree(v1_folder, os.path.join(drive, "data", "v1"))                 # the folder itself, as it lies in Drive
    v1_before = {n: sha(os.path.join(drive, "data", "v1", n)) for n in os.listdir(os.path.join(drive, "data", "v1")) if n.endswith((".jsonl", ".json"))}
    built, old_rows = expected_v1_1(v1_folder, nl_folder)
    assert run(content, extra=["USE_DRIVE = True", f"DRIVE_ROOT = {drive!r}", f"BUILT_V1_1_SHA256 = {built!r}"]) is None
    check_outputs(content, planted, old_rows)
    assert v1_before == {n: sha(os.path.join(drive, "data", "v1", n)) for n in v1_before}, "the folder of v1 was touched"
    target = os.listdir(os.path.join(drive, "data", "v1_2"))
    assert "dataset_v1_2.jsonl" in target and "human_tr.jsonl" in target and "cue_scan_v1_2.json" in target and len(target) == 16
    print("CHECKS PASSED: Drive mode reads the folder v1 without touching it and writes v1.2 into a folder of its own")

elif mode == "sha_differs":
    planted, v1_folder, nl_folder = standard_inputs(content)
    _, old_rows = expected_v1_1(v1_folder, nl_folder)
    assert run(content, extra=[f"BUILT_V1_1_SHA256 = {'f' * 64!r}"]) is None
    rep, _ = check_outputs(content, planted, old_rows, v1_1_equal=False)
    assert "WARNING: the rebuilt file is NOT dataset v1.1 as built on 20 Nov" in LAST_TEXT and "v1.1 rebuilt exactly: NO" in LAST_TEXT
    assert "compared_with_the_file_of_20_nov" not in rep["v1_1_check"]
    print("CHECKS PASSED: another checksum is reported loudly, in the output and in the report")

elif mode == "file_of_20_nov":
    # dataset_v1_1_outputs.zip was uploaded too, and the token counts of today differ from those in it (another tokenizer version)
    planted, v1_folder, nl_folder = standard_inputs(content)
    _, old_rows = expected_v1_1(v1_folder, nl_folder)
    file_rows = [dict(r, n_tokens_falcon=r["n_tokens_falcon"] + (1 if k % 5 == 0 else 0)) for k, r in enumerate(old_rows)]
    tp.write_jsonl(os.path.join(scratch, "dataset_v1_1.jsonl"), file_rows)
    built = sha(os.path.join(scratch, "dataset_v1_1.jsonl"))
    with zipfile.ZipFile(os.path.join(content, "dataset_v1_1_outputs.zip"), "w") as z:
        z.write(os.path.join(scratch, "dataset_v1_1.jsonl"), "dataset_v1_1.jsonl")
        z.writestr("dataset_report_v1_1.json", "{}")
    assert run(content, extra=[f"BUILT_V1_1_SHA256 = {built!r}"]) is None
    rep, _ = check_outputs(content, planted, old_rows, v1_1_equal=False)
    check = rep["v1_1_check"]
    assert check["equal_apart_from_token_counts"] is True and check["compared_with_the_file_of_20_nov"]["rows_that_differ_apart_from_token_counts"] == 0
    assert check["compared_with_the_file_of_20_nov"]["rows_with_other_token_count"] == len([k for k in range(len(old_rows)) if k % 5 == 0])
    assert "only token counts differ" in LAST_TEXT and "apart from token counts: yes" in LAST_TEXT and "file of dataset v1.1 among the uploads: yes" in LAST_TEXT
    print("CHECKS PASSED: with the file of 20 Nov among the uploads, a difference in token counts alone is told apart from a difference in texts")

elif mode == "no_code":
    standard_inputs(content, with_code=False)
    error = run(content)
    assert error is not None and "STOP. The code package is missing." in str(error)
    print("CHECKS PASSED: without the code package the run stops with one instruction")

elif mode == "old_code":
    standard_inputs(content, with_code=False)                        # the package of this night: no OPTIONS_VERSION in it
    make_code_zip(os.path.join(content, "thesis_code_2026-11-21.zip"),
                  patches={"src/dataset.py": (f'OPTIONS_VERSION = "{ds.OPTIONS_VERSION}"', 'OPTIONS_NAME = "none"')})
    error = run(content)
    assert error is not None and "STOP. The code package is missing (the one that was uploaded is an older package)" in str(error)
    os.remove(os.path.join(content, "thesis_code_2026-11-21.zip"))
    make_code_zip(os.path.join(content, "thesis_code_2026-12-01.zip"),
                  patches={"src/tr_source.py": ('MODULE_VERSION = "2026-11-21"', 'MODULE_VERSION = "2026-12-01"')})
    error = run(content, label="other Turkish rules in the package")
    assert error is not None and "STOP. The code package is not the one this notebook needs" in str(error)
    print("CHECKS PASSED: an older code package, or one with other Turkish rules, is not taken for the right one")

elif mode == "no_turkish":
    standard_inputs(content)
    os.remove(os.path.join(content, TR_NAME))
    error = run(content)
    assert error is not None and "STOP. The outputs zip of the Turkish run is missing" in str(error)
    assert not os.path.exists(os.path.join(OUT(content), "dataset_v1_2.jsonl"))
    print("CHECKS PASSED: without the Turkish run the build stops with one instruction")

elif mode == "turkish_unfinished":
    standard_inputs(content, finished=False)
    error = run(content)
    assert error is not None and "STOP. The Turkish run in this zip is not finished" in str(error)
    print("CHECKS PASSED: an unfinished Turkish run is not built on")

elif mode == "wrong_turkish":
    standard_inputs(content, old_ids=True)                           # a zip that looks like a run but holds texts with the old ids
    error = run(content)
    assert error is not None and "STOP. The Turkish texts in this zip are not those of notebook 03c" in str(error)
    print("CHECKS PASSED: Turkish texts with the ids of 14-15 Nov are not taken for the new run")

elif mode == "other_rules":
    standard_inputs(content, rules_version="2026-12-01")
    error = run(content)
    assert error is not None and "STOP. This Turkish run was made with other rules (2026-12-01)" in str(error)
    print("CHECKS PASSED: a Turkish run made with another version of the rules is not built on")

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

elif mode == "old_turkish_as_v1":
    # the folder "v1" holds the new Turkish files instead of those of 14-15 Nov
    standard_inputs(content)
    path = os.path.join(content, V1_NAME)
    new_tr = os.path.join(scratch, "make_tr", "turkish_run")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            base = os.path.basename(item.filename)
            data = open(os.path.join(new_tr, base), "rb").read() if base.endswith("_tr.jsonl") or base.startswith("ai_tr_") else zin.read(item.filename)
            zout.writestr(item, data)
    os.replace(path + ".tmp", path)
    error = run(content)
    assert error is not None and "STOP. The Turkish files in" in str(error) and "are those of the new run" in str(error)
    print("CHECKS PASSED: the new Turkish files in the place of those of 14-15 Nov stop the build")

elif mode == "real_inputs_guard":
    planted, _, _ = standard_inputs(content)
    error = run(content, standin=False)
    assert error is not None and "STOP. This Dutch run was not made from the examined NOS file" in str(error)
    # a Dutch run that passes the real guard, and a Turkish run from stand-in generators
    import nos_source as ns
    os.remove(os.path.join(content, NL_NAME))
    mb.make_dutch_run_zip(os.path.join(scratch, "nl.zip"), os.path.join(scratch, "make_nl2"), PER_CELL, N_RESERVE, nos_sha256=ns.NOS_SHA256)
    with zipfile.ZipFile(os.path.join(scratch, "nl.zip")) as zin, zipfile.ZipFile(os.path.join(content, NL_NAME), "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "generation_report_nl.json":
                data = json.dumps({**json.loads(data), "standin_generators": False}).encode("utf-8")
            zout.writestr(item, data)
    error = run(content, standin=False, label="Turkish run from stand-in generators")
    assert error is not None and "STOP. This Turkish run was made with stand-in generators" in str(error)
    print("CHECKS PASSED: with the real settings, a Dutch run from another file and a Turkish run from stand-in generators are refused")

elif mode == "several_zips":
    # what a Files pane can hold after two long days: an older code package next to the new one, an unfinished Turkish run
    # next to the finished one, the folder v1 packed by Drive into two zips, and the outputs zips of 17 and 20 Nov
    planted, v1_folder, nl_folder = standard_inputs(content)
    make_code_zip(os.path.join(content, "thesis_code_2026-11-21.zip"),
                  patches={"src/dataset.py": (f'OPTIONS_VERSION = "{ds.OPTIONS_VERSION}"', 'OPTIONS_NAME = "none"')})
    mb.make_turkish_run_zip(os.path.join(content, "turkish_run_outputs__tr-trnews64__zz_unfinished.zip"), os.path.join(scratch, "make_tr2"),
                            PER_CELL, N_RESERVE, finished=False)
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
    built, old_rows = expected_v1_1(v1_folder, nl_folder)
    with zipfile.ZipFile(os.path.join(content, "dataset_v1_1_outputs.zip"), "w") as z:
        z.write(os.path.join(scratch, "expected_v1_1", "dataset_v1_1.jsonl"), "dataset_v1_1.jsonl")
    with zipfile.ZipFile(os.path.join(content, "dataset_v1_outputs.zip"), "w") as z:
        z.writestr("dataset_v1.jsonl", "{}\n")
    assert run(content, extra=[f"BUILT_V1_1_SHA256 = {built!r}"]) is None
    rep, _ = check_outputs(content, planted, old_rows)
    assert rep["code"]["zip"] == CODE_NAME and f"Turkish run: {TR_NAME}" in LAST_TEXT
    assert "file of dataset v1.1 among the uploads: yes" in LAST_TEXT
    print("CHECKS PASSED: with several zips of each kind, the right code package, the finished Turkish run and both halves of v1 are used")

elif mode == "from_notebook_03c":
    # the Turkish run is made by notebook 03c itself, on its invented corpus with its stand-in generators
    make_code_zip(os.path.join(content, CODE_NAME))
    mb.make_v1_zip(os.path.join(content, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE, oddities=True)
    mb.make_dutch_run_zip(os.path.join(content, NL_NAME), os.path.join(scratch, "make_nl"), PER_CELL, N_RESERVE, oddities=True)
    run_scratch = os.path.join(os.path.dirname(os.path.abspath(scratch)), os.path.basename(scratch) + "__03c")
    done = subprocess.run([sys.executable, os.path.join(pkg, "tools", "dry_run_notebook_03c.py"), pkg, run_scratch, "upload"],
                          capture_output=True, text=True)
    assert done.returncode == 0 and "CHECKS PASSED" in done.stdout, done.stdout[-1500:] + done.stderr[-1500:]
    made = [n for n in os.listdir(os.path.join(run_scratch, "content")) if n.startswith("turkish_run_outputs__") and n.endswith(".zip")]
    assert len(made) == 1
    shutil.copy(os.path.join(run_scratch, "content", made[0]), content)
    built, old_rows = expected_v1_1(os.path.join(scratch, "make_v1", "v1"), os.path.join(scratch, "make_nl", "dutch_run"))
    assert run(content, extra=[f"BUILT_V1_1_SHA256 = {built!r}"]) is None
    rep, rows = check_outputs(content, None, old_rows, turkish_planted=False)
    assert rep["turkish_run"]["standin_generators"] is True and rep["turkish_selection"]["kept"] == 520
    assert sum(rep["turkish_selection"]["left_out_first_reason"].values()) == rep["turkish_selection"]["left_out"] == 200
    assert all(c["pairs"] == PER_CELL for c in rep["pairing"]["tr"].values())
    assert not any("source_rule" in k for c in rep["pairing"]["tr"].values() for k in c["rejection_reasons"])
    assert set(rep["turkish_human_texts_per_part_of_the_corpus"]) == {"trnews-64/test", "trnews-64/val"}
    shutil.rmtree(run_scratch, ignore_errors=True)
    print("CHECKS PASSED: the build reads what notebook 03c writes, and no pair of that run is lost to a rule of the source")

elif mode == "real_runs":
    real_nl, real_tr = sys.argv[5:7]
    make_code_zip(os.path.join(content, CODE_NAME))
    mb.make_v1_zip(os.path.join(content, V1_NAME), os.path.join(scratch, "make_v1"), PER_CELL, N_RESERVE)
    shutil.copy(real_nl, os.path.join(content, os.path.basename(real_nl)))
    shutil.copy(real_tr, os.path.join(content, os.path.basename(real_tr)))
    nb_settings = [c for c in nbformat.read(os.path.join(pkg, "notebooks", NOTEBOOK), as_version=4).cells if "settings" in c.metadata.get("tags", [])][0]
    delivered = {}
    exec(nb_settings.source, delivered)
    # the real guards for both runs, the real tokenizer if it can be fetched, the unifications as delivered
    assert run(content, standin=False, unify=delivered["SMALL_UNIFICATIONS"]) is None
    rep = json.load(open(os.path.join(content, "dataset_report_v1_2.json"), encoding="utf-8"))
    assert rep["complete"] and rep["turkish_run"]["standin_generators"] is False and rep["turkish_run"]["finished"] is True
    assert rep["small_unifications"] is delivered["SMALL_UNIFICATIONS"]
    assert rep["turkish_selection"]["module_version"] == trs.MODULE_VERSION and rep["v1_1_check"]["equal"] in (None, False)
    with zipfile.ZipFile(os.path.join(content, "dataset_v1_2_outputs.zip")) as z:
        rows = [json.loads(line) for line in z.read("dataset_v1_2.jsonl").decode("utf-8").splitlines()]
    tr = [r for r in rows if r["language"] == "tr"]
    assert len(tr) == 4 * PER_CELL and all(trs.leave_out_reason(r["text"]) is None for r in tr)
    print(f"CHECKS PASSED: the notebook reads the real Dutch and Turkish runs with its real settings: {len(tr)} Turkish texts built; "
          f"pairing {rep['pairing']['tr']}")

else:
    raise SystemExit("unknown mode")

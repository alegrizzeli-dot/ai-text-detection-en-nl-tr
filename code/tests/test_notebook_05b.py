"""Notebook 05b (the detector run on the frozen dataset v1.2) as it is delivered: the frozen file and the model
versions of the first run in its settings, the scoring cells of notebook 05 taken over unchanged, no stored
output, and nothing but numbers offered for the chat."""
import ast
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "05b_run_detectors_v1_2.ipynb")
FIRST_RUN_NOTEBOOK = os.path.join(HERE, "..", "notebooks", "05_detector_scores.ipynb")
DATASET_V1_2 = "6e520fe3b489868b1248bafbb535c1364c3e4495160af229fe4e3fce30d0d506"          # frozen on 21 Nov 2026


def _cells(path=NOTEBOOK):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cells"]


def _source(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def _code():
    return "\n".join(_source(c) for c in _cells() if c["cell_type"] == "code")


def _settings():
    cells = [c for c in _cells() if "settings" in c.get("metadata", {}).get("tags", [])]
    assert len(cells) == 1
    values = {}
    exec(_source(cells[0]), values)
    return values, _source(cells[0])


def test_every_code_cell_is_valid_python_and_has_no_stored_output():
    code = [c for c in _cells() if c["cell_type"] == "code"]
    assert len(_cells()) == 21 and len(code) == 10
    for cell in code:
        ast.parse(_source(cell))
        assert not re.search(r"^\s*[!%]", _source(cell), flags=re.M), "a shell or magic line cannot be dry-run"
        assert cell.get("outputs", []) == [] and cell.get("execution_count") is None


def test_settings_name_the_frozen_dataset_and_the_run_settings_that_were_confirmed():
    import detectors as D
    values, source = _settings()
    assert values["DATASET_VERSION"] == "v1.2" and values["DATASET_FILE"] == "dataset_v1_2.jsonl"
    assert values["EXPECTED_SHA256"] == DATASET_V1_2
    assert values["OTHER_DATASET_FILES"] == ("dataset_v1.jsonl", "dataset_v1_1.jsonl")
    # D4 and the run part of D14 (confirmed 17 Nov 2026): the Falcon pair, bfloat16, every text read in full
    assert values["OBSERVER"] == D.OBSERVER_NAME == "tiiuae/falcon-7b"
    assert values["PERFORMER"] == D.PERFORMER_NAME == "tiiuae/falcon-7b-instruct"
    assert values["DTYPE"] == "bfloat16" and values["MAX_TOKENS"] == 1024
    assert values["CHECK_TEXTS_PER_CELL"] == 3 and values["RUN_FLOAT16_CHECK"] is True and values["SAVE_EVERY"] == 200
    assert values["DEVICE"] == "cuda:0" and values["MIN_GPU_GB"] == 38
    assert values["USE_DRIVE"] is False and values["WORK_DIR"] == "/content" and "added for the dry run" not in source


def test_the_run_settings_equal_those_of_notebook_05():
    """What notebook 05 set on 17 Nov and this notebook sets must be the same, apart from the dataset and the model versions."""
    first = [c for c in _cells(FIRST_RUN_NOTEBOOK) if "settings" in c.get("metadata", {}).get("tags", [])]
    old = {}
    exec(_source(first[0]), old)
    new, _ = _settings()
    for name in ("USE_DRIVE", "WORK_DIR", "DRIVE_DIR", "REQUIRED_CODE_VERSION", "OBSERVER", "PERFORMER", "DTYPE", "MAX_TOKENS",
                 "DEVICE", "MIN_GPU_GB", "CHECK_TEXTS_PER_CELL", "RUN_FLOAT16_CHECK", "SAVE_EVERY"):
        assert new[name] == old[name], name
    assert old["EXPECTED_SHA256"].startswith("22a9b829") and old["REVISIONS"] == {old["OBSERVER"]: None, old["PERFORMER"]: None}


def test_the_model_versions_are_those_of_the_run_of_17_nov():
    values, source = _settings()
    assert values["REVISIONS"] == {"tiiuae/falcon-7b": "ec89142b67d748a1865ea4451372db8313ada0d8",
                                   "tiiuae/falcon-7b-instruct": "8782b5c5d8c9290412416618f36a133653e85285"}
    assert all(re.fullmatch(r"[0-9a-f]{40}", v) for v in values["REVISIONS"].values())
    assert "the run of 17 Nov loaded" in source


def test_the_scoring_code_is_the_file_of_the_first_run():
    import detectors as D
    values, _ = _settings()
    with open(os.path.join(HERE, "..", "src", "detectors.py"), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert values["FIRST_RUN_DETECTORS_SHA256"] == digest == "c9d01d57899e304f084ab240b7447f77e37a52f761cc190a939fb31617d067c3"
    assert values["REQUIRED_CODE_VERSION"] == D.DETECTORS_VERSION == "2026-11-17"
    code = _code()
    assert "if D.sha256_file(right_version[0]) != FIRST_RUN_DETECTORS_SHA256:" in code


def test_the_cells_that_check_score_and_save_are_those_of_notebook_05():
    new, old = _cells(), _cells(FIRST_RUN_NOTEBOOK)
    assert len(new) == len(old) == 21
    for i in (3, 5, 11, 12, 13, 14, 15, 16, 17, 18):        # session heading, files heading, check A, full run, save, check B
        assert _source(new[i]) == _source(old[i]), i
        assert new[i]["cell_type"] == old[i]["cell_type"]
    for i, start in ((12, "LIMIT_FAST_DETECT_FORMULA"), (14, "try:\n    from tqdm.auto"), (16, 'report["score_sanity_all_texts_together"]'),
                     (18, "if RUN_FLOAT16_CHECK and DTYPE")):
        assert _source(new[i]).startswith(start), i
    # in the cells that did change, the calls into the scoring code are the same calls
    for call in ("D.prepare_tokens(rows, tok_obs, tok_perf, MAX_TOKENS)", "D.load_model(OBSERVER, DTYPE, DEVICE, REVISIONS[OBSERVER])",
                 "D.load_model(PERFORMER, DTYPE, DEVICE, REVISIONS[PERFORMER])",
                 "D.config_key(DATASET_SHA, DTYPE, MAX_TOKENS, OBSERVER, PERFORMER, revisions_used)",
                 "D.load_dataset(frozen[0], EXPECTED_SHA256)"):
        assert call in _code() and call in "\n".join(_source(c) for c in old if c["cell_type"] == "code"), call


def test_result_files_carry_the_dataset_version_and_no_name_stem_of_the_notebook():
    """17 Nov: the notebook 05_detector_scores.ipynb was taken for the scores file detector_scores__....csv."""
    code = _code()
    assert 'DATASET_TAG = DATASET_VERSION.replace(".", "_")' in code
    assert 'RUN_TAG = f"{DATASET_TAG}__{DTYPE}__code{REQUIRED_CODE_VERSION}__{START:%Y%m%d-%H%M}"' in code
    assert 'OUT_DIR = os.path.join(DRIVE_DIR, "scores", DATASET_TAG)' in code
    name = os.path.basename(NOTEBOOK)
    for stem in ("detector_scores", "detector_token_values", "detector_run_report", "detector_outputs"):
        assert stem not in name
    assert "may download several files" in code


def test_only_the_report_and_the_scores_are_offered_for_the_chat():
    last = _source([c for c in _cells() if c["cell_type"] == "code"][-1])
    sends = [ln for ln in last.splitlines() if "SEND this one" in ln]
    assert len(sends) == 2 and "numbers only" in sends[0] and "no text" in sends[1]
    assert "os.path.basename(REPORT_PATH)" in last and "os.path.basename(SCORES_PATH)" in last
    assert "Do NOT send dataset_v1_2_outputs.zip" in last
    intro = _source(_cells()[0])
    assert "this notebook computes no accuracy and no other\nperformance number" in intro
    assert "Not `dataset_v1_2_outputs.zip`" in intro


def test_no_key_or_token_is_asked_for_or_written():
    everything = "\n".join(_source(c) for c in _cells())
    for needle in ("userdata", "getpass", "HF_TOKEN =", "OPENAI_API_KEY", "login(", "use_auth_token", "token="):
        assert needle not in everything, needle
    assert not re.search(r"\b(hf_|sk-)[A-Za-z0-9]{8,}", everything)
    assert "Never paste a token or key anywhere" in everything
    assert "trust_remote_code" not in _code()          # the scoring code sets it to False itself; the notebook never touches it


def test_the_intro_names_the_package_the_notebook_was_run_with():
    """The notebook was run on 21 Nov 2026 with package 2026-11-21c and is kept as it was, so its introduction names
    that package also in later packages. (Until 21c this test read the name from the file VERSION.)"""
    assert "`thesis_code_2026-11-21c.zip`" in _source(_cells()[0])

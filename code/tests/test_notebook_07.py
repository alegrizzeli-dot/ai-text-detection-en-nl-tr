"""Notebook 07 (the check of the 5% line) as it is delivered: named as an addition made after the test results were
seen, the scores file of 21 Nov and the evaluation code of 21 Nov named by their checksums, no text read, nothing
computed outside line_check.check, no stored output, and nothing but counts offered for the chat."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "07_check_five_percent_line.ipynb")
EVALUATION_NOTEBOOK = os.path.join(HERE, "..", "notebooks", "06_evaluate_v1_2.ipynb")
CODE_ZIP = "thesis_code_2026-11-21f.zip"                  # the package this notebook was delivered with; a fixed name, because
                                                           # later packages carry another VERSION and the notebook is kept as it was
SCORES_21_NOV = "0e44c494366933bbb40f409f4432ecbf29a9829104e7a8c6ebfb56870060abfa"        # the detector run on v1.2


def _cells(path=NOTEBOOK):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cells"]


def _source(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def _code_cells(path=NOTEBOOK):
    return [_source(c) for c in _cells(path) if c["cell_type"] == "code"]


def _code():
    return "\n".join(_code_cells())


def _settings(path=NOTEBOOK):
    cells = [c for c in _cells(path) if "settings" in c.get("metadata", {}).get("tags", [])]
    assert len(cells) == 1
    values = {}
    exec(_source(cells[0]), values)
    return values, _source(cells[0])


def _sha(name):
    with open(os.path.join(SRC, name), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_the_notebook_in_the_package_is_what_its_builder_writes(tmp_path):
    out = tmp_path / "again.ipynb"
    subprocess.run([sys.executable, os.path.join(HERE, "..", "tools", "build_notebook_07.py"), str(out), CODE_ZIP], check=True, capture_output=True)
    with open(out, "rb") as a, open(NOTEBOOK, "rb") as b:
        assert a.read() == b.read()


def test_every_code_cell_is_valid_python_and_has_no_stored_output():
    code = [c for c in _cells() if c["cell_type"] == "code"]
    assert len(_cells()) == 13 and len(code) == 6
    for cell in code:
        ast.parse(_source(cell))
        assert not re.search(r"^\s*[!%]", _source(cell), flags=re.M), "a shell or magic line cannot be dry-run"
        assert cell.get("outputs", []) == [] and cell.get("execution_count") is None


def test_the_notebook_says_that_it_was_made_after_the_test_results_were_seen():
    """A check that was thought of after the results were seen must not look like a planned one: the notebook says so
    in its title and first paragraph, carries the date of the decision, and writes both into its results file."""
    intro = _source(_cells()[0])
    assert "made after the test results were seen" in intro.split("\n")[0]
    assert "not part of the evaluation plan and changes none of its numbers" in intro
    values, source = _settings()
    assert values["DECIDED_ON"] == "21 Nov 2026, 17:07" and "added for the dry run" not in source
    last = _code_cells()[-1]
    assert '"made_after_the_test_results_were_seen": True, "decided_on": DECIDED_ON' in last
    assert "It is not part of the evaluation plan and changes no planned number" in last
    assert '"notebook": "07_check_five_percent_line.ipynb"' in last


def test_settings_name_the_scores_and_the_code_that_made_the_results():
    import evaluation as ev
    import line_check as lc
    values, source = _settings()
    assert values["SCORES_SHA256"] == SCORES_21_NOV and values["DATASET_VERSION"] == "v1.2"
    assert values["REQUIRED_EVALUATION_CODE"] == ev.MODULE_VERSION == "2026-11-21b"
    assert values["REQUIRED_LINE_CHECK_CODE"] == lc.MODULE_VERSION
    assert values["EVALUATION_SHA256"] == _sha("evaluation.py") and values["EVALKIT_SHA256"] == _sha("evalkit.py")
    assert values["N_DIVISIONS"] == lc.SETTINGS["n_divisions"] == 1000 and values["FIRST_SEED"] == lc.SETTINGS["first_seed"] == 1
    assert values["USE_DRIVE"] is False and values["WORK_DIR"] == "/content"
    # the same scores file and the same evaluation code as the evaluation notebook
    evaluation_settings, _ = _settings(EVALUATION_NOTEBOOK)
    assert values["SCORES_SHA256"] == evaluation_settings["SCORES_SHA256"]
    assert values["REQUIRED_EVALUATION_CODE"] == evaluation_settings["REQUIRED_EVALUATION_CODE"]
    assert set(k for k in values if k.isupper()) == {"USE_DRIVE", "WORK_DIR", "DRIVE_DIR", "DECIDED_ON", "DATASET_VERSION", "SCORES_SHA256",
                                                     "REQUIRED_EVALUATION_CODE", "EVALUATION_SHA256", "EVALKIT_SHA256",
                                                     "REQUIRED_LINE_CHECK_CODE", "N_DIVISIONS", "FIRST_SEED"}


def test_the_notebook_stops_when_the_code_or_the_division_is_not_the_one_of_the_results():
    code = _code()
    files = [c for c in _code_cells() if "CODE_DIR, CODE_ZIP, PACKAGE, CODE_FILES = unpack_code()" in c]
    assert len(files) == 1
    cell = files[0]
    # the two files with the division rule and the rule for the line are compared before anything is imported
    assert cell.index('(("evaluation.py", EVALUATION_SHA256), ("evalkit.py", EVALKIT_SHA256))') < cell.index("import evaluation as ev")
    assert "is not the file that made the results of 21 Nov" in cell
    assert 'if not RESULT["the_rule_with_the_frozen_seed_gives_the_frozen_division"]:' in code
    assert 'if RESULT["the_frozen_seed_is_among_the_other_divisions"]:' in code
    assert code.count("raise RuntimeError(") >= 8


def test_the_notebook_computes_nothing_by_itself():
    """Every number comes from line_check.check, which the unit tests cover; the notebook finds files and writes down."""
    code = _code()
    assert code.count("lc.check(scores, SETTINGS, ev.PLAN)") == 1 and code.count("lc.check(") == 1
    assert '"frozen_seed": lc.SETTINGS["frozen_seed"]' in code
    for call in ("threshold_for_rate", "other_split", "np.quantile", "np.percentile", "roc_auc", ".mean(", "ev.evaluate", "ev.prepare"):
        assert call not in code, call
    assert '"check": RESULT' in code and "json.dump(ev.plain(report)" in code


def test_no_text_is_read_and_only_counts_are_offered_for_the_chat():
    everything = "\n".join(_source(c) for c in _cells())
    code = _code()
    for needle in ("dataset_v1_2", ".jsonl", "import stylometry", "st.table", '["text"]', "texts["):
        assert needle not in code, needle
    assert "SEND this one to the chat (counts and rates only, no text and no id)" in code
    assert "files.download(RESULTS_PATH)" in code and code.count("files.download(") == 1
    assert not re.search(r"\b(hf_|sk-)[A-Za-z0-9]{8,}", everything)
    assert "Never paste a token or key anywhere" in everything
    for needle in ("torch", "transformers", "cuda", "pip install", "getpass", "userdata"):   # no model, no GPU, no key, nothing to install
        assert needle not in code, needle


def test_the_intro_names_the_package_and_the_file_to_upload():
    intro = _source(_cells()[0])
    assert f"`{CODE_ZIP}`" in intro and "CODE_ZIP_NAME" not in intro and "DECIDED_VALUE" not in "\n".join(_source(c) for c in _cells())
    assert "`detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip`" in intro
    assert "dataset_v1_2_outputs.zip" not in intro                      # the dataset is not needed and is not asked for
    assert "1,000 times" in intro and "The stylometric baseline is left out" in intro

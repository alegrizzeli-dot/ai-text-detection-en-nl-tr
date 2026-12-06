"""Notebook 04b as it is delivered: real settings, the three confirmed rules, no stored output."""
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "04b_build_dataset_v1_1.ipynb")


def _cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
        return json.load(f)["cells"]


def _source(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def _settings():
    cells = [c for c in _cells() if "settings" in c.get("metadata", {}).get("tags", [])]
    assert len(cells) == 1
    values = {}
    exec(_source(cells[0]), values)
    return values, _source(cells[0])


def test_every_code_cell_is_valid_python_and_has_no_stored_output():
    code = [c for c in _cells() if c["cell_type"] == "code"]
    assert len(code) == 8
    for cell in code:
        ast.parse(_source(cell))
        assert not re.search(r"^\s*[!%]", _source(cell), flags=re.M), "a shell or magic line cannot be dry-run"
        assert cell.get("outputs", []) == [] and cell.get("execution_count") is None


def test_settings_are_the_real_ones():
    import dataset as ds
    values, source = _settings()
    assert values["RULES"] == ds.RULES_V1_1 == {"titles": True, "opening": True, "source_rules": True}
    assert values["REQUIRED_DATASET_CODE"] == ds.CODE_VERSION == "2026-11-20"
    assert values["FROZEN_V1_0_SHA256"] == "22a9b829ed01416e5c32c7c2522f61baff8259e7642f502ab5315d00be609f98"
    assert values["USE_DRIVE"] is False and values["STANDIN_INPUTS"] is False and values["PAIRS_PER_CELL"] is None
    assert values["WORK_DIR"] == "/content" and "added for the dry run" not in source


def test_the_notebook_writes_v1_1_under_names_of_its_own():
    code = "\n".join(_source(c) for c in _cells() if c["cell_type"] == "code")
    assert "version='v1_1'" in code and "report_name='dataset_report_v1_1.json'" in code
    # v1.0 is rebuilt only in a scratch copy, with none of the three rules
    assert "ds.build_dataset(V1_CHECK, count_tokens=count_tokens, version='v1', **kw)" in code
    assert "shutil.copytree(V1, V1_CHECK)" in code


def test_nothing_that_looks_like_a_key():
    with open(NOTEBOOK, encoding="utf-8") as f:
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}", f.read())

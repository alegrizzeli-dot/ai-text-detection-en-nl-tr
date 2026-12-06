"""Notebook 04d (the build of dataset v1.2 and its scan) as it is delivered: real settings, the confirmed
rules, no stored output, and nothing but numbers offered for the chat."""
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "04d_build_dataset_v1_2.ipynb")


def _cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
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
    assert len(code) == 9
    for cell in code:
        ast.parse(_source(cell))
        assert not re.search(r"^\s*[!%]", _source(cell), flags=re.M), "a shell or magic line cannot be dry-run"
        assert cell.get("outputs", []) == [] and cell.get("execution_count") is None


def test_settings_are_the_real_ones():
    import cue_scan as cs
    import dataset as ds
    import tr_source as trs
    values, source = _settings()
    assert values["RULES"] == ds.RULES_V1_2 == {"titles": True, "opening": True, "source_rules": True, "source_rules_tr": True}
    assert values["REQUIRED_DATASET_CODE"] == ds.CODE_VERSION == "2026-11-20"
    assert values["REQUIRED_OPTIONS"] == ds.OPTIONS_VERSION and values["REQUIRED_TURKISH_RULES"] == trs.MODULE_VERSION
    assert values["REQUIRED_SCAN_CODE"] == cs.MODULE_VERSION
    assert values["BUILT_V1_1_SHA256"] == "5b6e7a75dbd57ba319d05ef90d2e0dddfa29a133a64a71ebe36303b0b26b4ca7"
    assert values["SMALL_UNIFICATIONS"] in (True, False)
    assert values["USE_DRIVE"] is False and values["STANDIN_INPUTS"] is False and values["PAIRS_PER_CELL"] is None
    assert values["WORK_DIR"] == "/content" and "added for the dry run" not in source


def test_the_unifications_are_on_only_with_a_recorded_answer():
    """The four small unifications are a method choice: the settings cell says who decided and when."""
    values, source = _settings()
    line = next(ln for ln in source.splitlines() if ln.startswith("# ") and source.splitlines().index(ln) ==
                [k for k, t in enumerate(source.splitlines()) if t.startswith("SMALL_UNIFICATIONS")][0] - 1)
    if values["SMALL_UNIFICATIONS"]:
        assert "confirmed by Alexandros" in line, line
    else:
        assert "NOT decided" in line or "declined by Alexandros" in line, line


def test_the_notebook_writes_v1_2_under_names_of_its_own():
    code = _code()
    assert "version='v1_2'" in code and "report_name='dataset_report_v1_2.json'" in code
    assert "rules=RULES_USED" in code and "RULES_USED = {**RULES, 'unify': True} if SMALL_UNIFICATIONS else dict(RULES)" in code
    # v1.1 is rebuilt only in a folder of its own, with the rules of 20 Nov
    assert "ds.build_dataset(V11C, count_tokens=count_tokens, version='v1_1', rules=ds.RULES_V1_1," in code
    assert "BUILD = f'{WORK_DIR}/build_v1_2'" in code


def test_only_numbers_and_the_turkish_part_are_offered_for_the_chat():
    code = _code()
    downloads = re.findall(r"files\.download\(([^)]*)\)", code)
    assert downloads == ["f'{WORK_DIR}/dataset_report_v1_2.json'", "f'{WORK_DIR}/cue_scan_v1_2.json'", "TR_FILE", "out_zip"]
    assert "KEEP this one" in code and "do not upload it to the chat" in code
    # the Turkish file is written only from rows of trnews-64 and our own AI texts
    assert "'multitude' in str(r.get('source', '')).lower()" in code and "startswith('trnews')" in code


def test_nothing_that_looks_like_a_key():
    with open(NOTEBOOK, encoding="utf-8") as f:
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}", f.read())

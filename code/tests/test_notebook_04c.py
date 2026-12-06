"""Notebook 04c as it is delivered: real settings, the checksum of dataset v1.1, no stored output,
and only two files written: the scan (no words) and the Turkish part."""
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "04c_cue_scan_v1_1.ipynb")


def _cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
        return json.load(f)["cells"]


def _source(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def _code():
    return "\n".join(_source(c) for c in _cells() if c["cell_type"] == "code")


def test_every_code_cell_is_valid_python_and_has_no_stored_output():
    code = [c for c in _cells() if c["cell_type"] == "code"]
    assert len(code) == 9
    for cell in code:
        ast.parse(_source(cell))
        assert not re.search(r"^\s*[!%]", _source(cell), flags=re.M), "a shell or magic line cannot be dry-run"
        assert cell.get("outputs", []) == [] and cell.get("execution_count") is None


def test_settings_are_the_real_ones():
    import cue_scan as cs
    cells = [c for c in _cells() if "settings" in c.get("metadata", {}).get("tags", [])]
    assert len(cells) == 1
    values = {}
    exec(_source(cells[0]), values)
    # the checksum that notebook 04b reported for dataset v1.1 on 20 Nov 2026 (dataset_report_v1_1.json)
    assert values["DATASET_SHA256"] == "5b6e7a75dbd57ba319d05ef90d2e0dddfa29a133a64a71ebe36303b0b26b4ca7"
    assert values["DATASET_NAME"] == "dataset_v1_1.jsonl" and values["REQUIRED_SCAN_CODE"] == cs.MODULE_VERSION == "2026-11-20"
    assert values["USE_DRIVE"] is False and values["WORK_DIR"] == "/content" and values["WRITE_TURKISH_PART"] is True
    assert "added for the dry run" not in _source(cells[0])


def test_the_notebook_writes_two_files_and_offers_only_those():
    code = _code()
    written = re.findall(r"open\(([A-Z_]+), 'w'", code)
    assert set(written) == {"SCAN_FILE", "TR_FILE"}, written
    assert re.findall(r"files\.download\(([A-Z_]+)\)", code) == ["SCAN_FILE", "TR_FILE"]
    assert "SCAN_FILE = f'{WORK_DIR}/cue_scan_v1_1.json'" in code and "TR_FILE = f'{WORK_DIR}/turkish_part_of_dataset_v1_1.jsonl'" in code
    # the Turkish file takes Turkish rows only and refuses texts that do not come from trnews-64
    assert "tr_rows = [r for r in rows if r['language'] == 'tr']" in code and "'multitude' in str(r.get('source', '')).lower()" in code
    assert ".startswith('trnews')" in code
    # the words of the texts go to the screen, not into the file: for_screen is printed and deleted
    assert code.count("cs.for_screen(rows)") == 1 and "del screen" in code and "json.dump(screen" not in code


def test_the_dataset_is_checked_by_its_checksum_before_anything_is_read():
    code = _code()
    assert code.index("sha == DATASET_SHA256") < code.index("rows = [json.loads(line)") < code.index("cs.scan(rows)")


def test_nothing_that_looks_like_a_key():
    with open(NOTEBOOK, encoding="utf-8") as f:
        assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}", f.read())

"""Notebook 03b as it is delivered: real settings, no stored output, nothing that looks like a key."""
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "03b_dutch_nos_generation.ipynb")


def _cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
        return json.load(f)["cells"]


def _source(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def test_every_code_cell_is_valid_python():
    code = [_source(c) for c in _cells() if c["cell_type"] == "code"]
    assert len(code) == 10
    for src in code:
        ast.parse(src)
        assert not re.search(r"^\s*[!%]", src, flags=re.M), "a shell or magic line cannot be dry-run"


def test_settings_are_the_real_ones():
    settings = [c for c in _cells() if "settings" in c.get("metadata", {}).get("tags", [])]
    assert len(settings) == 1
    values = {}
    exec(_source(settings[0]), values)
    assert (values["N_SAMPLE"], values["N_RESERVE"], values["N_RESERVE_GEN"]) == (700, 100, 60)
    assert values["USE_DRIVE"] is False and values["STANDIN_BACKENDS"] is False
    assert values["NOS_FILE_URL"] is None and values["NOS_FILE_SHA256"] is None and values["NOS_FILE_ROWS"] is None
    assert values["MIN_GPU_GB"] == 20
    assert values["REQUIRED_CODE"] == "2026-11-20" and values["WORK_DIR"] == "/content"
    assert "added for the dry run" not in _source(settings[0])


def test_required_code_is_the_version_of_the_nos_module():
    import nos_source as ns
    settings = [c for c in _cells() if "settings" in c.get("metadata", {}).get("tags", [])][0]
    assert f"REQUIRED_CODE = '{ns.MODULE_VERSION}'" in _source(settings)


def test_no_stored_output_and_nothing_that_looks_like_a_key():
    with open(NOTEBOOK, encoding="utf-8") as f:
        raw = f.read()
    for cell in _cells():
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == [] and cell.get("execution_count") is None
    assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}", raw)


def test_keys_are_never_printed_or_written():
    code = "\n".join(_source(c) for c in _cells() if c["cell_type"] == "code")
    for name in ("OPENAI_API_KEY", "HF_TOKEN"):
        for line in code.splitlines():
            if name in line and re.search(r"\b(print|json\.dump|write)\s*\(", line):
                assert f"'{name}'" in line and f"{{{name}" not in line, line      # only the name, never the value


def test_the_report_holds_no_key():
    code = "\n".join(_source(c) for c in _cells() if c["cell_type"] == "code")
    report_part = code[code.index("report = {"):code.index("report['finished']")]
    assert "OPENAI_API_KEY" not in report_part and "HF_TOKEN" not in report_part

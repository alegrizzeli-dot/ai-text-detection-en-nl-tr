"""Notebook 03c (the Turkish run, proposed on 21 Nov 2026) as it is delivered: real settings, no stored
output, nothing that looks like a key, and the quality check that the build expects."""
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "03c_turkish_generation.ipynb")


def _cells():
    with open(NOTEBOOK, encoding="utf-8") as f:
        return json.load(f)["cells"]


def _source(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def _code():
    return "\n".join(_source(c) for c in _cells() if c["cell_type"] == "code")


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
    assert (values["N_SAMPLE"], values["N_RESERVE"], values["N_RESERVE_GEN"]) == (700, 100, 100)
    assert values["USE_DRIVE"] is False and values["STANDIN_BACKENDS"] is False
    assert values["TRNEWS_ARCHIVE_URL"] is None and values["TRNEWS_ARTICLES_PER_SPLIT"] is None
    assert values["MIN_GPU_GB"] == 20
    assert values["REQUIRED_CODE"] == "2026-11-21" and values["WORK_DIR"] == "/content"
    assert "added for the dry run" not in _source(settings[0])


def test_required_code_is_the_version_of_the_turkish_module():
    import tr_source as trs
    settings = [c for c in _cells() if "settings" in c.get("metadata", {}).get("tags", [])][0]
    assert f"REQUIRED_CODE = '{trs.MODULE_VERSION}'" in _source(settings)


def test_the_source_is_the_published_archive_and_both_parts():
    import tr_source as trs
    assert trs.ARCHIVE_URL == "https://zenodo.org/record/5180654/files/trnews-64.tar.bz2?download=1"
    assert trs.SPLITS == ("test", "val") and trs.ARTICLES_PER_SPLIT == 5000
    code = _code()
    assert "ARCHIVE_URL = TRNEWS_ARCHIVE_URL or trs.ARCHIVE_URL" in code
    assert "PER_SPLIT = TRNEWS_ARTICLES_PER_SPLIT or trs.ARTICLES_PER_SPLIT" in code
    assert "trs.select_turkish_human(trnews_articles, n=N_SAMPLE, n_reserve=N_RESERVE)" in code     # seed and window: the defaults
    assert trs.select_turkish_human.__defaults__ == (700, 100, 200, 600, 42)


def test_every_quality_check_uses_the_title_rule_and_the_rules_of_the_source():
    code = _code()
    assert "source_rule = trs.generation_rule" in code
    calls = re.findall(r"(?:ql\.check_generated|ds\.first_attempt_rejections)\(([^\n]*)", code)
    assert len(calls) == 4, calls
    for call in calls:
        assert "drop_title=True" in call and "source_rule=source_rule" in call, call


def test_the_notebook_is_about_turkish_only():
    whole = "\n".join(_source(c) for c in _cells())
    assert not re.search(r"\bNOS\b|nos_source|_nl\b|dutch_run|multitude_v3", whole)
    for name in ("human_tr.jsonl", "headlines_tr.jsonl", "ai_tr_", "human_selection_report_tr.json", "generation_report_tr.json",
                 "turkish_run_outputs__tr-trnews64__code"):
        assert name in whole, name
    assert "Run this notebook only after you have said yes" in _source(_cells()[0])


def test_no_stored_output_and_nothing_that_looks_like_a_key():
    with open(NOTEBOOK, encoding="utf-8") as f:
        raw = f.read()
    for cell in _cells():
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == [] and cell.get("execution_count") is None
    assert not re.search(r"sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}", raw)


def test_keys_are_never_printed_or_written():
    code = _code()
    for name in ("OPENAI_API_KEY", "HF_TOKEN"):
        for line in code.splitlines():
            if name in line and re.search(r"\b(print|json\.dump|write)\s*\(", line):
                assert f"'{name}'" in line and f"{{{name}" not in line, line      # only the name, never the value


def test_the_report_holds_no_key():
    code = _code()
    report_part = code[code.index("report = {"):code.index("report['finished']")]
    assert "OPENAI_API_KEY" not in report_part and "HF_TOKEN" not in report_part

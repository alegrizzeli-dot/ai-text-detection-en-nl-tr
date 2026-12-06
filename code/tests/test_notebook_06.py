"""Notebook 06 (the evaluation of the frozen dataset v1.2) as it is delivered: the test part closed, the frozen
dataset and the scores file of 21 Nov named by their checksums, every choice of the plan taken from the plan in
the code, no stored output, and nothing but numbers offered for the chat."""
import ast
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
NOTEBOOK = os.path.join(HERE, "..", "notebooks", "06_evaluate_v1_2.ipynb")
DETECTOR_NOTEBOOK = os.path.join(HERE, "..", "notebooks", "05b_run_detectors_v1_2.ipynb")
DATASET_V1_2 = "6e520fe3b489868b1248bafbb535c1364c3e4495160af229fe4e3fce30d0d506"          # frozen on 21 Nov 2026
SCORES_21_NOV = "0e44c494366933bbb40f409f4432ecbf29a9829104e7a8c6ebfb56870060abfa"        # the detector run on v1.2
RUN_WITH_PACKAGE = "thesis_code_2026-11-21e.zip"                                           # the package of both evaluation runs of 21 Nov


def _cells(path=NOTEBOOK):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cells"]


def _source(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def _code_cells():
    return [_source(c) for c in _cells() if c["cell_type"] == "code"]


def _code():
    return "\n".join(_code_cells())


def _settings(path=NOTEBOOK):
    cells = [c for c in _cells(path) if "settings" in c.get("metadata", {}).get("tags", [])]
    assert len(cells) == 1
    values = {}
    exec(_source(cells[0]), values)
    return values, _source(cells[0])


def test_the_notebook_in_the_package_is_what_its_builder_writes(tmp_path):
    """The notebook is written by tools/build_notebook_06.py. Whoever changes one has to change the other."""
    values, _ = _settings()
    out = tmp_path / "again.ipynb"
    decided = values["PLAN_DECIDED_ON"] or "draft"
    subprocess.run([sys.executable, os.path.join(HERE, "..", "tools", "build_notebook_06.py"), str(out), RUN_WITH_PACKAGE, decided],
                   check=True, capture_output=True)
    with open(out, "rb") as a, open(NOTEBOOK, "rb") as b:
        assert a.read() == b.read()


def test_every_code_cell_is_valid_python_and_has_no_stored_output():
    code = [c for c in _cells() if c["cell_type"] == "code"]
    assert len(_cells()) == 19 and len(code) == 9
    for cell in code:
        ast.parse(_source(cell))
        assert not re.search(r"^\s*[!%]", _source(cell), flags=re.M), "a shell or magic line cannot be dry-run"
        assert cell.get("outputs", []) == [] and cell.get("execution_count") is None


def test_the_notebook_carries_the_date_on_which_the_evaluation_plan_was_decided():
    """Every method choice stays proposed until Alexandros says yes, and running the code is not a yes. While the nine
    choices were open (package 2026-11-21d), the settings cell said None and the notebook stopped before it read a
    file. Alexandros confirmed the plan on 21 Nov 2026 at 15:31; the builder wrote that date into the settings cell.
    The lock itself stays in the notebook."""
    values, source = _settings()
    assert values["PLAN_DECIDED_ON"] == "21 Nov 2026, 15:31"
    cells = _code_cells()
    guard = [i for i, c in enumerate(cells) if "if not PLAN_DECIDED_ON:" in c]
    files = [i for i, c in enumerate(cells) if "CODE_DIR, CODE_ZIP, PACKAGE, CODE_FILES = unpack_code()" in c]
    assert len(guard) == 1 and len(files) == 1 and guard[0] < files[0]
    assert cells[guard[0]].index("if not PLAN_DECIDED_ON:") < cells[guard[0]].index("print(")     # before the cell says anything else
    assert "raise RuntimeError(\"The evaluation plan (the nine choices) is not decided yet" in cells[guard[0]]
    assert "DRAFT" not in _source(_cells()[0])
    assert '"plan_decided_on": PLAN_DECIDED_ON' in cells[-1]


def test_the_test_part_is_closed_as_delivered():
    values, source = _settings()
    assert values["OPEN_TEST"] is False and source.count("OPEN_TEST = ") == 1
    assert "added for the dry run" not in source
    assert values["USE_DRIVE"] is False and values["WORK_DIR"] == "/content"


def test_with_the_switch_off_the_test_rows_are_dropped_before_anything_is_computed():
    cells = _code_cells()
    table = [i for i, c in enumerate(cells) if 'frame = frame[frame["split"] != "test"]' in c]
    assert len(table) == 1
    cell = cells[table[0]]
    drop = cell.index('frame = frame[frame["split"] != "test"]')
    assert "if not OPEN_TEST:" in cell[:drop] and 'texts = {t: texts[t] for t in frame["text_id"]}' in cell[drop:]
    # nothing is fitted, measured or evaluated before that line: no forest, no measure of a text, no result
    before = "\n".join(cells[:table[0]]) + cell[:drop]
    for call in ("st.table(", "st.tune(", "st.forest(", "ev.prepare(", "ev.evaluate(", "ev.Cell(", "ev.auroc_ha(", "roc_auc"):
        assert call not in before, call
    # the test part is reached in one place only, behind the switch
    code = _code()
    assert code.count('ev.evaluate(prepared, "test"') == 1 and code.count("open_test=True") == 2
    last_part = cells[[i for i, c in enumerate(cells) if 'ev.evaluate(prepared, "test"' in c][0]]
    assert last_part.index("if not OPEN_TEST:") < last_part.index("else:") < last_part.index('ev.evaluate(prepared, "test"')
    assert last_part.index("else:") < last_part.index("ev.other_splits_check(")
    assert 'auroc_of_extra_columns("test")' in last_part and code.count('auroc_of_extra_columns("test")') == 1


def test_settings_name_the_frozen_dataset_and_the_scores_of_the_run_on_it():
    import evaluation as ev
    import stylometry as st
    values, _ = _settings()
    assert values["DATASET_VERSION"] == "v1.2" and values["DATASET_FILE"] == "dataset_v1_2.jsonl"
    assert values["DATASET_SHA256"] == DATASET_V1_2 == _settings(DETECTOR_NOTEBOOK)[0]["EXPECTED_SHA256"]
    assert values["SCORES_SHA256"] == SCORES_21_NOV
    assert values["REQUIRED_EVALUATION_CODE"] == ev.MODULE_VERSION and values["REQUIRED_STYLOMETRY_CODE"] == st.MODULE_VERSION
    code = _code()
    assert "sha256(data) == wanted_sha" in code                       # a file is taken by its checksum, never by its name alone
    assert "DATASET_SHA256, f\"The frozen dataset {DATASET_VERSION}\"" in code and "SCORES_SHA256," in code


def test_every_choice_of_the_plan_comes_from_the_plan_in_the_code():
    import evaluation as ev
    import stylometry as st
    values, _ = _settings()
    assert values["PLAN_CHANGES"] == {} and values["STYLOMETRIC_MODEL"] == "better on validation"
    assert values["RF_TREES"] == st.N_TREES == 300 and values["IMPORTANCE_REPEATS"] == 20
    code = _code()
    assert "PLAN = {**ev.PLAN, **PLAN_CHANGES}" in code and "set(PLAN_CHANGES) - set(ev.PLAN)" in code
    for call in ("ev.prepare(frame, ev.DETECTORS, PLAN)", 'ev.evaluate(prepared, "val", ev.DETECTORS, PLAN)',
                 'ev.evaluate(prepared, "test", ev.DETECTORS, PLAN, open_test=True)',
                 "ev.other_splits_check(prepared, ev.DETECTORS, PLAN, stylometric=stylometric_on, open_test=True)"):
        assert code.count(call) == 1, call
    # what the plan fixes is not written a second time in the notebook
    for number in ("0.05", "2000", "20261121,", "n_bins", "0.08"):
        assert number not in code, number
    assert ev.PLAN["target_false_positive_rate"] == 0.05 and ev.PLAN["n_resamples"] == 2000 and ev.PLAN["calibration_bins"] == 10
    assert ev.PLAN["n_other_splits"] == 20 and ev.PLAN["fastdetect_lowered_by"] == 0.08 and ev.PLAN["interval"] == 0.95
    assert ev.DETECTORS == ("binoculars", "fastdetect", "stylometric") and ev.REFERENCE == "en"


def test_the_forest_scores_of_training_texts_are_the_held_out_ones():
    code = _code()
    assert code.count('p[train] = tuned["held_out"]') == 1 and code.count('p[here & train] = tuned["held_out"]') == 1
    assert "p[train] = np.nan" in code                                  # reduced versions: their training scores are never used
    assert "st.folds_by_pair(" in code and '"|" + frame.loc[train, "pair_generator"]' in code
    assert "del texts" in code                                          # after the measures are taken, the notebook holds numbers only


def test_result_files_have_no_name_stem_of_the_notebook_and_say_which_stage_they_are():
    """17 Nov: the notebook 05_detector_scores.ipynb was taken for the scores file detector_scores__....csv."""
    code = _code()
    assert 'STAGE = "test" if OPEN_TEST else "validation"' in code
    assert 'RUN_TAG = f"{DATASET_TAG}__{STAGE}__{START:%Y%m%d-%H%M}"' in code
    assert 'f"results__{RUN_TAG}.json"' in code and 'f"results_and_pictures__{RUN_TAG}.zip"' in code
    assert 'OUT_DIR = os.path.join(DRIVE_DIR, "results", DATASET_TAG)' in code
    name = os.path.basename(NOTEBOOK)
    for stem in ("results", "score_distributions", "reliability_curves", "evaluation_outputs"):
        assert stem not in name
    assert "may download several files" in code


def test_only_the_results_file_is_offered_for_the_chat():
    last = _code_cells()[-1]
    sends = [ln for ln in last.splitlines() if "SEND this one" in ln]
    assert len(sends) == 1 and "numbers and names of measures only, no text" in sends[0]
    assert "os.path.basename(RESULTS_PATH)" in last and "Do NOT send dataset_v1_2_outputs.zip" in last
    assert "Leave OPEN_TEST = False until the validation results have been looked at together." in last
    assert "ev.plain(report)" in last
    intro = _source(_cells()[0])
    assert "Not `dataset_v1_2_outputs.zip`" in intro and "no text of the dataset, no id of a text" in intro
    # ids of texts and pairs stay out of what is written
    assert '"text_id"' not in last and '"pair_id"' not in last


def test_no_key_or_token_is_asked_for_or_written():
    everything = "\n".join(_source(c) for c in _cells())
    for needle in ("userdata", "getpass", "HF_TOKEN", "OPENAI_API_KEY", "login(", "use_auth_token", "token=", "api_key"):
        assert needle not in everything, needle
    assert not re.search(r"\b(hf_|sk-)[A-Za-z0-9]{8,}", everything)
    assert "Never paste a token or key anywhere" in everything
    for needle in ("torch", "transformers", "cuda", "pip install"):   # no model, no GPU, nothing to install
        assert needle not in _code(), needle


def test_the_intro_names_the_package_of_this_version_and_the_three_files():
    # the notebook was run on 21 Nov 2026 with package 2026-11-21e (both results files name it) and is kept as it was,
    # so its introduction names that package also in later packages (until 21e this test read the file VERSION)
    intro = _source(_cells()[0])
    assert f"`{RUN_WITH_PACKAGE}`" in intro
    assert "`dataset_v1_2_outputs.zip`" in intro and "`detector_outputs__v1_2__bfloat16__code2026-11-17__20261121-1226.zip`" in intro
    assert "RUN_TIME_NOTE" not in intro and "CODE_ZIP_NAME" not in intro


def test_the_pictures_use_the_checked_colours_and_show_no_text():
    cell = [c for c in _code_cells() if "def pictures(results):" in c]
    assert len(cell) == 1
    for colour in ("#2a78d6", "#eb6834", "#1baf7a"):                   # the three series colours that passed the palette check
        assert colour in cell[0]
    assert "twinx" not in cell[0] and 'linestyle="--"' not in cell[0] and "legend(" in cell[0]
    assert "texts[" not in cell[0] and "text_id" not in cell[0]

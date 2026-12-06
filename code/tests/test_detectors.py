"""Tests for src/detectors.py. Run on a CPU with:  python -m pytest tests/test_detectors.py -q

The tests use made-up numbers, invented sentences and two tiny Falcon models with random
weights (tests/make_tiny_models.py). They show that the code computes what the official
functions compute; they say nothing about how well a detector works.
"""
import csv
import hashlib
import inspect
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import detectors as D  # noqa: E402
import official_reference as OFFICIAL  # noqa: E402
from make_tiny_models import build_all  # noqa: E402


# ------------------------------------------------------------------ stand-ins, built once
@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("tiny"))
    paths = build_all(folder, pairs_per_cell=4)
    tok_obs = D.load_tokenizer(paths["observer"])
    tok_perf = D.load_tokenizer(paths["performer"])
    observer = D.load_model(paths["observer"], dtype="float32", device="cpu")
    performer = D.load_model(paths["performer"], dtype="float32", device="cpu")
    rows, digest = D.load_dataset(paths["dataset"], expected_sha256=paths["sha256"])
    prepared, summary = D.prepare_tokens(rows, tok_obs, tok_perf, max_tokens=1024)
    return SimpleNamespace(paths=paths, tok=tok_obs, tok_perf=tok_perf, observer=observer, performer=performer,
                           rows=rows, sha=digest, prepared=prepared, summary=summary)


@pytest.fixture(scope="session")
def scored(tiny, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("run"))
    values, scores, resumed = D.score_all(tiny.rows, tiny.prepared, tiny.observer, tiny.performer, "cpu",
                                          tiny.tok.pad_token_id, out, key="testkey")
    return SimpleNamespace(values=values, scores=scores, resumed=resumed, out=out)


def random_case(seed, n=60, vocab=300, scale=2.0):
    g = torch.Generator().manual_seed(seed)
    lo = torch.randn(1, n, vocab, generator=g) * scale
    lp = torch.randn(1, n, vocab, generator=g) * scale
    ids = torch.randint(0, vocab, (1, n), generator=g)
    return lo, lp, ids


def official_binoculars(lo, lp, ids, pad_token_id=-1):
    enc = SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))
    ppl = OFFICIAL.perplexity(enc, lp)
    x_ppl = OFFICIAL.entropy(lo, lp, enc, pad_token_id)
    return float((ppl / x_ppl).tolist()[0])


def official_fast_detect(lo, lp, ids):
    return OFFICIAL.get_sampling_discrepancy_analytic(lo[:, :-1], lp[:, :-1], ids[:, 1:])


# ------------------------------------------------------------------ the official code is untouched
def test_copied_official_functions_are_unchanged():
    for name, expected in OFFICIAL.OFFICIAL_SOURCE_SHA256.items():
        source = inspect.getsource(getattr(OFFICIAL, name)).rstrip("\n")
        assert hashlib.sha256(source.encode("utf-8")).hexdigest() == expected, name


def test_shipped_constants_are_those_of_the_official_code():
    assert D.BINOCULARS_THRESHOLD_F1 == 0.9015310749276843
    assert D.BINOCULARS_THRESHOLD_LOW_FPR == 0.8536432310785527
    assert D.BINOCULARS_OFFICIAL_MAX_TOKENS == 512
    assert D.FAST_DETECT_FALCON_PARAMS == {"mu0": -0.0707, "sigma0": 0.9520, "mu1": 2.9306, "sigma1": 1.9039}
    assert (D.OBSERVER_NAME, D.PERFORMER_NAME) == ("tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct")


# ------------------------------------------------------------------ formulas, on made-up model outputs
@pytest.mark.parametrize("seed", range(8))
def test_scores_equal_the_official_functions_for_every_cut_length(seed):
    lo, lp, ids = random_case(seed, n=40 + 7 * seed)
    a, b, v = D.per_token_values(lo, lp, ids)
    n = ids.shape[1]
    assert a.shape == (n - 1,) and b.shape == (n,) and v.shape == (n - 1,)
    for w in sorted({2, 3, 17, n // 2, n - 1, n}):
        # a model that reads from left to right gives the same outputs for the first w tokens
        # whatever follows, so "the official code on the cut text" = official functions on the first w rows
        assert D.binoculars_score(a, b, w) == pytest.approx(official_binoculars(lo[:, :w], lp[:, :w], ids[:, :w]), rel=2e-5)
        assert D.fast_detect_score(a, b, v, w) == pytest.approx(official_fast_detect(lo[:, :w], lp[:, :w], ids[:, :w]), rel=2e-4, abs=2e-4)


def test_a_window_of_one_token_has_no_score():
    lo, lp, ids = random_case(1)
    a, b, v = D.per_token_values(lo, lp, ids)
    assert math.isnan(D.binoculars_score(a, b, 1)) and math.isnan(D.fast_detect_score(a, b, v, 1))


def test_values_must_come_from_one_text_at_a_time():
    lo, lp, ids = random_case(2)
    with pytest.raises(ValueError):
        D.per_token_values(torch.cat([lo, lo]), torch.cat([lp, lp]), torch.cat([ids, ids]))


def test_sixteen_bit_outputs_are_turned_into_32_bit_before_any_arithmetic():
    lo, lp, ids = random_case(3)
    a32, b32, v32 = D.per_token_values(lo, lp, ids)
    for fmt in (torch.bfloat16, torch.float16):
        a, b, v = D.per_token_values(lo.to(fmt), lp.to(fmt), ids)
        assert a.dtype == np.float32 and np.isfinite(a).all() and np.isfinite(b).all() and (v > 0).all()
        # the outputs were rounded to 16 bits, so the result is close to, not equal to, the 32-bit one
        assert D.binoculars_score(a, b, 60) == pytest.approx(D.binoculars_score(a32, b32, 60), abs=0.02)


def test_probability_is_the_official_formula():
    x = np.linspace(-8, 8, 321)
    p = D.FAST_DETECT_FALCON_PARAMS
    official = OFFICIAL.compute_prob_norm(x, p["mu0"], p["sigma0"], p["mu1"], p["sigma1"])
    assert np.allclose(D.fast_detect_probability(x), official, atol=1e-12)
    assert isinstance(D.fast_detect_probability(0.0), float)


def test_shipped_probability_is_not_a_simple_threshold():
    """Documents a property of the shipped formula: P >= 0.5 on the right AND on the far left."""
    assert D.fast_detect_probability(1.3119) == pytest.approx(0.5, abs=1e-3)
    assert D.fast_detect_probability(-3.4544) == pytest.approx(0.5, abs=1e-3)
    assert D.fast_detect_probability(-5.0) > 0.9 and D.fast_detect_probability(3.0) > 0.9
    grid = np.linspace(-8, 8, 16001)
    assert D.fast_detect_probability(grid).min() == pytest.approx(0.0871, abs=5e-4)


# ------------------------------------------------------------------ words and tokens
def test_tokens_within_first_words_on_hand_made_offsets():
    text = "aa bb cc dd"
    offsets = [(0, 2), (3, 4), (4, 5), (6, 8), (9, 11)]          # "bb" is two tokens
    assert D.tokens_within_first_words(text, offsets, 2) == (3, True)
    assert D.tokens_within_first_words(text, offsets, 4) == (5, True)      # the text has only 4 words
    assert D.tokens_within_first_words(text, offsets, 9) == (5, True)
    straddling = [(0, 2), (3, 8), (9, 11)]                        # one token covers "bb cc"
    assert D.tokens_within_first_words(text, straddling, 2) == (1, False)


def test_word_spans_agree_with_split():
    text = "  Bir  dükkân sahibi, \"evet\" dedi.\n"
    assert [text[s:e] for s, e in D.word_spans(text)] == text.split()


def test_prepare_tokens_finds_nothing_wrong_in_the_stand_in_data(tiny):
    s = tiny.summary
    assert s["n_texts"] == len(tiny.rows) == 48
    for key in ("n_word_count_differs_from_dataset", "n_token_count_differs_from_dataset", "n_fewer_than_window_words",
                "n_100w_cut_not_clean", "n_100w_cut_text_tokenises_differently", "n_tokenizers_disagree",
                "n_special_tokens_added", "n_longer_than_max_tokens"):
        assert s[key] == 0, key
    assert s["n_dataset_rows_with_token_count"] == 48
    assert 512 < s["max_tokens_seen"] <= 1024                      # some stand-in texts are longer than 512 tokens
    for r in tiny.rows:
        info = tiny.prepared[r["text_id"]]
        assert info["n_tokens"] == len(info["ids"]) and 0 < info["tokens_100w"] < info["n_tokens"]


def test_prepare_tokens_stops_when_a_text_would_be_cut(tiny):
    with pytest.raises(ValueError, match="longer than 300 tokens"):
        D.prepare_tokens(tiny.rows, tiny.tok, tiny.tok_perf, max_tokens=300)


def test_prepare_tokens_stops_when_the_models_do_not_share_a_vocabulary(tiny, tmp_path):
    from make_tiny_models import build_tokenizer
    other = build_tokenizer(str(tmp_path / "other"), vocab_size=400)
    with pytest.raises(ValueError, match="vocabulary"):
        D.prepare_tokens(tiny.rows[:2], tiny.tok, other, max_tokens=1024)


def test_token_table_counts(tiny):
    table = D.token_table(tiny.rows, tiny.prepared)
    assert sum(t["n_texts"] for t in table) == 48
    assert {t["writer"] for t in table} == {"human", "gpt-4o-mini", "llama-3-8b-instruct"}
    assert sum(t["n_over_512"] for t in table) == sum(p["n_tokens"] > 512 for p in tiny.prepared.values())


# ------------------------------------------------------------------ dataset file
def test_wrong_dataset_file_is_refused(tiny):
    with pytest.raises(ValueError, match="not the frozen dataset"):
        D.load_dataset(tiny.paths["dataset"], expected_sha256="0" * 64)


def test_dataset_with_a_missing_field_is_refused(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"text_id": "x", "text": "a b", "language": "en", "label": 0}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        D.load_dataset(str(p))


# ------------------------------------------------------------------ whole pipeline, tiny Falcon models
def test_main_run_equals_the_official_binoculars_pipeline(tiny, scored):
    """The official way: cut the text at 512 tokens with the official tokenizer call, one pass of
    its own over the cut text, the official functions. The main run read the whole text."""
    long_ones = [r for r in tiny.rows if tiny.prepared[r["text_id"]]["n_tokens"] > 512]
    short_ones = [r for r in tiny.rows if tiny.prepared[r["text_id"]]["n_tokens"] <= 512]
    assert len(long_ones) >= 5 and len(short_ones) >= 5
    for r in long_ones[:6] + short_ones[:6]:
        enc = tiny.tok([r["text"]], return_tensors="pt", padding=False, truncation=True, max_length=512,
                       return_token_type_ids=False)
        with torch.inference_mode():
            lo, lp = tiny.observer(**enc).logits, tiny.performer(**enc).logits
        official = official_binoculars(lo, lp, enc.input_ids, tiny.tok.pad_token_id)
        s = scored.scores[r["text_id"]]
        assert s["tokens_512"] == enc.input_ids.shape[1] == min(512, tiny.prepared[r["text_id"]]["n_tokens"])
        assert s["binoculars_512"] == pytest.approx(official, rel=1e-4)
        assert s["binoculars_official_512"] == pytest.approx(official, rel=1e-6)   # stored: the official way itself
        assert s["binoculars_512_cut_pass"] == pytest.approx(official, rel=1e-4)


def test_main_run_equals_the_official_fast_detect_pipeline(tiny, scored):
    """The official way (scripts/local_infer.py): its tokenizer call, a pass over the whole text, its function."""
    for r in tiny.rows[:10]:
        tokenized = tiny.tok(r["text"], truncation=True, return_tensors="pt", padding=True, return_token_type_ids=False)
        labels = tokenized.input_ids[:, 1:]
        with torch.no_grad():
            logits_score = tiny.performer(**tokenized).logits[:, :-1]
            logits_ref = tiny.observer(**tokenized).logits[:, :-1]
            official = OFFICIAL.get_sampling_discrepancy_analytic(logits_ref, logits_score, labels)
        assert scored.scores[r["text_id"]]["fastdetect_full"] == pytest.approx(official, rel=1e-3, abs=1e-3)


def test_windows_differ_only_where_they_should(tiny, scored):
    n_differs = 0
    for r in tiny.rows:
        s, n = scored.scores[r["text_id"]], tiny.prepared[r["text_id"]]["n_tokens"]
        if n <= 512:                              # nothing is cut: the versions are the same number
            assert s["binoculars_512"] == s["binoculars_full"] == s["binoculars_512_cut_pass"]
            assert s["fastdetect_512"] == s["fastdetect_full"] == s["fastdetect_512_cut_pass"]
        else:
            n_differs += s["binoculars_512"] != s["binoculars_full"]
            # read on or not: the first 512 tokens get the same numbers (left-to-right model)
            assert s["binoculars_512"] == pytest.approx(s["binoculars_512_cut_pass"], rel=1e-5)
            assert s["fastdetect_512"] == pytest.approx(s["fastdetect_512_cut_pass"], rel=1e-4, abs=1e-4)
    assert n_differs >= 5


def test_first_100_words_equal_scoring_the_cut_text_on_its_own(tiny, scored):
    for r in tiny.rows[:8]:
        spans = D.word_spans(r["text"])
        cut = r["text"][: spans[99][1]]
        ids, _ = D.encode(tiny.tok, cut)
        (a, b, v), s_cut = D.score_one(ids, len(ids), tiny.observer, tiny.performer, "cpu", tiny.tok.pad_token_id)
        s = scored.scores[r["text_id"]]
        assert len(ids) == tiny.prepared[r["text_id"]]["tokens_100w"]
        assert s["binoculars_100w"] == pytest.approx(s_cut["binoculars_full"], rel=1e-4)
        assert s["fastdetect_100w"] == pytest.approx(s_cut["fastdetect_full"], rel=1e-3, abs=1e-3)


def test_an_interrupted_run_continues_and_gives_the_same_numbers(tiny, scored, tmp_path):
    out = str(tmp_path / "resume")
    values, scores, resumed = D.score_all(tiny.rows, tiny.prepared, tiny.observer, tiny.performer, "cpu",
                                          tiny.tok.pad_token_id, out, key="k", save_every=3, stop_after=7)
    assert len(values) == 7 and resumed == 0 and os.path.exists(os.path.join(out, "partial__k.npz"))
    values, scores, resumed = D.score_all(tiny.rows, tiny.prepared, tiny.observer, tiny.performer, "cpu",
                                          tiny.tok.pad_token_id, out, key="k", save_every=3)
    assert resumed == 7 and len(values) == len(tiny.rows)
    for r in tiny.rows:
        t = r["text_id"]
        for c in D.SCORE_COLUMNS:
            assert scores[t][c] == pytest.approx(scored.scores[t][c], rel=1e-6), (t, c)
        for x, y in zip(values[t], scored.values[t]):
            assert np.allclose(x, y, rtol=1e-6)
    # a run with other settings (another key) does not pick up this half-finished file
    _, _, resumed_other = D.score_all(tiny.rows[:2], tiny.prepared, tiny.observer, tiny.performer, "cpu",
                                      tiny.tok.pad_token_id, out, key="other")
    assert resumed_other == 0


def test_config_key_depends_on_every_setting():
    base = dict(dataset_sha256="s", dtype="bfloat16", max_tokens=1024, observer="o", performer="p", revisions={"o": "1"})
    keys = {D.config_key(**base)}
    for change in (dict(dataset_sha256="t"), dict(dtype="float16"), dict(max_tokens=512), dict(observer="x"),
                   dict(performer="y"), dict(revisions={"o": "2"})):
        keys.add(D.config_key(**{**base, **change}))
    assert len(keys) == 7


# ------------------------------------------------------------------ output files
@pytest.fixture(scope="session")
def saved(tiny, scored, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("out"))
    report = {"what": "test", "score_sanity": D.score_sanity(tiny.rows, scored.scores)}
    paths = D.save_outputs(tiny.rows, tiny.prepared, scored.values, scored.scores, out, "testrun", report)
    return SimpleNamespace(scores=paths[0], values=paths[1], report=paths[2])


def test_output_files_hold_no_text_and_no_token_ids(tiny, saved):
    with open(saved.scores, encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(tiny.rows)
    assert list(table[0].keys()) == list(D.COPIED_FIELDS) + ["n_tokens", "tokens_512", "tokens_100w"] + list(D.SCORE_COLUMNS)
    assert "text" not in table[0] and "source" not in table[0]

    with np.load(saved.values, allow_pickle=False) as z:
        assert sorted(z.files) == ["a", "b", "n_tokens", "text_ids", "v"]
        assert z["a"].dtype == z["b"].dtype == z["v"].dtype == np.float32      # numbers, not token ids
        n = z["n_tokens"]
        assert len(z["b"]) == n.sum() and len(z["a"]) == len(z["v"]) == (n - 1).sum()

    # no long word of any invented text appears in the three files
    words = {w.strip('".,') for r in tiny.rows for w in r["text"].split() if len(w.strip('".,')) >= 7}
    assert len(words) > 50
    for path in (saved.scores, saved.report):
        content = open(path, encoding="utf-8").read()
        assert not [w for w in words if w in content], path
    report = json.load(open(saved.report, encoding="utf-8"))
    assert set(report["outputs"]) == {os.path.basename(saved.scores), os.path.basename(saved.values)}
    assert report["outputs"][os.path.basename(saved.scores)] == D.sha256_file(saved.scores)


def test_any_window_can_be_computed_again_from_the_saved_values(tiny, scored, saved):
    values = D.load_token_values(saved.values)
    with open(saved.scores, encoding="utf-8") as f:
        table = {row["text_id"]: row for row in csv.DictReader(f)}
    for r in tiny.rows:
        t = r["text_id"]
        a, b, v = values[t]
        again = D.window_scores(a, b, v, int(table[t]["n_tokens"]), int(table[t]["tokens_100w"]))
        for c in ("binoculars_512", "binoculars_full", "binoculars_100w", "fastdetect_512", "fastdetect_full", "fastdetect_100w"):
            assert again[c] == pytest.approx(float(table[t][c]), rel=1e-9), (t, c)
        # and a window that was not planned, for example the first 256 tokens
        assert math.isfinite(D.binoculars_score(a, b, 256)) and math.isfinite(D.fast_detect_score(a, b, v, 256))


def test_sanity_summary_has_nothing_per_class_or_split(tiny, scored):
    sanity = D.score_sanity(tiny.rows, scored.scores)
    assert set(sanity) == set(D.SCORE_COLUMNS)
    for c in D.SCORE_COLUMNS:
        assert set(sanity[c]) == {"n", "n_not_finite", "smallest", "largest"}
        assert sanity[c]["n"] == len(tiny.rows) and sanity[c]["n_not_finite"] == 0
    agreement = D.agreement_all_texts(tiny.rows, tiny.prepared, scored.scores)
    arithmetic = agreement["binoculars_32bit_against_official_16bit_arithmetic"]
    assert arithmetic["n"] == len(tiny.rows) and arithmetic["largest_difference"] < 1e-4   # 32-bit stand-in models
    reading = agreement["first_512_tokens_whole_text_read_against_only_512_read"]
    assert reading["n_texts_longer_than_512_tokens"] == sum(p["n_tokens"] > 512 for p in tiny.prepared.values()) > 5
    assert reading["binoculars"]["largest_difference"] < 1e-4 and reading["fastdetect"]["largest_difference"] < 1e-3


# ------------------------------------------------------------------ check cells
def test_check_texts_are_few_fixed_and_from_the_training_part(tiny):
    chosen, used_split = D.select_check_texts(tiny.rows, per_cell=1)
    again, _ = D.select_check_texts(list(reversed(tiny.rows)), per_cell=1)
    assert used_split and len(chosen) == 12                       # 3 languages x 2 classes x 2 generators
    assert [r["text_id"] for r in chosen] == [r["text_id"] for r in again]
    assert {r["split"] for r in chosen} == {"train"}
    no_split, used = D.select_check_texts([{**r, "split": "x"} for r in tiny.rows], per_cell=1)
    assert not used and len(no_split) == 12


def test_check_a_reports_agreement_with_the_official_code(tiny, scored):
    chosen, _ = D.select_check_texts(tiny.rows, per_cell=1)
    result = D.check_against_official(chosen, tiny.prepared, scored.values, scored.scores, tiny.tok,
                                      tiny.observer, tiny.performer, "cpu")
    assert result["n_texts"] == 12 and result["all_same_tokens_as_official_call"]
    assert result["binoculars_main_run_minus_official"]["largest"] < 1e-4
    assert result["binoculars_effect_of_reading_the_whole_text"]["largest"] < 1e-4
    assert result["fastdetect_main_run_minus_official_function"]["largest"] < 1e-3
    assert "text" not in result["per_text"][0] and "ids" not in result["per_text"][0]


def test_official_sixteen_bit_arithmetic_is_coarser_than_32_bit():
    """Documents why the main run does its arithmetic in 32-bit numbers. The official Binoculars
    functions compute in the format of the model outputs. With outputs in bfloat16 (about 3
    significant digits) their result moves away from the 32-bit result on the SAME outputs."""
    differences = []
    for seed in range(6):
        lo, lp, ids = random_case(seed, n=400, vocab=500)
        lo16, lp16 = lo.to(torch.bfloat16), lp.to(torch.bfloat16)
        try:
            official_16 = D.official_binoculars_on_logits(lo16, lp16, ids, 400, pad_token_id=-1)
        except RuntimeError as error:                        # this CPU build cannot do it; a GPU can
            pytest.skip(f"16-bit arithmetic not available on this CPU: {error}")
        a, b, v = D.per_token_values(lo16, lp16, ids)        # same 16-bit outputs, 32-bit arithmetic
        mine = D.binoculars_score(a, b, 400)
        exact = official_binoculars(lo16.float(), lp16.float(), ids)   # official functions in 32-bit
        assert mine == pytest.approx(exact, rel=2e-5)
        differences.append(abs(official_16 - mine))
    assert max(differences) > 1e-4                           # visibly coarser than 32-bit arithmetic
    assert max(differences) < 0.05                           # but the same quantity


def test_check_b_separates_model_format_and_arithmetic(tiny, scored):
    chosen, _ = D.select_check_texts(tiny.rows, per_cell=1)
    # stand-in for "the same models in another number format": the same tiny models again
    result = D.check_other_number_format(chosen, tiny.prepared, scored.scores, tiny.tok,
                                         tiny.observer, tiny.performer, "cpu")
    assert result["n_texts"] == 12 and result["n_official_value_not_finite"] == 0
    assert result["fastdetect_effect_of_model_format"]["largest"] < 1e-3
    assert result["fastdetect_main_run_minus_official_float16"]["largest"] < 1e-3


@pytest.mark.parametrize("with_accelerate", [True, False])
def test_models_load_in_the_format_asked_for(tiny, monkeypatch, with_accelerate):
    import importlib.util
    real_find_spec = importlib.util.find_spec
    if with_accelerate and real_find_spec("accelerate") is None:
        pytest.skip("the accelerate package is not installed here")
    if not with_accelerate:                                       # behave as if accelerate were not installed
        monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "accelerate" else real_find_spec(name, *a))
    for fmt in ("float32", "bfloat16", "float16"):
        model = D.load_model(tiny.paths["observer"], dtype=fmt, device="cpu")
        first = next(model.parameters())
        assert str(first.dtype) == "torch." + fmt and str(first.device) == "cpu" and not model.training
        assert D.model_commit(model) is None                      # a local folder has no commit
    with pytest.raises(ValueError):
        D.resolve_dtype("float8")


def test_both_ways_of_loading_give_the_same_model(tiny, monkeypatch):
    import importlib.util
    real_find_spec = importlib.util.find_spec
    a = D.load_model(tiny.paths["performer"], dtype="bfloat16", device="cpu")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *x: None if name == "accelerate" else real_find_spec(name, *x))
    b = D.load_model(tiny.paths["performer"], dtype="bfloat16", device="cpu")
    for (name_a, p_a), (name_b, p_b) in zip(a.named_parameters(), b.named_parameters()):
        assert name_a == name_b and torch.equal(p_a, p_b)

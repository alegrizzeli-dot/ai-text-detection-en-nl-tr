"""Tests of the optional rules added on 21 Nov 2026 for dataset v1.2: the four small unifications
(proposed, off by default), the count of how texts end, and that nothing changes when they are off."""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import dataset as ds  # noqa: E402
import make_build_standins as mb  # noqa: E402
import textprep as tp  # noqa: E402

PLAIN = "The council met on Tuesday. It approved the budget for next year. The mayor thanked the members."


def _letters(text):
    return re.sub(r"[\W_]", "", text)


# ---- unifications 1 to 3: characters ---------------------------------------------------------------------

CASES = [
    ("The plan​ stands. It was­ agreed.\u007f", "The plan stands. It was agreed.", {"invisible_removed": 3}),
    ("He said it was *very* clear. She agreed.", "He said it was very clear. She agreed.", {"asterisks_removed": 2}),
    ("Points: * taxes * rents * wages. All rose.", "Points: taxes rents wages. All rose.", {"asterisks_removed": 3}),
    ("The talks -- the third round -- ended. Both sides left.", "The talks - the third round - ended. Both sides left.",
     {"hyphen_runs_replaced": 2}),
    ("The talks---long ones---ended. Both left.", "The talks-long ones-ended. Both left.", {"hyphen_runs_replaced": 2}),
    ("He paused * , then spoke. All listened.", "He paused, then spoke. All listened.", {"asterisks_removed": 1}),
]


@pytest.mark.parametrize("before,after,changed", CASES)
def test_unify_characters(before, after, changed):
    text, counts = tp.unify_characters(before)
    assert text == after
    assert counts == {"invisible_removed": 0, "asterisks_removed": 0, "hyphen_runs_replaced": 0, **changed}
    assert tp.unify_characters(text) == (text, {"invisible_removed": 0, "asterisks_removed": 0, "hyphen_runs_replaced": 0})
    assert _letters(text) == _letters("".join(ch for ch in before if ch.isprintable()))        # no letter or digit is touched


def test_unify_characters_leaves_other_text_alone():
    for text in (PLAIN, "A well-known writer - born in 1950 - spoke. He said: \"No.\"", "Prices rose 3-4% (see table). ----- End."):
        assert tp.unify_characters(text) == (text, {"invisible_removed": 0, "asterisks_removed": 0, "hyphen_runs_replaced": 0})


# ---- unification 4: the opening rule repeated ------------------------------------------------------------

def test_the_opening_rule_is_repeated_only_with_unify():
    text = "ANKARA - 6 Ağustos 2023 - İsviçre'nin başkentinde toplantı yapıldı. Karar açıklandı."
    once, counts = tp.repair_formatting(text, opening=True)
    assert once.startswith("6 Ağustos 2023 - ") and "more_openings_removed" not in counts and "unified" not in counts
    all_, counts = tp.repair_formatting(text, opening=True, unify=True)
    assert all_ == "İsviçre'nin başkentinde toplantı yapıldı. Karar açıklandı."
    assert counts["opening_removed"]["n_words"] == 1 and [o["n_words"] for o in counts["more_openings_removed"]] == [3]


def test_a_double_hyphen_after_a_place_is_an_opening_once_it_is_a_dash():
    text = "WASHINGTON -- The president signed the bill on Friday. Congress had passed it."
    assert tp.repair_formatting(text, opening=True)[0] == text                           # v1.1: not seen as an opening
    fixed, counts = tp.repair_formatting(text, opening=True, unify=True)
    assert fixed == "The president signed the bill on Friday. Congress had passed it."
    assert counts["unified"]["hyphen_runs_replaced"] == 1 and counts["opening_removed"]["n_words"] == 1


def test_without_unify_the_repairs_are_those_of_20_nov():
    for text in (PLAIN, "DEN HAAG - Het kabinet komt met een plan. Dat zei de premier.", "He said *this* -- twice. Then left."):
        for opening in (False, True):
            out, counts = tp.repair_formatting(text, opening=opening)
            assert set(counts) == {"link_notes_removed", "spaces_inserted", "left_alone"} | ({"opening_removed"} if opening else set())
            assert "*" in out or "*" not in text
    with_unify, counts = tp.repair_formatting(PLAIN, opening=True, unify=True)
    assert with_unify == PLAIN and counts["more_openings_removed"] == [] and not any(counts["unified"].values())


# ---- the build ----------------------------------------------------------------------------------------------

def _inputs(human, ai, lang="en"):
    rec = {"id": f"{lang}_000001", "language": lang, "generator": "gpt-4o-mini", "source": "invented", "role": "sample",
           "text": tp.normalize_text(human)}
    ai_row = {"id": rec["id"], "language": lang, "text_raw": ai, "finish_reason": "stop", "model": "m"}
    return rec, ai_row


def test_build_unifies_only_when_the_rule_is_on():
    human = "LONDON -- " + mb.text("en", 31, 30).replace(". ", " -- as expected. ", 1)
    ai = "NEW YORK - March 3, 2023 - " + mb.text("en", 32, 30).replace(". ", ". The *key* point follows. ", 1)
    rec, ai_row = _inputs(human, ai)
    old, why = ds._try_pair(rec, ai_row, "A headline", rules=ds.RULES_V1_2)
    assert old is not None, why
    assert old["human_text"].startswith("LONDON -- ") and "*key*" in old["ai_text"] and old["ai_text"].startswith("March 3, 2023 - ")
    rows = ds.to_text_rows([old], {old["pair_id"]: "train"})
    assert all("n_characters_unified" not in r and "n_openings_removed" not in r for r in rows)
    new, why = ds._try_pair(rec, ai_row, "A headline", rules={**ds.RULES_V1_2, "unify": True})
    assert new is not None, why
    for text in (new["human_text"], new["ai_text"]):
        assert "*" not in text and "--" not in text and tp.find_opening(text) is None
    assert not new["human_text"].startswith("LONDON") and not new["ai_text"].startswith(("NEW YORK", "March"))
    human_row, ai_row_ = ds.to_text_rows([new], {new["pair_id"]: "train"})
    assert human_row["n_characters_unified"] == 2 and human_row["n_openings_removed"] == 1 and human_row["n_opening_words_removed"] == 1
    assert ai_row_["n_characters_unified"] == 2 and ai_row_["n_openings_removed"] == 2 and ai_row_["n_opening_words_removed"] == 5
    summary = ds.summarize_unifications([new])
    assert summary["en|human"]["texts_with_hyphen_runs_replaced"] == 1 and summary["en|human"]["texts_changed"] == 1
    assert summary["en|gpt-4o-mini"]["texts_with_asterisks_removed"] == 1
    assert summary["en|gpt-4o-mini"]["texts_with_a_second_opening_removed"] == 1 and summary["en|gpt-4o-mini"]["asterisks_removed"] == 2


def test_rule_sets_and_versions():
    assert ds.CODE_VERSION == "2026-11-20" and ds.OPTIONS_VERSION == "2026-11-21b"
    assert ds.RULES_V1_1 == {"titles": True, "opening": True, "source_rules": True}
    assert ds.RULES_V1_2 == {**ds.RULES_V1_1, "source_rules_tr": True} and "unify" not in ds.RULES_V1_2
    assert ds.OPTIONAL_RULES == ("source_rules_tr", "unify")


def test_build_dataset_reports_the_options_only_when_one_is_on(tmp_path):
    folder = str(tmp_path / "v1")
    for lang, fmt, source in (("en", "en_{:06d}", "multitude_v3/voa"), ("tr", "tr_t{:06d}", "trnews-64/test")):
        mb.make_language_files(folder, lang, 6, 2, fmt, source, human_openings=lang == "en")
    plain = ds.build_dataset(folder, languages=("en", "tr"), pairs_per_cell=6, version="a", rules=ds.RULES_V1_1, report_name="a.json")
    assert plain["complete"] and "options_version" not in plain and "unifications" not in plain
    with_tr = ds.build_dataset(folder, languages=("en", "tr"), pairs_per_cell=6, version="b", rules=ds.RULES_V1_2, report_name="b.json")
    assert with_tr["complete"] and with_tr["options_version"] == ds.OPTIONS_VERSION and "unifications" not in with_tr
    assert with_tr["rules"]["rules_of_20_nov"] == ds.RULES_V1_2
    # invented texts have nothing to unify and pass the Turkish rules: the three builds hold the same texts
    unified = ds.build_dataset(folder, languages=("en", "tr"), pairs_per_cell=6, version="c",
                               rules={**ds.RULES_V1_2, "unify": True}, report_name="c.json")
    assert unified["complete"] and set(unified["unifications"]) == {"en|human", "en|gpt-4o-mini", "en|llama-3-8b",
                                                                    "tr|human", "tr|gpt-4o-mini", "tr|llama-3-8b"}
    assert all(c["texts_changed"] == 0 for c in unified["unifications"].values())
    texts = {v: [r["text"] for r in tp.read_jsonl(f"{folder}/dataset_{v}.jsonl")] for v in "abc"}
    assert texts["a"] == texts["b"] == texts["c"]
    assert plain["dataset_sha256"] == with_tr["dataset_sha256"] != unified["dataset_sha256"]        # c has two more fields per row


# ---- how texts end --------------------------------------------------------------------------------------------

def test_count_ends():
    rows = [{"language": "tr", "generator": "human", "text": t} for t in (
        "Karar açıklandı.", "Bakan, \"Karar açıklandı.\"", "Kim kazandı?", "Maç bitti (Torku Konyaspor)",
        "Derginin editörü, \"", "Törende \"İyi Müslüman\"", "Toplantı sürüyor")]
    rows.append({"language": "en", "generator": "gpt-4o-mini", "text": "It ended (he said.) "})
    ends = ds.count_ends(rows)
    assert ends["tr|human"] == {"n": 7, "final_mark": 2, "final_mark_then_closing_mark": 1,
                                "closing_mark_without_final_mark": 3, "other": 1}
    assert ends["en|gpt-4o-mini"] == {"n": 1, "final_mark": 0, "final_mark_then_closing_mark": 1,
                                      "closing_mark_without_final_mark": 0, "other": 0}


# ---- nothing changes for datasets v1.0 and v1.1 ------------------------------------------------------------------

# Checksums of two builds of the invented inputs of make_build_standins, made on 21 Nov 2026 with code package
# 2026-11-20b, the package that built dataset v1.1 (rules off: the build of dataset v1.0; RULES_V1_1: that of v1.1).
BUILT_BY_PACKAGE_2026_11_20B = {
    "rules_off": "dd08364470750f6572889ac2bfd7a90945b94923f9508515ee478ae0aef75945",
    "rules_v1_1": "302b9b3c901426491a692cca0ec4add441111e6913e9cb908dad088a6ced7a48",
}


def test_this_code_builds_what_package_2026_11_20b_built(tmp_path):
    mb.make_v1_zip(str(tmp_path / "v1.zip"), str(tmp_path / "make"), 12, 4)
    tokens = lambda texts: [2 * len(t.split()) for t in texts]      # noqa: E731
    for name, rules in (("rules_off", None), ("rules_v1_1", ds.RULES_V1_1)):
        folder = str(tmp_path / name)
        os.makedirs(folder)
        for file in os.listdir(tmp_path / "make" / "v1"):
            if file.endswith(".jsonl") and file.startswith(("human_", "headlines_", "ai_")):
                with open(tmp_path / "make" / "v1" / file, "rb") as fin, open(os.path.join(folder, file), "wb") as fout:
                    fout.write(fin.read())
        kw = {} if rules is None else {"rules": rules}
        report = ds.build_dataset(folder, pairs_per_cell=12, version="x", count_tokens=tokens, **kw)
        assert report["complete"] and report["dataset_sha256"] == BUILT_BY_PACKAGE_2026_11_20B[name], name
        assert "options_version" not in report and report["code_version"] == "2026-11-20"

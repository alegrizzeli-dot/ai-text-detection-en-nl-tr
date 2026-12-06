"""Tests for the Dutch source (NOS articles): the leave-out rules, the file check and the selection.
All texts are invented; no NOS article is part of the package. No network, no GPU."""
import random
import re
import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nos_source as ns  # noqa: E402
import quality as q  # noqa: E402
import textprep as tp  # noqa: E402
from make_nos_standins import StandInChat, article, make_nos_csv  # noqa: E402

TITLE = "Kabinet trekt geld uit voor fietspaden"
PLAIN = ("Het kabinet trekt volgend jaar extra geld uit voor de aanleg van fietspaden. Dat heeft de minister vandaag "
         "gezegd. \"We willen dat meer mensen de fiets pakken\", zei hij na de vergadering. De oppositie vindt het "
         "bedrag te laag. Minister Jansen zei dat er in 2027 meer geld komt (ongeveer 3,5 miljoen euro).")


def why(text, title=TITLE):
    return ns.leave_out_reason(title, tp.normalize_text(text))


# ---------------- the rules, one by one ----------------

def test_plain_article_is_kept():
    assert why(PLAIN) is None


@pytest.mark.parametrize("title", ["Wekdienst 13/10: zonnige zaterdag", "Video: brand in de haven", "In beeld: de storm",
                                   "LIVE: debat in de Kamer"])
def test_title_marks_briefing_or_media_item(title):
    assert why(PLAIN, title) == "title_marks_briefing_or_media_item"


@pytest.mark.parametrize("title", ["Videobeelden tonen brand in de haven", "Liveblog gesloten na debat", "In beelden gevat"])
def test_title_rule_needs_the_whole_word(title):
    assert why(PLAIN, title) is None


@pytest.mark.parametrize("opening", ["Door verslaggever Jan Jansen ", "Door correspondent Anna de Vries ", "Goedemorgen! "])
def test_opens_with_byline_or_greeting(opening):
    assert why(opening + PLAIN) == "opens_with_byline_or_greeting"


def test_door_inside_the_text_is_no_byline():
    assert why(PLAIN + " Door de storm vielen er bomen om.") is None


@pytest.mark.parametrize("ending", [" Dat is hier te zien:", " en daarna volgde", " Tips: redactie"])
def test_no_final_mark_at_end(ending):
    assert why(PLAIN + ending) == "no_final_mark_at_end"


@pytest.mark.parametrize("ending", [' "Dat klopt."', " (Zie het rapport.)", " Klopt dat?", " Zeker!"])
def test_final_mark_may_be_followed_by_closing_marks(ending):
    assert why(PLAIN + ending) is None


@pytest.mark.parametrize("extra", ["Bekijk hier de beelden.", "Op onderstaande kaart staat de route.",
                                   "De cijfers staan hieronder.", "Klik voor meer informatie op de knop.",
                                   "Lees ook het eerdere bericht.", "Zie ook het overzicht."])
def test_points_to_the_page(extra):
    assert why(PLAIN + " " + extra) == "points_to_the_page"


def test_points_to_the_page_needs_whole_words():
    assert why(PLAIN + " De commissie bekijkt het voorstel later en de minister bekeek het al.") is None


@pytest.mark.parametrize("extra", ["Meer staat op www.voorbeeld.nl.", "Meld het via https://voorbeeld.nl/tips.",
                                   "Volg @voorbeeld voor meer."])
def test_web_address_or_at_sign(extra):
    assert why(PLAIN + " " + extra) == "web_address_or_at_sign"


def test_colon_before_new_sentence():
    assert why(PLAIN + " De schade is op deze beelden goed te zien: De gemeente wil snel herstellen.") \
        == "colon_before_new_sentence"


@pytest.mark.parametrize("extra", ['Hij zei: "Dat klopt niet."', "Het gevolg: minder files in de stad.",
                                   "De trein vertrekt om 12:30 uur.", "De uitslag: 3-1 voor de thuisclub."])
def test_colon_rule_leaves_quotations_and_small_letters_alone(extra):
    assert why(PLAIN + " " + extra) is None


@pytest.mark.parametrize("label", ["Kritiek", "Geen besluit", "Lange wachttijd in zorg", "100 miljard rommel"])
def test_subheading_candidate(label):
    text = PLAIN.replace("De oppositie vindt", label + " De oppositie vindt")
    assert why(text) == "subheading_candidate"


def test_ordinary_sentences_are_no_subheadings():
    assert why(PLAIN + " Rutte zei dat het plan doorgaat. Burgemeester Aboutaleb reageerde verheugd.") is None


def test_known_false_positive_of_the_subheading_rule_is_left_out():
    # "Volgens" + "De Telegraaf" looks like a one-word label followed by a sentence start. The rule is rough
    # on purpose; with about 150,000 candidates, leaving out some ordinary texts costs nothing.
    assert why(PLAIN + " Volgens De Telegraaf gaat het om miljoenen.") == "subheading_candidate"


def test_first_rule_in_the_order_gives_the_reason():
    text = "Door verslaggever Jan Jansen " + PLAIN.replace("De oppositie vindt", "Kritiek De oppositie vindt")
    assert why(text) == "opens_with_byline_or_greeting"
    assert why(text, "Wekdienst 1/1: nieuwjaar") == "title_marks_briefing_or_media_item"
    assert list(ns.RULES) == ["title_marks_briefing_or_media_item", "opens_with_byline_or_greeting",
                              "no_final_mark_at_end", "points_to_the_page", "web_address_or_at_sign",
                              "colon_before_new_sentence", "subheading_candidate"]


# ---------------- accounting ----------------

def _row(i, content, title=TITLE):
    return {"row": i, "datetime": "2015-03-04 10:00:00", "title": title, "content": content,
            "category": "Binnenland", "url": f"https://example.invalid/{i}"}


def test_filter_accounts_for_every_row():
    rng = random.Random(1)
    good = [article(rng, 200) for _ in range(6)]
    rows = [_row(0, good[0]), _row(1, good[1]), _row(2, ""), _row(3, "   "),
            _row(4, article(rng, 60)),                                   # too short
            _row(5, article(rng, 800)),                                  # too long
            _row(6, "Door verslaggever Jan Jansen " + good[2]),
            _row(7, good[3], "Wekdienst 2/2: verzonnen"),
            _row(8, good[4] + " Bekijk hier de beelden."),
            _row(9, good[5][:-1] + " zoals te zien:")]
    kept, rep = ns.filter_articles(rows)
    assert [r["row"] for r in kept] == [0, 1]
    assert (rep["rows"], rep["empty"], rep["outside_length_window"], rep["in_length_window"]) == (10, 2, 2, 6)
    assert rep["left_out_first_reason"] == {
        "title_marks_briefing_or_media_item": 1, "opens_with_byline_or_greeting": 1, "no_final_mark_at_end": 1,
        "points_to_the_page": 1, "web_address_or_at_sign": 0, "colon_before_new_sentence": 0, "subheading_candidate": 0}
    assert rep["rows"] == rep["empty"] + rep["outside_length_window"] + rep["left_out"] + rep["kept"]
    assert rep["kept_per_year"] == {"2015": 2} and rep["window_words"] == [150, 600]


# ---------------- the file ----------------

@pytest.fixture(scope="module")
def standin(tmp_path_factory):
    return make_nos_csv(str(tmp_path_factory.mktemp("nos") / "nos-news.csv"), n_rows=700, seed=11)


def test_read_refuses_another_file(standin):
    with pytest.raises(ValueError, match="not the NOS file that was examined"):
        ns.read_nos(standin["path"])                                     # the real SHA-256 is expected by default
    with pytest.raises(ValueError, match=standin["sha256"]):
        ns.read_nos(standin["path"], expected_sha256="0" * 64)


def test_read_gives_rows_in_file_order_and_keeps_text_as_text(standin):
    rows, info = ns.read_nos(standin["path"], expected_sha256=standin["sha256"])
    assert len(rows) == standin["rows"] == info["rows"] and [r["row"] for r in rows] == list(range(len(rows)))
    assert set(rows[0]) == {"row", "datetime", "title", "content", "category", "url"}
    assert [r for r in rows if r["title"] == "NA"][0]["content"] == "NA"       # not turned into a missing value
    assert [r for r in rows if r["title"] == "Leeg bericht"][0]["content"] == ""
    assert info["sha256"] == standin["sha256"] and info["datetime_min"] < info["datetime_max"]


def test_read_needs_the_five_columns(tmp_path):
    p = tmp_path / "other.csv"
    p.write_text("date,title,text\n2015,a,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Columns missing"):
        ns.read_nos(str(p), expected_sha256=None)


def test_constants_name_one_fixed_file():
    assert re.fullmatch(r"[0-9a-f]{64}", ns.NOS_SHA256) and ns.NOS_URL.endswith("/nos-news.csv")
    assert ns.NOS_COLUMNS == ("datetime", "title", "content", "category", "url")


# ---------------- the selection ----------------

@pytest.fixture(scope="module")
def selected(standin):
    rows, _ = ns.read_nos(standin["path"], expected_sha256=standin["sha256"])
    records, report = ns.select_dutch_human(rows, n=60, n_reserve=10)
    return rows, records, report


def test_selection_gives_records_like_the_other_languages(selected):
    rows, records, report = selected
    assert len(records) == 70 and [r["role"] for r in records] == ["sample"] * 60 + ["reserve"] * 10
    assert all(re.fullmatch(r"nl_nos\d{6}", r["id"]) for r in records) and len({r["id"] for r in records}) == 70
    assert all(r["language"] == "nl" and r["source"] == ns.SOURCE for r in records)
    sample = [r["generator"] for r in records[:60]]
    assert sample.count("gpt-4o-mini") == sample.count("llama-3-8b") == 30 and sample[:2] == ["gpt-4o-mini", "llama-3-8b"]
    for r in records:
        src = rows[r["orig_index"]]
        assert r["id"] == f"nl_nos{src['row']:06d}"
        assert (r["published"], r["category"], r["url"], r["title"]) == (src["datetime"], src["category"], src["url"], src["title"])
        assert r["text"] == tp.normalize_text(src["content"]) and r["n_words"] == tp.word_count(r["text"])
        assert 150 <= r["n_words"] <= 600 and ns.leave_out_reason(r["title"], r["text"]) is None


def test_selection_report_adds_up(selected):
    rows, records, report = selected
    assert report["rows"] == len(rows) == report["empty"] + report["outside_length_window"] + report["left_out"] + report["kept"]
    assert report["empty"] >= 1 and report["left_out"] > 0 and all(v >= 0 for v in report["left_out_first_reason"].values())
    sel = report["selection"]
    assert sel["n_source"] == report["kept"] and sel["excluded_length"] == 0        # the window was applied before
    assert sel["n_candidates"] == report["kept"] - sel["excluded_caps_subheadings"] - sel["excluded_duplicates"]
    assert (sel["n_sample"], sel["n_reserve"], sel["seed"], sel["min_words"], sel["max_words"]) == (60, 10, 42, 150, 600)
    assert report["drawn"]["n"] == 70 and report["drawn"]["per_role"] == {"sample": 60, "reserve": 10}
    assert sum(report["drawn"]["per_year"].values()) == 70 and report["module_version"] == ns.MODULE_VERSION


def test_selection_is_reproducible_and_depends_on_the_seed(selected):
    rows, records, _ = selected
    again, _ = ns.select_dutch_human(rows, n=60, n_reserve=10)
    other, _ = ns.select_dutch_human(rows, n=60, n_reserve=10, seed=43)
    assert [r["id"] for r in again] == [r["id"] for r in records]
    assert [r["id"] for r in other] != [r["id"] for r in records]


def test_selected_texts_are_in_the_composed_unicode_form(selected):
    rows, records, _ = selected
    assert any("́" in r["content"] for r in rows)                   # the stand-in file is in NFKD, like the real one
    assert all(unicodedata.is_normalized("NFC", r["text"]) for r in records)
    assert any("één" in r["text"] and "coöperatie" in r["text"] for r in records)


def test_too_few_candidates_is_an_error(selected):
    rows, _, _ = selected
    with pytest.raises(ValueError, match="only .* candidates"):
        ns.select_dutch_human(rows, n=100_000)


# ---------------- the stand-ins themselves (so that the dry run means something) ----------------

def test_standin_texts_pass_as_dutch_news_text():
    text = article(random.Random(3), 220)
    assert q.detect_language(text) == "nl" and q.max_sentence_repeats(text) == 1 and why(text) is None


def test_standin_generators_give_good_and_faulty_texts():
    chat = StandInChat("openai")
    row = lambda seed: {"id": "x", "language": "nl", "finish_reason": "stop",        # noqa: E731
                        "text_raw": chat.chat("Task: Write a news article", 1.0, 0.95, 512, seed)["text"]}
    problems = lambda seed: q.check_generated([row(seed)])[0][0]["problems"]         # noqa: E731
    assert problems(1) == [] and problems(18) == ["too_short"] and problems(22) == ["repeated_sentence"]
    head = chat.chat("Write a news headline in Dutch for the following news article.", 0.0, 1.0, 96, 5)
    assert 3 <= len(head["text"].split()) <= 20 and head["finish_reason"] == "stop"
    assert StandInChat("llama").top_k == 50 and not hasattr(chat, "top_k")

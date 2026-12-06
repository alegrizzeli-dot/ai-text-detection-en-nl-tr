"""The three rules decided on 20 Nov 2026 (D21 parts a and b, D22), and the proof that the code
with these rules switched off still builds what code version 2026-11-17 built."""
import hashlib
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import dataset as ds  # noqa: E402
import quality as ql  # noqa: E402
import textprep as tp  # noqa: E402
from make_nos_standins import article  # noqa: E402
from test_dataset import make_language, make_text  # noqa: E402

# built by the unchanged package thesis_code_2026-11-17b.zip from the invented data of make_language(20, 6)
SHA_OF_THE_2026_11_17_BUILD = "9d181b9d318260cb0ecb503521d2b70044373f2206a40cea3a24cd50fa639160"


def write_language(folder, human, ai, headlines, lang="tr"):
    tp.write_jsonl(str(folder / f"human_{lang}.jsonl"), human)
    tp.write_jsonl(str(folder / f"headlines_{lang}.jsonl"), [{"id": k, **v} for k, v in headlines.items()])
    for g in ds.GENERATORS:
        tp.write_jsonl(str(folder / f"ai_{lang}_{g}.jsonl"), list(ai[g].values()))


# ---------------- with the rules off, nothing has changed ----------------

def test_rules_off_builds_exactly_the_dataset_of_code_version_2026_11_17(tmp_path):
    human, ai, headlines = make_language(n_sample=20, n_reserve=6)
    write_language(tmp_path, human, ai, headlines)
    for rules in (None, ds.NO_NEW_RULES):
        report = ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20, rules=rules,
                                  count_tokens=lambda texts: [2 * len(t.split()) for t in texts])
        assert report["rules"]["rules_of_20_nov"] == ds.NO_NEW_RULES and "rules_of_20_nov" not in report
        assert hashlib.sha256((tmp_path / "dataset_v1.jsonl").read_bytes()).hexdigest() == SHA_OF_THE_2026_11_17_BUILD
    rows = tp.read_jsonl(str(tmp_path / "dataset_v1.jsonl"))
    assert "n_opening_words_removed" not in rows[0] and "n_title_words_removed" not in rows[0]


def test_default_arguments_are_the_old_behaviour():
    raw = ("Rutte zal Poetin confronteren met eis om Russische homowet te schrappen tijdens ontmoeting in Sotsji\n\n"
           "DEN HAAG - Premier Rutte reist morgen af. Hij spreekt daar met de president.")
    old, flags = tp.clean_generated(raw, "stop")
    assert old.startswith("Rutte zal Poetin confronteren") and "title_dropped_as" not in flags      # 15 words: the old rule keeps it
    assert tp.clean_generated(raw, "stop", headline="x", drop_title=False)[0] == old
    text, counts = tp.repair_formatting("DEN HAAG - Premier Rutte reist morgen af.")
    assert text.startswith("DEN HAAG - ") and "opening_removed" not in counts
    assert set(ds.NO_NEW_RULES) == set(ds.RULES_V1_1) and not any(ds.NO_NEW_RULES.values()) and all(ds.RULES_V1_1.values())
    assert ds.CODE_VERSION == "2026-11-20"


# ---------------- D21 part a: the title line ----------------

HEADLINE = "Rutte zal Poetin confronteren met eis om Russische homowet te schrappen tijdens ontmoeting in Sotsji"
BODY = "Premier Rutte reist morgen naar Sotsji. Hij spreekt daar met de Russische president over de wet."


@pytest.mark.parametrize("line, headline, expected", [
    (HEADLINE, HEADLINE, "headline"),                                                  # 15 words, no final mark
    ('Onderzoek naar MH17-ramp in "moeilijkste fase": wie is verantwoordelijk?',
     'Onderzoek naar MH17-ramp in "moeilijkste fase": wie is verantwoordelijk?', "headline"),      # ends in a question mark
    ("Griekse autoriteiten maken grote fouten in zaak moordverdachte Hussein K.",
     "Griekse autoriteiten maken grote fouten in zaak moordverdachte Hussein K.", "headline"),
    ("Titel: Herdenking van een jaar staatsgreep in Turkije", "iets heel anders", "label"),
    ("Title: Senate passes the budget after a long night.", None, "label"),
    ("Başlık: Meclis bütçeyi kabul etti", None, "label"),
    ("BAŞLIK: Meclis bütçeyi kabul etti.", None, "label"),
    ("**Headline:** Senate passes the budget", None, "label"),
    ("Kopzorgen: de minister weet het niet meer.", None, None),                         # a word that only starts like a label
    ("Ongewenst gedrag op mbo-scholen neemt toe: minister spreekt van 'trendbreuk'", "Een andere kop", "no_final_mark"),
    ("Kabinet wil het aantal Kamerleden verminderen van 150 naar 100 in de Tweede Kamer en van 75 naar 50 in de Eerste Kamer",
     None, "no_final_mark"),                                                           # 24 words
    ("De informateur is inmiddels aan de slag om te onderzoeken of de gesprekken kunnen worden hervat.",
     "Informateur zoekt naar mogelijkheden om gesprekken te hervatten", None),         # a sentence that resembles the headline
    ("AMSTERDAM - Vier verdachten zijn aangehouden na de explosies bij twee supermarkten.", "Vier verdachten aangehouden", None),
    (" ".join(["woord"] * 31), None, None),                                            # 31 words without a final mark: a paragraph
])
def test_title_reason(line, headline, expected):
    assert tp.title_reason(line, headline) == expected


def test_title_line_is_dropped_whatever_its_length():
    for title in (HEADLINE,                                                            # longer than 14 words
                  "Minister spreekt van 'trendbreuk'",                                 # short, ends in a quotation mark
                  "Wordt dit de warmste zomer ooit?",                                  # is the headline, ends in a question mark
                  "Titel: " + HEADLINE):
        raw = f"**{title}**\n\n{BODY}\n\nDe ontmoeting duurt twee dagen."
        text, flags = tp.clean_generated(raw, "stop", headline=title.replace("Titel: ", ""), drop_title=True)
        assert text == BODY + " De ontmoeting duurt twee dagen.", title
        assert flags["dropped_lines"] == 1
    # the short title without a final mark was already dropped by the rule of 14 Nov: no new-rule flag for it
    text, flags = tp.clean_generated("Rutte naar Sotsji\n\n" + BODY, "stop", headline="Rutte naar Sotsji", drop_title=True)
    assert text == BODY and "title_dropped_as" not in flags and flags["dropped_lines"] == 1


def test_title_and_a_second_heading_line_are_both_dropped_but_text_is_not():
    deck = "De premier wil dat de Russische regering de omstreden wet intrekt en zegt dat hij dit ook persoonlijk zal vragen"
    raw = f"{HEADLINE}\n{deck}\n\n{BODY}\n\nTussenkop\n\nDe ontmoeting duurt twee dagen."
    text, flags = tp.clean_generated(raw, "stop", headline=HEADLINE, drop_title=True)
    assert text == BODY + " De ontmoeting duurt twee dagen." and flags["dropped_lines"] == 3
    # after the first line of article text, a long line without a final mark is text again
    raw = f"{HEADLINE}\n\n{BODY}\n\n{deck}\n\nSlotzin van het artikel."
    assert deck in tp.clean_generated(raw, "stop", headline=HEADLINE, drop_title=True)[0]


def test_title_rule_leaves_article_text_alone():
    one_line = BODY
    assert tp.clean_generated(one_line, "stop", headline=HEADLINE, drop_title=True)[0] == one_line       # one line: nothing to drop
    long_start = " ".join(["Dit"] + ["woord"] * 48) + " zonder eindteken"                               # a 50-word paragraph
    raw = f"{long_start}\n\n{BODY}"
    assert tp.clean_generated(raw, "stop", headline=HEADLINE, drop_title=True)[0].startswith("Dit woord")
    cut_off = f"{HEADLINE}\n\nPremier Rutte reist morgen naar Sotsji en spreekt daar met de"            # stopped at the token limit
    text, flags = tp.clean_generated(cut_off, "length", headline=HEADLINE, drop_title=True)
    # the title goes; the last line, cut off by the token limit, is never taken for a title
    assert flags["title_dropped_as"] == "headline" and text == "Premier Rutte reist morgen naar Sotsji en spreekt daar met de"


def test_check_generated_passes_the_headline_and_counts_new_removals():
    body = make_text(7, 17)
    rows = [{"id": "a", "language": "tr", "headline": "Uzun bir başlık " * 5, "finish_reason": "stop",
             "text_raw": ("Uzun bir başlık " * 5).strip() + "\n\n" + body},
            {"id": "b", "language": "tr", "headline": "Kısa başlık", "finish_reason": "stop", "text_raw": "Kısa başlık\n\n" + body}]
    old, summary_old = ql.check_generated(rows)
    new, summary_new = ql.check_generated(rows, drop_title=True)
    assert old[0]["text"].startswith("Uzun bir başlık") and new[0]["text"] == body == new[1]["text"] == old[1]["text"]
    assert "titles_dropped_by_new_rule" not in summary_old and summary_new["titles_dropped_by_new_rule"] == {"headline": 1}
    assert new[0]["flags"]["title_words"] == 15


# ---------------- D21 part b: an opening place and dash ----------------

OPENINGS = {
    "AMSTERDAM - De politie heeft drie mannen aangehouden.": ("AMSTERDAM", {"n_words": 1, "capitals": True, "digit": False, "bracket": False}),
    "Den Haag - Het kabinet komt met een plan.": ("Den Haag", {"n_words": 2, "capitals": False, "digit": False, "bracket": False}),
    "Velsen, 12 oktober 2023 - De tunnel blijft dicht.": ("Velsen, 12 oktober 2023", {"n_words": 4, "capitals": False, "digit": True, "bracket": False}),
    "Washington, D.C. - De regering heeft een schip in beslag genomen.": ("Washington, D.C.", {"n_words": 2, "capitals": False, "digit": False, "bracket": False}),
    "DEN OEVER (ANP) - Een vissersboot is gezonken.": ("DEN OEVER (ANP)", {"n_words": 3, "capitals": True, "digit": False, "bracket": True}),
    "Alphen aan den Rijn - De brug is weer open.": ("Alphen aan den Rijn", {"n_words": 4, "capitals": False, "digit": False, "bracket": False}),
    "'s-Hertogenbosch - De rechtbank doet morgen uitspraak.": ("'s-Hertogenbosch", {"n_words": 1, "capitals": False, "digit": False, "bracket": False}),
    "Terschelling, Ameland en Schiermonnikoog - De Kustwacht waarschuwt.": ("Terschelling, Ameland en Schiermonnikoog", {"n_words": 4, "capitals": False, "digit": False, "bracket": False}),
    "WASHINGTON - The Senate passed the bill on Tuesday.": ("WASHINGTON", {"n_words": 1, "capitals": True, "digit": False, "bracket": False}),
    "UNITED NATIONS - Diplomats met for a second day.": ("UNITED NATIONS", {"n_words": 2, "capitals": True, "digit": False, "bracket": False}),
    "ANKARA (AA) - Cumhurbaşkanı yarın açıklama yapacak.": ("ANKARA (AA)", {"n_words": 2, "capitals": True, "digit": False, "bracket": True}),
    "İstanbul, 15 Mart 2023 - Belediye yeni hattı açtı.": ("İstanbul, 15 Mart 2023", {"n_words": 4, "capitals": False, "digit": True, "bracket": False}),
    'New York, 16 november 2011 - "We blijven hier", zeggen de betogers.': ("New York, 16 november 2011", {"n_words": 5, "capitals": False, "digit": True, "bracket": False}),
}
NOT_OPENINGS = [
    "De minister - die gisteren aftrad - heeft spijt van zijn woorden.",          # ordinary words before the dash
    "Rutte - die morgen naar Brussel reist - wil er niets over zeggen.",          # a lower-case word follows the dash
    "Brussel is vandaag - anders dan gisteren - rustig gebleven.",
    "Amsterdam - de hoofdstad - telt steeds meer inwoners.",
    "Vandaag: Amsterdam - De politie heeft drie mannen aangehouden.",             # a label with a colon comes first
    "Het is gebeurd. Amsterdam - De politie heeft drie mannen aangehouden.",      # a sentence ends before the dash
    "Een Twee Drie Vier Vijf Zes Zeven - De opening is te lang.",                 # seven words before the dash
    "Zuid-Afrika wil de regels voor toeristen versoepelen.",                      # a hyphen inside a word
    "2023 - Het jaar begon met storm.",                                           # a number alone is not a place
    "- De regel begint met een streepje.",
    "De politie heeft drie mannen aangehouden na een overval in Amsterdam - Zuid.",    # the dash comes after the first 8 words
    "Amsterdam -",
]


@pytest.mark.parametrize("text", list(OPENINGS))
def test_opening_is_found_and_removed(text):
    lead, description = OPENINGS[text]
    assert tp.find_opening(text) == description
    rest, found = tp.remove_opening(text)
    assert found == description and text == f"{lead} - {rest}" and rest[0].isupper() or rest[0] == '"'
    assert tp.find_opening(rest) is None                                          # nothing more to remove


@pytest.mark.parametrize("text", NOT_OPENINGS)
def test_running_text_is_not_an_opening(text):
    assert tp.find_opening(text) is None and tp.remove_opening(text) == (text, None)


def test_opening_rule_has_a_known_limit():
    # Two names around a free-standing dash look like a place line. One Turkish human text of v1.0 at most
    # can be affected (0.1% had a dash among the first 8 words); the build report counts every removal.
    assert tp.remove_opening("Fenerbahçe - Galatasaray derbisi bu akşam oynanacak.")[0] == "Galatasaray derbisi bu akşam oynanacak."


def test_repair_formatting_removes_the_opening_only_when_asked():
    text = "DEN HAAG - Het kabinet komt met een plan.Dat zei de premier."
    plain, counts = tp.repair_formatting(text)
    assert plain == "DEN HAAG - Het kabinet komt met een plan. Dat zei de premier." and "opening_removed" not in counts
    fixed, counts = tp.repair_formatting(text, opening=True)
    assert fixed == "Het kabinet komt met een plan. Dat zei de premier." and counts["opening_removed"]["n_words"] == 2
    same, counts = tp.repair_formatting("Het kabinet komt met een plan.", opening=True)
    assert same == "Het kabinet komt met een plan." and counts["opening_removed"] is None


def test_opening_rule_on_random_texts_only_removes_a_prefix():
    rng = random.Random(3)
    for k in range(200):
        text = make_text(k, rng.randint(3, 12))
        if k % 3 == 0:
            text = rng.choice(["ANKARA", "İzmir", "Van, 3 Mayıs", "New York"]) + " - " + text
        rest, found = tp.remove_opening(text)
        assert text.endswith(rest) and (found is None) == (rest == text)
        assert (k % 3 == 0) == (found is not None)


# ---------------- D22: the rules of the Dutch source on both texts of a pair ----------------

def dutch_pair(seed, ai_extra="", human_extra=""):
    rng = random.Random(seed)
    rec = {"id": f"nl_nos{seed:06d}", "language": "nl", "source": "NOS/dutch-news-articles", "role": "sample",
           "generator": "gpt-4o-mini", "text": tp.normalize_text(article(rng, 200) + human_extra)}
    ai = {"id": rec["id"], "language": "nl", "generator": "gpt-4o-mini", "model": "m", "attempt": 0, "finish_reason": "stop",
          "headline": "Kabinet komt met plan", "text_raw": tp.normalize_text(article(rng, 200) + ai_extra)}
    return rec, ai


def test_source_rule_only_exists_for_dutch_and_skips_the_title_rule():
    assert ds.source_rule("nl", "Het plan is klaar. De conclusie: Nederland moet meer doen.") == "colon_before_new_sentence"
    assert ds.source_rule("nl", "Het plan is klaar. Nederland moet meer doen.") is None
    assert ds.source_rule("en", "The plan is ready. The conclusion: England must do more.") is None
    assert ds.source_rule("tr", "Plan hazır. Sonuç: Türkiye daha fazlasını yapmalı.") is None


def test_dutch_pair_without_a_rule_match_is_kept_and_the_rule_can_be_switched_off():
    rec, ai = dutch_pair(11)
    assert ds._try_pair(rec, ai, "kop", rules=ds.RULES_V1_1)[0] is not None
    first = tp.split_sentences(ai["text_raw"])[0]
    ai["text_raw"] = ai["text_raw"].replace(first, first[:-1] + ": Nederland telt mee.", 1)
    assert ds._try_pair(rec, ai, "kop", rules=ds.RULES_V1_1)[0] is None
    assert ds._try_pair(rec, ai, "kop", rules=ds.NO_NEW_RULES)[0] is not None and ds._try_pair(rec, ai, "kop")[0] is not None


def test_source_rule_is_checked_on_the_final_texts_of_both_classes():
    for seed in range(20, 26):
        rec, ai = dutch_pair(seed)
        first = tp.split_sentences(ai["text_raw"])[0]
        ai["text_raw"] = ai["text_raw"].replace(first, first[:-1] + ": Nederland telt mee.", 1)      # early in the text: survives the cut
        pair, why = ds._try_pair(rec, ai, "kop", rules=ds.RULES_V1_1)
        assert pair is None and why == "ai_final:source_rule:colon_before_new_sentence"
        rec2, ai2 = dutch_pair(seed)
        first = tp.split_sentences(rec2["text"])[0]
        rec2["text"] = rec2["text"].replace(first, first[:-1] + ": Nederland telt mee.", 1)
        assert ds._try_pair(rec2, ai2, "kop", rules=ds.RULES_V1_1) == (None, "human_final:source_rule:colon_before_new_sentence")


# ---------------- the build with the rules on ----------------

def make_language_with_openings(n_sample=20, n_reserve=6):
    """The invented Turkish data, with a long title and a place line in every second AI text and a place
    line in every third human text."""
    human, ai, headlines = make_language(n_sample=n_sample, n_reserve=n_reserve)
    for k, rec in enumerate(human):
        if k % 3 == 0:
            rec["text"] = "ANKARA - " + rec["text"]
    for g in ds.GENERATORS:
        for k, (rid, row) in enumerate(sorted(ai[g].items())):
            headlines[rid] = {"headline": f"Hükümetin açıkladığı yeni ekonomi programı {k} numaralı toplantıda bütün ayrıntılarıyla "
                                          "kamuoyuna duyuruldu ve geniş yankı uyandırdı"}
            row["headline"] = headlines[rid]["headline"]
            body = row["text_raw"].split("\n\n", 1)[1]
            if k % 2 == 0:
                row["text_raw"] = f"**{row['headline']}**\n\nİSTANBUL (AA) - {body}"
    return human, ai, headlines


def test_build_with_the_rules_of_v1_1_removes_titles_and_openings_and_counts_them(tmp_path):
    human, ai, headlines = make_language_with_openings()
    write_language(tmp_path, human, ai, headlines)
    old = ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20, version="old")
    new = ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20, version="new", rules=ds.RULES_V1_1,
                           report_name="dataset_report_new.json")
    assert old["complete"] and new["complete"] and (tmp_path / "dataset_report_new.json").exists()
    assert new["rules"]["rules_of_20_nov"] == ds.RULES_V1_1 and old["rules"]["rules_of_20_nov"] == ds.NO_NEW_RULES
    rows_old, rows_new = tp.read_jsonl(str(tmp_path / "dataset_old.jsonl")), tp.read_jsonl(str(tmp_path / "dataset_new.jsonl"))
    title_start = "Hükümetin açıkladığı yeni ekonomi programı"
    assert sum(r["text"].startswith(title_start) for r in rows_old) == 20           # the old rule kept the 16-word titles
    assert sum(r["text"].startswith("ANKARA - ") for r in rows_old) > 0
    assert not any(r["text"].startswith((title_start, "ANKARA - ", "İSTANBUL (AA) - ")) for r in rows_new)
    assert old["description"]["tr|human"]["share_dash_in_first_8_words"] > 0.3
    assert all(new["description"][k]["share_dash_in_first_8_words"] == 0 for k in new["description"])
    counts = new["rules_of_20_nov"]
    assert counts["titles_removed_by_new_rule"]["tr|gpt-4o-mini"] == {"n": 20, "texts": 10, "headline": 10}
    assert counts["openings_removed"]["tr|llama-3-8b"]["texts"] == 10 and counts["openings_removed"]["tr|llama-3-8b"]["with_bracket"] == 10
    n_human = sum(1 for r in rows_new if r["generator"] == "human" and r["n_opening_words_removed"] == 1)
    assert counts["openings_removed"]["tr|human"]["texts"] == n_human > 0 and counts["openings_removed"]["tr|human"]["words_1"] == n_human
    ai_rows = [r for r in rows_new if r["label"] == 1]
    title_words = tp.word_count(next(iter(headlines.values()))["headline"])       # 16: more than the 14 of the old rule
    assert title_words > 14 and sum(r["n_title_words_removed"] == title_words for r in ai_rows) == 20
    assert sum(r["n_opening_words_removed"] == 2 for r in ai_rows) == 20
    assert all(r["n_title_words_removed"] == 0 for r in rows_new if r["label"] == 0)
    assert "n_opening_words_removed" not in rows_old[0]
    # the first-attempt check of the report uses the same cleaning as the build
    assert new["first_attempt_qc"]["tr|gpt-4o-mini"]["rejected"] == 0


def test_build_rejects_rules_with_unknown_keys(tmp_path):
    human, ai, headlines = make_language(n_sample=20, n_reserve=6)
    write_language(tmp_path, human, ai, headlines)
    with pytest.raises(AssertionError):
        ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20, rules={"titles": True})

"""The scan for surface differences between the classes (src/cue_scan.py).

Two things are tested: that each count finds what is planted, and that the result of `scan`
holds no word of any text (numbers, code points and token shapes only).
"""
import itertools
import json
import random
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import cue_scan as cs  # noqa: E402
import dataset as ds  # noqa: E402
import textprep as tp  # noqa: E402
import make_build_standins as mb  # noqa: E402

MARKERS = ("Zzqfirst", "zzqsecond", "zzqclosing", "zzqshared", "zzqmiddle")


def row(text, lang="en", generator="gpt-4o-mini", label=1, pair="p1", split="train", cut=False, tokens=None):
    r = {"text_id": f"{pair}_{'a' if label else 'h'}", "pair_id": pair, "language": lang, "pair_generator": generator,
         "split": split, "label": label, "generator": generator if label else "human", "was_cut": cut, "text": text}
    if tokens is not None:
        r["n_tokens_falcon"] = tokens
    return r


def planted_rows(n=30, lang="en"):
    """n pairs per generator. The AI texts have longer sentences, a favourite opening, a favourite last
    sentence and a letter the human texts never have; six human texts share one sentence; one human
    text hides a zero-width space. Every planted word starts with "zzq" so that a leak can be found."""
    rng = random.Random(7)
    rows = []
    for g, k in itertools.product(("gpt-4o-mini", "llama-3-8b"), range(n)):
        split = ("train", "val", "test")[k % 3]
        short = [" ".join(rng.sample(mb.EN_POOL, 1)[0].split()[:4]) + "." for _ in range(12)]        # four words: too short to count as shared
        human = "WASHINGTON said so. " * (k % 5 == 0) + " ".join(short)
        if k < 6:
            human += " This zzqshared line closes many of the human texts here."
        if k == 7:
            human = human.replace(" ", " ​", 1)
        long = [s.rstrip(".") + " and " + t.lower() for s, t in zip(rng.sample(mb.EN_POOL, 6), rng.sample(mb.EN_POOL, 6))]
        ai = ("Zzqfirst zzqsecond " if k % 2 == 0 else "Then again ") + " ".join(long) + " fâcade is zzqmiddle here."
        if k % 3 == 0:
            ai += " Zzqclosing remarks end this text."
        rows.append(row(human, lang, g, 0, f"{lang}_{g}_{k}", split, cut=k % 2 == 0, tokens=2 * len(human.split())))
        rows.append(row(ai, lang, g, 1, f"{lang}_{g}_{k}", split, cut=False, tokens=3 * len(ai.split())))
    return rows


# ---------------- the two small tools ----------------

def test_auc_is_the_share_of_pairs_ordered_the_right_way():
    assert cs.auc([3, 4, 5], [0, 1, 2]) == 1.0
    assert cs.auc([0, 1, 2], [3, 4, 5]) == 0.0
    assert cs.auc([1, 1, 1], [1, 1, 1]) == 0.5
    rng = random.Random(3)
    pos, neg = [rng.randint(0, 9) for _ in range(40)], [rng.randint(0, 7) for _ in range(31)]
    by_hand = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))
    assert cs.auc(pos, neg) == pytest.approx(by_hand, abs=1e-12)
    assert cs.auc([], [1]) != cs.auc([], [1])              # nothing to compare: not a number


@pytest.mark.parametrize("token, shape", [
    ("Amsterdam", "Aa"), ("NOS", "AA"), ("A", "A"), ("U.S.", "A.A."), ("iPhone", "aAa"), ("2023", "9"), ("COVID-19", "AA-9"),
    ("(AP)", "(AA)"), ("İstanbul'da", "Aa'a"), ("'s-Hertogenbosch", "'a-Aa"), ("-", "-"), ("12,5%", "9,9%"), ('"De', '"Aa'),
    ("中文", "x"), ("été", "a"), ("word.", "a."), ("ÇOK", "AA"), ("ğüşiöç", "a"),
])
def test_token_shape_keeps_the_form_and_no_letter(token, shape):
    assert cs.token_shape(token) == shape


def test_token_shape_never_returns_a_letter_or_digit_of_the_text():
    rng = random.Random(1)
    alphabet = "abcçdefgğhıijklmnoöprsştuüvyzABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ0123456789éëïâñßдж中"
    for _ in range(300):
        token = "".join(rng.choice(alphabet + ".,-'\"()") for _ in range(rng.randint(1, 12)))
        assert not [ch for ch in cs.token_shape(token) if ch.isalnum() and ch not in "Aax9"], token


# ---------------- single numbers and their separation ----------------

def test_text_properties_of_a_small_text():
    p = cs.text_properties('The NATO summit ended in 2023. "We agreed," she said; 12 of 30 members did not (yet).', n_tokens=40)
    assert p["words"] == 17 and p["sentences"] == 2 and p["words per sentence"] == 8.5
    assert p["first sentence (words)"] == 6 and p["last sentence (words)"] == 11
    assert p["longest sentence (words)"] == 11 and p["shortest sentence (words)"] == 6
    assert p["words in capitals"] == 1 and p["numbers"] == 3 and p["years"] == 1
    assert p["semicolons per 100 words"] == pytest.approx(100 / 17) and p["double quotation marks per 100 words"] == pytest.approx(200 / 17)
    assert p["Falcon tokens"] == 40 and p["Falcon tokens per word"] == pytest.approx(40 / 17)
    assert "Falcon tokens" not in cs.text_properties("One sentence only.")


def test_separation_finds_the_planted_difference_and_leaves_the_test_part_out():
    rows = planted_rows()
    sep = cs.separation(rows)
    assert set(sep) == {"en|gpt-4o-mini", "en|llama-3-8b"}
    cell = sep["en|gpt-4o-mini"]
    assert cell["n_pairs"] == 20 and cell["splits"] == ["train", "val"]            # 30 pairs, a third of them in the test part
    wps = cell["properties"]["words per sentence"]
    assert wps["auc"] == 1.0 and wps["median_ai"] > wps["median_human"] and wps["pairs_ai_higher"] == 20
    assert cell["properties"]["full stops per 100 words"]["auc"] == 0.0
    # the test part changes nothing: reverse the classes there and the numbers stay
    flipped = [dict(r, label=1 - r["label"]) if r["split"] == "test" else r for r in rows]
    assert cs.separation(flipped) == sep
    assert cs.separation(rows, splits=("train", "val", "test"))["en|gpt-4o-mini"]["n_pairs"] == 30


def test_separation_works_without_token_counts():
    rows = [{k: v for k, v in r.items() if k != "n_tokens_falcon"} for r in planted_rows(9)]
    assert "Falcon tokens" not in cs.separation(rows)["en|gpt-4o-mini"]["properties"]


# ---------------- characters ----------------

def test_characters_lists_what_one_class_has_and_the_other_lacks():
    chars = cs.characters(planted_rows())["en"]
    assert chars["n"] == {"human": 60, "gpt-4o-mini": 30, "llama-3-8b": 30}
    only_ai = {e["code_point"]: e["texts"] for e in chars["only_in_ai_texts"]}
    assert only_ai["U+00E2"] == {"gpt-4o-mini": 30, "llama-3-8b": 30}
    assert [e["code_point"] for e in chars["only_in_human_texts"]] == ["U+200B"]
    listed = {e["code_point"] for e in chars["characters"]}
    assert "U+002E" in listed and not listed & {"U+0041", "U+0061", "U+0030", "U+0020"}       # no plain letter, digit or space
    top = chars["characters"][0]
    assert top["code_point"] == "U+00E2" and top["largest_gap"] == 1.0 and top["name"] == "LATIN SMALL LETTER A WITH CIRCUMFLEX"


def test_spacing_and_invisible_characters_are_counted():
    rows = [row("Soft­hyphen here. Two  spaces.", label=0, pair="a"), row("No break space .", label=0, pair="b"),
            row("Clean text here.", label=1, pair="a"), row("Zero​width and a line separator.", label=1, pair="b")]
    out = cs.spacing_and_invisible(rows)
    assert out["en|human"] == {"n": 2, "invisible_or_control_character": 1, "space_character_other_than_the_plain_space": 1,
                               "two_spaces_in_a_row": 1, "space_before_comma_or_final_mark": 1, "space_at_start_or_end": 0,
                               "by_code_point": {"U+00A0": 1, "U+00AD": 1}}
    assert out["en|gpt-4o-mini"]["invisible_or_control_character"] == 1 and out["en|gpt-4o-mini"]["by_code_point"] == {"U+200B": 1, "U+2028": 1}


# ---------------- starts and ends ----------------

def test_position_shapes_show_a_start_that_one_class_has():
    shapes = cs.position_shapes(planted_rows())["en"]
    first = {e["shape"]: e["share"] for e in shapes["first_token"]["shapes"]}
    assert first["AA"] == {"human": 0.2, "gpt-4o-mini": 0.0, "llama-3-8b": 0.0}          # "WASHINGTON" opens every fifth human text
    assert shapes["first_token"]["shapes"][0]["shape"] == "AA"                              # the largest gap comes first
    assert all(len(e["shape"].split(" ")) == 3 for e in shapes["last_3_tokens"]["shapes"])
    assert all(max(e["share"].values()) >= 0.02 for e in shapes["first_3_tokens"]["shapes"])            # rare shapes are not listed
    gaps = [e["largest_gap"] for e in shapes["first_3_tokens"]["shapes"]]
    assert gaps == sorted(gaps, reverse=True)


def test_favourite_starts_give_shares_and_no_words():
    fav = cs.favourite_starts(planted_rows())["en"]
    gpt = fav["first_2_words"]["gpt-4o-mini"]
    assert gpt["n"] == 30 and gpt["top1"] == 0.5 and gpt["top5"] == 1.0 and gpt["same_starts_in"]["human"] == {"top1": 0.0, "top5": 0.0}
    assert gpt["same_starts_in"]["llama-3-8b"]["top1"] == 0.5
    closing = fav["last_sentence_first_2_words"]["gpt-4o-mini"]
    assert closing["top1"] == 0.3333 and closing["same_starts_in"]["human"]["top1"] == 0.0             # every third AI text closes alike
    whole = fav["last_sentence_first_2_words_whole_texts_only"]
    assert whole["human"]["n"] == 30 and whole["gpt-4o-mini"]["n"] == 30                    # half of the human texts were cut
    assert not any(m.lower() in json.dumps(fav).lower() for m in MARKERS)


def test_shared_sentences_find_a_line_that_many_texts_carry():
    rows = planted_rows()
    out = cs.shared_sentences(rows)
    human = out["en|human"]
    assert human["sentences_in_5_or_more_texts"] == 1 and human["most_texts_with_the_same_sentence"] == 12       # 6 per generator
    assert human["texts_with_such_a_sentence"] >= 12
    assert out["en|gpt-4o-mini"]["texts_that_share_a_sentence_with_a_human_text"] == 0
    copy = rows + [row(rows[0]["text"], label=1, pair="copy")]
    assert cs.shared_sentences(copy)["en|gpt-4o-mini"]["texts_that_share_a_sentence_with_a_human_text"] == 1


# ---------------- leftovers ----------------

@pytest.mark.parametrize("name, hit, miss", [
    ("asterisk", "The journal *Nature* said so.", "The journal Nature said so."),
    ("asterisks_around_words", "The journal *Nature* said so.", "A star * alone and 3 * 4."),
    ("underscore_at_the_edge_of_a_word", "This is _very_ odd.", "The file my_notes is here."),
    ("hash_sign", "Tagged #news today.", "Number 5 today."),
    ("hash_sign_directly_before_a_word", "Tagged #news today.", "A heading mark # stayed."),
    ("hash_sign_followed_by_a_space", "A heading mark # stayed.", "Tagged #news today."),
    ("square_bracket", "He said [sic] it.", "He said (sic) it."),
    ("curly_bracket", "Dear {name}, hello.", "Dear name, hello."),
    ("tag_in_angle_brackets", "A <b>bold</b> word.", "Five < six and a > b."),
    ("html_entity", "Fish &amp; chips.", "Fish & chips; more."),
    ("web_address_or_at_sign", "See www.example.org now.", "See the website now."),
    ("numbered_item_at_a_sentence_start", "Two points. 1. The first one.", "It grew by 1.5 per cent."),
    ("bullet_character", "Points: • one", "Points: one"),
    ("vertical_bar", "News | Sport", "News and sport"),
    ("three_dots", "Well... no.", "Well. No."),
    ("two_hyphens_in_a_row", "LONDON -- The city", "LONDON - The city"),
    ("repeated_question_or_exclamation_mark", "Really?!", "Really?"),
    ("first_token_ends_with_a_colon", "Title: something happened.", "Something happened: here."),
    ("starts_with_a_quotation_mark", '"We go," he said.', 'He said: "We go."'),
    ("starts_with_a_digit", "41 per cent agreed.", "About 41 per cent agreed."),
    ("starts_with_a_bracket", "(Reuters) The city", "The city (Reuters)"),
    ("ends_with_a_quotation_mark_or_bracket", 'He said: "We go."', '"We go," he said.'),
    ("free_standing_dash_among_the_first_8_tokens", "In a turn of events - the city", "A well-known city and nine more words came - late"),
    ("other_token_of_marks_only_among_the_first_8_tokens", "LONDON -- The city", "LONDON - The city"),
    ("colon_among_the_first_4_tokens", "In the news: two things", "Nothing in the first four words: here"),
    ("place_line_left_by_the_rule_of_20_nov", "Den Haag - The cabinet met.", "The cabinet met in Den Haag."),
    ("first_token_in_capitals_2_to_4_letters", "NASA chose a lander.", "Nasa chose a lander."),
    ("first_token_in_capitals_5_or_more_letters", "BERNIER, 26 September. News.", "NASA chose a lander."),
    ("three_words_in_capitals_in_a_row", "Then BREAKING NEWS NOW came.", "Then BREAKING news NOW came."),
    ("odd_number_of_double_quotation_marks", 'He said: "We go. And then nothing.', 'He said: "We go." And then nothing.'),
    ("a_year", "It happened in 1999.", "It happened 19990 times."),
    ("a_year_of_2023_or_later", "On 12 October 2023 it rained.", "On 12 October 2022 it rained."),
])
def test_each_leftover_pattern_has_a_hit_and_a_miss(name, hit, miss):
    counts = cs.leftovers([row(hit, label=0, pair="a"), row(miss, label=1, pair="a")])
    assert counts["en|human"]["texts"][name] == 1, name
    assert counts["en|gpt-4o-mini"]["texts"][name] == 0, name


@pytest.mark.parametrize("lang, name, hit, miss", [
    ("en", "names_its_own_outlet", "He told VOA that it rained.", "He told a voa reporter nothing."),
    ("en", "news_agency_name", "According to Reuters it rained.", "According to reports it rained."),
    ("en", "credit_or_source_label", "Reporting by Jane Doe.", "She was reporting from the city."),
    ("en", "pointer_to_the_page", "Click here for more.", "He clicked the button here."),
    ("en", "remark_about_the_task", "As an AI I wrote this, said [Name].", "As an aide she wrote this."),
    ("nl", "names_its_own_outlet", "Dat zegt hij tegen de NOS.", "Dat zegt hij tegen ons."),
    ("nl", "news_agency_name", "Volgens persbureau ANP regende het.", "Volgens de buren regende het."),
    ("nl", "credit_or_source_label", "Foto: Jan Jansen.", "Hij maakte een foto van Jan."),
    ("nl", "pointer_to_the_page", "Lees ook dit bericht.", "Hij leest ook de krant."),
    ("nl", "remark_about_the_task", 'Dat zei [naam] gisteren.', "Dat zei de naamgever gisteren."),
    ("tr", "news_agency_name", "AA muhabirine konuştu.", "Muhabire konuştu."),
    ("tr", "credit_or_source_label", "Kaynak: Anadolu.", "Kaynak bulundu."),
    ("tr", "pointer_to_the_page", "Haberin devamı için tıklayın.", "Kapıyı tıklattı."),
    ("tr", "remark_about_the_task", "Bir dil modeli olarak yazdım.", "Bir dil öğrendi."),
    ("tr", "remark_about_the_task", "Not: Bu metin bir örnektir.", "Notu aldı ve gitti."),
    ("en", "remark_about_the_task", "Note: this text is an example.", "He took a note and left."),
    ("nl", "remark_about_the_task", "Let op: dit is een voorbeeld.", "Hij let op de weg."),
])
def test_each_phrase_list_has_a_hit_and_a_miss(lang, name, hit, miss):
    counts = cs.leftovers([row(hit, lang=lang, label=0, pair="a"), row(miss, lang=lang, label=1, pair="a")])
    assert counts[f"{lang}|human"]["texts"][name] == 1 and counts[f"{lang}|gpt-4o-mini"]["texts"][name] == 0, name


def test_leftovers_report_every_name_and_how_many_texts_were_shortened():
    out = cs.leftovers(planted_rows())
    names = set(out["en|human"]["texts"])
    assert names == set(cs.LEFTOVER_PATTERNS) | set(cs._custom_leftovers("x")) | set(cs.PHRASES["en"])
    assert out["en|human"]["shortened"] == 30 and out["en|gpt-4o-mini"]["shortened"] == 0
    assert set(cs.PHRASES) == {"en", "nl", "tr"} and len({frozenset(v) for v in cs.PHRASES.values()}) == 1


# ---------------- the whole scan ----------------

def _strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, path)
    elif isinstance(obj, str):
        yield path, obj


def test_the_scan_holds_no_word_of_any_text():
    rows = planted_rows()
    result = cs.scan(rows)
    dumped = json.dumps(result, ensure_ascii=False)
    assert json.loads(dumped) == result                                    # plain data
    assert not [m for m in MARKERS if m.lower() in dumped.lower()]
    words = {w.strip(".,").lower() for r in rows for w in r["text"].split() if len(w.strip(".,")) >= 7}
    for path, value in _strings(result):
        if path.endswith("/code_point"):
            assert re.fullmatch(r"U\+[0-9A-F]{4,6}", value)
        elif path.endswith("/shape"):
            assert not [ch for ch in value if ch.isalnum() and ch not in "Aax9"], value
        elif path.endswith(("/name", "/category")):
            assert value == value.upper() or len(value) == 2               # a Unicode name or a category code
        else:
            assert path.startswith(("/scan/", "/separation/")), (path, value)
        assert value.lower() not in words, (path, value)
    assert result["scan"]["n_texts"] == 120 and result["scan"]["separation_uses_splits"] == ["train", "val"]
    assert result["scan"]["texts_per_split"] == {"test": 40, "train": 40, "val": 40}


def test_strongest_ranks_by_distance_from_one_half():
    top = cs.strongest(cs.scan(planted_rows()), k=3)["en|gpt-4o-mini"]
    assert len(top) == 3 and all(abs(a - 0.5) == 0.5 for _, a, _, _ in top)


def test_for_screen_is_where_the_words_are():
    screen = cs.for_screen(planted_rows())
    assert screen["en|gpt-4o-mini"]["first_2_words"][0] == ("Zzqfirst zzqsecond", 50.0)
    assert screen["en|human"]["first_token_in_capitals"] == [("WASHINGTON", 12)]
    assert screen["en|human"]["sentences_in_most_texts"][0][1] == 12
    assert all(v for v in screen["en|human"]["examples"].values())          # no empty list of examples


def test_scan_of_a_dataset_built_by_the_package(tmp_path):
    folder = str(tmp_path / "data")
    mb.make_language_files(folder, "en", 12, 4, "en_{:06d}", "multitude_v3/voa", 0, human_openings=True)
    mb.make_language_files(folder, "nl", 12, 4, "nl_nos{:06d}", "NOS/dutch-news-articles", 3000)
    mb.make_language_files(folder, "tr", 12, 4, "tr_{:06d}", "trnews-64", 2000)
    report = ds.build_dataset(folder, pairs_per_cell=12, rules=ds.RULES_V1_1, version="v1_1",
                              count_tokens=lambda texts: [2 * len(t.split()) for t in texts])
    assert report["complete"]
    rows = tp.read_jsonl(f"{folder}/dataset_v1_1.jsonl")
    result = cs.scan(rows)
    assert len(result["separation"]) == 6 and set(result["characters"]) == {"en", "nl", "tr"}
    assert all(v["n_pairs"] == 7 for v in result["separation"].values())                    # 5 + 2 of the 12 pairs: train and validation
    assert all(d["texts"]["place_line_left_by_the_rule_of_20_nov"] == 0 for d in result["leftovers"].values())
    assert "Falcon tokens per word" in result["separation"]["tr|llama-3-8b"]["properties"]
    json.dumps(result)

"""Tests of the Turkish source rules (proposed on 21 Nov 2026). The example sentences are of the kinds
found in the Turkish human texts of dataset v1.1; trnews-64 is published under CC BY 4.0."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import dataset as ds  # noqa: E402
import make_build_standins as mb  # noqa: E402
import quality as ql  # noqa: E402
import textprep as tp  # noqa: E402
import tr_source as trs  # noqa: E402

PLAIN = ("İstanbul Emniyet Müdürlüğü, pazar günü saat 09.00'dan itibaren bazı caddelerin trafiğe kapatılacağını bildirdi. "
         "Açıklamada, sürücülerin alternatif yolları kullanması istendi. Vali, \"Gerekli önlemler alındı\" dedi.")

CAUGHT = [
    ("no_final_mark_at_end", "Maçın en skorer ismi 35 sayıyla Boone oldu (Torku Konyaspor)"),
    ("no_final_mark_at_end", "Proje kültürel çeşitliliği hedefliyor. Derginin editörü, \""),
    ("starts_in_capitals", "CUMHURİYET Vahşete döndü İktidarın stratejisinin ardından polis eyleme müdahale etti."),
    ("starts_in_capitals", "PENCERE Çevre ülke değil, merkez ülke olan devletlerin tarihi uzundur."),
    ("starts_in_capitals", "İZMİT- Kandıra karayolunda dün meydana gelen kazada iki kişi yaralandı."),
    ("starts_in_capitals", "DENİZLİ'de bir kişi, iddiaya göre arkadaşını bıçakladı."),
    ("capitals_in_a_row", "Kira istendiği ileri sürüldü. ARSAYI ARKADAŞI BULMUŞTU Deniz Baykal'a bu arazi önerilmişti."),
    ("capitals_in_a_row", "Yazı ortaya çıktı. HAFTALARDIR ELEKTRİKLERİN KESİLMEDİĞİ DİYARBAKIR'DA DA ELEKTRİKLER KESİLDİ Kentte dün akşam."),
    ("capitals_in_a_row", "Turizmciler memnun. KARARI SEVİNÇLE KARŞILADI, TURLAR HEMEN BAŞLADI Bölgede rezervasyonlar arttı."),
    ("starts_in_capitals", "BOTAŞ'taki iddialar üzerine müfettişler görevlendirildi."),           # caught as well: see the rule
    ("suffix_apart", "Vurgun sürüyor. Sadece Marmaris' e, Bodrum'a bakmak yeterli."),
    ("broken_word", "Açıklamada, şirketin a new media ban list hazırladığı öne sürüldü."),      # an English passage
    ("space_inside_quotation_marks", "Bütün sevenlerine başsağlığı diledi. \" Yeri doldurulmaz \" denir ya, öyle biriydi."),
    ("space_inside_quotation_marks", "Yaşadıklarını şöyle anlattı: \" Sabah 6.30'da yola çıktık.\" Sonra sustu."),
    ("space_inside_quotation_marks", "Kitabın adı \"Musiki Tarihi \" olarak açıklandı."),
    ("suffix_apart", "Yazar Yaşar Kemal 'in yoğun bakıma alınması üzüntü yarattı."),
    ("suffix_apart", "Başkan Ömer Ofluoğlu' nun davetlisi olarak kente gelen üyeler toplandı."),
    ("suffix_apart", "Sanatçılar, Kemal Kılıçdaroğlu 'ndan aday çıkarmasını istedi."),
    ("space_before_mark", "Alev Alatlı bir \"yazar\" . Kitapları çok okunuyor."),
    ("backslash", "Kişi olduğu iddia edildi.\\n Tuncay Özkan da duruşmaya katıldı."),
    ("broken_word", "Erdoğan, Münevver Karabulut'u n katil zanlısının teslim olmasını değerlendirdi."),
    ("broken_word", "Siyasette soluklar tutuld u ve herkes açıklamayı bekledi."),
    ("web_address_or_at_sign", "Liste http://100yil100film.gov.tr/ adresinden öğrenilebilir."),
    ("asterisk_bullet_or_square_bracket", "Yanıtlar özetle şöyle: *Kredi kartına taksit yapılması mümkün olacak."),
    ("asterisk_bullet_or_square_bracket", "Son olarak, [şehrin adı] Belediye Başkanı seçim sonuçlarını değerlendirdi."),
    ("column_first_person", "Bu yazımı ilk yarı sonunda yazmaya karar verdim. Sonuç değişmedi."),
    ("column_first_person", "Bana kalırsa sorun başka yerde aranmalı."),
    ("column_first_person", "Yazıma kongreden söz ederek başlamak istiyorum."),
    ("column_first_person", "Merhuma Allah'tan rahmet diliyoruz."),
    ("column_first_person", "Bu konuyu gelecek hafta yeniden yazacağım."),
    ("column_question_mark", "Peki, yazar kimdir? Doğası gereği sorgulayan kişidir."),
    ("column_exclamation_mark", "İstanbullular heyecan içinde! Yeni stat yarın açılıyor."),
    ("column_three_dots", "Günlerden çarşamba, hava yağmurlu... Kentte hayat durmuş gibiydi."),
]

KEPT = [
    PLAIN,
    "O gün Ankara'da toplanan kurul, kararını açıkladı.",                                 # o: the one-letter word of Turkish
    "Bakan, \"Ben bu kararı desteklemiyorum, peki kim destekliyor?\" diye konuştu.",       # first person and ? inside a quotation
    "Sözcü, \"Bekliyoruz... Karar yakında!\" dedi.",                                       # dots and ! inside a quotation
    "Telefonun ekranı 1080 x 1920 piksel çözünürlüğe sahip.",                             # x between two numbers
    "CHP Genel Başkanı Kemal Kılıçdaroğlu, grup toplantısında konuştu.",                  # an abbreviation at the start
    "TBMM Genel Kurulu'nda AKP ve CHP milletvekilleri tasarıyı görüştü.",                  # abbreviations, never three in a row
    "Hikmet Sami Türk, 'Tufan Planı' için açıklama yaptı.",                                # a single quotation mark that opens a name
    "Yardım kampanyasına ilişkin yorum yapan vali, adım adım ilerlediklerini söyledi.",   # yorum, yardım, adım are no verb forms
    "Toplantı 15. kez düzenlendi. 20. dakikada ilk gol geldi.",                            # ordinal numbers
    "Sözcü, seçimlerin AKP'den başlayarak CHP, MHP, BDP sırasıyla değerlendirildiğini söyledi.",   # a list of abbreviations
    "Ülkenin tepesinde IMF, AB, AB Merkez Bankası bulunuyor.",                             # the same, with a name after it
    "Bakan, 'one minute' da dahil bütün konuları değerlendirdi.",                          # da after a closing mark: a word
    "Sürücüler 'kaza geçirdim' ya da 'kaza tehlikesi atlattım' yanıtını verdi.",           # ya da: "or"
    "Araçlar özellikle \"rent a car\" şirketlerinden kiralanıyor.",                        # rent a car
]


@pytest.mark.parametrize("reason,text", CAUGHT)
def test_rule_catches(reason, text):
    assert trs.leave_out_reason(tp.normalize_text(text)) == reason
    assert reason in trs.all_reasons(tp.normalize_text(text))


@pytest.mark.parametrize("text", KEPT)
def test_plain_text_is_kept(text):
    assert trs.leave_out_reason(tp.normalize_text(text)) is None
    assert trs.all_reasons(tp.normalize_text(text)) == []


def test_every_rule_has_a_test_and_a_description():
    assert {r for r, _ in CAUGHT} == set(trs.RULES)
    assert all(isinstance(v, str) and v for v in trs.RULES.values())
    assert set(trs.SOURCE_LEFTOVER_RULES) | {"column_first_person", "column_question_mark", "column_exclamation_mark",
                                              "column_three_dots"} == set(trs.RULES)


def test_first_reason_follows_the_order_of_the_rules():
    text = "CUMHURİYET Peki, kim kazandı? \" Bilmiyorum \" dedi."
    assert trs.leave_out_reason(text) == "starts_in_capitals"
    order = list(trs.RULES)
    found = trs.all_reasons(text)
    assert found == sorted(found, key=order.index) and len(found) >= 3


def test_outside_quotation_marks():
    assert "soru" not in trs.outside_quotation_marks('Bakan "bu bir soru mu?" dedi.')
    assert trs.outside_quotation_marks('Bakan "bu bir soru mu?" dedi.').split() == ["Bakan", "dedi."]
    # an opening mark without a partner hides the rest: a text cut inside a long quotation
    assert trs.outside_quotation_marks('Bakan şunları söyledi: "Ben bunu bilmiyorum. Kim biliyor?').strip() == "Bakan şunları söyledi:"


def test_a_passing_text_passes_as_a_prefix_too():
    """The dataset keeps the opening of an article. An article that passes must pass when it is cut after a sentence."""
    article = PLAIN + " Sözcü, \"Ben de aynı görüşteyim. Peki ne olacak? Bekleyeceğiz\" dedi. Toplantı sona erdi."
    assert trs.leave_out_reason(article) is None and trs.whole_text_reason(article) is None
    sentences = tp.split_sentences(article)
    for k in range(1, len(sentences) + 1):
        assert trs.leave_out_reason(" ".join(sentences[:k])) is None, k


# ---- a whole text is judged in the form in which the build uses it ----------------------------

WHOLE_KEPT = [
    # an opening place line in capitals: the build removes it (rule of 20 Nov), so it is no reason to leave the article out
    "ANKARA (AA) - " + PLAIN,
    "İSTANBUL - " + PLAIN,
    # how a whole text ends does not reach the dataset: an agency's name, a sentence cut off by the token limit
    PLAIN + " (AA)",
    PLAIN + " Belediye önümüzdeki aylarda yeni pla",
    PLAIN + " Toplantının ardından ne olacak",          # the question mark of the unfinished sentence is not there either
]


@pytest.mark.parametrize("text", WHOLE_KEPT)
def test_whole_text_is_judged_as_the_build_uses_it(text):
    assert trs.whole_text_reason(tp.normalize_text(text)) is None
    assert trs.generation_rule("tr", tp.normalize_text(text)) is None


def test_the_same_texts_are_caught_when_they_are_final_texts():
    """The rule on the end and the rule on capitals at the start still guard a final text."""
    assert trs.leave_out_reason(tp.normalize_text("ANKARA (AA) - " + PLAIN)) == "starts_in_capitals"
    assert trs.leave_out_reason(tp.normalize_text(PLAIN + " (AA)")) == "no_final_mark_at_end"
    assert trs.leave_out_reason(tp.normalize_text(PLAIN + " Belediye önümüzdeki aylarda yeni pla")) == "no_final_mark_at_end"


@pytest.mark.parametrize("reason,text", [c for c in CAUGHT if c[0] != "no_final_mark_at_end"])
def test_whole_text_rules_catch_what_the_rules_catch(reason, text):
    whole = tp.normalize_text(PLAIN + " " + text + " " + PLAIN.replace("pazar", "salı"))
    if reason == "starts_in_capitals":
        whole = tp.normalize_text(text + " " + PLAIN)
    assert trs.whole_text_reason(whole) == reason
    assert trs.generation_rule("tr", whole) == reason and trs.generation_rule("nl", whole) is None


def test_whole_text_rules_are_all_rules_but_the_one_on_the_end():
    assert trs.WHOLE_TEXT_RULES == tuple(trs.RULES)[1:] and "no_final_mark_at_end" not in trs.WHOLE_TEXT_RULES


def test_the_form_is_the_one_of_the_build():
    """``as_the_build_uses_it`` must do what dataset._try_pair and harmonize_pair do before the cut:
    the final texts of a built pair are the start of that form."""
    assert ds.REPAIRS == {"notes": True, "spacing": True, "commas": True} and ds.RULES_V1_2["opening"] is True
    human = "ANKARA (AA) - " + mb.text("tr", 11, 30) + " Toplantının ardından yeni bir açıkla"
    raw = "İZMİR - " + mb.text("tr", 12, 24) + " Belediye önümüzdeki aylarda yeni pla"
    rec = {"id": "tr_t000001", "language": "tr", "generator": "gpt-4o-mini", "source": "trnews-64/test", "role": "sample",
           "text": tp.normalize_text(human)}
    ai_row = {"id": "tr_t000001", "language": "tr", "text_raw": raw, "finish_reason": "length", "model": "m"}
    pair, why = ds._try_pair(rec, ai_row, "Bir başlık", rules=ds.RULES_V1_2)
    assert pair is not None, why
    cleaned = ql.check_generated([ai_row], drop_title=True)[0][0]["text"]
    assert trs.as_the_build_uses_it(rec["text"]).startswith(pair["human_text"])
    assert trs.as_the_build_uses_it(cleaned).startswith(pair["ai_text"])
    assert not pair["human_text"].startswith("ANKARA") and not pair["ai_text"].startswith("İZMİR")


# ---- the switch at the build ------------------------------------------------------------------

def _pair_inputs(human_text, ai_text):
    rec = {"id": "tr_t000002", "language": "tr", "generator": "llama-3-8b", "source": "trnews-64/test", "role": "sample",
           "text": tp.normalize_text(human_text)}
    ai_row = {"id": "tr_t000002", "language": "tr", "text_raw": ai_text, "finish_reason": "stop", "model": "m"}
    return rec, ai_row


def test_build_applies_the_turkish_rules_only_with_the_new_switch():
    plain_h, plain_a = mb.text("tr", 21, 30), mb.text("tr", 22, 30)
    column = plain_h.replace(". ", ". Peki bu karar kimi ilgilendiriyor? ", 1)
    cases = ((column, plain_a, "human_final:source_rule:column_question_mark"),          # a column sign in the human text
             (plain_h, plain_a.replace(". ", "! ", 1), "ai_generation:source_rule"),      # an AI text that the run rejects
             (mb.text("tr", 23, 36), mb.text("tr", 24, 14) + " (Dünya Haber Ajansı)",     # the AI text is used whole and
              "ai_final:source_rule:no_final_mark_at_end"))                               # ends without a final mark
    for human, ai, reason in cases:
        rec, ai_row = _pair_inputs(human, ai)
        pair, why = ds._try_pair(rec, ai_row, "Bir başlık", rules=ds.RULES_V1_1)          # dataset v1.1: no Turkish rules
        assert pair is not None, why
        pair, why = ds._try_pair(rec, ai_row, "Bir başlık", rules=ds.RULES_V1_2)
        assert pair is None and why == reason, why
    rec, ai_row = _pair_inputs(plain_h, plain_a)
    assert ds._try_pair(rec, ai_row, "Bir başlık", rules=ds.RULES_V1_2)[0] is not None
    assert ds.RULES_V1_1 == {"titles": True, "opening": True, "source_rules": True}              # unchanged since 20 Nov
    assert ds.RULES_V1_2 == {**ds.RULES_V1_1, "source_rules_tr": True}
    assert ds.source_rule("tr", column) is None and ds.source_rule("tr", column, turkish=True) == "column_question_mark"
    assert ds.source_rule("en", column, turkish=True) is None


def _corpus(folder, n=60, seed0=0):
    paths = {}
    for j, split in enumerate(trs.SPLITS):
        blocks = []
        for i in range(n):
            t = mb.text("tr", seed0 + 1000 * j + i, 26 + i % 10)
            if i % 6 == 1:
                t = t.replace(". ", "... ", 1)                     # a column sign
            if i % 6 == 2:
                t = "CUMHURİYET " + t                              # a source leftover
            if i % 10 == 9:
                t = " ".join(t.split()[:40])                       # too short
            blocks.append(t)
        paths[split] = os.path.join(folder, trs.FILE_NAMES[split])
        with open(paths[split], "w", encoding="utf-8") as f:
            f.write("\n\n".join(blocks) + "\n")
    return paths


def test_read_and_filter_account_for_every_article(tmp_path):
    paths = _corpus(str(tmp_path))
    articles, info = trs.read_trnews(paths, articles_per_split=60)
    assert len(articles) == 120 and [a["index"] for a in articles] == list(range(120))
    assert info["test"]["articles"] == 60 and len(info["val"]["sha256"]) == 64
    assert articles[60]["split"] == "val" and articles[60]["position"] == 0
    kept, rep = trs.filter_articles(articles)
    assert rep["articles"] == rep["empty"] + rep["outside_length_window"] + rep["left_out"] + rep["kept"] == 120
    assert rep["left_out_first_reason"]["starts_in_capitals"] > 0 and rep["left_out_first_reason"]["column_three_dots"] > 0
    assert list(rep["left_out_first_reason"]) == list(trs.WHOLE_TEXT_RULES) == list(rep["rules_in_order"])
    assert rep["left_out"] == rep["left_out_source_leftover"] + rep["left_out_column_sign"]
    assert rep["left_out"] == sum(rep["left_out_per_part"].values()) and set(rep["left_out_per_part"]) == {"test", "val"}
    assert all(rep["in_length_window_per_part"][s] == rep["left_out_per_part"][s] + rep["kept_per_part"][s] for s in trs.SPLITS)
    assert rep["outside_length_window"] >= 12 and len(kept) == rep["kept"] > 40
    assert all(trs.whole_text_reason(tp.normalize_text(a["text"])) is None for a in kept)


def test_wrong_file_is_refused(tmp_path):
    paths = _corpus(str(tmp_path), n=20)
    with pytest.raises(ValueError, match="This is not that file"):
        trs.read_trnews(paths, articles_per_split=5000)
    with pytest.raises(ValueError, match="missing"):
        trs.read_trnews({"test": paths["test"]}, articles_per_split=20)


def test_selection_ids_parts_and_generators(tmp_path):
    articles, _ = trs.read_trnews(_corpus(str(tmp_path)), articles_per_split=60)
    records, rep = trs.select_turkish_human(articles, n=40, n_reserve=10)
    assert len(records) == 50 and len({r["id"] for r in records}) == 50
    assert rep["drawn"]["per_role"] == {"sample": 40, "reserve": 10}
    assert rep["drawn"]["per_generator_in_sample"] == {"gpt-4o-mini": 20, "llama-3-8b": 20}
    by_place = {(a["split"], a["position"]): a for a in articles}
    for r in records:
        assert r["language"] == "tr" and r["source"] == f"trnews-64/{r['part']}"
        assert r["id"] == f"tr_{'t' if r['part'] == 'test' else 'v'}{r['position']:06d}"
        assert tp.normalize_text(by_place[(r["part"], r["position"])]["text"]).startswith(r["text"][:80])
        assert 200 <= r["n_words"] <= 600 and trs.whole_text_reason(r["text"]) is None
    assert set(rep["drawn"]["per_part"]) == {"test", "val"}
    again, _ = trs.select_turkish_human(articles, n=40, n_reserve=10)
    assert [r["id"] for r in again] == [r["id"] for r in records]


def test_ids_cannot_be_mistaken_for_the_old_ones():
    import re
    assert re.fullmatch(r"tr_[tv]\d{6}", trs.text_id("test", 4028)) and not re.fullmatch(r"tr_\d{6}", trs.text_id("val", 17))


def _row(text, language="tr"):
    return {"id": "x", "language": language, "text_raw": text, "finish_reason": "stop"}


def test_quality_check_takes_the_rules_of_the_source():
    good = mb.text("tr", 5, 30)
    column = good.replace(". ", "! ", 1)
    place_line = "ANKARA - " + good                       # removed by the build, so no reason to reject
    cut_off = {**_row(good + " Belediye önümüzdeki aylarda yeni pla"), "finish_reason": "length"}
    checked, summary = ql.check_generated([_row(good), _row(column), _row(place_line), cut_off], source_rule=trs.generation_rule)
    assert [c["problems"] for c in checked] == [[], ["source_rule=column_exclamation_mark"], [], []]
    assert summary["problems"] == {"source_rule": 1} and summary["source_rule_reasons"] == {"column_exclamation_mark": 1}
    # without the argument nothing changes
    checked, summary = ql.check_generated([_row(good), _row(column)])
    assert [c["problems"] for c in checked] == [[], []] and "source_rule_reasons" not in summary

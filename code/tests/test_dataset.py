"""Tests for dataset building: length matching, pairing with reserves, splits, description."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dataset as ds  # noqa: E402
import textprep as tp  # noqa: E402

# A pool of distinct Turkish news-style sentences; texts are built by sampling without replacement.
POOL = """Hükümet yeni ekonomi programının ayrıntılarını bugün kamuoyuyla paylaştı.
Muhalefet partileri açıklanan önlemlerin yetersiz kaldığını savundu.
Merkez Bankası faiz kararını önümüzdeki hafta duyuracak.
Uzmanlar enflasyonun yıl sonuna doğru gerilemesini bekliyor.
İstanbul'da toplu taşıma ücretlerine yapılan zam tartışma yarattı.
Belediye başkanı yeni metro hattının gelecek yıl açılacağını söyledi.
Sağlık Bakanlığı grip vakalarındaki artışa karşı vatandaşları uyardı.
Okullarda ara tatil öncesinde karne heyecanı yaşandı.
Meteoroloji yetkilileri hafta sonu için kuvvetli yağış uyarısı yaptı.
Çiftçiler kuraklık nedeniyle hasadın düşük olacağından endişe ediyor.
Turizm sektörü bu yaz rekor sayıda ziyaretçi ağırlamayı hedefliyor.
Milli takım hazırlık maçında rakibini iki farkla yenmeyi başardı.
Teknik direktör genç oyuncuların performansından memnun olduğunu belirtti.
Üniversite öğrencileri barınma sorununa dikkat çekmek için yürüyüş düzenledi.
Mahkeme uzun süredir devam eden davada kararını açıkladı.
Savcılık olayla ilgili geniş çaplı bir soruşturma başlattı.
Polis ekipleri kent merkezinde güvenlik önlemlerini artırdı.
Enerji şirketi doğal gaz fiyatlarında indirime gidileceğini bildirdi.
Sanayi üretimi geçen aya göre yüzde üç oranında büyüdü.
İhracatçılar döviz kurundaki dalgalanmadan şikayet ediyor.
Kültür festivali bu yıl on farklı ülkeden sanatçıyı buluşturacak.
Ünlü yazarın yeni romanı okurlardan büyük ilgi gördü.
Arkeologlar antik kentte iki bin yıllık bir mozaik buldu.
Bilim insanları deprem riskine karşı yeni bir erken uyarı sistemi geliştirdi.
Orman yangını ekiplerin yoğun çabasıyla kontrol altına alındı.
Köprüdeki bakım çalışmaları nedeniyle trafikte uzun kuyruklar oluştu.
Havayolu şirketi kış tarifesinde yeni seferler ekleyeceğini açıkladı.
Emekliler maaşlarına yapılacak artışın geçim sıkıntısını hafifletmesini umuyor.
Sendikalar asgari ücret görüşmelerinde taleplerini masaya koydu.
Dışişleri Bakanı komşu ülkelerle ilişkilerin güçlendirileceğini vurguladı.
Cumhurbaşkanı yarın başkentte yabancı konuklarla bir araya gelecek.
Vatandaşlar artan kira fiyatları karşısında çözüm bekliyor.
Tarihi çarşıdaki esnaf alışveriş sezonunun canlı geçtiğini anlattı.
Gönüllüler sahil temizliği için sabahın erken saatlerinde toplandı.
Hastanenin yeni acil servisi önümüzdeki ay hizmete girecek.
Yerel yönetim parkların yenilenmesi için ek bütçe ayırdı.""".splitlines()


def make_text(seed: int, n_sentences: int) -> str:
    rng = random.Random(seed)
    return " ".join([f"Haber numarası {seed} olan gelişme ülke gündemine oturdu."] + rng.sample(POOL, n_sentences - 1))


def ten_word_sentences(k: int) -> str:
    return " ".join(f"Cümle {i} tam olarak on kelimeden oluşuyor ve burada bitiyor." for i in range(k))


# ---------------- length matching ----------------

def test_cut_near_picks_closest_sentence_end_within_bounds():
    text = ten_word_sentences(30)                                     # sentence ends at 10, 20, ..., 300 words
    assert tp.word_count(ds.cut_near(text, 120)) == 120
    assert tp.word_count(ds.cut_near(text, 124)) == 120               # closest below
    assert tp.word_count(ds.cut_near(text, 127)) == 130               # closest above (no downward bias)
    assert tp.word_count(ds.cut_near(text, 40)) == 100                # never below the floor
    assert tp.word_count(ds.cut_near(text, 400)) == 250               # never above the cap


def test_cut_near_keeps_intact_text_unchanged_and_rejects_impossible_cases():
    whole = ten_word_sentences(15)
    assert ds.cut_near(whole, 150) == whole
    assert ds.cut_near(ten_word_sentences(9), 90) is None             # 90 words: below the floor
    one_long = " ".join(["kelime"] * 300) + "."
    assert ds.cut_near(one_long, 200) is None                         # no sentence end inside 100-250


def test_cut_near_does_not_cut_after_abbreviations_initials_or_ordinals():
    head, tail = ten_word_sentences(10), " " + ten_word_sentences(5)              # head = exactly 100 words
    # Turkish ordinal: the splitter sees a boundary after "19." (102 words); real sentence ends at 100 and 106
    tr = head + " Açıklamayı 19. Uluslararası Zirve öncesinde yaptı." + tail
    assert tp.word_count(ds.cut_near(tr, 102)) == 100
    assert tp.word_count(ds.cut_near(tr, 104)) == 106
    # English initials: boundary after "U.S." at 105 words is skipped, 109 is the nearest real one
    en = head + " The statement came from U.S. President Biden on Monday." + tail
    assert tp.word_count(ds.cut_near(en, 105)) == 109
    # Dutch title: boundary after "dr." at 102 words is skipped
    nl = head + " Volgens dr. Jansen is dat helemaal niet waar." + tail
    assert tp.word_count(ds.cut_near(nl, 102)) == 100
    for text in (tr, en, nl):
        for target in range(100, 131):
            assert not ds.weak_sentence_end(ds.cut_near(text, target))
    assert ds.weak_sentence_end("Güneri İnşaat Pazarlama ve Tic.") and ds.weak_sentence_end('ortağı olan A.Ş."')
    assert not ds.weak_sentence_end("Bu yolun sonuna varacağız dedi.") and not ds.weak_sentence_end("It happened in 2019.")
    assert not ds.weak_sentence_end("Is that true?")
    whole = ten_word_sentences(11) + " Listenin son sırasındaki şirket Güneri Tic."   # the end of the text is always kept
    assert ds.weak_sentence_end(whole) and ds.cut_near(whole, 116) == whole


def test_harmonize_pair_matches_lengths_and_trims_unfinished_tails():
    human = make_text(1, 30)                                          # long human article
    ai = make_text(2, 14) + " Yarım kalan bir cüm"                    # shorter AI text, cut off mid-sentence
    h, a, target = ds.harmonize_pair(human, ai)
    assert a == make_text(2, 14)                                      # tail removed, rest intact
    assert target == tp.word_count(a)
    assert ds.MIN_WORDS <= tp.word_count(h) <= ds.MAX_WORDS
    assert abs(tp.word_count(h) - tp.word_count(a)) <= 12             # within about one sentence
    assert human.startswith(h) and h != human                         # the human text was shortened from the end


def test_harmonize_pair_second_cut_when_one_text_has_few_sentence_ends():
    # human: sentence ends at 110 words, then one 200-word sentence -> the only valid cut is at 110
    human = ten_word_sentences(11) + " Uzun " + " ".join(["kelime"] * 198) + " bitti. " + ten_word_sentences(3)
    ai = ten_word_sentences(20)                                       # complete AI text of 200 words
    h, a, target = ds.harmonize_pair(human, ai)
    assert tp.word_count(h) == 110 and tp.word_count(a) == 110 and target == 110   # not 110 against 200


def test_content_problems_same_checks_for_any_text():
    assert ds.content_problems(make_text(3, 14), "tr") == []
    assert "foreign_script" in ds.content_problems(make_text(3, 14) + " Полиция olay yerine geldi.", "tr")
    looping = " ".join(POOL[:12]) + " " + POOL[0]                     # the first sentence comes back at the end
    assert ds.content_problems(looping, "tr") == ["repeated_sentence"]
    english = ("The government announced a new economic programme today, and opposition parties said the "
               "measures were not enough to help families facing higher prices for food, energy and housing.")
    assert ds.content_problems(english, "tr")[0] == "language=en"
    assert ds.content_problems(english, "en") == []


# ---------------- pairing ----------------

def make_language(n_sample=20, n_reserve=6, seed0=0):
    human, ai, headlines = [], {g: {} for g in ds.GENERATORS}, {}
    k = seed0
    for g in ds.GENERATORS:
        for role, n in (("sample", n_sample), ("reserve", n_reserve)):
            for _ in range(n):
                k += 1
                text = make_text(1000 + k, 28)
                rid = f"tr_{k:06d}"
                human.append({"id": rid, "language": "tr", "source": "fake", "role": role, "generator": g,
                              "n_words": tp.word_count(text), "text": text})
                sents = tp.split_sentences(make_text(5000 + k, 17))            # 17 distinct sentences
                raw = "**Başlık Satırı**\n\n" + " ".join(sents[:9]) + "\n\n" + " ".join(sents[9:])
                ai[g][rid] = {"id": rid, "language": "tr", "generator": g, "model": "fake-model",
                              "text_raw": raw, "finish_reason": "stop", "attempt": 0}
                headlines[rid] = {"headline": f"Başlık {k}"}
    # sample first, then reserves, as in the real files
    human.sort(key=lambda r: r["role"] != "sample")
    return human, ai, headlines


def test_build_pairs_replaces_invalid_pairs_from_reserves():
    human, ai, headlines = make_language()
    g = "llama-3-8b"
    sample = [r for r in human if r["generator"] == g and r["role"] == "sample"]
    reserve = [r for r in human if r["generator"] == g and r["role"] == "reserve"]
    ai[g][sample[0]["id"]]["text_raw"] += " Olay yerine 警察 geldi."        # garbled AI text
    sample[1]["text"] = sample[1]["text"].replace("Haber", "Новость", 1)     # human text with foreign script
    ai[g][reserve[0]["id"]]["text_raw"] = "Çok kısa bir metin."              # first reserve is unusable too

    pairs, report = ds.build_pairs(human, ai, headlines, n_per_generator=20)
    assert report[g]["pairs"] == 20 and report["gpt-4o-mini"]["pairs"] == 20
    assert report[g]["sample_dropped"] == 2 and report[g]["reserves_used"] == 2
    assert report[g]["rejection_reasons"] == {"ai_generation:foreign_script": 1, "human_final:foreign_script": 1,
                                              "ai_generation:too_short": 1}
    assert report["gpt-4o-mini"]["sample_dropped"] == 0
    ids = [p["pair_id"] for p in pairs]
    assert len(ids) == len(set(ids)) == 40
    used = {p["pair_id"] for p in pairs if p["generator"] == g}
    assert sample[0]["id"] not in used and sample[1]["id"] not in used and reserve[0]["id"] not in used
    assert sum(p["from_reserve"] for p in pairs) == 2
    for p in pairs:                                                   # every final text obeys the length rule
        for key in ("human_text", "ai_text"):
            assert ds.MIN_WORDS <= tp.word_count(p[key]) <= ds.MAX_WORDS
            assert "\n" not in p[key] and "**" not in p[key]
        assert p["headline"].startswith("Başlık")


def test_build_pairs_reports_shortfall_instead_of_inventing_data():
    human, ai, headlines = make_language(n_sample=10, n_reserve=1)
    g = "gpt-4o-mini"
    for r in [r for r in human if r["generator"] == g and r["role"] == "sample"][:3]:
        ai[g][r["id"]]["text_raw"] = "Kısa."
    pairs, report = ds.build_pairs(human, ai, headlines, n_per_generator=10)
    assert report[g]["pairs"] == 8 and report[g]["needed"] == 10      # 3 dropped, only 1 reserve


# ---------------- splits ----------------

def fake_pairs():
    return [{"pair_id": f"{lang}_{g[:3]}_{i:04d}", "language": lang, "generator": g, "human_source": "s",
             "human_text": "insan metni", "ai_text": "yapay metin", "human_words_before": 300,
             "ai_words_before": 200, "human_cut": True, "ai_cut": False, "ai_model": "m"}
            for lang in ("en", "nl", "tr") for g in ds.GENERATORS for i in range(350)]


def test_splits_are_exact_stratified_and_reproducible():
    pairs = fake_pairs()
    s = ds.assign_splits(pairs, seed=42)
    per_cell = Counter((p["language"], p["generator"], s[p["pair_id"]]) for p in pairs)
    for lang in ("en", "nl", "tr"):
        for g in ds.GENERATORS:
            assert (per_cell[(lang, g, "train")], per_cell[(lang, g, "val")], per_cell[(lang, g, "test")]) == (140, 70, 140)
    assert ds.assign_splits(list(reversed(pairs)), seed=42) == s      # independent of input order
    assert ds.assign_splits(pairs, seed=43) != s                      # a new seed gives a new split


def test_text_rows_keep_pairs_together():
    pairs = fake_pairs()
    s = ds.assign_splits(pairs)
    rows = ds.to_text_rows(pairs, s)
    assert len(rows) == 2 * len(pairs) and len({r["text_id"] for r in rows}) == len(rows)
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)
    assert all(len(v) == 2 and v[0]["split"] == v[1]["split"] and {v[0]["label"], v[1]["label"]} == {0, 1}
               for v in by_pair.values())
    test_rows = [r for r in rows if r["split"] == "test" and r["language"] == "tr"]
    assert sum(r["label"] == 0 for r in test_rows) == 280 and sum(r["label"] == 1 for r in test_rows) == 280
    assert Counter(r["generator"] for r in test_rows) == {"human": 280, "gpt-4o-mini": 140, "llama-3-8b": 140}


# ---------------- description ----------------

def test_describe_and_first_attempt_rejections():
    human, ai, headlines = make_language()
    pairs, _ = ds.build_pairs(human, ai, headlines, n_per_generator=20)
    rows = ds.to_text_rows(pairs, ds.assign_splits(pairs))
    d = ds.describe(rows, token_counts={r["text_id"]: 3 * r["n_words"] for r in rows})
    assert set(d) == {"tr|human", "tr|gpt-4o-mini", "tr|llama-3-8b"}
    assert d["tr|human"]["n"] == 40 and d["tr|gpt-4o-mini"]["n"] == 20
    assert d["tr|human"]["share_cut"] == 1.0                          # long human texts were shortened
    assert d["tr|human"]["falcon_tokens_per_word_median"] == 3.0
    lo, _, med, _, hi = d["tr|llama-3-8b"]["words_min_p5_median_p95_max"]
    assert ds.MIN_WORDS <= lo <= med <= hi <= ds.MAX_WORDS

    g = "gpt-4o-mini"
    history = list(ai[g].values())
    bad_id = history[0]["id"]
    history[0] = {**history[0], "text_raw": "Kısa."}                               # first attempt failed ...
    history.append({**ai[g][bad_id], "attempt": 1})                                # ... the retry was fine
    fa = ds.first_attempt_rejections(history)
    assert fa["n"] == len(ai[g]) and fa["rejected"] == 1 and fa["reasons"] == {"too_short": 1}


def test_build_dataset_end_to_end(tmp_path):
    human, ai, headlines = make_language(n_sample=20, n_reserve=6)
    g = "llama-3-8b"
    first = [r for r in human if r["generator"] == g and r["role"] == "sample"][0]["id"]
    tp.write_jsonl(str(tmp_path / "human_tr.jsonl"), human)
    tp.write_jsonl(str(tmp_path / "headlines_tr.jsonl"), [{"id": k, **v} for k, v in headlines.items()])
    for gen_name in ds.GENERATORS:
        rows = list(ai[gen_name].values())
        if gen_name == g:      # history: a failed first attempt followed by a good regeneration
            good = dict(ai[g][first], attempt=1)
            rows = [dict(r, text_raw="Kısa.") if r["id"] == first else r for r in rows] + [good]
        tp.write_jsonl(str(tmp_path / f"ai_tr_{gen_name}.jsonl"), rows)

    report = ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20,
                              count_tokens=lambda texts: [2 * len(t.split()) for t in texts])

    assert report["complete"] and report["n_texts"] == 80
    assert report["first_attempt_qc"]["tr|llama-3-8b"]["rejected"] == 1
    assert report["ai_attempt_used"]["tr|llama-3-8b"] == {"0": 19, "1": 1}      # the regenerated text is used
    assert report["counts"]["tr|test|human"] == 16 and report["counts"]["tr|val|gpt-4o-mini"] == 4
    rows = tp.read_jsonl(str(tmp_path / "dataset_v1.jsonl"))
    assert len(rows) == 80 and all(r["n_tokens_falcon"] == 2 * r["n_words"] for r in rows)
    pairs = tp.read_jsonl(str(tmp_path / "pairs_v1.jsonl"))
    assert len(pairs) == 40 and "human_text" not in pairs[0] and pairs[0]["split"] in {"train", "val", "test"}
    assert len(report["dataset_sha256"]) == 64
    import json
    assert json.load(open(tmp_path / "dataset_report.json"))["complete"] is True


def test_build_dataset_does_not_write_incomplete_dataset(tmp_path):
    human, ai, headlines = make_language(n_sample=20, n_reserve=6)
    tp.write_jsonl(str(tmp_path / "human_tr.jsonl"), human)
    tp.write_jsonl(str(tmp_path / "headlines_tr.jsonl"), [{"id": k, **v} for k, v in headlines.items()])
    for gen_name in ds.GENERATORS:
        tp.write_jsonl(str(tmp_path / f"ai_tr_{gen_name}.jsonl"), list(ai[gen_name].values()))
    report = ds.build_dataset(str(tmp_path), languages=("tr",))                # needs 350 per cell, only 26 exist
    assert report["complete"] is False and "dataset_sha256" not in report
    assert not (tmp_path / "dataset_v1.jsonl").exists() and (tmp_path / "dataset_report.json").exists()


# ---------------- fixes and report additions of 16 Nov 2026 ----------------

QUOTED = ('Başkan kararlı konuştu. "Bu adımı birlikte atacağız." Ardından salondan ayrıldı. '
          '"Yeni dönem başladı," dedi sözcü. (Toplantı basına kapalıydı.) Açıklama yarın yapılacak.')


def test_length_matching_keeps_closing_quotes_and_brackets():
    # until 15 Nov the closing quote after a full stop was lost at every sentence boundary
    human = ten_word_sentences(12) + " " + QUOTED + " " + ten_word_sentences(14)
    ai = ten_word_sentences(13) + " " + QUOTED
    h, a, _ = ds.harmonize_pair(human, ai)
    assert a == ai                                                    # nothing to cut: the text comes back unchanged
    assert human.startswith(h) and h != human                        # only whole sentences were removed from the end
    assert '"Bu adımı birlikte atacağız."' in h and '"Bu adımı birlikte atacağız."' in a
    assert a.count('"') == 4 and "(Toplantı basına kapalıydı.)" in a
    whole = ten_word_sentences(11) + " " + QUOTED
    assert ds.cut_near(whole, tp.word_count(whole)) == whole


def test_was_cut_is_true_only_when_words_were_removed():
    rid = "tr_000001"
    human_text = make_text(11, 14) + " " + QUOTED                     # the shorter text of the pair: not cut
    ai_raw = make_text(12, 28) + " " + QUOTED                         # longer: cut down to the human length
    rec = {"id": rid, "language": "tr", "source": "fake", "role": "sample", "generator": "gpt-4o-mini",
           "n_words": tp.word_count(human_text), "text": human_text}
    ai_row = {"id": rid, "language": "tr", "generator": "gpt-4o-mini", "model": "fake-model",
              "text_raw": ai_raw, "finish_reason": "stop", "attempt": 0}
    pair, why = ds._try_pair(rec, ai_row, "Başlık")
    assert why == "" and pair["human_cut"] is False and pair["ai_cut"] is True
    assert pair["human_text"] == human_text and pair["human_text"].count('"') == 4
    # the same pair with texts made of one repeated sentence pattern is rejected as repetitive
    looping = dict(ai_row, text_raw=ten_word_sentences(20))
    assert ds._try_pair(rec, looping, "Başlık") == (None, "ai_generation:repetitive")


def test_bracket_kinds_counts_shapes_without_keeping_content():
    text = ('Hij schreef [...] dat het klopte [EN]. Zie [1] en [eng] en [en/fr]. '
            'Het bericht [video] werd gedeeld [door de redactie toegevoegd]. '
            '[Dit is een langere toelichting van de redactie zelf] En [ ].')
    kinds = ds.bracket_kinds(text)
    assert kinds == {"dots_or_empty": 2, "letters_1_to_3": 2, "number": 1, "one_token_other": 1, "one_word": 1,
                     "words_2_to_5": 1, "words_6_or_more": 1}
    assert ds.bracket_kinds("Geen haakjes hier.") == {}


def test_report_has_gap_direction_and_punctuation_checks(tmp_path):
    human, ai, headlines = make_language(n_sample=20, n_reserve=6)
    tp.write_jsonl(str(tmp_path / "human_tr.jsonl"), human)
    tp.write_jsonl(str(tmp_path / "headlines_tr.jsonl"), [{"id": k, **v} for k, v in headlines.items()])
    for gen_name in ds.GENERATORS:
        tp.write_jsonl(str(tmp_path / f"ai_tr_{gen_name}.jsonl"), list(ai[gen_name].values()))
    report = ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20)
    assert report["code_version"] == ds.CODE_VERSION
    for cell in ("tr|gpt-4o-mini", "tr|llama-3-8b"):
        g = report["pair_word_gap_human_minus_ai"][cell]
        assert g["human_longer"] + g["equal"] + g["ai_longer"] == 20
        assert 0 <= g["pairs_over_max_gap"] <= 20
        assert abs(g["median"]) <= report["pair_word_gap_median_p95_max"][cell][2]
    d = report["description"]["tr|human"]
    assert d["share_glued_sentence_end"] == 0.0 and d["share_end_without_final_mark"] == 0.0
    assert d["share_odd_number_of_double_quotes"] == 0.0 and d["n_not_unicode_nfc"] == 0
    assert d["square_bracket_kinds"] == {} and d["glued_sentence_ends_per_text_median_max"] == [0, 0]
    assert d["share_with_asterisk_hash_or_backtick"] == 0.0 and d["share_first_letter_lower_case"] == 0.0
    assert report["description"]["tr|gpt-4o-mini"]["share_with_asterisk_hash_or_backtick"] == 0.0   # "**" was cleaned
    rows = [{"text_id": "x_h", "language": "nl", "generator": "human", "n_words": 6, "was_cut": False,
             "text": 'Hij zei: "Het klopt [...] niet.Daarna vertrok hij'},
            {"text_id": "x_a", "language": "nl", "generator": "gpt-4o-mini", "n_words": 6, "was_cut": False,
             "text": "en zo begon het verhaal in *De Krant* gisteren."}]
    described = ds.describe(rows)
    d2 = described["nl|human"]
    assert d2["share_glued_sentence_end"] == 1.0 and d2["share_end_without_final_mark"] == 1.0
    assert d2["share_odd_number_of_double_quotes"] == 1.0 and d2["square_bracket_kinds"] == {"dots_or_empty": [1, 1]}
    d3 = described["nl|gpt-4o-mini"]
    assert d3["share_with_asterisk_hash_or_backtick"] == 1.0 and d3["share_first_letter_lower_case"] == 1.0


# ---------------- repairs at dataset building (code version 2026-11-17) ----------------

def glue(text: str, every: int = 3) -> str:
    """Join every ``every``-th sentence to the next one without a space, as in the MULTITuDE human texts."""
    sents = tp.split_sentences(text)
    return "".join(s + ("" if (i + 1) % every == 0 and i + 1 < len(sents) else " ") for i, s in enumerate(sents)).strip()


def test_repairs_run_on_both_classes_before_length_matching():
    rid = "tr_000001"
    clean_human = make_text(21, 14)                                   # the shorter text of the pair
    human_text = glue(clean_human).replace(" ", " [en - alle links] ", 1) + ' Sözcü "evet" dedi[...] ve gitti.'
    assert tp.count_glued_sentence_ends(human_text) == 4
    ai_clean = make_text(22, 28)
    rec = {"id": rid, "language": "tr", "source": "fake", "role": "sample", "generator": "gpt-4o-mini",
           "n_words": tp.word_count(human_text), "text": human_text}
    ai_row = {"id": rid, "language": "tr", "generator": "gpt-4o-mini", "model": "fake-model",
              "text_raw": glue(ai_clean, every=5), "finish_reason": "stop", "attempt": 0}
    pair, why = ds._try_pair(rec, ai_row, "Başlık")
    assert why == ""
    # both texts are repaired, and the human text is the unglued original again (plus its last sentence)
    assert pair["human_text"] == clean_human + ' Sözcü "evet" dedi[...] ve gitti.'
    assert tp.count_glued_sentence_ends(pair["human_text"]) == 0 == tp.count_glued_sentence_ends(pair["ai_text"])
    assert ai_clean.startswith(pair["ai_text"])
    assert pair["human_repairs"]["link_notes_removed"] == 1 and pair["human_repairs"]["spaces_inserted"] == {"plain": 4}
    assert pair["ai_repairs"]["spaces_inserted"] == {"plain": 5} and pair["ai_repairs"]["link_notes_removed"] == 0
    # "cut" means that words were removed; a repaired text that keeps all its words is not cut
    assert pair["human_cut"] is False and pair["ai_cut"] is True
    assert pair["human_words_before"] == tp.word_count(pair["human_text"])
    # without the repairs the glued human text keeps its glue and its note
    raw_pair, _ = ds._try_pair(rec, ai_row, "Başlık", repairs={"notes": False, "spacing": False, "commas": False})
    assert "[en - alle links]" in raw_pair["human_text"] and tp.count_glued_sentence_ends(raw_pair["human_text"]) > 0
    rows = ds.to_text_rows([pair], {rid: "train"})
    assert [(r["n_link_notes_removed"], r["n_spaces_inserted"]) for r in rows] == [(1, 4), (0, 5)]


def test_report_counts_repairs_and_what_is_left(tmp_path):
    human, ai, headlines = make_language(n_sample=20, n_reserve=6)
    for k, rec in enumerate(human):                                    # every human text glued; a link note in every second one
        rec["text"] = glue(rec["text"])
        if k % 2 == 0:
            rec["text"] = rec["text"].replace(" ", " [Engels - alle links] ", 1)
    tp.write_jsonl(str(tmp_path / "human_tr.jsonl"), human)
    tp.write_jsonl(str(tmp_path / "headlines_tr.jsonl"), [{"id": k, **v} for k, v in headlines.items()])
    for gen_name in ds.GENERATORS:
        tp.write_jsonl(str(tmp_path / f"ai_tr_{gen_name}.jsonl"), list(ai[gen_name].values()))
    report = ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20)
    assert report["complete"] and report["rules"]["repairs"] == {"notes": True, "spacing": True, "commas": True}
    fr = report["formatting_repairs"]
    assert fr["tr|human"]["n"] == 40 and fr["tr|human"]["texts_changed"] == 40
    assert fr["tr|human"]["link_notes_removed"] == [20, 20]
    assert fr["tr|human"]["spaces_inserted"][1] == 40 and fr["tr|human"]["spaces_inserted_by_kind"]["plain"][0] == 9 * 40
    for writer in ds.GENERATORS:
        assert fr[f"tr|{writer}"] == {"n": 20, "texts_changed": 0, "link_notes_removed": [0, 0], "spaces_inserted": [0, 0],
                                      "spaces_inserted_by_kind": {}, "left_alone": {}}
    d = report["description"]
    for key, v in d.items():                                           # nothing is left after the repairs
        assert v["share_glued_sentence_end"] == 0.0 and v["stuck_forms"] == {} and v["share_with_square_bracket"] == 0.0, key
        assert v["share_with_link_word_in_bracket"] == 0.0 and v["share_with_asterisk"] == 0.0
    # the same data without repairs: the glue and the notes are still there and are counted
    raw = ds.build_dataset(str(tmp_path), languages=("tr",), pairs_per_cell=20,
                           repairs={"notes": False, "spacing": False, "commas": False})
    h = raw["description"]["tr|human"]
    assert h["share_glued_sentence_end"] == 1.0 and h["stuck_forms"]["word.Word"][1] == 40
    assert h["share_with_link_word_in_bracket"] == 0.5
    assert raw["formatting_repairs"]["tr|human"]["texts_changed"] == 0
    rows = tp.read_jsonl(str(tmp_path / "dataset_v1.jsonl"))
    assert all("n_spaces_inserted" in r and "n_link_notes_removed" in r for r in rows)

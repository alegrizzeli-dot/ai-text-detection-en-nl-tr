"""Tests for text preparation, generation bookkeeping and quality checks (no network, no GPU)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate as g  # noqa: E402
import quality as q  # noqa: E402
import textprep as tp  # noqa: E402


# ---------------- text preparation ----------------

def test_normalize_unifies_typography_and_layout():
    raw = "Ankara’da “yeni” karar – açıklandı .\n\nBakan , konuştu…"
    assert tp.normalize_text(raw) == "Ankara'da \"yeni\" karar - açıklandı. Bakan, konuştu..."


def test_normalize_keeps_numbers_and_ranges():
    assert tp.normalize_text("Dolar 2.49 - 2.50 lira oldu.") == "Dolar 2.49 - 2.50 lira oldu."


def test_normalize_is_idempotent():
    once = tp.normalize_text("A  ‘b’ ,  c .\nD")
    assert tp.normalize_text(once) == once


def test_sentence_split_and_truncate():
    text = "Birinci cümle burada. İkinci cümle 3.5 puan aldı! Üçüncü cümle mi? Dördüncü cümle."
    sents = tp.split_sentences(text)
    assert len(sents) == 4 and sents[1].startswith("İkinci")
    short = tp.truncate_to_words(text, 8)
    assert short == "Birinci cümle burada. İkinci cümle 3.5 puan aldı!"
    assert tp.truncate_to_words(text, 1) == "Birinci cümle burada."      # always keeps the first sentence


def test_trim_incomplete_tail():
    assert tp.trim_incomplete_tail("Tam cümle. Yarım kalan cüm") == "Tam cümle."
    assert tp.trim_incomplete_tail("Tam cümle. Bu da tam.") == "Tam cümle. Bu da tam."


def test_caps_run_detects_subheadings_only():
    assert tp.has_caps_run("Haber metni. YAZACAK SUÇ BULAMADI DEDİ sonra devam etti.")
    assert not tp.has_caps_run("AKP ve CHP ile TBMM üyeleri bugün toplandı.")   # 3 in a row max
    assert not tp.has_caps_run("Normal bir cümle, hiç büyük harfli başlık yok.")


def test_clean_generated_removes_layout_but_not_content():
    raw = ("**Yeni Karar Açıklandı**\n\nİşte haber metni:\n\nAnkara’da bugün önemli bir toplantı yapıldı. "
           "Bakan açıklama yaptı.\n\n## Ayrıntılar\n\nToplantı üç saat sürdü ve katılımcılar memnun ayrıldı.")
    text, flags = tp.clean_generated(raw, "stop")
    assert text == ("Ankara'da bugün önemli bir toplantı yapıldı. Bakan açıklama yaptı. "
                    "Toplantı üç saat sürdü ve katılımcılar memnun ayrıldı.")
    assert flags["had_markdown"] and flags["dropped_lines"] == 3 and "\n" not in text


def test_clean_generated_trims_cut_off_ending():
    raw = "İlk paragraf tamamlandı ve nokta kondu.\n\nİkinci paragraf yarıda kes"
    text, flags = tp.clean_generated(raw, "length")
    assert text == "İlk paragraf tamamlandı ve nokta kondu." and flags["trimmed_tail"]


def test_clean_generated_single_paragraph_untouched():
    text, flags = tp.clean_generated("Tek paragraf, başlık yok. İkinci cümle.", "stop")
    assert text == "Tek paragraf, başlık yok. İkinci cümle." and flags["dropped_lines"] == 0


def _fake_articles(n=60):
    body = " ".join(["kelime"] * 250) + "."
    arts = [f"Haber {i} başladı. {body}" for i in range(n)]
    arts.append("Kısa haber.")                                         # too short
    arts.append(f"Uzun haber. ÇOK BÜYÜK HARFLİ ARA BAŞLIK {body}")     # caps sub-heading
    arts.append(arts[0])                                               # duplicate
    return arts


def test_select_human_filters_balances_and_is_reproducible():
    arts = _fake_articles()
    recs, rep = tp.select_human(arts, "tr", "fake", n=40, n_reserve=10, seed=1)
    assert rep["excluded_length"] == 1 and rep["excluded_caps_subheadings"] == 1 and rep["excluded_duplicates"] == 1
    sample = [r for r in recs if r["role"] == "sample"]
    assert len(sample) == 40 and len(recs) == 50 and len({r["id"] for r in recs}) == 50
    assert sum(r["generator"] == "gpt-4o-mini" for r in sample) == 20
    again, _ = tp.select_human(arts, "tr", "fake", n=40, n_reserve=10, seed=1)
    assert [r["id"] for r in again] == [r["id"] for r in recs]
    other, _ = tp.select_human(arts, "tr", "fake", n=40, n_reserve=10, seed=2)
    assert [r["id"] for r in other] != [r["id"] for r in recs]
    assert all(r["id"] == f"tr_{r['orig_index']:06d}" for r in recs)


def test_select_human_fails_loudly_when_too_few():
    with pytest.raises(ValueError):
        tp.select_human(_fake_articles(10), "tr", "fake", n=40)


# ---------------- generation bookkeeping ----------------

class FakeBackend:
    def __init__(self):
        self.calls = []

    def chat(self, prompt, temperature, top_p, max_tokens, seed):
        self.calls.append(dict(prompt=prompt, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed))
        text = '"Sahte Başlık"' if max_tokens == g.HEADLINE_PARAMS["max_tokens"] else f"Sahte haber metni {seed}."
        return {"text": text, "finish_reason": "stop", "model": "fake-model", "tokens_out": 3}


def test_prompts():
    p = g.article_prompt("Test", "tr")
    assert p == ('You are a multilingual journalist.\n\nTask: Write a news article in Turkish for the following '
                 'headline: "Test". Leave out the instructions, return just the text of the article.\n\nOutput:')
    hp = g.headline_prompt(" ".join(["w"] * 1000), "nl")
    assert "in Dutch" in hp and len(hp.split("Article:\n")[1].split()) == g.HEADLINE_INPUT_WORDS


def test_stable_seed_and_clean_headline():
    assert g.stable_seed("tr_000001", "x") == g.stable_seed("tr_000001", "x")
    assert g.stable_seed("tr_000001", "x") != g.stable_seed("tr_000002", "x")
    assert g.clean_headline('"Sahte Başlık"\nfazla satır') == "Sahte Başlık"
    assert g.clean_headline("**Başlık**") == "Başlık"
    # quotes inside a headline are kept; the old version cut the closing one
    assert g.clean_headline('Erdoğan: "Önemli Bir Adım Atılmıştır"') == 'Erdoğan: "Önemli Bir Adım Atılmıştır"'
    assert g.clean_headline('Bakan\'dan "şok" tepki: "Bu bir suikasttır"') == 'Bakan\'dan "şok" tepki: "Bu bir suikasttır"'


def test_params_override_and_foreign_script(tmp_path):
    recs, _ = tp.select_human(_fake_articles(), "tr", "fake", n=4, n_reserve=0, seed=3)
    be = FakeBackend(); be.top_k = 50
    h = {r["id"]: {"headline": "Başlık"} for r in recs}
    store = g.JsonlStore(str(tmp_path / "a.jsonl"))
    g.run_articles(recs, h, be, store, "llama-3-8b", params={"temperature": 0.7, "top_p": 0.9, "max_tokens": 512})
    assert be.calls[0]["temperature"] == 0.7 and store.rows()[0]["params"] == {
        "temperature": 0.7, "top_p": 0.9, "max_tokens": 512, "top_k": 50}
    assert q.count_foreign_script("Normal Türkçe metin: çğıöşü ÇĞİÖŞÜ.") == 0
    assert q.count_foreign_script("kırmaya सफl oldu 泊 \ufffd") == 4


def test_runs_write_everything_and_resume_without_repeating(tmp_path):
    recs, _ = tp.select_human(_fake_articles(), "tr", "fake", n=10, n_reserve=0, seed=3)
    be = FakeBackend()
    hstore = g.JsonlStore(str(tmp_path / "headlines.jsonl"))
    g.run_headlines(recs[:6], be, hstore)
    assert len(be.calls) == 6 and all(c["temperature"] == 0.0 for c in be.calls)
    assert be.calls[0]["max_tokens"] == 96
    g.run_headlines(recs, be, g.JsonlStore(str(tmp_path / "headlines.jsonl")))   # reopen file = resume
    assert len(be.calls) == 10                                                   # only the 4 missing ones
    hstore = g.JsonlStore(str(tmp_path / "headlines.jsonl"))
    assert hstore.done[recs[0]["id"]]["headline"] == "Sahte Başlık"

    be2 = FakeBackend()
    astore = g.JsonlStore(str(tmp_path / "ai_gpt.jsonl"))
    g.run_articles(recs, hstore.done, be2, astore, "gpt-4o-mini")
    assert len(be2.calls) == 5                                                   # only records assigned to it
    c = be2.calls[0]
    assert (c["temperature"], c["top_p"], c["max_tokens"]) == (1.0, 0.95, 512)
    row = astore.rows()[0]
    for key in ("id", "language", "generator", "model", "headline", "prompt", "params", "seed",
                "text_raw", "finish_reason", "created"):
        assert key in row
    g.run_articles(recs, hstore.done, be2, astore, "gpt-4o-mini")
    assert len(be2.calls) == 5                                                   # nothing generated twice


# ---------------- quality checks ----------------

def test_check_generated_flags_problems():
    good = ("Ankara'da bugün düzenlenen toplantıda ekonomi yönetimi yeni dönemin yol haritasını açıkladı. "
            "Bakanlar, enflasyonla mücadelede kararlı olduklarını belirterek vatandaşlara güven mesajı verdi. "
            "Toplantının ardından yapılan yazılı açıklamada, önümüzdeki aylarda atılacak adımlar tek tek sıralandı. "
            "Uzmanlar ise alınan kararların piyasalarda olumlu karşılanacağını, ancak kalıcı sonuç için zamana "
            "ihtiyaç duyulduğunu söyledi. Muhalefet partileri programı yetersiz bularak hükümeti eleştirdi. "
            "Sendika temsilcileri, ücretlerin alım gücünü koruyacak düzenlemelerin gecikmemesi gerektiğini vurguladı. "
            "İş dünyası kuruluşları da yatırım ortamını güçlendirecek reformların hızla hayata geçirilmesini istedi. "
            "Merkez Bankası Başkanı, fiyat istikrarı sağlanana kadar sıkı duruşun süreceğini yineledi. "
            "Ekonomistlere göre yıl sonu hedeflerine ulaşılması, dış talebin seyrine ve enerji fiyatlarına bağlı olacak. "
            "Hükümet sözcüsü, programın ayrıntılarının gelecek hafta kamuoyuyla paylaşılacağını duyurdu.")
    rows = [
        {"id": "a", "language": "tr", "text_raw": good, "finish_reason": "stop"},
        {"id": "b", "language": "tr", "text_raw": "The government announced a new economic plan today. " * 30,
         "finish_reason": "stop"},
        {"id": "c", "language": "tr", "text_raw": "Üzgünüm, bu konuda haber yazamam.", "finish_reason": "stop"},
    ]
    checked, summary = q.check_generated(rows)
    by = {c["id"]: c["problems"] for c in checked}
    assert by["a"] == []
    assert "language=en" in by["b"]
    assert "too_short" in by["c"] and "refusal_or_meta" in by["c"]
    assert summary["n"] == 3 and summary["ok"] == 1 and summary["detected_languages"]["en"] == 1


def test_language_tags_removed_and_counted():
    raw = "De blogger schreef [en] dat het protest [es] groeide."
    assert tp.count_lang_tags(raw) == 2
    assert tp.normalize_text(raw) == "De blogger schreef dat het protest groeide."
    assert tp.normalize_text("Lijst [1] en [EN] blijven staan.") == "Lijst [1] en [EN] blijven staan."


def test_select_human_uses_given_row_numbers():
    arts = _fake_articles(30)[:30]
    recs, rep = tp.select_human(arts, "nl", "fake", n=10, n_reserve=5, indices=list(range(1000, 1030)))
    assert all(1000 <= r["orig_index"] < 1030 and r["id"] == f"nl_{r['orig_index']:06d}" for r in recs)
    assert rep["source_texts_with_language_tags"] == 0


def test_parallel_run_and_regeneration(tmp_path):
    recs, _ = tp.select_human(_fake_articles(), "tr", "fake", n=40, n_reserve=0, seed=3)
    be = FakeBackend()
    hs = g.JsonlStore(str(tmp_path / "h.jsonl"))
    g.run_headlines(recs, be, hs, workers=8)
    assert len(hs.done) == 40 and len({c["seed"] for c in be.calls}) == 40
    st_ = g.JsonlStore(str(tmp_path / "a.jsonl"))
    g.run_articles(recs, hs.done, be, st_, "gpt-4o-mini", workers=8)
    assert len(st_.done) == 20 and all(r["attempt"] == 0 for r in st_.rows())
    bad = set(list(st_.done)[:3])
    old = {i: st_.done[i]["seed"] for i in bad}
    g.run_articles(recs, hs.done, be, st_, "gpt-4o-mini", attempt=1, only_ids=bad)
    reread = g.JsonlStore(str(tmp_path / "a.jsonl"))                  # newest row wins after reload
    assert all(reread.done[i]["attempt"] == 1 and reread.done[i]["seed"] != old[i] for i in bad)
    assert sum(r["attempt"] == 0 for r in reread.rows()) == 17
    n_calls = len(be.calls)
    g.run_articles(recs, hs.done, be, reread, "gpt-4o-mini", attempt=1, only_ids=bad)   # not repeated
    assert len(be.calls) == n_calls


def test_repeated_sentence_detected():
    t = "Kazı çalışması bölgede başlatılmıştı. Uzmanlar inceleme yaptı. Kazı çalışması bölgede başlatılmıştı."
    assert q.max_sentence_repeats(t) == 2
    assert q.max_sentence_repeats("Birinci cümle burada yer alıyor. İkinci cümle ondan farklı.") == 1


# ---------------- sentence ends (added 16 Nov 2026) ----------------

NEWS_STYLE = [
    # English: full stop inside the quotation marks, a question in quotes, a parenthesis, initials
    'The minister was clear. "We will not accept this." Officials said talks would resume Monday. '
    '"It is too early to say," he added.',
    'She asked, "Who will pay for it?" Nobody answered. The meeting ended at noon.',
    'The agency cut its forecast (it had expected growth.) Markets fell sharply. Analysts were surprised.',
    'The statement came from U.S. President Biden on Monday. He spoke at 5 p.m. The talks continue.',
    'He wrote: "The city [...] was calm." Then the protests began. [The post was later deleted.] Nobody commented.',
    # Dutch: single quotation marks, a title, a sentence that starts with an apostrophe
    "De minister was duidelijk. 'Dit accepteren wij niet.' Volgens dr. Jansen is dat niet waar. "
    "'s Avonds volgde een verklaring.",
    # Turkish: quotation, ordinal number, thousands written with a full stop
    'Bakan net konuştu. "Bunu kabul etmeyeceğiz." Açıklamayı 19. Uluslararası Zirve öncesinde yaptı. '
    'Toplantıya 1.500 kişi katıldı. Görüşmeler sürecek.',
]


def test_split_sentences_removes_nothing():
    # the bug of the 15 Nov version: the closing quote or bracket after a full stop was lost
    for text in NEWS_STYLE:
        assert " ".join(tp.split_sentences(text)) == text
    sents = tp.split_sentences(NEWS_STYLE[0])
    assert sents[1] == '"We will not accept this."' and len(sents) == 4
    assert tp.split_sentences(NEWS_STYLE[1])[0] == 'She asked, "Who will pay for it?"'
    assert tp.split_sentences(NEWS_STYLE[2])[0].endswith("growth.)")
    assert tp.split_sentences(NEWS_STYLE[4])[2] == "[The post was later deleted.]"


def test_split_sentences_boundaries():
    assert tp.split_sentences("Eerste zin. Tweede zin begint hier. en dit hoort er nog bij.") == [
        "Eerste zin.", "Tweede zin begint hier. en dit hoort er nog bij."]          # no capital, no new sentence
    assert len(tp.split_sentences("Het werd één. één ding bleef onduidelijk.")) == 1   # accented lower-case letter
    assert len(tp.split_sentences("İlk cümle bitti. İkinci cümle başladı. Şimdi üçüncü.")) == 3
    assert len(tp.split_sentences("Prices rose 3.5 per cent. In 2024 they fell.")) == 2  # digit starts a sentence
    assert tp.split_sentences("Tek cümle") == ["Tek cümle"] and tp.split_sentences("") == []


def test_glued_sentence_ends_are_counted_not_split():
    glued = 'The talks ended without a deal.Officials said they would meet again. "We made progress."The next round is in May.'
    assert tp.count_glued_sentence_ends(glued) == 2
    assert len(tp.split_sentences(glued)) == 2                       # the splitter needs a space
    for clean in NEWS_STYLE + ["Visit example.com or call the U.S.A office. Ph.D students came."]:
        assert tp.count_glued_sentence_ends(clean) == 0


def test_trim_incomplete_tail_stops_at_real_sentence_ends_only():
    cases = {
        "Prices rose sharply this year. Inflation reached 3.5 per cent in the fi": "Prices rose sharply this year.",
        "The deal was signed in Ankara. It was announced by U.S. President Bid": "The deal was signed in Ankara.",
        "Zirve yarın başlıyor. Toplantıya yaklaşık 1.500 kişi kat": "Zirve yarın başlıyor.",
        "Zirve yarın başlıyor. Açıklama 19. Uluslararası Zirve öncesinde yap": "Zirve yarın başlıyor.",
        "De vergadering begon om 17.30 uur. Volgens dr. Jansen was dat te la": "De vergadering begon om 17.30 uur.",
        'He was clear. "We will not accept this." Officials said talks would res': 'He was clear. "We will not accept this."',
        "The talks ended without a deal.Officials said they would me": "The talks ended without a deal.",
        "Tam cümle. Yarım kalan cüm": "Tam cümle.",
    }
    for raw, expected in cases.items():
        assert tp.trim_incomplete_tail(raw) == expected
    for whole in ["Tam cümle. Bu da tam.", 'He said: "We are ready."', "Geen enkel leesteken hier", ""]:
        assert tp.trim_incomplete_tail(whole) == whole               # complete texts stay as they are
    text, flags = tp.clean_generated("İlk paragraf tamamlandı. Enflasyon yüzde 3.5 oranında art", "length")
    assert text == "İlk paragraf tamamlandı." and flags["trimmed_tail"]


# ---------------- repairs at dataset building (code version 2026-11-17) ----------------

LINK_NOTES = ["[en - alle links]", "[Engels - alle links]", "[en-alle links]", "[es - alle links tenzij anders aangegeven]",
              "[En - alle links]", "[alle links - fr]", "[en, alle links]", "[link - eng]", "[en- alle links]",
              "[Engels - alle links, tenzij anders aangegeven]", "[EN - alle links]", "[en]", "[en, ar]", "[ja/en]", "[en, ru]"]
NOT_NOTES = ["[...]", "[..]", "[sic]", "[and]", "[the]", "[ing]", "[En]", "[mkd]", "[US]", "[links]", "[links op de foto]",
             "[rechts - links]", "[voormalig eerste minister]", "[grensposten]", "[1]", "[$103 million]", "[May 19]"]


def test_link_notes_are_removed_and_other_brackets_stay():
    for note in LINK_NOTES:
        assert tp.is_link_note(note[1:-1]), note
        assert tp.remove_link_notes(f"De blogger schrijft {note} over het nieuws.") == ("De blogger schrijft over het nieuws.", 1)
    for other in NOT_NOTES:
        assert not tp.is_link_note(other[1:-1]), other
        text = f"De blogger schrijft {other} over het nieuws."
        assert tp.remove_link_notes(text) == (text, 0)
    # spaces around the place where a note stood
    assert tp.remove_link_notes("Zo schrijft hij [en - alle links]. De rest volgt [en, ar], zegt zij.") == \
        ("Zo schrijft hij. De rest volgt, zegt zij.", 2)
    assert tp.remove_link_notes("[en - alle links] De tekst begint hier [...] en gaat door.") == \
        ("De tekst begint hier [...] en gaat door.", 1)
    # a note between two glued paragraphs leaves the glue for the spacing rule
    text, n = tp.remove_link_notes("Dat was het einde.[en - alle links]De volgende alinea begint.")
    assert (text, n) == ("Dat was het einde.De volgende alinea begint.", 1)
    assert tp.insert_missing_spaces(text)[0] == "Dat was het einde. De volgende alinea begint."


SPACING_CASES = {
    # plain: a finished sentence and the start of the next paragraph
    "The talks ended without a deal.Officials said so.": "The talks ended without a deal. Officials said so.",
    "Is dat zo?Ja, zegt hij.Echt waar!Dan gaan we.": "Is dat zo? Ja, zegt hij. Echt waar! Dan gaan we.",
    "Toplantı bitti.İkinci oturum yarın.Öncelikle şunu söyledi.": "Toplantı bitti. İkinci oturum yarın. Öncelikle şunu söyledi.",
    "Hij wachtte...Daarna ging hij weg.": "Hij wachtte... Daarna ging hij weg.",
    # after a digit, after capitals, chains of titles
    "It happened in 2015.The court ruled later.": "It happened in 2015. The court ruled later.",
    "It hurts the U.S.The order was signed.": "It hurts the U.S. The order was signed.",
    "Prof.Dr.Ensar Gül konuştu.": "Prof. Dr. Ensar Gül konuştu.",
    # closing marks before or after the full stop
    "Hij zag het (zie onder).Daarna ging hij.": "Hij zag het (zie onder). Daarna ging hij.",
    "Hij zag het (en ging weg.)Daarna kwam zij.": "Hij zag het (en ging weg.) Daarna kwam zij.",
    'Hij noemde het "een schande".De rest zweeg.': 'Hij noemde het "een schande". De rest zweeg.',
    # an opening bracket starts the next paragraph
    "Dat was het einde.(Zie ook de bron.)": "Dat was het einde. (Zie ook de bron.)",
    # a one-letter word or a word in capitals, only after a clear sentence end
    "You better believe it.A spokesman said so.": "You better believe it. A spokesman said so.",
    "The talks ended.I think so too.": "The talks ended. I think so too.",
    "The talks ended.NATO said nothing.": "The talks ended. NATO said nothing.",
    "It was 2015.A year later he left.": "It was 2015. A year later he left.",
    "Bakan bunu söyledi.T.C. Merkez Bankası yarın açıklayacak.": "Bakan bunu söyledi. T.C. Merkez Bankası yarın açıklayacak.",
    "She said so.J.K. Rowling wrote it.": "She said so. J.K. Rowling wrote it.",
    # a Dutch sentence that starts with a shortened word
    "Dat was een vergissing.'s Avonds volgde een verklaring.": "Dat was een vergissing. 's Avonds volgde een verklaring.",
    "Zo noemde hij het: \"een vergissing\".'t Is niet anders.": "Zo noemde hij het: \"een vergissing\". 't Is niet anders.",
    # quotation marks: closes the old sentence
    '"We agree."The minister left the room.': '"We agree." The minister left the room.',
    # quotation marks: opens the new sentence
    'He left the room and said."We go on," he added.': 'He left the room and said. "We go on," he added.',
    # two in a row: one for each side
    '"We agree.""We too," she said.': '"We agree." "We too," she said.',
    # single quotation marks, with apostrophes inside words around them
    "Hij zei: 'Wij gaan door met de foto's.'De minister knikte.": "Hij zei: 'Wij gaan door met de foto's.' De minister knikte.",
    "De minister knikte.'Zo'n dag is het,' zei hij.": "De minister knikte. 'Zo'n dag is het,' zei hij.",
    # several paragraphs in a row, each decided on its own
    'It ended."We agree."The minister left."We too," she said.': 'It ended. "We agree." The minister left. "We too," she said.',
}
SPACING_UNCHANGED = [
    "Prices rose 3.5 per cent. In 2024 they fell to 1.500 units at 17.30 hours.",
    "He has a Ph.D in physics and a Ph.D. in law. The U.S.A said no. J.K. Rowling wrote it.",
    "See e.g.this example, art.3 and nr.5 of the list. No.1 is first.",
    "Visit www.Example.Com/Page or http://Site.Org/Start.Html today. Mail naam@Voorbeeld.Nl for more.",
    'He was clear. "We will not accept this." Officials said talks would resume. (More follows.) Then it ended.',
    "Yeni karar açıklandı. Bakan konuştu. T.C. Devlet Demiryolları açıklama yaptı.",
    "Het begon in 200 v.Chr. en eindigde in 50 n.Chr. volgens haar. Zij heeft een M.Sc in fysica en een D.Phil in recht.",
    "",
]


def test_missing_spaces_are_inserted_where_a_sentence_end_is_glued():
    for glued, expected in SPACING_CASES.items():
        out, inserted, _ = tp.insert_missing_spaces(glued)
        assert out == expected, (glued, out)
        assert out.replace(" ", "") == glued.replace(" ", "")              # only spaces were added
        assert len(out) - len(glued) == sum(inserted.values())
        assert tp.insert_missing_spaces(out)[0] == out                     # a second pass changes nothing
        assert tp.count_glued_sentence_ends(out) == 0
    for clean in SPACING_UNCHANGED + NEWS_STYLE:
        out, inserted, _ = tp.insert_missing_spaces(clean)
        assert out == clean and not inserted, (clean, out)


def test_missing_spaces_kinds_and_places_left_alone():
    kinds = lambda text: dict(tp.insert_missing_spaces(text)[1])   # noqa: E731
    assert kinds("The talks ended.Officials said so.") == {"plain": 1}
    assert kinds("He left (at last.)Then she came.") == {"after_closing_mark": 1}
    assert kinds("The talks ended.NATO said nothing.A man left.") == {"one_letter_word_or_capitals": 2}
    assert kinds("Dat was het einde.(Zie ook de bron.)") == {"before_opening_bracket": 1}
    assert kinds('"We agree."The minister left the room.') == {"quotation_mark_closes_by_balance": 1}
    assert kinds('He said."We go on," he added.') == {"quotation_mark_opens_by_balance": 1}
    assert kinds('"We agree.""We too," she said.') == {"between_two_quotation_marks": 1}
    # no side needs the mark: it closes a quotation only if one is open at that point
    assert tp.insert_missing_spaces('He said so."Then he left.')[0] == 'He said so. "Then he left.'
    assert kinds('He said so."Then he left.') == {"quotation_mark_opens_by_count": 1}
    assert kinds('He said "so again."Then he left "at last.') == {"quotation_mark_closes_by_count": 1}    # both sides odd
    # a web or e-mail address is never touched, also when it ends a paragraph
    out, inserted, left = tp.insert_missing_spaces("Zie www.voorbeeld.nl.De rest volgt.Het einde.")
    assert out == "Zie www.voorbeeld.nl.De rest volgt. Het einde." and left == {"in_web_or_email_address": 1}
    assert tp.insert_missing_spaces("Het begon in 200 v.Chr. en eindigde later.")[2] == {"dotted_abbreviation": 1}
    # a name with @ in front is not an address
    assert tp.insert_missing_spaces("Dat schreef @Gebruiker.De rest volgt.")[0] == "Dat schreef @Gebruiker. De rest volgt."


def test_space_after_comma_semicolon_colon_between_two_letters():
    out, inserted, left = tp.insert_missing_spaces("Foto:Jan Jansen,gebruikt met toestemming;daarna volgt de tekst.")
    assert out == "Foto: Jan Jansen, gebruikt met toestemming; daarna volgt de tekst."
    assert inserted == {"after_comma_semicolon_colon": 3} and not left
    for same in ["Om 17:30 waren er 1,5 miljoen mensen; 3:2 werd het.", "Zie http://voorbeeld.nl/a,b en mail a@b.nl,c@d.nl nu.",
                 "Zo'n dag, zei hij: goed; heel goed."]:
        assert tp.insert_missing_spaces(same)[0] == same
    out, inserted, left = tp.insert_missing_spaces("Hij zei &quot;ja&quot;tegen AT&amp;T,en ging.")
    assert out == "Hij zei &quot;ja&quot;tegen AT&amp;T, en ging." and left == {"semicolon_of_html_entity": 3}
    assert tp.insert_missing_spaces("Foto:Jan Jansen,daarna de tekst.", commas=False)[0] == "Foto:Jan Jansen,daarna de tekst."


def test_repair_formatting_runs_both_repairs_and_counts():
    raw = ("De blogger schrijft [en - alle links] over het nieuws.Hij zegt: \"Het gaat goed.\"De rest volgt [...] later,"
           "zegt hij.")
    text, counts = tp.repair_formatting(raw)
    assert text == ('De blogger schrijft over het nieuws. Hij zegt: "Het gaat goed." De rest volgt [...] later, zegt hij.')
    assert counts["link_notes_removed"] == 1
    assert counts["spaces_inserted"] == {"plain": 1, "quotation_mark_closes_by_balance": 1, "after_comma_semicolon_colon": 1}
    assert tp.repair_formatting(text) == (text, {"link_notes_removed": 0, "spaces_inserted": {}, "left_alone": {}})
    assert tp.repair_formatting(raw, notes=False, spacing=False)[0] == raw
    # counting patterns: before the repair the glue is seen, after it nothing is left
    assert tp.count_stuck_forms(raw) == {"word.Word": 1, 'word."Word': 1, "word,word": 1}
    assert not tp.count_stuck_forms(text)


def test_repairs_on_random_texts_only_add_spaces_and_are_stable():
    import random
    rng = random.Random(7)
    words = ["deal", "said", "minister", "Ankara", "the", "U.S.", "2015", "it", "NATO", "A", "foto's", "zo'n", "Dr.", "3.5"]
    ends = [".", "?", "!", '."', ".'", ".)", '".', '.""', "...", ","]
    for _ in range(400):
        parts = []
        for _ in range(rng.randint(2, 7)):
            sent = " ".join(rng.choice(words) for _ in range(rng.randint(2, 9)))
            parts.append(sent[0].upper() + sent[1:] + rng.choice(ends))
        text = "".join(p + rng.choice(["", " "]) for p in parts).strip()
        out, inserted, _ = tp.insert_missing_spaces(text)
        assert out.replace(" ", "") == text.replace(" ", "")
        assert len(out) - len(text) == sum(inserted.values())
        again, inserted2, _ = tp.insert_missing_spaces(out)
        assert again == out and not inserted2

"""Invented stand-ins for the Turkish run (notebook 03c): two small files in the format of trnews-64,
an archive that holds them, and a generator that takes the place of the OpenAI API and of Llama.

Nothing here comes from trnews-64. The sentences are built from four short word lists; they are
Turkish enough for the language check and have no question mark, no exclamation mark, no first
person and no odd spacing unless one is planted on purpose.
"""
from __future__ import annotations

import hashlib
import os
import random
import tarfile

SUBJECTS = ["Bakanlık", "Hükümet", "Belediye", "Emniyet müdürlüğü", "Belediye başkanı", "Şirket yönetimi", "Mahkeme heyeti",
            "Üniversite yönetimi", "Sendika temsilcileri", "Valilik", "Kurul üyeleri", "Meclis komisyonu", "Dernek başkanı",
            "Federasyon yetkilileri", "Bölge müdürlüğü", "Ticaret odası"]
TAILS = ["önümüzdeki aylarda", "bölge halkıyla görüştükten sonra", "önceki itirazlara rağmen", "bir sözcünün açıklamasına göre",
         "geçen hafta yapılan toplantıda", "yeni yılın ilk günlerinde", "uzun süren tartışmaların ardından",
         "resmi verilere dayanarak", "dün akşam saatlerinde", "yapılan yazılı açıklamayla"]
OBJECTS = ["yeni planı", "konut projesini", "sokak güvenliği önlemlerini", "bölgedeki eğitim çalışmalarını", "ulaşım yatırımlarını",
           "sağlık hizmetlerindeki değişikliği", "çevre düzenlemesini", "bütçe taslağını", "enerji anlaşmasını",
           "turizm programını", "tarım desteklerini", "kültür merkezinin yapımını"]
VERBS = ["açıkladı", "onayladı", "yeniden ele aldı", "kamuoyuyla paylaştı", "gündemine aldı", "erteledi", "başlattı",
         "değerlendirdi", "kabul etti", "duyurdu"]
PLANTED = {   # what is added to an article, and the rule of tr_source that must catch it
    "column_three_dots": lambda t: t.replace(". ", "... ", 1),
    "column_question_mark": lambda t: t.replace(". ", ". Peki bu karar kimi ilgilendiriyor? ", 1),
    "column_first_person": lambda t: t.replace(". ", ". Bu yazımı toplantıdan hemen sonra yazmaya karar verdim. ", 1),
    "starts_in_capitals": lambda t: "CUMHURİYET Karar bekleniyor " + t,
    "space_inside_quotation_marks": lambda t: t.replace(". ", '. Yetkililer " Çalışmalar sürüyor " dedi. ', 1),
    "suffix_apart": lambda t: t.replace(". ", ". Toplantıya Ahmet Yılmaz 'ın ekibi de katıldı. ", 1),
    "capitals_in_a_row": lambda t: t.replace(". ", ". KARAR YARIN AÇIKLANACAK ", 1),
}
HARMLESS = {  # what the build removes or cuts away anyway: an article with it must be KEPT
    "place_line_in_capitals": lambda t: "ANKARA (AA) - " + t,
    "agency_name_at_the_end": lambda t: t + " (AA)",
    "unfinished_last_sentence": lambda t: t + " Toplantının ardından yeni bir açıkla",
}


PLACES = ["Ankara'daki", "İzmir'deki", "Bursa'daki", "Konya'daki", "Adana'daki", "Antalya'daki", "Trabzon'daki", "Samsun'daki",
          "Kayseri'deki", "Eskişehir'deki", "Mersin'deki", "Erzurum'daki", "Van'daki", "Denizli'deki", "Malatya'daki",
          "Diyarbakır'daki", "Manisa'daki", "Balıkesir'deki", "Edirne'deki", "Rize'deki", "Muğla'daki", "Hatay'daki"]
ADJECTIVES = ["kapsamlı", "uzun vadeli", "tartışmalı", "beklenen", "yenilenen", "ortak", "bölgesel", "ek", "geçici", "kalıcı",
              "öncelikli", "güncel"]


def sentence(rng: random.Random) -> str:
    # a year and an amount in every sentence: enough different words for the check on repetitive texts
    return (f"{rng.choice(SUBJECTS)} {rng.randint(1990, 2022)} yılında {rng.choice(TAILS)} {rng.choice(PLACES)} "
            f"{rng.randint(2, 980)} milyon liralık {rng.choice(ADJECTIVES)} {rng.choice(OBJECTS)} {rng.choice(VERBS)}.")


def sentences(rng: random.Random, n_words: int) -> list[str]:
    """Different sentences with about ``n_words`` words in all."""
    out, seen, words = [], set(), 0
    while words < n_words:
        s = sentence(rng)
        if s not in seen:
            seen.add(s)
            out.append(s)
            words += len(s.split())
    return out


def article(rng: random.Random, n_words: int) -> str:
    return " ".join(sentences(rng, n_words))


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def make_trnews(folder: str, n_per_split: int = 400, seed: int = 7, without_part: str | None = None,
                names_in_archive: dict | None = None) -> dict:
    """Two raw files in the format of trnews-64 (one article per block, blocks separated by an empty line)
    and the archive ``trnews-64.tar.bz2`` that holds them. Returns paths, numbers of articles and checksums.
    Of every 20 articles: 12 plain ones of the right length (3 of them with something harmless that the
    build removes or cuts away, see HARMLESS), 2 outside the length window, 1 repeat of the article before
    it, and 5 with something planted that a rule must catch.
    without_part: leave that part out of the archive (to test a broken download).
    names_in_archive: {part: file name inside the archive}, for an archive that names a part differently."""
    os.makedirs(folder, exist_ok=True)
    info = {"paths": {}, "articles": {}, "sha256": {}, "planted": {}, "harmless": {}}
    kinds = list(PLANTED)
    for j, split in enumerate(("test", "val")):
        rng = random.Random(f"trnews|{seed}|{split}")
        blocks, planted, harmless = [], {}, {}
        for i in range(n_per_split):
            k = i % 20
            text = article(rng, rng.randint(230, 520))
            if k in (3, 13):
                text = article(rng, 90 if k == 3 else 760)                       # outside 200-600 words
            elif k == 7 and blocks:
                text = blocks[-1]                                                 # a repeat
            elif k in (1, 5, 9, 15, 18):
                kind = kinds[(i // 20 * 5 + (1, 5, 9, 15, 18).index(k)) % len(kinds)]
                text = PLANTED[kind](text)
                planted[kind] = planted.get(kind, 0) + 1
            elif k in (11, 14, 17):
                kind = list(HARMLESS)[(11, 14, 17).index(k)]
                text = HARMLESS[kind](text)
                harmless[kind] = harmless.get(kind, 0) + 1
            blocks.append(text)
        path = os.path.join(folder, f"trnews-64.{split}.raw")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(blocks) + "\n")
        info["paths"][split], info["articles"][split], info["sha256"][split] = path, len(blocks), _sha256(path)
        info["planted"][split], info["harmless"][split] = planted, harmless
    info["archive"] = os.path.join(folder, "trnews-64.tar.bz2")
    with tarfile.open(info["archive"], "w:bz2") as tar:
        for split, path in info["paths"].items():
            if split != without_part:
                tar.add(path, arcname=f"trnews-64/{(names_in_archive or {}).get(split, os.path.basename(path))}")
        tar.add(info["paths"]["test"], arcname="trnews-64/trnews-64.train.raw")        # a member that must be ignored
    return info


class StandInChat:
    """Takes the place of ``generate.OpenAIChat`` or ``generate.LlamaLocal`` in tests and dry runs.

    The answer depends only on the prompt kind and the seed. Some seeds give a faulty text on purpose
    (too short, one sentence twice, or a sign that a rule of the Turkish source catches), so that the
    quality check and the regeneration have something to do; a regeneration uses another seed and
    therefore usually succeeds. Every fourth text starts with a place line in capitals, as chat models
    often write one: the build removes it, so the quality check must not reject the text for it."""

    def __init__(self, flavour: str):
        self.flavour = flavour                              # "openai" or "llama"
        self.model = f"standin-{flavour}"
        self.calls = 0
        if flavour == "llama":
            self.top_k = 50

    def chat(self, prompt: str, temperature: float, top_p: float, max_tokens: int, seed: int) -> dict:
        self.calls += 1
        rng = random.Random(f"{self.flavour}|{seed}")
        if prompt.startswith("Write a news headline"):
            text = f"{rng.choice(SUBJECTS)} {rng.choice(OBJECTS)} {rng.choice(VERBS)}"
            return {"text": text, "finish_reason": "stop", "model": self.model, "tokens_in": 300, "tokens_out": 14}
        finish = "stop"
        if seed % 9 == 0:                                   # faulty on purpose: far too short
            body = sentences(rng, 40)
        elif seed % 11 == 0:                                # faulty on purpose: one sentence twice
            body = sentences(rng, 220)
            body.append(body[2])
        elif seed % 7 == 0:                                 # faulty on purpose: the voice of a column
            body = sentences(rng, 240)
            body.insert(3, "Gelişmeleri yakından takip ediyoruz!")
        else:
            body = sentences(rng, rng.randint(230, 420))
        if seed % 4 == 1:                                   # a place line: harmless, the build removes it
            body[0] = "ANKARA - " + body[0]
        if self.flavour == "openai":                        # a title line and paragraphs, as chat models like to write
            third = max(1, len(body) // 3)
            text = "**Uydurma haberin başlığı**\n\n" + " ".join(body[:third]) + "\n\n" + " ".join(body[third:])
        else:
            text = " ".join(body)
        if seed % 5 == 0 and seed % 9 and seed % 11 and seed % 7:        # stopped by the token limit: the last sentence is cut off
            text, finish = text + " Belediye önümüzdeki aylarda yeni pla", "length"
        return {"text": text, "finish_reason": finish, "model": self.model, "tokens_in": 60,
                "tokens_out": min(max_tokens, int(len(text.split()) * 2.6))}

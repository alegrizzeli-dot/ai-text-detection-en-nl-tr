"""Stand-ins for testing the Dutch run without the NOS file, without an API key and without a GPU.

Everything here is INVENTED. The sentences are built from a small list of Dutch words, so that the
language check recognises them as Dutch; they report nothing that happened.

* ``article``            an invented Dutch news-like text of a given length
* ``make_nos_csv``       a file with the five columns of the NOS file, with the oddities that the
                         leave-out rules are written for (bylines, briefings, sub-headings, ...)
* ``StandInChat``        takes the place of the OpenAI and the Llama backend of ``generate.py``
"""
from __future__ import annotations

import csv
import hashlib
import os
import random
import unicodedata

SUBJECTS = ["De minister", "Het kabinet", "De gemeente", "De politie", "De burgemeester", "Het bedrijf", "De rechter",
            "De vakbond", "Het ziekenhuis", "De school", "De provincie", "Het bestuur", "De commissie",
            "De woordvoerder", "De onderzoeker", "Het ministerie", "De organisatie", "De inspectie", "Het parlement",
            "De raad", "Een groep bewoners", "De directeur", "Het waterschap", "De universiteit"]
VERBS = ["heeft vandaag besloten tot", "wil volgend jaar beginnen met", "zegt geen bezwaar te hebben tegen",
         "onderzoekt de gevolgen van", "waarschuwt voor problemen met", "maakte gisteren geld vrij voor",
         "verwacht veel van", "is niet tevreden over", "werkt sinds vorige maand aan", "trekt extra geld uit voor",
         "kondigde een onderzoek aan naar", "ziet weinig in", "stemde na lang overleg in met",
         "spreekt van een succes bij", "heeft stevige kritiek op", "vraagt meer aandacht voor"]
OBJECTS = ["het nieuwe plan", "de bouw van woningen", "de veiligheid op straat", "het onderwijs in de regio",
           "de kosten van de zorg", "het verkeer in de binnenstad", "de opvang van vluchtelingen",
           "de prijzen in de supermarkt", "het vervoer per trein", "de regels voor bedrijven",
           "het gebruik van energie", "de kwaliteit van het water", "de toekomst van de haven",
           "het werk van de brandweer", "de begroting van volgend jaar", "de aanleg van fietspaden",
           "het tekort aan leraren", "de hulp aan gezinnen"]
TAILS = ["in de komende maanden", "na overleg met de bewoners", "ondanks eerdere bezwaren", "volgens een woordvoerder",
         "omdat de situatie is veranderd", "zodat niemand hoeft te wachten", "tot verrassing van de oppositie",
         "in het hele land", "na een lange vergadering", "zonder verdere toelichting",
         "met steun van een meerderheid", "voor het einde van het jaar", "al is niet iedereen het daarmee eens",
         "terwijl de kosten blijven stijgen"]
SUBHEADINGS = ["Kritiek", "Geen besluit", "Onderzoek loopt", "Zorgen", "Lange wachttijd"]
CATEGORIES = ["Binnenland", "Buitenland", "Politiek", "Economie", "Regionaal nieuws"]


def sentence(rng: random.Random) -> str:
    return f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} {rng.choice(TAILS)}."


def sentences(rng: random.Random, n_words: int) -> list[str]:
    """Different sentences that together have about n_words words."""
    out, seen, n = [], set(), 0
    while n < n_words:
        s = sentence(rng)
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
        n += len(s.split())
    return out


def article(rng: random.Random, n_words: int) -> str:
    return " ".join(sentences(rng, n_words))


def make_nos_csv(path: str, n_rows: int = 1600, seed: int = 7) -> dict:
    """Write a stand-in for nos-news.csv. Returns its size and SHA-256 and how many rows of each kind it has."""
    rng = random.Random(seed)
    rows, kinds = [], {}

    def add(kind, title, content, year=None):
        y = year or rng.randint(2010, 2021)
        when = f"{y}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00"
        # the real file stores its texts in the Unicode form NFKD
        rows.append([when, title, unicodedata.normalize("NFKD", content), rng.choice(CATEGORIES),
                     f"https://example.invalid/artikel/{len(rows)}"])
        kinds[kind] = kinds.get(kind, 0) + 1

    for i in range(n_rows):
        body = sentences(rng, rng.choice([60, 110, 170, 200, 240, 280, 330, 420, 520, 720]))
        title = f"Verzonnen bericht {i} over de begroting"
        p = rng.random()
        if p < 0.03:
            add("briefing", f"Wekdienst {i % 28 + 1}/10: verzonnen dag", "Goedemorgen! " + " ".join(body) + " Fijne dag!")
        elif p < 0.07:
            add("byline", title, "Door verslaggever Jan Jansen " + " ".join(body))
        elif p < 0.12:
            k = rng.randrange(1, len(body))
            add("subheading", title, " ".join(body[:k]) + " " + rng.choice(SUBHEADINGS) + " " + " ".join(body[k:]))
        elif p < 0.16:
            k = rng.randrange(1, len(body))
            add("colon", title, " ".join(body[:k])[:-1] + " zoals hier te zien: " + " ".join(body[k:]))
        elif p < 0.19:
            add("no_final_mark", title, " ".join(body)[:-1] + " en dat is te zien op deze beelden:")
        elif p < 0.22:
            add("points_to_page", title, " ".join(body) + " Bekijk hier de reacties.")
        elif p < 0.24:
            add("web_address", title, " ".join(body) + " Meer staat op www.example.invalid.")
        else:
            text = " ".join(body)
            if rng.random() < 0.2:                         # accents, quotation marks: must survive untouched
                text += ' "Dit is één goed idee voor de coöperatie", zei de directeur café-eigenaar.'
            add("plain", title, text)
    add("empty", "Leeg bericht", "", year=2015)
    add("literal_NA", "NA", "NA", year=2015)
    rows.append(list(rows[5]))                             # the same text twice, as in the real file
    rows[-1][4] = "https://example.invalid/artikel/dubbel"
    kinds["repeat"] = 1
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["datetime", "title", "content", "category", "url"])
        w.writerows(rows)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"path": path, "bytes": os.path.getsize(path), "sha256": sha, "rows": len(rows), "kinds": kinds}


class StandInChat:
    """Takes the place of ``generate.OpenAIChat`` or ``generate.LlamaLocal`` in tests and dry runs.

    The answer depends only on the prompt kind and the seed. Some seeds give a faulty text on
    purpose (too short, or one sentence twice), so that the quality check and the regeneration
    have something to do; a regeneration uses another seed and therefore usually succeeds."""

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
            text = f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)}"
            return {"text": text, "finish_reason": "stop", "model": self.model, "tokens_in": 300, "tokens_out": 14}
        finish = "stop"
        if seed % 9 == 0:                                   # faulty on purpose: far too short
            body = sentences(rng, 40)
        elif seed % 11 == 0:                                # faulty on purpose: one sentence twice
            body = sentences(rng, 220)
            body.append(body[2])
        else:
            body = sentences(rng, rng.randint(230, 420))
        if self.flavour == "openai":                        # a title line and paragraphs, as chat models like to write
            third = max(1, len(body) // 3)
            text = "**Verzonnen kop boven het bericht**\n\n" + " ".join(body[:third]) + "\n\n" + " ".join(body[third:])
        else:
            text = " ".join(body)
        if seed % 5 == 0 and seed % 9 and seed % 11:        # stopped by the token limit: the last sentence is cut off
            text, finish = text + " De gemeente heeft vandaag besloten tot het nieu", "length"
        return {"text": text, "finish_reason": finish, "model": self.model, "tokens_in": 60,
                "tokens_out": min(max_tokens, int(len(text.split()) * 1.8))}

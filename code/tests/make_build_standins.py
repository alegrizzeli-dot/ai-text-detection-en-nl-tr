"""Invented generation files in three languages, for the dry run of the build notebook (04b).

Nothing here is real text. The files have the shape of the real ones: human_<lang>.jsonl,
headlines_<lang>.jsonl, ai_<lang>_<generator>.jsonl, a zip of the folder "v1" as Google Drive
packs it, and a zip of a Dutch run as notebook 03b writes it. Some AI texts open with a long
title and a place line, and some English human texts open with a place line, so that the rules
of 20 Nov have something to remove.
"""
from __future__ import annotations

import json
import os
import random
import zipfile

from make_nos_standins import article as dutch_article
from test_dataset import POOL as TR_POOL

GENERATORS = ("gpt-4o-mini", "llama-3-8b")
EN_POOL = """The government presented the details of its new economic programme on Tuesday.
Opposition parties said the measures announced by the cabinet did not go far enough.
The central bank will announce its decision on interest rates next week.
Economists expect inflation to fall slowly towards the end of the year.
A rise in public transport fares caused a heated debate in the capital.
The mayor said the new underground line would open to passengers next year.
The health ministry warned citizens about a sharp increase in flu cases.
Schools across the country closed early because of the heavy snowfall.
Weather officials issued a warning for strong rain during the weekend.
Farmers fear that the harvest will be poor because of the long drought.
The tourism sector hopes to welcome a record number of visitors this summer.
The national team won its friendly match by two goals on Saturday evening.
The coach said he was pleased with the performance of the young players.
University students marched through the city to draw attention to high rents.
The court announced its ruling in a case that had lasted for many years.
Prosecutors opened a wide investigation into the incident at the harbour.
Police increased security measures in the centre of the city after the protest.
The energy company said it would lower the price of natural gas in spring.
Industrial production grew by three per cent compared with the previous month.
Exporters complained about the sudden swings in the exchange rate.
The culture festival will bring together artists from ten different countries.
The new novel by the famous writer attracted great interest from readers.
Archaeologists found a mosaic in the ancient town that is two thousand years old.
Scientists developed a new early warning system against the risk of earthquakes.
The forest fire was brought under control after hours of work by the crews.
Long queues formed on the motorway because of repair work on the bridge.
The airline announced that it would add new flights to its winter timetable.
Pensioners hope that the planned rise will ease the pressure on their budgets.
Trade unions put their demands on the table in the talks about the minimum wage.
The foreign minister stressed that relations with neighbouring countries would improve.
The president will meet foreign guests in the capital on Thursday afternoon.
Residents are waiting for a solution to the rapid rise in housing costs.
Shopkeepers in the old market said the holiday season had been a busy one.
Volunteers gathered early in the morning to clean the beach near the port.
The new emergency ward of the hospital will open its doors next month.
The local council set aside extra money for the renewal of the city parks.""".splitlines()
PLACES = {"en": ("WASHINGTON", "NEW YORK", "London, 3 May"), "nl": ("AMSTERDAM", "Den Haag", "Velsen, 12 oktober 2023"),
          "tr": ("ANKARA (AA)", "İstanbul", "İzmir, 15 Mart")}
LONG_TITLES = {
    "en": "Government presents the details of its new economic programme in a long session of parliament number {k} on Tuesday",
    "nl": "Kabinet presenteert alle details van het nieuwe economische programma in een lange zitting van de Kamer nummer {k}",
    "tr": "Hükümetin açıkladığı yeni ekonomi programı {k} numaralı toplantıda bütün ayrıntılarıyla kamuoyuna duyuruldu ve geniş yankı uyandırdı",
}
OPENERS = {"en": "Story number {k} of the invented data set begins with this sentence.",
           "tr": "Haber numarası {k} olan gelişme ülke gündemine oturdu."}
# for the four small unifications of 21 Nov (planted only with oddities=True)
# (a Dutch date alone is no opening for the rule, because its month has no capital: the Dutch one names a place too)
DATES = {"en": "March 3, 2023", "nl": "Brussel, 3 maart 2023", "tr": "6 Ağustos 2023"}
ASIDES = {"en": " -- as expected. ", "nl": " -- zoals verwacht. ", "tr": " -- beklendiği gibi. "}
EMPHASIS = {"en": ". The *key* point follows. ", "nl": ". Het *belangrijkste* punt volgt. ", "tr": ". Bunun *önemli* olduğu belirtildi. "}


def text(lang: str, seed: int, n_sentences: int = 28) -> str:
    rng = random.Random(f"{lang}|{seed}")
    if lang == "nl":
        return dutch_article(rng, 9 * n_sentences)
    pool = EN_POOL if lang == "en" else TR_POOL
    return " ".join([OPENERS[lang].format(k=seed)] + rng.sample(pool, n_sentences - 1))


def _write(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_language_files(folder: str, lang: str, n_sample: int, n_reserve: int, id_format, source,
                        seed0: int = 0, human_openings: bool = False, oddities: bool = False) -> dict:
    """Write the four generation files of one language into ``folder``. Returns what was planted.
    id_format and source: a format string, or a function of the running number k.
    oddities: also plant what the four small unifications of 21 Nov act on: True for all four kinds, or
    some of "hyphens" and "invisible" (human texts), "asterisks" and "second_openings" (AI texts)."""
    odd = {"hyphens", "invisible", "asterisks", "second_openings"} if oddities is True else set(oddities or ())
    os.makedirs(folder, exist_ok=True)
    human, heads, ai = [], [], {g: [] for g in GENERATORS}
    planted = {"long_titles": 0, "ai_openings": 0, "human_openings": 0, "regenerated": 0,
               "human_hyphen_runs": 0, "human_invisible": 0, "ai_asterisks": 0, "ai_second_openings": 0}
    k = seed0
    for role, n in (("sample", n_sample), ("reserve", n_reserve)):
        for g in GENERATORS:
            for _ in range(n):
                k += 1
                rid = id_format(k) if callable(id_format) else id_format.format(k)
                body = text(lang, 1000 + k)
                if "hyphens" in odd and k % 5 == 1:
                    body = body.replace(". ", ASIDES[lang], 1)
                    planted["human_hyphen_runs"] += role == "sample"
                if "invisible" in odd and k % 5 == 3:
                    body = body.replace(" ", "\u200b ", 1)
                    planted["human_invisible"] += role == "sample"
                if human_openings and k % 3 == 0:
                    body = f"{PLACES[lang][k % 2]} - {body}"
                    planted["human_openings"] += role == "sample"
                human.append({"id": rid, "language": lang, "source": source(k) if callable(source) else source, "role": role, "generator": g,
                              "n_words": len(body.split()), "text": body, "orig_index": k})
                long_title = k % 2 == 0
                headline = LONG_TITLES[lang].format(k=k) if long_title else f"{'Kop' if lang == 'nl' else 'Headline' if lang == 'en' else 'Başlık'} {k}"
                heads.append({"id": rid, "language": lang, "headline": headline, "finish_reason": "stop"})
                parts = text(lang, 5000 + k, 20).split(". ")
                first, second = ". ".join(parts[:10]) + ".", ". ".join(parts[10:])
                if "asterisks" in odd and k % 5 == 2:
                    first = first.replace(". ", EMPHASIS[lang], 1)
                    planted["ai_asterisks"] += role == "sample"
                if k % 4 in (0, 1):
                    if "second_openings" in odd and k % 8 == 0:   # a date behind the place: a second opening
                        first = f"{DATES[lang]} - {first}"
                        planted["ai_second_openings"] += role == "sample"
                    first = f"{PLACES[lang][k % 3]} - {first}"
                    planted["ai_openings"] += role == "sample"
                planted["long_titles"] += long_title and role == "sample"
                raw = f"**{headline}**\n\n{first}\n\n{second}"
                row = {"id": rid, "language": lang, "generator": g, "model": "stand-in", "headline": headline,
                       "text_raw": raw, "finish_reason": "stop", "attempt": 0, "seed": k, "tokens_out": 300,
                       "params": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 512, "top_k": 50 if g == "llama-3-8b" else None}}
                if role == "sample" and k % 17 == 0:               # a rejected first attempt, then a good second one
                    ai[g].append({**row, "text_raw": "Too short."})
                    row = {**row, "attempt": 1}
                    planted["regenerated"] += 1
                ai[g].append(row)
    human.sort(key=lambda r: r["role"] != "sample")                # sample first, then reserves, as in the real files
    _write(f"{folder}/human_{lang}.jsonl", human)
    _write(f"{folder}/headlines_{lang}.jsonl", heads)
    for g in GENERATORS:
        rows = sorted(ai[g], key=lambda r: r["attempt"])            # regenerations are appended after the first attempts
        _write(f"{folder}/ai_{lang}_{g}.jsonl", rows)
    return planted


def make_v1_zip(path: str, scratch: str, n_sample: int = 12, n_reserve: int = 4, extra_files: bool = True,
                oddities: bool = False) -> dict:
    """A zip of the folder ``v1`` as Google Drive packs it: three languages, the old Dutch ids, some other files."""
    folder = os.path.join(scratch, "v1")
    planted = {"en": make_language_files(folder, "en", n_sample, n_reserve, "en_{:06d}", "multitude_v3/voa", 0, human_openings=True,
                                         oddities=oddities),
               "nl": make_language_files(folder, "nl", n_sample, n_reserve, "nl_{:06d}", "multitude_v3/globalvoices", 1000),
               "tr": make_language_files(folder, "tr", n_sample, n_reserve, "tr_{:06d}", "trnews-64", 2000, oddities=oddities)}
    if extra_files:                                                 # files of earlier builds that the notebook has to ignore
        with open(f"{folder}/generation_report.json", "w") as f:
            json.dump({"note": "invented"}, f)
        os.makedirs(f"{folder}/before_16nov_fix", exist_ok=True)
        for name in ("dataset_v1.jsonl", "pairs_v1.jsonl", "dataset_report.json"):
            with open(f"{folder}/before_16nov_fix/{name}", "w") as f:
                f.write("{}\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, names in os.walk(folder):
            for name in sorted(names):
                full = os.path.join(root, name)
                z.write(full, "v1/" + os.path.relpath(full, folder))
    return planted


def make_dutch_run_zip(path: str, scratch: str, n_sample: int = 12, n_reserve: int = 4, finished: bool = True,
                       nos_sha256: str = "0" * 64, oddities: bool = False) -> dict:
    """A zip with the six files of a Dutch run (notebook 03b), with invented texts and ids of the NOS form."""
    folder = os.path.join(scratch, "dutch_run")
    planted = make_language_files(folder, "nl", n_sample, n_reserve, "nl_nos{:06d}", "NOS/dutch-news-articles", 3000,
                                  oddities=oddities)
    n = 2 * (n_sample + n_reserve)
    selection = {"rows": 5000, "empty": 1, "outside_length_window": 2000, "in_length_window": 2999, "left_out": 600, "kept": 2399,
                 "left_out_first_reason": {"colon_before_new_sentence": 600}, "window_words": [150, 600],
                 "selection": {"n_candidates": 2390, "n_sample": 2 * n_sample, "n_reserve": 2 * n_reserve, "seed": 42},
                 "drawn": {"n": n}, "module_version": "2026-11-20", "nos_file": {"sha256": nos_sha256, "rows": 5000}}
    report = {"run": "invented dutch run", "made": "2026-11-20 17:16 UTC", "standin_generators": True, "finished": finished,
              "enough_for_the_build": True, "gpu": None, "llama_minutes": None,
              "code": {"zip": "thesis_code_2026-11-20.zip", "sha256": "1" * 64, "version": "2026-11-20"},
              "models": {"openai": "stand-in", "llama": "stand-in", "llama_snapshots": ["0" * 40]},
              "expected": {"headlines": n, "gpt-4o-mini": n // 2, "llama-3-8b": n // 2},
              "headlines": {"n": n}, "first_attempt": {}, "final": {}, "human_selection": selection}
    with open(f"{folder}/human_selection_report_nl.json", "w", encoding="utf-8") as f:
        json.dump(selection, f)
    with open(f"{folder}/generation_report_nl.json", "w", encoding="utf-8") as f:
        json.dump(report, f)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(folder)):
            z.write(os.path.join(folder, name), name)
    return planted


def make_turkish_run_zip(path: str, scratch: str, n_sample: int = 12, n_reserve: int = 4, finished: bool = True,
                         rules_version: str = "2026-11-21", oddities: bool = False, old_ids: bool = False) -> dict:
    """A zip with the six files of a Turkish run (notebook 03c), with invented texts and ids of the new form
    (tr_t... for the test part of the corpus, tr_v... for its validation part).

    Planted for the build, once per generator: a sample text whose newest attempt still breaks a rule of the
    Turkish source (an exclamation outside quotation marks), and a sample text that is used whole and ends in
    a bracket without a final mark. The build must drop both pairs and take reserves.
    oddities: as in ``make_language_files``, but without asterisks: the quality check of a Turkish run rejects
    a text with an asterisk, so the outputs of a run hold none.
    old_ids: ids and source of the Turkish files of 14-15 Nov (to test that such files are refused)."""
    folder = os.path.join(scratch, "turkish_run")
    part = lambda k: "test" if k % 2 else "val"                                    # noqa: E731
    id_format = "tr_{:06d}" if old_ids else (lambda k: f"tr_{part(k)[0]}{k:06d}")
    source = "trnews-64" if old_ids else (lambda k: f"trnews-64/{part(k)}")
    planted = make_language_files(folder, "tr", n_sample, n_reserve, id_format, source, 4000,
                                  oddities=("hyphens", "invisible", "second_openings") if oddities else False)
    human = [json.loads(line) for line in open(f"{folder}/human_tr.jsonl", encoding="utf-8")]
    if not old_ids:
        for r in human:
            r.update(part=r["source"].split("/")[1], position=int(r["id"][4:]))
        _write(f"{folder}/human_tr.jsonl", human)
    planted.update(still_rejected_by_a_source_rule=0, ends_without_final_mark=0)
    for g in GENERATORS:
        rows = [json.loads(line) for line in open(f"{folder}/ai_tr_{g}.jsonl", encoding="utf-8")]
        sample = [r["id"] for r in human if r["role"] == "sample" and r["generator"] == g]
        newest = {r["id"]: r for r in rows}
        bad, bracket = sample[1], sample[2]
        for attempt in (1, 2):                                                     # generated three times, a column sign each time
            rows.append({**newest[bad], "attempt": attempt,
                         "text_raw": newest[bad]["text_raw"].replace(". ", ". Gelişmeleri yakından takip ediyoruz! ", 1)})
        planted["still_rejected_by_a_source_rule"] += 1
        whole = text("tr", 9000 + len(rows), 20) + " (Dünya Haber Ajansı)"           # shorter than its human partner
        rows.append({**newest[bracket], "attempt": max(newest[bracket]["attempt"], 0) + 1, "text_raw": whole})
        planted["ends_without_final_mark"] += 1
        _write(f"{folder}/ai_tr_{g}.jsonl", rows)
    n = 2 * (n_sample + n_reserve)
    selection = {"articles": 800, "articles_per_part": {"test": 400, "val": 400}, "empty": 0, "outside_length_window": 80,
                 "in_length_window": 720, "in_length_window_per_part": {"test": 360, "val": 360},
                 "left_out_first_reason": {"starts_in_capitals": 60, "column_first_person": 80, "column_question_mark": 60},
                 "left_out": 200, "left_out_per_part": {"test": 100, "val": 100}, "left_out_source_leftover": 60,
                 "left_out_column_sign": 140, "kept": 520, "kept_per_part": {"test": 260, "val": 260}, "window_words": [200, 600],
                 "selection": {"n_candidates": 480, "n_sample": 2 * n_sample, "n_reserve": 2 * n_reserve, "seed": 42,
                               "excluded_duplicates": 40, "excluded_caps_subheadings": 0},
                 "drawn": {"n": n, "per_part": {"test": n // 2, "val": n // 2}}, "module_version": rules_version,
                 "files": {"test": {"file": "trnews-64.test.raw", "sha256": "2" * 64, "articles": 400},
                           "val": {"file": "trnews-64.val.raw", "sha256": "3" * 64, "articles": 400}},
                 "archive_url": "invented"}
    report = {"run": "invented turkish run", "made": "2026-11-21 04:30 UTC", "standin_generators": True, "finished": finished,
              "enough_for_the_build": True, "gpu": None, "llama_minutes": None,
              "code": {"zip": "thesis_code_2026-11-21.zip", "sha256": "1" * 64, "version": "2026-11-21"},
              "models": {"openai": "stand-in", "llama": "stand-in", "llama_snapshots": ["0" * 40]},
              "expected": {"headlines": n, "gpt-4o-mini": n // 2, "llama-3-8b": n // 2},
              "headlines": {"n": n}, "first_attempt": {}, "final": {},
              "quality_check": {"title_line_always_removed": True, "rules_of_the_source_on_generated_texts": True,
                                "source_module_version": rules_version},
              "human_selection": selection}
    with open(f"{folder}/human_selection_report_tr.json", "w", encoding="utf-8") as f:
        json.dump(selection, f)
    with open(f"{folder}/generation_report_tr.json", "w", encoding="utf-8") as f:
        json.dump(report, f)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(folder)):
            z.write(os.path.join(folder, name), name)
    return planted

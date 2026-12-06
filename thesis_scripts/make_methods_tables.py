"""Tables 1 to 3 of the thesis (Methods section), written from the report files of Alexandros's runs.
Usage: python3 make_methods_tables.py <dataset_report_v1_2.json> <human_selection_report_nl.json>
                                      <human_selection_report_tr.json> <out folder>

Every number is looked up in one of the three files, with one exception that is marked in the table and in the
manifest: the English column of Table 1. The English human texts were selected on 15 Nov 2026 and their selection
report is not among these files; its five numbers are taken from the project notes (F23) and have to be compared
with the report in Drive (thesis/data/v1/generation_report.json) before the table is used.

Writes tables/table_1_...tex to table_3_...tex (booktabs), methods_tables.md and methods_tables_sources.json, then
reads the Markdown again and compares every number with a fresh look-up."""
import hashlib
import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

SCRIPT_VERSION = "2026-11-22"
paths = dict(zip(("R", "NL", "TR"), sys.argv[1:4]))
out = sys.argv[4]
FILES = {k: json.load(open(p, encoding="utf-8")) for k, p in paths.items()}
ENGLISH_FROM_NOTES = {"articles": 1297, "outside": 224, "caps": 7, "duplicates": 0, "candidates": 1066}   # F23, 15 Nov 2026
MANIFEST = []


def get(tag, path):
    node = FILES[tag]
    for k in path.split("/"):
        node = node[int(k)] if isinstance(node, list) else node[k]
    return node


def fmt(value, d=0, scale=1):
    q = (Decimal(str(value)) * Decimal(scale)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{q:,.{d}f}"


class Cell:
    def __init__(self, text, sources=()):
        self.text, self.sources = text, list(sources)


def num(tag, path, d=0, scale=1):
    return Cell(fmt(get(tag, path), d, scale), [{"file": tag, "path": path, "decimals": d, "scale": scale}])


def total(tag, paths_, d=0):
    return Cell(fmt(sum(get(tag, p) for p in paths_), d), [{"file": tag, "path": p, "decimals": d, "scale": 1, "summed": True} for p in paths_])


def typed(value, why):
    return Cell(fmt(value), [{"file": "notes", "path": why, "value": value}])


def text(s):
    return Cell(s)


LANG = (("en", "English"), ("nl", "Dutch"), ("tr", "Turkish"))
CLASS = (("human", "Human"), ("gpt-4o-mini", "GPT-4o-mini"), ("llama-3-8b", "Llama-3-8B"))
E = ENGLISH_FROM_NOTES
n = "F23 of the project notes (selection report of 15 Nov 2026); compare with thesis/data/v1/generation_report.json"
TABLES = [
    {"key": "table_1_selection_of_human_texts", "title": "Selection of the Human-Written Texts",
     "columns": ["", "English", "Dutch", "Turkish"], "align": "lrrr",
     "rows": [
         [text("Source"), text("MULTITuDEv3"), text("NOS news"), text("trnews-64")],
         [text("Word window"), text("150--600"), Cell("150--600", [{"file": "NL", "path": "window_words"}]), Cell("200--600", [{"file": "TR", "path": "window_words"}])],
         [text("Articles read"), typed(E["articles"], n), num("NL", "rows"), num("TR", "articles")],
         [text("Empty or outside the word window"), typed(E["outside"], n), total("NL", ["empty", "outside_length_window"]), total("TR", ["empty", "outside_length_window"])],
         [text("Left out by the rules of the source"), text("--"), num("NL", "left_out"), num("TR", "left_out")],
         [text("Left out: sub-headings in capitals"), typed(E["caps"], n), num("NL", "selection/excluded_caps_subheadings"), num("TR", "selection/excluded_caps_subheadings")],
         [text("Left out: duplicates"), typed(E["duplicates"], n), num("NL", "selection/excluded_duplicates"), num("TR", "selection/excluded_duplicates")],
         [text("Candidates"), typed(E["candidates"], n), num("NL", "selection/n_candidates"), num("TR", "selection/n_candidates")],
         [text("Drawn at random (sample + reserves)"), text("700 + 100"),
          Cell("700 + 100", [{"file": "NL", "path": "selection/n_sample"}, {"file": "NL", "path": "selection/n_reserve"}]),
          Cell("700 + 100", [{"file": "TR", "path": "selection/n_sample"}, {"file": "TR", "path": "selection/n_reserve"}])]],
     "note": "Numbers of articles. Rules of the source: seven rules for the NOS articles and fourteen for trnews-64 that leave out texts "
             "which are not plain article text (Appendix~C); the English source needed none. The Turkish articles come from two files of the corpus "
             "(5,000 articles each). English column: selection of 15 November 2026."},
    {"key": "table_2_dataset_by_language_class_and_part", "title": "Dataset v1.2 by Language, Class and Part, With the Length of the Texts",
     "columns": ["Language and class", "Training", "Validation", "Test", "Words", "Words per\nsentence", "Shortened\n(\\%)"], "align": "lrrrrrr",
     "group": True,
     "rows": [[text(f"{L}|{C}"), num("R", f"counts/{l}|train|{c}"), num("R", f"counts/{l}|val|{c}"), num("R", f"counts/{l}|test|{c}"),
               num("R", f"description/{l}|{c}/words_min_p5_median_p95_max/2", 1), num("R", f"description/{l}|{c}/words_per_sentence_median", 1),
               num("R", f"description/{l}|{c}/share_cut", 1, 100)] for l, L in LANG for c, C in CLASS],
     "note": "Training, validation, test: number of texts; every AI text is in the same part as the human text whose headline it was written from. "
             "Words and words per sentence: medians. Shortened: share of the texts that were cut to the length of the other text of their pair."},
    {"key": "table_3_falcon_tokens", "title": "Length of the Texts in Tokens of the Falcon Tokenizer",
     "columns": ["Language and class", "Tokens\n(median)", "Tokens\n(longest)", "Tokens per\nword", "Longer than\n512 tokens (\\%)"], "align": "lrrrr",
     "group": True,
     "rows": [[text(f"{L}|{C}"), num("R", f"description/{l}|{c}/falcon_tokens_median_p95_max/0", 1), num("R", f"description/{l}|{c}/falcon_tokens_median_p95_max/2"),
               num("R", f"description/{l}|{c}/falcon_tokens_per_word_median", 2), num("R", f"description/{l}|{c}/share_over_512_tokens", 1, 100)] for l, L in LANG for c, C in CLASS],
     "note": "All 4,200 texts. Tokens per word: median over the texts. 512 tokens is the length that Binoculars reads as published."},
]


def latex(t):
    head = " & ".join((r"\shortstack{" + c.replace("\n", r"\\") + "}") if "\n" in c else c for c in t["columns"])
    lines = [f"% {t['key']} | written by make_methods_tables.py {SCRIPT_VERSION} | needs \\usepackage{{booktabs}}", r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{5pt}", f"\\caption{{{t['title']}}}", f"\\label{{tab:{t['key'].replace('_', '-')}}}",
             f"\\begin{{tabular}}{{@{{}}{t['align']}@{{}}}}", r"\toprule", head + r" \\", r"\midrule"]
    last = None
    for row in t["rows"]:
        cells = [c.text for c in row]
        if t.get("group"):
            g, label = cells[0].split("|")
            if g != last:
                lines.append(f"\\multicolumn{{{len(cells)}}}{{@{{}}l}}{{{g}}} \\\\")
                last = g
            cells[0] = r"\quad " + label
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{4pt}", r"\begin{minipage}{\linewidth}\footnotesize", r"\textit{Note.} " + t["note"], r"\end{minipage}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def markdown(t):
    cols = [c.replace("\n", " ").replace("\\%", "%") for c in t["columns"]]
    lines = [f"`{t['key']}`", "", f"**{t['title']}**", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in t["rows"]:
        lines.append("| " + " | ".join(c.text.replace("|", ": ").replace("--", "–") for c in row) + " |")
    lines += ["", "*Note.* " + t["note"].replace("~", " ").replace("\\%", "%"), ""]
    return "\n".join(lines)


os.makedirs(os.path.join(out, "tables"), exist_ok=True)
md = ["# Tables 1 to 3 (Methods section), from the report files", ""]
for t in TABLES:
    with open(os.path.join(out, "tables", t["key"] + ".tex"), "w", encoding="utf-8") as f:
        f.write(latex(t))
    md.append(markdown(t))
    for i, row in enumerate(t["rows"]):
        for j, c in enumerate(row):
            if c.sources:
                MANIFEST.append({"table": t["key"], "row": i, "column": j, "shown": c.text, "sources": c.sources})
with open(os.path.join(out, "methods_tables.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md))
sha = {k: hashlib.sha256(open(p, "rb").read()).hexdigest() for k, p in paths.items()}
with open(os.path.join(out, "methods_tables_sources.json"), "w", encoding="utf-8") as f:
    json.dump({"script": SCRIPT_VERSION, "files": {k: {"name": os.path.basename(p), "sha256": sha[k]} for k, p in paths.items()}, "english_column_of_table_1": n, "cells": MANIFEST}, f, indent=1)

# the check: every cell with one looked-up number is formatted again from the file and compared with the Markdown
shown_md = open(os.path.join(out, "methods_tables.md"), encoding="utf-8").read()
bad = looked = typed_n = 0
for m in MANIFEST:
    srcs = m["sources"]
    if srcs[0]["file"] == "notes":
        typed_n += 1
        continue
    if "decimals" in srcs[0]:
        value = sum(get(s["file"], s["path"]) for s in srcs) if srcs[0].get("summed") else get(srcs[0]["file"], srcs[0]["path"])
        again = fmt(value, srcs[0]["decimals"], srcs[0]["scale"])
        looked += 1
    elif srcs[0]["path"] == "window_words":
        again = "--".join(str(x) for x in get(srcs[0]["file"], "window_words"))
    else:
        again = " + ".join(str(get(s["file"], s["path"])) for s in srcs)
    if again != m["shown"] or again.replace("--", "–") not in shown_md:
        bad += 1
        print("MISMATCH", m)
# sums that must hold in Table 1
for tag in ("NL", "TR"):
    first = "rows" if tag == "NL" else "articles"
    left = get(tag, first) - get(tag, "empty") - get(tag, "outside_length_window") - get(tag, "left_out") - get(tag, "selection/excluded_caps_subheadings") - get(tag, "selection/excluded_duplicates")
    if left != get(tag, "selection/n_candidates"):
        bad += 1
        print("Table 1 does not add up for", tag, left)
if E["articles"] - E["outside"] - E["caps"] - E["duplicates"] != E["candidates"]:
    bad += 1
    print("Table 1 does not add up for English")
print(f"{len(TABLES)} tables | {len(MANIFEST)} cells with a source | {looked} numbers looked up again | {typed_n} numbers typed from the notes (English column of Table 1)")
print("ALL CHECKS PASSED" if not bad else f"{bad} PROBLEMS")
sys.exit(1 if bad else 0)

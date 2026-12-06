#!/usr/bin/env python3
"""Write the appendix tables on the leave-out rules, the generation settings, and the software and models.

Usage:
  make_appendix_rules_software.py --nl-selection human_selection_report_nl.json --dataset-report dataset_report_v1_2.json
        --detector-report detector_run_report__...json --test-results results__v1_2__test__...json
        --code-dir <unpacked code package> --out-dir <tables dir>

Every number and every version in the tables is read from these files; nothing is typed in. The descriptions
of the rules are the ones the selection reports carry (key ``rules_in_order``). The settings of the generation
are read from ``src/generate.py`` of the code package without running it (the constants are parsed).
"""
import argparse, ast, json, os, re, sys

VERSION = "2026-12-04"

def tex(s):
    s = str(s)
    rep = [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
           ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]
    out = ""
    for ch in s:
        for a, b in rep:
            if ch == a:
                out += b
                break
        else:
            out += ch
    out = out.replace("...", r"\ldots{}").replace("://", r":/\kern0pt/")
    out = re.sub(r"'([^']*)'", lambda m: m.group(0) if ";" in m.group(1) else "`" + m.group(1) + "'", out)
    return out

def n(x):
    return f"{x:,}"

def header(name):
    return (f"% {name} | written by make_appendix_rules_software.py {VERSION} | "
            "needs \\usepackage{booktabs} and \\usepackage{array}\n")

def rules_table(name, label, caption, rules, counts, note, extra=()):
    L = [header(name), "\\begin{table}[htbp]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n",
         f"\\caption{{{caption}}}\n\\label{{{label}}}\n",
         "\\begin{tabular}{@{}r>{\\raggedright\\arraybackslash}p{3.3cm}>{\\raggedright\\arraybackslash}p{6.6cm}r@{}}\n\\toprule\n",
         " & Rule & An article was left out when & Articles \\\\\n\\midrule\n"]
    total = 0
    for i, (key, desc) in enumerate(rules.items(), 1):
        c = counts.get(key, 0)
        total += c
        L.append(f"{i} & {tex(key.replace('_', ' '))} & {tex(desc)} & {n(c)} \\\\\n")
    for j, (key, desc) in enumerate(extra, len(rules) + 1):
        L.append(f"{j} & {tex(key.replace('_', ' '))} & {tex(desc)} & -- \\\\\n")
    L.append(f"\\midrule\n & All rules &  & {n(total)} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
    L.append("\\par\\vspace{4pt}\n\\begin{minipage}{\\linewidth}\\footnotesize\n\\textit{Note.} " + note + "\n\\end{minipage}\n\\end{table}\n")
    return "".join(L), total

def constants(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out

def main():
    ap = argparse.ArgumentParser()
    for a in ["--nl-selection", "--nl-generation", "--dataset-report", "--detector-report", "--test-results", "--code-dir", "--out-dir"]:
        ap.add_argument(a, required=True)
    A = ap.parse_args()
    nl = json.load(open(A.nl_selection, encoding="utf-8"))
    nlgen = json.load(open(A.nl_generation, encoding="utf-8"))
    ds = json.load(open(A.dataset_report, encoding="utf-8"))
    det = json.load(open(A.detector_report, encoding="utf-8"))
    res = json.load(open(A.test_results, encoding="utf-8"))
    tr = ds["turkish_selection"]
    os.makedirs(A.out_dir, exist_ok=True)
    facts = {}

    # ---- Dutch rules
    note = (f"The rules were applied in this order to the {n(nl['in_length_window'])} articles of "
            f"{nl['window_words'][0]} to {nl['window_words'][1]} words; an article is counted under the first rule that applies. "
            f"Of these articles {n(nl['kept'])} remained. The descriptions are those of the selection report "
            f"(module version {nl['module_version']}).")
    t, tot = rules_table("appendix_leave_out_rules_dutch", "tab:appendix-leave-out-rules-dutch",
                         "Rules for Leaving Out Dutch Articles (NOS), With the Number of Articles Left Out",
                         nl["rules_in_order"], nl["left_out_first_reason"], note)
    assert tot == nl["left_out"] and nl["in_length_window"] - tot == nl["kept"], "Dutch counts do not add up"
    open(os.path.join(A.out_dir, "appendix_leave_out_rules_dutch.tex"), "w", encoding="utf-8").write(t)
    facts["nl"] = dict(rules=len(nl["rules_in_order"]), left_out=tot, in_window=nl["in_length_window"], kept=nl["kept"],
                       rows=nl["rows"], empty=nl["empty"], outside=nl["outside_length_window"])

    # ---- Turkish rules
    kept_tr = tr["in_length_window"] - tr["left_out"]
    note = (f"The rules were applied in this order to the {n(tr['in_length_window'])} articles of the two files that lie in the "
            f"word window ({n(tr['articles'])} articles read); an article is counted under the first rule that applies. "
            f"Of these articles {n(kept_tr)} remained. The report groups the rules into leftovers of the source "
            f"({n(tr['left_out_source_leftover'])} articles) and signs of an opinion column ({n(tr['left_out_column_sign'])}). "
            "The last rule looks at the end of a text and was therefore applied to the texts after they were cut to length, "
            "not to whole articles; it has no count here. The descriptions are those of the selection report and, for the last rule, of the code.")
    TRC = constants(os.path.join(A.code_dir, "src", "tr_source.py"))
    end_rules = [(k, d) for k, d in TRC["RULES"].items() if k not in tr["rules_in_order"]]
    assert len(end_rules) == 1 and len(TRC["RULES"]) == len(tr["rules_in_order"]) + 1, "the code and the report disagree on the Turkish rules"
    assert all(TRC["RULES"][k] == d for k, d in tr["rules_in_order"].items()), "a rule is described differently in code and report"
    t, tot = rules_table("appendix_leave_out_rules_turkish", "tab:appendix-leave-out-rules-turkish",
                         "Rules for Leaving Out Turkish Articles (trnews-64), With the Number of Articles Left Out",
                         tr["rules_in_order"], tr["left_out_first_reason"], note, extra=end_rules)
    assert tot == tr["left_out"] == tr["left_out_source_leftover"] + tr["left_out_column_sign"], "Turkish counts do not add up"
    open(os.path.join(A.out_dir, "appendix_leave_out_rules_turkish.tex"), "w", encoding="utf-8").write(t)
    facts["tr"] = dict(rules=len(tr["rules_in_order"]) + len(end_rules), rules_in_code=len(TRC["RULES"]), reasons_with_articles=sum(1 for k in tr["rules_in_order"] if tr["left_out_first_reason"].get(k, 0) > 0),
                       left_out=tot, in_window=tr["in_length_window"], kept=kept_tr, articles=tr["articles"])

    # ---- generation settings (constants of src/generate.py, parsed, not run)
    C = constants(os.path.join(A.code_dir, "src", "generate.py"))
    hp, apar = C["HEADLINE_PARAMS"], C["ARTICLE_PARAMS"]
    rows = [("Model", tex(C["OPENAI_MODEL"]), tex(C["OPENAI_MODEL"]) + " and " + tex(C["LLAMA_MODEL"])),
            ("Input", f"the first {C['HEADLINE_INPUT_WORDS']} words of the article", "the derived headline"),
            ("Temperature", f"{hp['temperature']}", f"{apar['temperature']}"),
            ("Top-$p$", f"{hp['top_p']}", f"{apar['top_p']}"),
            ("Top-$k$", "not used", f"{C['LLAMA_TOP_K']} for Llama-3-8B-Instruct; not used for GPT-4o-mini"),
            ("Largest number of new tokens", f"{hp['max_tokens']}", f"{apar['max_tokens']}")]
    L = [header("appendix_generation_settings"), "\\begin{table}[htbp]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n",
         "\\caption{Settings of the Two Generation Steps}\n\\label{tab:appendix-generation-settings}\n",
         "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{3.4cm}>{\\raggedright\\arraybackslash}p{4.0cm}>{\\raggedright\\arraybackslash}p{4.6cm}@{}}\n\\toprule\n",
         "Setting & Headline from the human article & Article from the headline \\\\\n\\midrule\n"]
    L += [f"{a} & {b} & {c} \\\\\n" for a, b, c in rows]
    L.append("\\bottomrule\n\\end{tabular}\n\\par\\vspace{4pt}\n\\begin{minipage}{\\linewidth}\\footnotesize\n\\textit{Note.} "
             "The values are the constants of the generation code (code package " + tex(ds["code"]["package_version"]) + "). "
             "Each prompt was sent as a single user message without a system message; the seed of a call was derived from the id of the text.\n"
             "\\end{minipage}\n\\end{table}\n")
    open(os.path.join(A.out_dir, "appendix_generation_settings.tex"), "w", encoding="utf-8").write("".join(L))
    facts["gen"] = dict(C={k: C[k] for k in ["OPENAI_MODEL", "LLAMA_MODEL", "ARTICLE_PARAMS", "LLAMA_TOP_K", "HEADLINE_PARAMS", "HEADLINE_INPUT_WORDS"]})

    # ---- software and models
    names = {"python": "Python", "numpy": "NumPy", "pandas": "pandas", "scipy": "SciPy", "scikit-learn": "scikit-learn", "torch": "PyTorch",
             "transformers": "Transformers", "tokenizers": "Tokenizers", "accelerate": "Accelerate", "safetensors": "Safetensors",
             "huggingface_hub": "huggingface\\_hub", "openai": "OpenAI Python library", "lingua": "Lingua (lingua-language-detector)"}
    def vers(d):
        return "; ".join(f"{names[k]} {tex(v)}" for k, v in d.items() if k in names)
    env = det["environment"]
    trv = ds["turkish_run"]["versions"]
    rows = []
    rows.append(("Generation of the Turkish texts", vers(trv) + f"; GPU {tex(ds['turkish_run']['gpu'])}"))
    dutch_versions = nlgen.get("versions")
    rows.append(("Generation of the Dutch texts", (vers(dutch_versions) + f"; GPU {tex(nlgen['gpu'])}") if dutch_versions else "MISSING"))
    rows.append(("Generation of the English texts", "MISSING"))
    rows.append(("Building the dataset (v1.2)", vers(ds["versions"])))
    rows.append(("Detector scores", vers(env) + f"; CUDA {tex(env['cuda'])}; GPU {tex(env['gpu'])}"))
    rows.append(("Evaluation (test run)", vers(res["versions"])))
    models = []
    tm = ds["turkish_run"]["models"]; dm = nlgen.get("models", {})
    assert dm.get("openai") == tm["openai"] and dm.get("llama") == tm["llama"], "the Dutch and the Turkish run name other models"
    models.append(("GPT-4o-mini (headlines and articles)", tex(tm["openai"]) + ", through the API of OpenAI"))
    snaps = sorted(set(tm.get("llama_snapshots", [])) | set(dm.get("llama_snapshots", [])))
    models.append(("Llama-3-8B-Instruct (articles)", tex(tm["llama"]) + ", commit " + ", ".join("\\texttt{" + s[:12] + "}" for s in snaps) + " (Dutch and Turkish runs)"))
    for mid, rev in det["models"]["revisions_used"].items():
        models.append((("Falcon-7B-Instruct" if mid.endswith("instruct") else "Falcon-7B") + " (both detectors)", tex(mid) + ", commit \\texttt{" + rev[:12] + "}"))
    OC = constants(os.path.join(A.code_dir, "src", "official_reference.py"))
    models.append(("Official code of Binoculars (two functions copied unchanged)", "github.com/ahans30/Binoculars, commit \\texttt{" + OC["BINOCULARS_COMMIT"][:12] + "}"))
    models.append(("Official code of Fast-DetectGPT (two functions copied unchanged)", "github.com/baoguangsheng/fast-detect-gpt, commit \\texttt{" + OC["FAST_DETECT_GPT_COMMIT"][:12] + "}"))
    L = [header("appendix_software_and_models"), "\\begin{table}[htbp]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n",
         "\\caption{Software and Models, With Versions, by Step of the Work}\n\\label{tab:appendix-software-and-models}\n",
         "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{3.9cm}>{\\raggedright\\arraybackslash}p{8.1cm}@{}}\n\\toprule\n",
         "Step or model & Software and version \\\\\n\\midrule\n"]
    for a, b in rows:
        if b == "MISSING":
            b = "not recorded in the report of this run \\CONFIRM{versions of this run, or the sentence that they were not recorded}"
        L.append(f"{a} & {b} \\\\\n")
    L.append("\\midrule\n")
    for a, b in models:
        L.append(f"{a} & {b} \\\\\n")
    L.append("\\bottomrule\n\\end{tabular}\n\\par\\vspace{4pt}\n\\begin{minipage}{\\linewidth}\\footnotesize\n\\textit{Note.} "
             "Each line is taken from the report that the run wrote: the reports of the generation runs, the dataset report, the report of the detector run and the test results. "
             "A commit is given by its first 12 characters. The figures were drawn with Matplotlib \\CONFIRM{version of Matplotlib; no report records it}.\n"
             "\\end{minipage}\n\\end{table}\n")
    open(os.path.join(A.out_dir, "appendix_software_and_models.tex"), "w", encoding="utf-8").write("".join(L))
    facts["software"] = dict(rows=[r[0] + " :: " + r[1][:60] for r in rows], models=[m[0] + " :: " + m[1] for m in models])
    facts["run_settings"] = dict(dutch=nlgen.get("settings"), turkish=ds["turkish_run"].get("settings"))
    print(json.dumps(facts, ensure_ascii=False, indent=1))
    print("end rule from the code:", end_rules)

if __name__ == "__main__":
    main()

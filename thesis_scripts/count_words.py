"""A plain word count of LaTeX section files, in the manner of TeXcount's three numbers.

Usage:
    python scripts/count_words.py FILE.tex [FILE.tex ...]

Counted apart: words in running text, words in headings (\\section, \\subsection, \\paragraph),
words in the captions of figures. Not counted: comment lines, display formulas, inline formulas,
the contents of \\ref, \\label, \\input and \\includegraphics, and tables (they are separate files).
A word is a run of letters or digits; a hyphenated word, a number with a decimal point and a name
such as GPT-4o-mini count as one word each.

This is NOT TeXcount. On the two drafts that were counted with TeXcount 3.2.0.54 in November it
gives 2,248 against 2,249 (Methods, version 1) and 2,128 against 2,132 (Results, version 1).
The count that holds for the thesis is TeXcount's.
"""
import re
import sys

WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.,'’\-]*[A-Za-z0-9]|[A-Za-z0-9]")


def words(text):
    text = text.replace("\\%", "").replace("\\&", " ").replace("~", " ")
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)          # macro names; their {arguments} stay as text
    text = text.replace("``", " ").replace("''", " ").replace("--", "-")
    return WORD.findall(text)


def count(path):
    with open(path, encoding="utf-8") as f:
        body = "\n".join(ln for ln in f.read().splitlines() if not ln.lstrip().startswith("%"))
    body = re.sub(r"\\providecommand\{[^}]*\}(\[\d\])?\{.*\}", " ", body)
    captions = []
    for env in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", body, flags=re.S):
        captions += re.findall(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", env)
    body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", " ", body, flags=re.S)
    body = re.sub(r"\$\$.*?\$\$", " ", body, flags=re.S)
    body = re.sub(r"\\\[.*?\\\]", " ", body, flags=re.S)
    body = re.sub(r"\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", body, flags=re.S)
    body = re.sub(r"\$[^$]*\$", " ", body)
    body = re.sub(r"\\(ref|label|input)\{[^}]*\}", " ", body)
    body = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", " ", body)
    heads = re.findall(r"\\(?:sub)*section\*?\{([^}]*)\}|\\paragraph\{([^}]*)\}", body)
    heads = [a or b for a, b in heads]
    body = re.sub(r"\\(?:sub)*section\*?\{[^}]*\}|\\paragraph\{[^}]*\}", " ", body)
    return len(words(body)), sum(len(words(h)) for h in heads), sum(len(words(c)) for c in captions)


def main(paths):
    total = [0, 0, 0]
    print(f"{'text':>6} {'headings':>9} {'captions':>9}  file")
    for p in paths:
        c = count(p)
        total = [a + b for a, b in zip(total, c)]
        print(f"{c[0]:>6} {c[1]:>9} {c[2]:>9}  {p}")
    if len(paths) > 1:
        print(f"{total[0]:>6} {total[1]:>9} {total[2]:>9}  together")


if __name__ == "__main__":
    main(sys.argv[1:])

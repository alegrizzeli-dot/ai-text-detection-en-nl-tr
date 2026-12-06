"""Figure 1 of the thesis: the pipeline from the news articles to the error analysis, as a flowchart.
Usage: python3 make_methods_figure.py <out folder>
A diagram with fixed wording: it holds no result. The counts in it (4,200 texts, 700 pairs, 40/20/40, 24 measures,
20 divisions) are those of the dataset report and the evaluation plan; check_methods_draft.py compares them."""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SCRIPT_VERSION = "2026-11-22"
WIDTH = 4.96                                        # inches: the text block of the thesis template (359 pt)
BLUE, INK, INK_SOFT, RULE, FILL, FILL_BLUE = "#2a78d6", "#0b0b0b", "#52514e", "#9c9b96", "#f6f5f1", "#e9f1fb"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK})
TITLE, BODY, LINE, PAD, GAP, FORK = 8.0, 7.4, 0.146, 0.085, 0.17, 0.30      # sizes in points, distances in inches
LEFT, RIGHT = 0.30, WIDTH - 0.02
W = RIGHT - LEFT
SPACE = 0.09
THIRD, HALF = (W - 2 * SPACE) / 3, (W - SPACE) / 2
X3 = [LEFT, LEFT + THIRD + SPACE, LEFT + 2 * (THIRD + SPACE)]
X2 = [LEFT, LEFT + HALF + SPACE]


def height(body):
    return 2 * PAD + 0.165 + (0.035 + LINE * (body.count("\n") + 1) if body else 0)


ROWS = [
    ("three", [("English: MULTITuDEv3", ""), ("Dutch: NOS news", ""), ("Turkish: trnews-64", "")], "join"),
    ("one", [("Selection of human-written news articles", "word window; texts that are not plain article text left out;\n700 texts and 100 reserves per language, drawn at random")], "down"),
    ("one", [("AI-generated texts", "one headline per human article (GPT-4o-mini); one article per headline,\nhalf by GPT-4o-mini and half by Llama-3-8B; quality check with\nup to two new attempts")], "down"),
    ("one", [("Cleaning and pairing", "the same cleaning rules for both classes; the two texts of a pair\ncut at a sentence end to one length (100 to 250 words)")], "down"),
    ("one*", [("Dataset v1.2, frozen", "4,200 texts: per language 700 pairs of a human and an AI text")], "fork2"),
    ("two", [("Zero-shot detectors", "Binoculars and Fast-DetectGPT on\nFalcon-7B and Falcon-7B-Instruct;\nno training"), ("Stylometric baseline", "24 measures of style per text;\nRandom Forest per language")], "fork3"),
    ("three*", [("Training part (40%)", "fitted here: thresholds,\nprobability maps, the forest\n(5-fold cross-validation)"), ("Validation part (20%)", "first look; every choice\nbetween alternatives"),
                ("Test part (40%)", "the results of the thesis;\nevaluated once")], "join"),
    ("one", [("Evaluation per language", "AUROC and macro-F1 (RQ1a); false-positive rates at three thresholds and\ncalibration error under two probability maps (RQ1b); differences to\nEnglish, Dutch against Turkish (RQ1c); intervals from resampling pairs;\nrobustness on 20 other divisions of the pairs")], "down"),
    ("one", [("Error analysis", "confusion matrices; errors by generator, text length and amount of\ntext read; scores against sentence length inside one class")], None),
]
heights = [max(height(b) for _, b in boxes) for _, boxes, _ in ROWS]
gaps = [{"down": GAP, "join": FORK, "fork2": FORK, "fork3": FORK, None: 0}[link] for _, _, link in ROWS]
H = sum(heights) + sum(gaps) + 0.06
fig = plt.figure(figsize=(WIDTH, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WIDTH); ax.set_ylim(0, H); ax.axis("off")


def box(x, top, w, h, title, body, strong):
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.045", linewidth=1.1 if strong else 0.7,
                                edgecolor=BLUE if strong else RULE, facecolor=FILL_BLUE if strong else FILL))
    if body:
        ax.text(x + w / 2, top - PAD, title, ha="center", va="top", fontsize=TITLE, fontweight="bold")
        ax.text(x + w / 2, top - PAD - 0.2, body, ha="center", va="top", fontsize=BODY, color=INK_SOFT, linespacing=1.3)
    else:
        ax.text(x + w / 2, top - h / 2, title, ha="center", va="center", fontsize=TITLE, fontweight="bold")


def line(x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y1], color=INK_SOFT, linewidth=0.8, solid_capstyle="butt")


def arrow(x, y0, y1):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=INK_SOFT, linewidth=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))


def centres(kind):
    k = kind.rstrip("*")
    return [LEFT + W / 2] if k == "one" else [x + HALF / 2 for x in X2] if k == "two" else [x + THIRD / 2 for x in X3]


top = H - 0.03
tops = []
for (kind, boxes, link), h, gap in zip(ROWS, heights, gaps):
    k = kind.rstrip("*")
    xs, w = ([LEFT], W) if k == "one" else (X2, HALF) if k == "two" else (X3, THIRD)
    for i, (x, (title, body)) in enumerate(zip(xs, boxes)):
        box(x, top, w, h, title, body, strong=kind.endswith("*") and (k == "one" or i == len(boxes) - 1))
    tops.append((top, top - h))
    top -= h + gap
mid = LEFT + W / 2
for i, (kind, boxes, link) in enumerate(ROWS):
    if link is None:
        continue
    bottom, nxt = tops[i][1], tops[i + 1][0]
    here, there = centres(kind), centres(ROWS[i + 1][0])
    if link == "down":
        arrow(mid, bottom, nxt)
        continue
    bar = (bottom + nxt) / 2
    for x in here:
        line(x, bottom, x, bar)
    line(min(here + there), bar, max(here + there), bar)
    for x in there:
        arrow(x, bar, nxt)
for label, first, last in (("Data", 0, 4), ("Scoring", 5, 5), ("Out-of-sample evaluation", 6, 8)):
    y0, y1 = tops[last][1], tops[first][0]
    ax.plot([0.19, 0.19], [y0 + 0.02, y1 - 0.02], color=RULE, linewidth=0.6)
    ax.text(0.085, (y0 + y1) / 2, label, ha="center", va="center", fontsize=7, color=INK_SOFT, rotation=90)
os.makedirs(os.path.join(out := sys.argv[1], "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(out, "figures", "figure_1_pipeline." + ext), dpi=300)
print(f"written: figures/figure_1_pipeline.pdf and .png | {WIDTH} x {H:.2f} inches")

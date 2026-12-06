"""The figures of the thesis, drawn from the results files of notebook 06.

Usage: python3 make_thesis_figures.py <validation results json> <test results json> <output folder>

Every mark in a figure is a number of the results file: the histograms, the reliability groups, the confusion
matrices and the fitted thresholds are stored there. This script computes nothing except a change of sign for
Binoculars (the file holds its score turned, so that higher means "more like AI"; the figure shows the score as the
detector gives it, where a LOW score means AI) and the shares inside a confusion matrix (a count divided by the sum
of its row).

Each figure is written as PDF (for LaTeX) and PNG (300 dpi), 12.6 cm wide: the width of the text block of the thesis
template, so that the letters keep their size (8 to 9 points) when the figure is placed at full width. The panels of
a figure stand under each other per language, as the thesis guidelines ask. Figures carry no title: number and
title are written in the thesis.

Figures: 2 score distributions, 3 reliability curves, 4 confusion matrices, each for the test part; the same three
for the validation part with "_validation" in the name.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

SCRIPT_VERSION = "2026-11-21"
VALIDATION_PATH, TEST_PATH, OUT = sys.argv[1:4]
WIDTH = 4.96                                        # inches: 12.6 cm, the text block of the thesis template (359 pt)
L = ("en", "nl", "tr")
LANG = {"en": "English", "nl": "Dutch", "tr": "Turkish"}
DET = {"binoculars": "Binoculars", "fastdetect": "Fast-DetectGPT", "stylometric": "Stylometric baseline"}
# colours: three series hues that were checked as a set (colour-vision deficiencies included), and neutral inks
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_SOFT, RULE, GRID = "#0b0b0b", "#52514e", "#9c9b96", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "axes.edgecolor": RULE, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white",
})

with open(VALIDATION_PATH, encoding="utf-8") as f:
    VALIDATION = json.load(f)
with open(TEST_PATH, encoding="utf-8") as f:
    TEST = json.load(f)
if VALIDATION["stage"] != "validation" or TEST["stage"] != "test" or VALIDATION["fitted_on_training"] != TEST["fitted_on_training"]:
    raise SystemExit("The first file must be the validation stage and the second the test stage of the same evaluation.")
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
WRITTEN = []


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "figures", f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    WRITTEN.append(name)


def quiet(ax, grid="y"):
    """Left and bottom axis only, hairline grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)


def strip(ax, text):
    """The name of the language at the right edge of a row of panels."""
    ax.annotate(text, xy=(1.03, 0.5), xycoords="axes fraction", rotation=270, ha="left", va="center", fontsize=9, color=INK)


# ----------------------------------------------------------------------------------------------- Figure 2
def figure_scores(results, part, name):
    fitted = results["fitted_on_training"]
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 4.9), sharex="col", sharey=True)
    for j, det in enumerate(("binoculars", "fastdetect")):
        turned = det == "binoculars"                # the file holds minus the Binoculars score
        dist = results[part]["distributions"][det]
        edges = np.array(dist["edges"], dtype=float)
        edges = -edges[::-1] if turned else edges
        sign = -1.0 if turned else 1.0
        for i, lang in enumerate(L):
            ax = axes[i, j]
            quiet(ax)
            peaks = {}
            for kind, colour in (("human", BLUE), ("ai", ORANGE)):
                counts = np.array(dist["by_language"][lang][kind]["histogram"], dtype=float)
                counts = counts[::-1] if turned else counts
                assert counts.sum() == dist["by_language"][lang][kind]["n"] and len(counts) == len(edges) - 1
                ax.stairs(counts, edges, fill=True, color=colour, alpha=0.16, linewidth=0)
                ax.stairs(counts, edges, color=colour, linewidth=1.3)
                middle = sign * dist["by_language"][lang][kind]["quantiles"]["50"]        # the median of the class
                peaks[kind] = (middle, counts.max())
            ax.axvline(sign * fitted[det]["thresholds"]["english_5"], color=INK_SOFT, linewidth=0.9)
            ax.plot([sign * fitted[det]["thresholds"]["own_5"][lang]], [1.0], marker="v", markersize=5.5, color=INK, markeredgecolor="white", markeredgewidth=0.6,
                    transform=ax.get_xaxis_transform(), clip_on=False, linestyle="none", zorder=5)
            if i == 0:
                ax.set_title(DET[det], pad=9)
                for kind, label in (("human", "Human"), ("ai", "AI")):      # the two classes are named where they stand apart
                    ax.annotate(label, xy=peaks[kind], xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK,
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8}, zorder=6)
            if j == 1:
                strip(ax, LANG[lang])
    axes[1, 0].set_ylabel("Number of texts")
    axes[2, 0].set_xlabel("Binoculars score\n(a low score: more like AI)")
    axes[2, 1].set_xlabel("Fast-DetectGPT score\n(a high score: more like AI)")
    top = max(ax.get_ylim()[1] for ax in axes.flat)
    axes[0, 0].set_ylim(0, top * 1.12)
    handles = [Patch(facecolor=BLUE, alpha=0.16, edgecolor=BLUE, linewidth=1.3, label="Human-written texts"),
               Patch(facecolor=ORANGE, alpha=0.16, edgecolor=ORANGE, linewidth=1.3, label="AI-generated texts"),
               Line2D([0], [0], color=INK_SOFT, linewidth=0.9, label="Threshold fitted on English"),
               Line2D([0], [0], marker="v", markersize=5.5, color=INK, linestyle="none", label="Threshold fitted per language")]
    for h in handles[:2]:                            # the outline keeps its full colour, only the fill is washed out
        h.set_facecolor(matplotlib.colors.to_rgba(h.get_edgecolor(), 0.16))
        h.set_alpha(None)
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, columnspacing=1.6, handlelength=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.105, right=0.945, top=0.86, bottom=0.115, hspace=0.22, wspace=0.09)
    save(fig, name)


# ----------------------------------------------------------------------------------------------- Figure 3
def figure_reliability(results, part, name):
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 6.6), sharex=True, sharey=True)
    series = (("english_map", BLUE, "o", "Map fitted on English"), ("own_map", ORANGE, "s", "Map fitted per language"),
              ("as_is", AQUA, "^", "Probability as published (Fast-DetectGPT)"))
    for j, det in enumerate(("binoculars", "fastdetect")):
        for i, lang in enumerate(L):
            ax = axes[i, j]
            quiet(ax, grid="both")
            ax.plot([0, 1], [0, 1], color=RULE, linewidth=0.8, zorder=1)
            for key, colour, marker, _ in series:
                maps = results[part]["calibration"][det]
                if key not in maps or (key == "own_map" and lang == "en"):      # in English the map per language is the map fitted on English
                    continue
                groups = sorted(maps[key][lang]["reliability"], key=lambda g: g["mean_probability"])
                x, y = [g["mean_probability"] for g in groups], [g["share_of_ai"] for g in groups]
                ax.plot(x, y, color=colour, linewidth=1.3, marker=marker, markersize=5.2, markeredgecolor="white", markeredgewidth=0.7, zorder=3, clip_on=False)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_aspect("equal")
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            if i == 0:
                ax.set_title(DET[det], pad=6)
            if j == 1:
                strip(ax, LANG[lang])
    axes[1, 0].set_ylabel("Share of AI texts in the group")
    fig.supxlabel("Mean probability of AI given to the group", fontsize=8.5, y=0.012, x=0.525)
    handles = [Line2D([0], [0], color=c, linewidth=1.3, marker=m, markersize=5.2, markeredgecolor="white", markeredgewidth=0.7, label=label) for _, c, m, label in series]
    handles.append(Line2D([0], [0], color=RULE, linewidth=0.8, label="Perfect calibration"))
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, columnspacing=1.6, handlelength=2.0, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.12, right=0.93, top=0.895, bottom=0.07, hspace=0.12, wspace=0.02)
    save(fig, name)


# ----------------------------------------------------------------------------------------------- Figure 4
RAMP = LinearSegmentedColormap.from_list("one_hue", ["#f2f6fb", "#c9dcf3", "#7fb0e6", "#2a78d6", "#1b56a3"])


def luminance(colour):
    """Relative luminance of a colour (WCAG): 0 for black, 1 for white."""
    rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(colour)]
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def ink_on(colour):
    """White or near-black, whichever stands out more on this colour (the higher contrast ratio)."""
    on = luminance(colour)
    return "white" if (1.05) / (on + 0.05) > (on + 0.05) / (luminance(INK) + 0.05) else INK


def figure_confusion(results, part, name):
    dets = ("binoculars", "fastdetect", "stylometric")
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 4.75))
    for j, det in enumerate(dets):
        errors = results[part]["errors"][det]
        assert errors["line"] == "english_5"
        for i, lang in enumerate(L):
            ax = axes[i, j]
            c = errors["by_language"][lang]["confusion"]
            matrix = [[c["human_called_human"], c["human_called_ai"]], [c["ai_called_human"], c["ai_called_ai"]]]
            for r in range(2):
                total = sum(matrix[r])
                for k in range(2):
                    share = matrix[r][k] / total
                    ax.add_patch(Rectangle((k + 0.03, 1 - r + 0.03), 0.94, 0.94, facecolor=RAMP(share), edgecolor="none"))
                    ink = ink_on(RAMP(share))
                    ax.text(k + 0.5, 1 - r + 0.60, f"{matrix[r][k]}", ha="center", va="center", fontsize=9.5, color=ink, fontweight="bold")
                    ax.text(k + 0.5, 1 - r + 0.30, f"{100 * share:.1f}%", ha="center", va="center", fontsize=8, color=ink)
            ax.set_xlim(0, 2)
            ax.set_ylim(0, 2)
            ax.set_aspect("equal")
            ax.set_xticks([0.5, 1.5])
            ax.set_yticks([1.5, 0.5])
            ax.set_xticklabels(["Human", "AI"] if i == 2 else [])
            ax.set_yticklabels(["Human", "AI"] if j == 0 else [])
            ax.tick_params(length=0, pad=3)
            for side in ax.spines.values():
                side.set_visible(False)
            if i == 0:
                ax.set_title(DET[det], pad=6)
            if j == 2:
                strip(ax, LANG[lang])
    axes[1, 0].set_ylabel("Class of the text")
    axes[2, 1].set_xlabel("Class given by the detector")
    fig.subplots_adjust(left=0.15, right=0.945, top=0.945, bottom=0.085, hspace=0.07, wspace=0.07)
    save(fig, name)


for results, part, suffix in ((TEST, "test", ""), (VALIDATION, "validation", "_validation")):
    figure_scores(results, part, "figure_2_score_distributions" + suffix)
    figure_reliability(results, part, "figure_3_reliability_curves" + suffix)
    figure_confusion(results, part, "figure_4_confusion_matrices" + suffix)


def facts(results, part):
    """What a caption needs to say, read from the file."""
    n = results[part]["pairs"]
    assert len(set(n.values())) == 1
    n = n["en"]
    bins = {det: len(results[part]["distributions"][det]["edges"]) - 1 for det in ("binoculars", "fastdetect")}
    assert len(set(bins.values())) == 1
    groups = {(det, lang, key): len(results[part]["calibration"][det][key][lang]["reliability"])
              for det in ("binoculars", "fastdetect") for key in results[part]["calibration"][det] for lang in L
              if not (key == "own_map" and lang == "en")}                    # in English that curve is the curve of the map fitted on English
    usual = results["plan"]["calibration_bins"]
    other = {k: v for k, v in groups.items() if v != usual}
    return n, bins["binoculars"], usual, other


lines = ["# Figures of the thesis, drawn from the results files", "",
         f"Written by `make_thesis_figures.py` ({SCRIPT_VERSION}). Titles and notes are drafts to rewrite. Each figure is a PDF (for LaTeX) and a PNG, 12.6 cm wide.", ""]
for results, part, suffix, word in ((TEST, "test", "", "Test"), (VALIDATION, "validation", "_validation", "Validation")):
    n, bins, usual, other = facts(results, part)
    names = {"english_map": "the map fitted on English", "own_map": "the map fitted per language", "as_is": "the probability as published"}
    exceptions = (" (fewer where many texts share one probability: " + "; ".join(f"{v} groups for {DET[det]} in {LANG[lang]} under {names[key]}" for (det, lang, key), v in other.items()) + ")") if other else ""
    lines += [f"## {word} part", "",
              f"**`figure_2_score_distributions{suffix}`. Score Distributions of Human-Written and AI-Generated Texts per Detector and Language, {word} Part**", "",
              f"*Note.* {n} human-written and {n} AI-generated texts per language; {bins} bins of equal width per detector. The vertical line is the threshold fitted on English: "
              "5% of the English human training texts lie on its AI side. The triangle marks the threshold fitted in the same way on the training texts of the language itself; "
              "in English the two are the same threshold.", "",
              f"**`figure_3_reliability_curves{suffix}`. Reliability Curves Under the Probability Maps, {word} Part**", "",
              f"*Note.* Each point is a group of texts with similar probabilities; the {2 * n} texts of a language are divided into {usual} groups of equal size{exceptions}. "
              "A point on the grey line means that the share of AI texts in the group equals the mean probability given to it. "
              "In English the map fitted per language is the map fitted on English, so one curve is drawn.", "",
              f"**`figure_4_confusion_matrices{suffix}`. Confusion Matrices at the Threshold Fitted on English, {word} Part**", "",
              f"*Note.* {n} human-written and {n} AI-generated texts per language. Each cell holds the number of texts and its share of the row. "
              "For the stylometric baseline the threshold is fitted on its probabilities for the English human training texts.", ""]
with open(os.path.join(OUT, "figures_captions.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines).rstrip("\n") + "\n")
print(f"{len(WRITTEN)} figures (PDF and PNG each) -> {os.path.join(OUT, 'figures')}:", ", ".join(WRITTEN))

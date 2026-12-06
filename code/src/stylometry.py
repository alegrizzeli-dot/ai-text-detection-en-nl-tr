"""Stylometric baseline: simple measures of a text, and a Random Forest on them.

This is choice 7 of the evaluation plan (confirmed on 21 Nov 2026 at 15:31, decision D25). Nothing here needs a
language model.

The measures come in five groups, so that reduced versions of the model can answer how far one kind of
property alone separates human from AI texts:

    sentences        how long the sentences are and how much their length varies (full stops per 100 words included)
    marks            the other punctuation marks per 100 words
    characters       capitals, digits, word length in characters
    vocabulary       how varied the words are, on the first 100 words (so that text length plays no part)
    function_words   words such as "the", "van", "ve", from a fixed public list per language (first 100 words)

Nothing counts years, names or topics: that is content, not style.

The function-word lists are the stop-word lists of the NLTK data collection (corpus "stopwords"), copied on
21 Nov 2026 from https://github.com/nltk/nltk_data (packages/corpora/stopwords.zip, SHA-256 48c0e52d...). Its
README names the Snowball lists in the PostgreSQL sources as their origin. [VERIFY: open the address, compare the
checksums below, and check the licence before the lists are named in the thesis.]
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np

import cue_scan
import textprep as tp

MODULE_VERSION = "2026-11-21b"
FIRST_WORDS = 100      # every text of the dataset has at least 100 words
LONG_WORD = 10         # a "long word" has at least 10 characters
SEED = 42

GROUPS = {
    # full stops per 100 words is sentence length seen from the other side, so it belongs here and not with the marks:
    # otherwise a model "without the sentence group" would still be told how long the sentences are
    "sentences": ("words per sentence", "spread of sentence length", "shortest sentence", "longest sentence",
                  "full stops per 100 words"),
    "marks": ("commas per 100 words", "colons per 100 words", "semicolons per 100 words",
              "question marks per 100 words", "exclamation marks per 100 words", "double quotation marks per 100 words",
              "apostrophes and single quotation marks per 100 words", "round brackets per 100 words",
              "hyphens and dashes per 100 words"),
    "characters": ("capital letters per 100 letters", "digits per 100 characters", "characters per word",
                   "words in capitals per 100 words"),
    "vocabulary": ("different words in the first 100", "words used once in the first 100", "long words in the first 100",
                   "spread of word length in the first 100"),
    "function_words": ("function words in the first 100", "different function words in the first 100"),
}
FEATURES = tuple(name for names in GROUPS.values() for name in names)
GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}

# The full model and its three reduced versions (which groups each one sees).
VERSIONS = {
    "all": tuple(GROUPS),
    "without_sentences": ("marks", "characters", "vocabulary", "function_words"),
    "marks_and_characters": ("marks", "characters"),          # the "cue-only baseline": surface formatting alone
    "sentences_only": ("sentences",),
}

STOP_WORDS_SOURCE = {
    "collection": "NLTK data, corpus 'stopwords'",
    "address": "https://github.com/nltk/nltk_data (packages/corpora/stopwords.zip)",
    "copied": "2026-11-21",
    "zip_sha256": "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b",
    "file_sha256": {"en": "f6d005956f407dbc6ea32e5ff0c7e8e6f71488d3239b9023efdc7fc139d6375b",
                    "nl": "e5a2a7c390fe3ad0c0a132586ed11492b635d66a1f426cd89677f80b07bc76a6",
                    "tr": "f2c7f0c2bd3dba42da700776266831853a3b5f1207fada5c15207334109abb57"},
    "words": {"en": 198, "nl": 101, "tr": 53},
}
STOP_WORDS = {
    "en": frozenset("""a about above after again against ain all am an and any are aren aren't as at be because been before
        being below between both but by can couldn couldn't d did didn didn't do does doesn doesn't doing don don't down
        during each few for from further had hadn hadn't has hasn hasn't have haven haven't having he he'd he'll her here
        hers herself he's him himself his how i i'd if i'll i'm in into is isn isn't it it'd it'll it's its itself i've
        just ll m ma me mightn mightn't more most mustn mustn't my myself needn needn't no nor not now o of off on once
        only or other our ours ourselves out over own re s same shan shan't she she'd she'll she's should shouldn
        shouldn't should've so some such t than that that'll the their theirs them themselves then there these they
        they'd they'll they're they've this those through to too under until up ve very was wasn wasn't we we'd we'll
        we're were weren weren't we've what when where which while who whom why will with won won't wouldn wouldn't y
        you you'd you'll your you're yours yourself yourselves you've""".split()),
    "nl": frozenset("""de en van ik te dat die in een hij het niet zijn is was op aan met als voor had er maar om hem dan
        zou of wat mijn men dit zo door over ze zich bij ook tot je mij uit der daar haar naar heb hoe heeft hebben deze
        u want nog zal me zij nu ge geen omdat iets worden toch al waren veel meer doen toen moet ben zonder kan hun dus
        alles onder ja eens hier wie werd altijd doch wordt wezen kunnen ons zelf tegen na reeds wil kon niets uw
        iemand geweest andere""".split()),
    "tr": frozenset("""acaba ama aslında az bazı belki biri birkaç birşey biz bu çok çünkü da daha de defa diye eğer en
        gibi hem hep hepsi her hiç için ile ise kez ki kim mı mu mü nasıl ne neden nerde nerede nereye niçin niye o
        sanki şey siz şu tüm ve veya ya yani""".split()),
}
_EDGE = ".,:;!?\"'()[]{}-–—…«»“”‘’/"


def lower(word: str, language: str) -> str:
    """Lower case. Turkish has two pairs of the letter i (I/ı and İ/i), which the plain rule gets wrong."""
    if language == "tr":
        word = word.replace("I", "ı").replace("İ", "i")
    return word.lower()


def first_words(text: str, language: str, n: int = FIRST_WORDS) -> list[str]:
    """The first n words in lower case, marks at their edges removed; a token of marks only is dropped."""
    out = []
    for token in text.split()[:n]:
        word = lower(token.replace("’", "'").strip(_EDGE), language)
        if word:
            out.append(word)
    return out


def measures(text: str, language: str) -> dict[str, float]:
    """The measures of one text, by name (FEATURES)."""
    p = cue_scan.text_properties(text)
    m = {
        "words per sentence": p["words per sentence"],
        "spread of sentence length": p["spread of sentence length (standard deviation)"],
        "shortest sentence": p["shortest sentence (words)"],
        "longest sentence": p["longest sentence (words)"],
        "capital letters per 100 letters": p["capital letters per 100 letters"],
        "digits per 100 characters": p["digits per 100 characters"],
        "characters per word": p["characters per word"],
        "words in capitals per 100 words": 100 * p["words in capitals"] / p["words"],
    }
    for name in FEATURES:
        if name.endswith("per 100 words") and name in p:
            m[name] = p[name]
    words = first_words(text, language)
    counts = Counter(words)
    lengths = np.array([len(w) for w in words], dtype=float)
    n = max(len(words), 1)
    m["different words in the first 100"] = len(counts) / n
    m["words used once in the first 100"] = sum(1 for c in counts.values() if c == 1) / n
    m["long words in the first 100"] = float((lengths >= LONG_WORD).sum()) / n
    m["spread of word length in the first 100"] = float(lengths.std()) if len(lengths) else 0.0
    stop = STOP_WORDS[language]
    m["function words in the first 100"] = sum(1 for w in words if w in stop) / n
    m["different function words in the first 100"] = float(sum(1 for w in counts if w in stop))
    return {name: float(m[name]) for name in FEATURES}


def table(rows: list[dict]) -> np.ndarray:
    """One line per text, one column per measure (in the order of FEATURES)."""
    return np.array([[v for v in measures(r["text"], r["language"]).values()] for r in rows], dtype=float)


def columns(version: str = "all") -> list[int]:
    """The positions in FEATURES that a version of the model sees."""
    groups = VERSIONS[version]
    return [i for i, name in enumerate(FEATURES) if GROUP_OF[name] in groups]


# ---------------------------------------------------------------------------------------------------
# The Random Forest
# ---------------------------------------------------------------------------------------------------

N_TREES = 300
N_FOLDS = 5
GRID = tuple({"max_depth": depth, "min_samples_leaf": leaf, "max_features": features}
             for depth in (None, 4, 8) for leaf in (1, 5, 15) for features in ("sqrt", 0.5))


def folds_by_pair(pair_ids, cells, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """A fold number for every text. The two texts of a pair get the same fold, and the pairs of each cell
    (language and generator of the pair) are spread evenly over the folds."""
    by_cell = defaultdict(set)
    for pid, cell in zip(pair_ids, cells):
        by_cell[str(cell)].add(pid)
    fold_of = {}
    for cell in sorted(by_cell):
        ids = sorted(by_cell[cell])
        random.Random(f"{seed}|{cell}").shuffle(ids)
        for k, pid in enumerate(ids):
            fold_of[pid] = k % n_folds
    return np.array([fold_of[pid] for pid in pair_ids])


def with_language(X: np.ndarray, languages, order=("en", "nl", "tr")) -> np.ndarray:
    """The measures plus one column per language (1 or 0): what the model for all languages together is given."""
    flags = np.array([[1.0 if lang == o else 0.0 for o in order] for lang in languages])
    return np.hstack([X, flags])


def mean_auroc(y, p, languages) -> float:
    """AUROC inside each language, averaged over the languages. (An AUROC over several languages at once would
    also reward telling the languages apart.)"""
    from sklearn.metrics import roc_auc_score
    y, p, languages = np.asarray(y), np.asarray(p), np.asarray(languages)
    return float(np.mean([roc_auc_score(y[languages == lang], p[languages == lang]) for lang in sorted(set(languages))]))


def forest(params: dict, n_trees: int = N_TREES, seed: int = SEED):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=-1, **params)


def held_out_probabilities(X, y, fold, params, n_trees: int = N_TREES, seed: int = SEED) -> np.ndarray:
    """For every training text the probability from a forest that was fitted without the fold of that text."""
    X, y, fold = np.asarray(X), np.asarray(y), np.asarray(fold)
    out = np.full(len(y), np.nan)
    for k in sorted(set(fold)):
        model = forest(params, n_trees, seed).fit(X[fold != k], y[fold != k])
        out[fold == k] = model.predict_proba(X[fold == k])[:, 1]
    return out


def tune(X, y, fold, languages, grid=GRID, n_trees: int = N_TREES, seed: int = SEED) -> dict:
    """Tries every setting of the grid by cross-validation on the training part and keeps the best one.

    Returns the best setting, the table of all settings with their AUROC, and the held-out probabilities of the
    training texts under the best setting. Ties go to the setting that comes first in the grid."""
    rows, best, best_p = [], None, None
    for params in grid:
        p = held_out_probabilities(X, y, fold, params, n_trees, seed)
        score = mean_auroc(y, p, languages)
        rows.append({**{k: ("none" if v is None else v) for k, v in params.items()}, "auroc_cross_validation": round(score, 6)})
        if best is None or score > best[1] + 1e-12:
            best, best_p = (params, score), p
    return {"best": dict(best[0]), "auroc_cross_validation": best[1], "table": rows, "held_out": best_p}


def importance(model, X, y, languages, names, n_repeats: int = 20, seed: int = SEED) -> dict:
    """Permutation importance: how much the AUROC (mean over languages) drops when one measure, or one whole
    group of measures, is shuffled among the texts. Computed on texts the model has not seen."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    rng = np.random.default_rng(seed)
    base = mean_auroc(y, model.predict_proba(X)[:, 1], languages)

    def drop(cols):
        drops = []
        for _ in range(n_repeats):
            Z = X.copy()
            order = rng.permutation(len(Z))
            Z[:, cols] = Z[order][:, cols]
            drops.append(base - mean_auroc(y, model.predict_proba(Z)[:, 1], languages))
        return round(float(np.mean(drops)), 6)

    by_measure = {name: drop([i]) for i, name in enumerate(names)}
    by_group = {}
    for group in GROUPS:
        cols = [i for i, name in enumerate(names) if GROUP_OF.get(name) == group]
        if cols:
            by_group[group] = drop(cols)
    return {"auroc": round(base, 6), "by_measure": by_measure, "by_group": by_group}

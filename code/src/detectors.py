"""Zero-shot detector scores (Binoculars and Fast-DetectGPT) from one pass of two language models.

What this module does, in plain words
-------------------------------------
Both detectors ask the same question about a text: is it less surprising to a language model
than the model itself would expect? They need two models for that. In the official code of
both detectors the default pair is Falcon-7B and Falcon-7B-Instruct:

    observer  = sampling model = Falcon-7B            (called p below)
    performer = scoring model  = Falcon-7B-Instruct   (called q below)

Each text is read once by both models. At every position of the text three numbers are kept:

    a  the surprise: how unexpected the real next token is for q   (minus its log-probability)
    b  the expected surprise: how unexpected the next token would be for q on average
       if it were drawn from what p expects                         (cross-entropy of p and q)
    v  how much that surprise varies under p                        (its variance)

From these, for a text cut after W tokens:

    Binoculars     = mean of a over the first W-1 positions / mean of b over the first W positions
                     (LOW means "AI-generated")
    Fast-DetectGPT = sum of (b - a) / square root of the sum of v, over the first W-1 positions
                     (HIGH means "AI-generated")

Because Falcon reads from left to right, the numbers at a position do not depend on what
follows it. So one run gives the score for any window: the first 512 tokens (the official
Binoculars setting), the whole text (what the official Fast-DetectGPT script reads), or the
first 100 words. The tests compare all of this with the official functions, which are kept
unchanged in official_reference.py.

As a check, a text of more than 512 tokens is read a second time, cut at 512 tokens, exactly
as the official Binoculars code reads it. The official value from that pass is stored next
to the scores (binoculars_official_512), and so is the 512-token score of that pass
(*_512_cut_pass), which should equal the one taken from the pass over the whole text.

What this module never does
---------------------------
It writes no text and no token ids to any output file (token ids can be turned back into the
text), and it computes no performance number: no accuracy, no AUROC, nothing per class.

The functions in the first half need only numpy. PyTorch and transformers are imported inside
the functions that run the models, so the evaluation can use the first half on a CPU.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
from types import SimpleNamespace

import numpy as np

DETECTORS_VERSION = "2026-11-17"

OBSERVER_NAME = "tiiuae/falcon-7b"            # Binoculars: observer;  Fast-DetectGPT: sampling model
PERFORMER_NAME = "tiiuae/falcon-7b-instruct"  # Binoculars: performer; Fast-DetectGPT: scoring model

# Decision rules shipped with the official code (commits: see official_reference.py).
BINOCULARS_OFFICIAL_MAX_TOKENS = 512
BINOCULARS_THRESHOLD_F1 = 0.9015310749276843       # a score BELOW it means "AI-generated"
BINOCULARS_THRESHOLD_LOW_FPR = 0.8536432310785527  # a score BELOW it means "AI-generated"
FAST_DETECT_FALCON_PARAMS = {"mu0": -0.0707, "sigma0": 0.9520, "mu1": 2.9306, "sigma1": 1.9039}

WORDS_WINDOW = 100
REQUIRED_FIELDS = ("text_id", "text", "language", "label", "split")
COPIED_FIELDS = ("text_id", "pair_id", "language", "label", "generator", "pair_generator", "split", "n_words")
SCORE_COLUMNS = ("binoculars_512", "binoculars_full", "binoculars_100w",
                 "fastdetect_512", "fastdetect_full", "fastdetect_100w",
                 "binoculars_official_512", "binoculars_512_cut_pass", "fastdetect_512_cut_pass")


# =====================================================================================
# Part 1: numpy only (also used by the evaluation, on a CPU)
# =====================================================================================

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_dataset(path, expected_sha256=None):
    """Reads the dataset file (one JSON object per line). Stops if it is not the expected file."""
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            "This is not the frozen dataset file.\n"
            f"  SHA-256 of {os.path.basename(path)}: {digest}\n"
            f"  expected:                      {expected_sha256}\n"
            "Use dataset_v1.jsonl of the build of 17 Nov (its dataset_report.json has about 25 KB).")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED_FIELDS if k not in row]
            if missing:
                raise ValueError(f"line {line_number}: field(s) missing: {missing}")
            rows.append(row)
    ids = [r["text_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("text_id is not unique in the dataset file")
    return rows, digest


def word_spans(text):
    """(start, end) of every word; a word is a run of characters without white space."""
    return [m.span() for m in re.finditer(r"\S+", text)]


def tokens_within_first_words(text, offsets, n_words=WORDS_WINDOW):
    """How many tokens of the text lie inside its first n_words words.

    offsets: (start, end) character positions of every token, as the tokenizer reports them.
    Returns (number of tokens, clean). clean is False if the tokens are not neatly divided at
    that point, for example a token that covers the end of word n and the start of word n+1.
    """
    spans = word_spans(text)
    if len(spans) <= n_words:
        return len(offsets), True
    limit = spans[n_words - 1][1]            # character position where word n_words ends
    inside = [end <= limit for (start, end) in offsets]
    w = sum(inside)
    clean = all(inside[:w]) and not any(inside[w:]) and all(start >= limit for (start, end) in offsets[w:])
    return w, clean


def binoculars_score(a, b, w):
    """Binoculars for the first w tokens, from the stored values. LOW means AI."""
    if w < 2:
        return float("nan")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a[: w - 1].mean() / b[:w].mean())


def fast_detect_score(a, b, v, w):
    """Fast-DetectGPT (analytic criterion) for the first w tokens. HIGH means AI."""
    if w < 2:
        return float("nan")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return float((b[: w - 1] - a[: w - 1]).sum() / math.sqrt(v[: w - 1].sum()))


def fast_detect_probability(criterion, params=None):
    """The probability that the official script prints, from two normal curves (its own formula).

    Note: with the shipped Falcon parameters this is not a simple threshold. It is at least
    0.5 above 1.31 and also below -3.45, and it never falls below 0.087.
    """
    p = FAST_DETECT_FALCON_PARAMS if params is None else params
    x = np.asarray(criterion, dtype=np.float64)

    def pdf(mu, sigma):
        return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))

    d0, d1 = pdf(p["mu0"], p["sigma0"]), pdf(p["mu1"], p["sigma1"])
    out = d1 / (d0 + d1)
    return float(out) if np.ndim(out) == 0 else out


def window_scores(a, b, v, n_tokens, tokens_100w):
    """The six scores of one text: both detectors for the three windows."""
    w512 = min(n_tokens, BINOCULARS_OFFICIAL_MAX_TOKENS)
    return {
        "tokens_512": w512,
        "binoculars_512": binoculars_score(a, b, w512),
        "binoculars_full": binoculars_score(a, b, n_tokens),
        "binoculars_100w": binoculars_score(a, b, tokens_100w),
        "fastdetect_512": fast_detect_score(a, b, v, w512),
        "fastdetect_full": fast_detect_score(a, b, v, n_tokens),
        "fastdetect_100w": fast_detect_score(a, b, v, tokens_100w),
    }


def pack_token_values(text_ids, values):
    """Puts the values of all texts into a few long arrays. values: text_id -> (a, b, v)."""
    n_tokens = np.array([len(values[t][1]) for t in text_ids], dtype=np.int32)
    return {
        "text_ids": np.array(text_ids, dtype=str),
        "n_tokens": n_tokens,
        "a": np.concatenate([values[t][0] for t in text_ids]).astype(np.float32) if text_ids else np.zeros(0, np.float32),
        "b": np.concatenate([values[t][1] for t in text_ids]).astype(np.float32) if text_ids else np.zeros(0, np.float32),
        "v": np.concatenate([values[t][2] for t in text_ids]).astype(np.float32) if text_ids else np.zeros(0, np.float32),
    }


def unpack_token_values(packed):
    """The reverse of pack_token_values: text_id -> (a, b, v). a and v have n-1 values, b has n."""
    out, pos_ab, pos_b = {}, 0, 0
    for text_id, n in zip(packed["text_ids"], packed["n_tokens"]):
        n = int(n)
        out[str(text_id)] = (packed["a"][pos_ab: pos_ab + n - 1],
                             packed["b"][pos_b: pos_b + n],
                             packed["v"][pos_ab: pos_ab + n - 1])
        pos_ab += n - 1
        pos_b += n
    return out


def load_token_values(npz_path):
    """Reads the file with the values per token written by save_outputs."""
    with np.load(npz_path, allow_pickle=False) as z:
        return unpack_token_values({k: z[k] for k in ("text_ids", "n_tokens", "a", "b", "v")})


def config_key(dataset_sha256, dtype, max_tokens, observer, performer, revisions=None):
    """A short key for one run setting; a half-finished run is only continued under the same key."""
    blob = json.dumps({"dataset": dataset_sha256, "code": DETECTORS_VERSION, "dtype": str(dtype),
                       "max_tokens": int(max_tokens), "observer": observer, "performer": performer,
                       "revisions": revisions or {}}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def select_check_texts(rows, per_cell=3, split_prefix="train"):
    """A small, fixed set of texts for the check cells: per_cell texts from every combination of
    language, class and generator of the pair, taken from the training part only.

    The choice depends on the text ids alone (sorted by a hash of the id), so it is the same
    on every machine and does not depend on the order of the file.
    """
    pool = [r for r in rows if str(r.get("split", "")).lower().startswith(split_prefix)]
    used_split = True
    if not pool:
        pool, used_split = list(rows), False
    cells = {}
    for r in pool:
        cells.setdefault((r["language"], r["label"], r.get("pair_generator", r.get("generator"))), []).append(r)
    chosen = []
    for key in sorted(cells, key=str):
        ordered = sorted(cells[key], key=lambda r: hashlib.sha256(str(r["text_id"]).encode()).hexdigest())
        chosen.extend(ordered[:per_cell])
    return chosen, used_split


# =====================================================================================
# Part 2: tokenizer (needs transformers)
# =====================================================================================

def load_tokenizer(name, revision=None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token_id is None:           # as both official codes do; never used with one text at a time
        tok.pad_token = tok.eos_token
    return tok


def encode(tokenizer, text, max_tokens=None):
    """Token ids and character positions of one text. Same call as the official codes, plus offsets."""
    kwargs = dict(return_offsets_mapping=True, return_token_type_ids=False)
    if max_tokens is not None:
        kwargs.update(truncation=True, max_length=max_tokens)
    enc = tokenizer(text, **kwargs)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


def prepare_tokens(rows, tokenizer_observer, tokenizer_performer, max_tokens, n_words=WORDS_WINDOW):
    """Tokenises every text on the CPU, before any model is loaded, and checks what can be checked.

    Stops if the two tokenizers disagree on a text or if a text is longer than max_tokens.
    Returns (per text: ids, n_tokens, tokens_100w), a summary of counts for the report.
    """
    if tokenizer_observer.get_vocab() != tokenizer_performer.get_vocab():
        raise ValueError("The two models do not share one vocabulary; the detectors cannot be computed.")
    prepared, summary = {}, {
        "n_texts": len(rows), "max_tokens_seen": 0, "n_longer_than_max_tokens": 0,
        "n_word_count_differs_from_dataset": 0, "n_token_count_differs_from_dataset": 0,
        "n_dataset_rows_with_token_count": 0, "n_fewer_than_window_words": 0,
        "n_100w_cut_not_clean": 0, "n_100w_cut_text_tokenises_differently": 0,
        "n_tokenizers_disagree": 0, "n_special_tokens_added": 0,
    }
    for r in rows:
        text = r["text"]
        ids, offsets = encode(tokenizer_observer, text)
        ids_perf, _ = encode(tokenizer_performer, text)
        if ids != ids_perf:
            summary["n_tokenizers_disagree"] += 1
        n = len(ids)
        summary["max_tokens_seen"] = max(summary["max_tokens_seen"], n)
        if n > max_tokens:
            summary["n_longer_than_max_tokens"] += 1
        spans = word_spans(text)
        if "n_words" in r and r["n_words"] != len(spans):
            summary["n_word_count_differs_from_dataset"] += 1
        if "n_tokens_falcon" in r:
            summary["n_dataset_rows_with_token_count"] += 1
            if r["n_tokens_falcon"] != n:
                summary["n_token_count_differs_from_dataset"] += 1
        if len(spans) < n_words:
            summary["n_fewer_than_window_words"] += 1
        w100, clean = tokens_within_first_words(text, offsets, n_words)
        if not clean:
            summary["n_100w_cut_not_clean"] += 1
        if len(spans) > n_words:           # does the cut text, tokenised on its own, give the same tokens?
            cut_ids, _ = encode(tokenizer_observer, text[: spans[n_words - 1][1]])
            if cut_ids != ids[:w100]:
                summary["n_100w_cut_text_tokenises_differently"] += 1
        if list(tokenizer_observer(text, add_special_tokens=False)["input_ids"]) != ids:
            summary["n_special_tokens_added"] += 1   # the tokenizer put a start or end mark around the text
        prepared[r["text_id"]] = {"ids": ids, "n_tokens": n, "tokens_100w": w100}
    if summary["n_tokenizers_disagree"]:
        raise ValueError(f"The two tokenizers give different tokens for {summary['n_tokenizers_disagree']} texts.")
    if summary["n_longer_than_max_tokens"]:
        raise ValueError(f"{summary['n_longer_than_max_tokens']} texts are longer than {max_tokens} tokens "
                         f"(longest: {summary['max_tokens_seen']}). Raise MAX_TOKENS; no text may be cut here.")
    return prepared, summary


def token_table(rows, prepared):
    """Tokens per text by language and writer (counts only): n, median, maximum, texts over 512."""
    cells = {}
    for r in rows:
        writer = "human" if int(r["label"]) == 0 else str(r.get("generator", "ai"))
        cells.setdefault((r["language"], writer), []).append(prepared[r["text_id"]]["n_tokens"])
    table = []
    for (language, writer) in sorted(cells):
        n = np.array(cells[(language, writer)])
        table.append({"language": language, "writer": writer, "n_texts": int(n.size),
                      "tokens_median": float(np.median(n)), "tokens_max": int(n.max()),
                      "n_over_512": int((n > BINOCULARS_OFFICIAL_MAX_TOKENS).sum())})
    return table


# =====================================================================================
# Part 3: models (needs PyTorch and transformers)
# =====================================================================================

def resolve_dtype(name):
    """The number format by name. bfloat16 and float16 are two 16-bit formats that round differently."""
    import torch
    table = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if name not in table:
        raise ValueError(f"dtype must be one of {sorted(table)}")
    return table[name]


def load_model(name, dtype="bfloat16", device="cuda:0", revision=None):
    """Loads one model in the given number format and puts it on the device.

    trust_remote_code=False: the Falcon code that ships with transformers is used, never code
    downloaded with the model. With the accelerate package the weights go straight to the
    device (as in the official Binoculars code); without it they are loaded on the CPU first.
    """
    import importlib.util
    from transformers import AutoModelForCausalLM
    kwargs = dict(revision=revision, trust_remote_code=False)
    straight_to_device = importlib.util.find_spec("accelerate") is not None
    if straight_to_device:
        kwargs["device_map"] = {"": device}
    wanted, model = resolve_dtype(dtype), None
    for keyword in ("dtype", "torch_dtype"):   # the argument was renamed between transformers versions
        try:
            candidate = AutoModelForCausalLM.from_pretrained(name, **{keyword: wanted}, **kwargs)
        except TypeError:
            continue
        if next(candidate.parameters()).dtype == wanted:
            model = candidate
            break
        del candidate
    if model is None:
        raise RuntimeError(f"{name} could not be loaded as {dtype} with this version of transformers")
    if not straight_to_device:
        model.to(device)
    model.eval()
    return model


def model_commit(model):
    """The exact version of the model files that was loaded (None for a local folder)."""
    return getattr(model.config, "_commit_hash", None)


def per_token_values(logits_observer, logits_performer, input_ids):
    """The three values per position (a, b, v) from the outputs of the two models for ONE text.

    The model outputs may be in a 16-bit format; all arithmetic here is done in 32-bit numbers.
    Returns numpy arrays: a (n-1 values), b (n values), v (n-1 values).
    """
    import torch
    if logits_observer.shape[0] != 1 or logits_performer.shape[0] != 1 or input_ids.shape[0] != 1:
        raise ValueError("one text at a time")
    with torch.inference_mode():
        log_q = torch.log_softmax(logits_performer[0].float(), dim=-1)   # performer / scoring model
        p = torch.softmax(logits_observer[0].float(), dim=-1)            # observer / sampling model
        next_tokens = input_ids[0, 1:].to(log_q.device)
        a = -log_q[:-1].gather(1, next_tokens.unsqueeze(1)).squeeze(1)
        mean = (p * log_q).sum(dim=-1)
        v = (p * torch.square(log_q)).sum(dim=-1) - torch.square(mean)
        b = -mean
    return (a.cpu().numpy().astype(np.float32), b.cpu().numpy().astype(np.float32),
            v[:-1].cpu().numpy().astype(np.float32))


def official_binoculars_on_logits(logits_observer, logits_performer, input_ids, w, pad_token_id):
    """Binoculars for the first w tokens exactly as the official functions compute it,
    in the number format of the model outputs (for Falcon as shipped: bfloat16)."""
    import torch
    from official_reference import entropy, perplexity
    with torch.inference_mode():
        enc = SimpleNamespace(input_ids=input_ids[:, :w], attention_mask=torch.ones_like(input_ids[:, :w]))
        ppl = perplexity(enc, logits_performer[:, :w])
        x_ppl = entropy(logits_observer[:, :w], logits_performer[:, :w], enc, pad_token_id)
        return float((ppl / x_ppl).tolist()[0])


def run_models(ids, observer, performer, device):
    """One pass of both models over one text. Returns the two outputs and the ids as a tensor."""
    import torch
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        logits_observer = observer(input_ids=input_ids, attention_mask=attention_mask).logits
        logits_performer = performer(input_ids=input_ids, attention_mask=attention_mask).logits
    return logits_observer, logits_performer, input_ids


def score_one(ids, tokens_100w, observer, performer, device, pad_token_id):
    """Everything that is kept for one text: values per token and the scores of the three windows.

    A text of more than 512 tokens is also read a second time, cut at 512 tokens, the way the
    official Binoculars code reads it. That gives (1) binoculars_official_512, exactly what the
    official code computes, and (2) the two *_cut_pass scores, which show whether the first 512
    tokens get the same numbers when the models have read on (they should: Falcon reads from
    left to right).
    """
    logits_observer, logits_performer, input_ids = run_models(ids, observer, performer, device)
    a, b, v = per_token_values(logits_observer, logits_performer, input_ids)
    n = len(ids)
    scores = window_scores(a, b, v, n, tokens_100w)
    w = scores["tokens_512"]
    if n > w:
        del logits_observer, logits_performer
        logits_observer, logits_performer, input_ids = run_models(ids[:w], observer, performer, device)
        a_cut, b_cut, v_cut = per_token_values(logits_observer, logits_performer, input_ids)
        scores["binoculars_512_cut_pass"] = binoculars_score(a_cut, b_cut, w)
        scores["fastdetect_512_cut_pass"] = fast_detect_score(a_cut, b_cut, v_cut, w)
    else:
        scores["binoculars_512_cut_pass"] = scores["binoculars_512"]
        scores["fastdetect_512_cut_pass"] = scores["fastdetect_512"]
    scores["binoculars_official_512"] = official_binoculars_on_logits(
        logits_observer, logits_performer, input_ids, w, pad_token_id)
    return (a, b, v), scores


def score_all(rows, prepared, observer, performer, device, pad_token_id, out_dir, key,
              save_every=200, progress=None, stop_after=None):
    """Scores every text, one at a time. Saves what is done every save_every texts and, when
    started again with the same key, continues after the last saved text.

    stop_after is for the tests only (it imitates an interrupted run).
    Returns (values per token: text_id -> (a, b, v), scores: text_id -> dict, texts resumed).
    """
    os.makedirs(out_dir, exist_ok=True)
    partial = os.path.join(out_dir, f"partial__{key}.npz")
    values, scores = {}, {}
    if os.path.exists(partial):
        with np.load(partial, allow_pickle=False) as z:
            saved = {k: z[k] for k in ("text_ids", "n_tokens", "a", "b", "v", "scores")}
        values = unpack_token_values(saved)
        for i, text_id in enumerate(saved["text_ids"]):
            scores[str(text_id)] = {c: float(saved["scores"][i, j]) for j, c in enumerate(SCORE_COLUMNS)}
            scores[str(text_id)]["tokens_512"] = int(min(int(saved["n_tokens"][i]), BINOCULARS_OFFICIAL_MAX_TOKENS))
    resumed = len(values)

    def save_partial():
        done = [r["text_id"] for r in rows if r["text_id"] in values]
        packed = pack_token_values(done, values)
        packed["scores"] = np.array([[scores[t][c] for c in SCORE_COLUMNS] for t in done], dtype=np.float64)
        tmp = partial + ".tmp.npz"
        np.savez_compressed(tmp, **packed)
        os.replace(tmp, partial)

    todo = [r for r in rows if r["text_id"] not in values]
    iterator = progress(todo) if progress is not None else todo
    for count, r in enumerate(iterator, 1):
        info = prepared[r["text_id"]]
        values[r["text_id"]], scores[r["text_id"]] = score_one(
            info["ids"], info["tokens_100w"], observer, performer, device, pad_token_id)
        if count % save_every == 0:
            save_partial()
        if stop_after is not None and count >= stop_after:
            save_partial()
            return values, scores, resumed
    save_partial()
    return values, scores, resumed


# =====================================================================================
# Part 4: checks against the official code (run inside notebook 05, on the GPU)
# =====================================================================================

def _summary(differences):
    d = np.abs(np.asarray(differences, dtype=np.float64))
    return {"n": int(d.size), "largest": float(d.max()), "median": float(np.median(d))}


def check_against_official(check_rows, prepared, values, scores, tokenizer, observer, performer, device):
    """Check A, with the models of the main run. For every check text:

    1. Binoculars as the official class computes it (the text cut at 512 tokens by the official
       tokenizer call, a pass of its own, the official functions) against binoculars_512 of the
       main run. The difference has two sources, shown apart:
         - arithmetic: the official functions work in the 16-bit format of the model outputs;
         - reading: the main run read the whole text, the official code only the first 512 tokens.
    2. Fast-DetectGPT: the official function on the same model outputs (as 32-bit numbers)
       against fastdetect_full of the main run. This must agree closely: it is the same formula.
    """
    import torch
    from official_reference import entropy, get_sampling_discrepancy_analytic, perplexity
    rows_out = []
    for r in check_rows:
        text, text_id = r["text"], r["text_id"]
        ids = prepared[text_id]["ids"]
        # --- Binoculars, official way: its own tokenizer call and its own pass over the cut text
        enc = tokenizer([text], return_tensors="pt", padding=False, truncation=True,
                        max_length=BINOCULARS_OFFICIAL_MAX_TOKENS, return_token_type_ids=False).to(device)
        same_ids = enc.input_ids[0].tolist() == ids[:BINOCULARS_OFFICIAL_MAX_TOKENS]
        with torch.inference_mode():
            lo = observer(**enc).logits
            lp = performer(**enc).logits
            ppl = perplexity(enc, lp)
            x_ppl = entropy(lo, lp, enc, tokenizer.pad_token_id)
            official = float((ppl / x_ppl).tolist()[0])
            a_cut, b_cut, _ = per_token_values(lo, lp, enc.input_ids)
        mine_on_cut_pass = binoculars_score(a_cut, b_cut, enc.input_ids.shape[1])
        # --- Fast-DetectGPT, official function on the outputs of a pass over the whole text
        lo_full, lp_full, input_ids = run_models(ids, observer, performer, device)
        with torch.inference_mode():
            fd_official = get_sampling_discrepancy_analytic(
                lo_full[:, :-1].float(), lp_full[:, :-1].float(), input_ids[:, 1:])
        rows_out.append({
            "text_id": text_id, "language": r["language"], "n_tokens": len(ids), "same_tokens_as_official_call": same_ids,
            "binoculars_official": official,
            "binoculars_main_run": scores[text_id]["binoculars_512"],
            "binoculars_official_stored": scores[text_id]["binoculars_official_512"],
            "binoculars_32bit_on_cut_pass": mine_on_cut_pass,
            "fastdetect_official_function": float(fd_official),
            "fastdetect_main_run": scores[text_id]["fastdetect_full"],
        })
    result = {
        "n_texts": len(rows_out),
        "all_same_tokens_as_official_call": all(x["same_tokens_as_official_call"] for x in rows_out),
        "binoculars_main_run_minus_official": _summary(
            [x["binoculars_main_run"] - x["binoculars_official"] for x in rows_out]),
        "binoculars_effect_of_16bit_arithmetic": _summary(
            [x["binoculars_32bit_on_cut_pass"] - x["binoculars_official"] for x in rows_out]),
        "binoculars_effect_of_reading_the_whole_text": _summary(
            [x["binoculars_main_run"] - x["binoculars_32bit_on_cut_pass"] for x in rows_out]),
        "binoculars_official_stored_minus_official": _summary(
            [x["binoculars_official_stored"] - x["binoculars_official"] for x in rows_out]),
        "fastdetect_main_run_minus_official_function": _summary(
            [x["fastdetect_main_run"] - x["fastdetect_official_function"] for x in rows_out]),
        "per_text": [{k: v for k, v in x.items()} for x in rows_out],
    }
    return result


def check_other_number_format(check_rows, prepared, scores, tokenizer, observer_16, performer_16, device):
    """Check B, with both models loaded in float16, the format of the official Fast-DetectGPT script.

    For every check text the official way (its tokenizer call, its function, its arithmetic)
    against fastdetect_full of the main run. Shown apart: how much comes from the models being
    in another format, and how much from the official 16-bit arithmetic.
    """
    import torch
    from official_reference import get_sampling_discrepancy_analytic
    rows_out = []
    for r in check_rows:
        text, text_id = r["text"], r["text_id"]
        tokenized = tokenizer(text, truncation=True, return_tensors="pt", padding=True,
                              return_token_type_ids=False).to(device)
        labels = tokenized.input_ids[:, 1:]
        same_ids = tokenized.input_ids[0].tolist() == prepared[text_id]["ids"]
        with torch.inference_mode():
            full_score = performer_16(**tokenized).logits
            full_ref = observer_16(**tokenized).logits
            official = get_sampling_discrepancy_analytic(full_ref[:, :-1], full_score[:, :-1], labels)
            a, b, v = per_token_values(full_ref, full_score, tokenized.input_ids)
        n = tokenized.input_ids.shape[1]
        rows_out.append({
            "text_id": text_id, "language": r["language"], "n_tokens": n, "same_tokens_as_official_call": same_ids,
            "fastdetect_official_float16": float(official),
            "fastdetect_32bit_on_float16_models": fast_detect_score(a, b, v, n),
            "fastdetect_main_run": scores[text_id]["fastdetect_full"],
            "binoculars_32bit_on_float16_models_512": binoculars_score(a, b, min(n, BINOCULARS_OFFICIAL_MAX_TOKENS)),
            "binoculars_main_run_512": scores[text_id]["binoculars_512"],
        })
    finite = [x for x in rows_out if math.isfinite(x["fastdetect_official_float16"])]
    result = {
        "n_texts": len(rows_out),
        "n_official_value_not_finite": len(rows_out) - len(finite),
        "all_same_tokens_as_official_call": all(x["same_tokens_as_official_call"] for x in rows_out),
        "fastdetect_main_run_minus_official_float16": _summary(
            [x["fastdetect_main_run"] - x["fastdetect_official_float16"] for x in finite]) if finite else None,
        "fastdetect_effect_of_model_format": _summary(
            [x["fastdetect_main_run"] - x["fastdetect_32bit_on_float16_models"] for x in rows_out]),
        "fastdetect_effect_of_16bit_arithmetic": _summary(
            [x["fastdetect_32bit_on_float16_models"] - x["fastdetect_official_float16"] for x in finite]) if finite else None,
        "binoculars_effect_of_model_format": _summary(
            [x["binoculars_main_run_512"] - x["binoculars_32bit_on_float16_models_512"] for x in rows_out]),
        "shipped_sigma_of_human_texts_for_scale": FAST_DETECT_FALCON_PARAMS["sigma0"],
        "per_text": rows_out,
    }
    return result


# =====================================================================================
# Part 5: output files and report
# =====================================================================================

def environment_info():
    info = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__}
    for name in ("torch", "transformers", "tokenizers", "accelerate", "safetensors", "huggingface_hub", "scipy"):
        try:
            info[name] = __import__(name).__version__
        except Exception:
            info[name] = None
    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_memory_gb"] = round(props.total_memory / 1e9, 1)
            info["cuda"] = torch.version.cuda
    except Exception:
        pass
    return info


def score_sanity(rows, scores):
    """Counts and ranges over ALL texts together. On purpose nothing per class or per split."""
    out = {}
    for c in SCORE_COLUMNS:
        x = np.array([scores[r["text_id"]][c] for r in rows], dtype=np.float64)
        ok = np.isfinite(x)
        out[c] = {"n": int(x.size), "n_not_finite": int((~ok).sum()),
                  "smallest": float(x[ok].min()) if ok.any() else None,
                  "largest": float(x[ok].max()) if ok.any() else None}
    return out


def agreement_all_texts(rows, prepared, scores):
    """Two measurements over ALL texts together (nothing per class or per split):

    arithmetic  how far the 32-bit Binoculars score is from the official 16-bit arithmetic on the
                same pass, and how many texts fall on different sides of the two shipped thresholds;
    reading     for the texts of more than 512 tokens, how far the score of the first 512 tokens
                moves when the models have read the whole text instead of only those tokens.
    """
    def column(name):
        return np.array([scores[r["text_id"]][name] for r in rows], dtype=np.float64)

    def spread(d):
        d = np.abs(d[np.isfinite(d)])
        return {"n": int(d.size), "largest_difference": float(d.max()) if d.size else None,
                "median_difference": float(np.median(d)) if d.size else None}

    official, cut = column("binoculars_official_512"), column("binoculars_512_cut_pass")
    ok = np.isfinite(official) & np.isfinite(cut)
    arithmetic = spread(cut - official)
    arithmetic["n_distinct_official_values"] = int(np.unique(official[ok]).size)
    arithmetic["n_on_different_sides_of_threshold_f1"] = int(
        ((cut[ok] < BINOCULARS_THRESHOLD_F1) != (official[ok] < BINOCULARS_THRESHOLD_F1)).sum())
    arithmetic["n_on_different_sides_of_threshold_low_fpr"] = int(
        ((cut[ok] < BINOCULARS_THRESHOLD_LOW_FPR) != (official[ok] < BINOCULARS_THRESHOLD_LOW_FPR)).sum())

    long_ones = np.array([prepared[r["text_id"]]["n_tokens"] > BINOCULARS_OFFICIAL_MAX_TOKENS for r in rows])
    reading = {
        "n_texts_longer_than_512_tokens": int(long_ones.sum()),
        "binoculars": spread((column("binoculars_512") - cut)[long_ones]),
        "fastdetect": spread((column("fastdetect_512") - column("fastdetect_512_cut_pass"))[long_ones]),
    }
    return {"binoculars_32bit_against_official_16bit_arithmetic": arithmetic,
            "first_512_tokens_whole_text_read_against_only_512_read": reading}


def save_outputs(rows, prepared, values, scores, out_dir, run_tag, report):
    """Writes the three result files. None of them holds text or token ids.

      detector_scores__<run_tag>.csv        one row per text: ids, counts, the scores
      detector_token_values__<run_tag>.npz  the three values per token of every text
      detector_run_report__<run_tag>.json   settings, versions, checks, checksums
    """
    os.makedirs(out_dir, exist_ok=True)
    scores_path = os.path.join(out_dir, f"detector_scores__{run_tag}.csv")
    values_path = os.path.join(out_dir, f"detector_token_values__{run_tag}.npz")
    report_path = os.path.join(out_dir, f"detector_run_report__{run_tag}.json")

    columns = list(COPIED_FIELDS) + ["n_tokens", "tokens_512", "tokens_100w"] + list(SCORE_COLUMNS)
    with open(scores_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            t = r["text_id"]
            line = [r.get(k, "") for k in COPIED_FIELDS]
            line += [prepared[t]["n_tokens"], scores[t]["tokens_512"], prepared[t]["tokens_100w"]]
            line += [repr(float(scores[t][c])) for c in SCORE_COLUMNS]
            writer.writerow(line)

    np.savez_compressed(values_path, **pack_token_values([r["text_id"] for r in rows], values))

    report = dict(report)
    report["outputs"] = {
        os.path.basename(scores_path): sha256_file(scores_path),
        os.path.basename(values_path): sha256_file(values_path),
    }
    report["columns"] = {
        "binoculars_*": "Binoculars score; LOW means AI-generated. 512 = first 512 tokens (official window), "
                        "full = whole text, 100w = first 100 words.",
        "fastdetect_*": "Fast-DetectGPT criterion; HIGH means AI-generated. Same three windows; "
                        "full is what the official script reads.",
        "binoculars_official_512": "Exactly what the official code computes: a pass of its own over the text cut at "
                                   "512 tokens, the official functions, arithmetic in the 16-bit format of the models.",
        "*_512_cut_pass": "The 512-token score in 32-bit arithmetic from that pass over the cut text. For texts of at "
                          "most 512 tokens it is the same number as *_512. A check that reading on changes nothing.",
        "tokens_512 / tokens_100w": "Number of tokens inside the window.",
    }
    write_report(report_path, report)
    return scores_path, values_path, report_path


def write_report(path, report):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
        f.write("\n")

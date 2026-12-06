"""Headline derivation and article generation.

Design
------
* One fixed prompt per task, identical for all languages (only the language
  name changes). The article prompt is the one used to build MULTITuDE
  (Macko et al., 2023), so our AI texts are comparable with that benchmark.
* Every call is written to a JSONL file immediately, with model id, sampling
  parameters, seed and timestamp. Re-running a step skips ids already done,
  so an interrupted run continues where it stopped and nothing is paid twice.
* Backends (OpenAI API, local Llama) share one interface: ``chat(prompt, ...)``
  returns a dict with ``text``, ``finish_reason`` and ``model``.
"""
from __future__ import annotations

import json
import os
import time
import zlib
from datetime import datetime, timezone

LANGUAGE_NAMES = {"en": "English", "nl": "Dutch", "tr": "Turkish"}

OPENAI_MODEL = "gpt-4o-mini-2024-07-18"                 # pinned snapshot (API shutdown: 14 Jan 2027)
LLAMA_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

# Sampling settings for article generation: same for both generators and all languages.
ARTICLE_PARAMS = {"temperature": 1.0, "top_p": 0.95, "max_tokens": 512}
# Open models additionally use top-k = 50, as in MULTITuDE. Pilot 2 (14 Nov 2026) showed that without it
# Llama-3-8B produced garbled Turkish, while lower temperatures (0.6-0.7) produced looping, repetitive text.
LLAMA_TOP_K = 50
# Headlines are a preprocessing step, so they are made as deterministic as possible.
HEADLINE_PARAMS = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 96}
HEADLINE_INPUT_WORDS = 250                               # the headline is derived from the article's opening


def headline_prompt(article: str, language: str) -> str:
    opening = " ".join(article.split()[:HEADLINE_INPUT_WORDS])
    return (f"Write a news headline in {LANGUAGE_NAMES[language]} for the following news article. "
            f"Return only the headline, without quotation marks.\n\nArticle:\n{opening}")


def article_prompt(headline: str, language: str) -> str:
    """MULTITuDE prompt, verbatim (kinit-sk/mgt-detection-benchmark, 02_generate_text.py)."""
    return (f"You are a multilingual journalist.\n\nTask: Write a news article in {LANGUAGE_NAMES[language]} "
            f"for the following headline: \"{headline}\". Leave out the instructions, return just the text "
            f"of the article.\n\nOutput:")


def stable_seed(item_id: str, salt: str = "") -> int:
    """Same id -> same seed on every machine (Python's hash() is not stable)."""
    return zlib.crc32(f"{salt}:{item_id}".encode("utf-8")) % (2**31 - 1)


def clean_headline(text: str) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = line.strip().strip("*# ").strip()
    pairs = {'"': '"', "'": "'", "“": "”", "‘": "’", "«": "»"}
    # remove quotation marks only when they wrap the whole headline (quotes inside it are kept)
    if len(line) > 1 and line[0] in pairs and line[-1] == pairs[line[0]]:
        inner = line[1:-1]
        if not any(q in inner for q in '"“”«»'):
            line = inner.strip()
    return line


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


class JsonlStore:
    """Append-only result file; knows which ids are already done."""

    def __init__(self, path: str):
        self.path = path
        self.done: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        row = json.loads(ln)
                        self.done[row["id"]] = row

    def add(self, row: dict) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.done[row["id"]] = row

    def rows(self) -> list[dict]:
        return list(self.done.values())


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class OpenAIChat:
    def __init__(self, api_key: str, model: str = OPENAI_MODEL, max_retries: int = 6):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model, self.max_retries = model, max_retries

    def chat(self, prompt: str, temperature: float, top_p: float, max_tokens: int, seed: int) -> dict:
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}],
                    temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
                ch = r.choices[0]
                return {"text": ch.message.content or "", "finish_reason": ch.finish_reason, "model": r.model,
                        "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens}
            except Exception as e:  # rate limit or temporary server error: wait and retry
                if attempt == self.max_retries - 1:
                    raise
                print(f"  retry {attempt + 1} after error: {type(e).__name__}: {str(e)[:120]}")
                time.sleep(delay)
                delay *= 2


class LlamaLocal:
    """Llama-3-8B-Instruct on a local GPU (about 16 GB of GPU memory in bfloat16)."""

    def __init__(self, hf_token: str, model: str = LLAMA_MODEL, top_k: int = LLAMA_TOP_K):
        """top_k = 0 switches top-k filtering off (nucleus sampling only, like the OpenAI API)."""
        self.top_k = top_k
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.model_name = torch, model
        self.tok = AutoTokenizer.from_pretrained(model, token=hf_token)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, token=hf_token, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
        self.model.generation_config.max_length = None      # our max_new_tokens is the only length limit
        self.stop_ids = [self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|eot_id|>")]

    def chat(self, prompt: str, temperature: float, top_p: float, max_tokens: int, seed: int) -> dict:
        torch = self.torch
        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.model.device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        sampling = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=self.top_k) if temperature > 0 \
            else dict(do_sample=False)
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=max_tokens, eos_token_id=self.stop_ids,
                                      pad_token_id=self.tok.eos_token_id, **sampling)
        new = out[0, ids["input_ids"].shape[1]:]
        stopped = len(new) > 0 and int(new[-1]) in self.stop_ids
        return {"text": self.tok.decode(new, skip_special_tokens=True),
                "finish_reason": "stop" if stopped else "length", "model": self.model_name,
                "tokens_in": int(ids["input_ids"].shape[1]), "tokens_out": int(len(new))}


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run(todo: list, work, workers: int, log_every: int) -> None:
    """Apply ``work`` to every item; with workers > 1 the calls run in parallel threads
    (useful for API backends; a local GPU model must use workers = 1)."""
    if workers <= 1:
        for k, item in enumerate(todo, 1):
            work(item)
            if k % log_every == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}")
        return
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, item) for item in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            fut.result()                                   # re-raise errors from the worker
            if k % log_every == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}")


def run_headlines(records: list[dict], backend, store: JsonlStore, workers: int = 1, log_every: int = 100) -> None:
    """One headline per human article (same model and prompt for every language)."""
    import threading
    lock = threading.Lock()
    todo = [r for r in records if r["id"] not in store.done]
    print(f"headlines: {len(records) - len(todo)} already done, {len(todo)} to do")

    def work(r):
        prompt = headline_prompt(r["text"], r["language"])
        seed = stable_seed(r["id"], "headline")
        res = backend.chat(prompt, seed=seed, **HEADLINE_PARAMS)
        row = {"id": r["id"], "language": r["language"], "headline": clean_headline(res["text"]),
               "headline_raw": res["text"], "model": res["model"], "params": HEADLINE_PARAMS,
               "seed": seed, "finish_reason": res["finish_reason"], "created": _now()}
        with lock:
            store.add(row)

    _run(todo, work, workers, log_every)


def run_articles(records: list[dict], headlines: dict[str, dict], backend, store: JsonlStore,
                 generator: str, params: dict | None = None, workers: int = 1, attempt: int = 0,
                 only_ids: set | None = None, log_every: int = 50) -> None:
    """Generate one article per record assigned to ``generator``.

    params   : overrides ARTICLE_PARAMS (used in pilots that compare sampling settings).
    attempt  : 0 for the first generation. To regenerate rejected texts, pass their ids in
               ``only_ids`` with attempt = 1, 2, ...; each attempt uses a different seed and the
               newest row replaces the older one when the file is read.
    """
    import threading
    lock = threading.Lock()
    params = dict(params or ARTICLE_PARAMS)
    used = {**params, "top_k": getattr(backend, "top_k", None)}
    mine = [r for r in records if r["generator"] == generator]
    if only_ids is not None:
        todo = [r for r in mine if r["id"] in only_ids and store.done.get(r["id"], {}).get("attempt", -1) < attempt]
    else:
        todo = [r for r in mine if r["id"] not in store.done]
    print(f"{generator} (attempt {attempt}): {len(todo)} to do")

    def work(r):
        headline = headlines[r["id"]]["headline"]
        prompt = article_prompt(headline, r["language"])
        seed = stable_seed(r["id"], generator if attempt == 0 else f"{generator}#{attempt}")
        res = backend.chat(prompt, seed=seed, **params)
        row = {"id": r["id"], "language": r["language"], "generator": generator, "model": res["model"],
               "headline": headline, "prompt": prompt, "params": used, "seed": seed, "attempt": attempt,
               "text_raw": res["text"], "finish_reason": res["finish_reason"],
               "tokens_out": res.get("tokens_out"), "created": _now()}
        with lock:
            store.add(row)

    _run(todo, work, workers, log_every)

"""Builds src/official_reference.py from the official repositories (read as text, never imported).

Usage: python3 -I build_official_reference.py <Binoculars repo> <fast-detect-gpt repo> <output file>
The function bodies are copied character by character with ast.get_source_segment, so the
file holds the official code, not a re-typed version.
"""
import ast, hashlib, subprocess, sys, textwrap

bino_repo, fd_repo, out_path = sys.argv[1:4]

def commit(repo):
    return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

def segment(path, name):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise SystemExit(f"{name} not found in {path}")

def assign(path, name):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.get_source_segment(src, node)
    raise SystemExit(f"{name} not found in {path}")

bino_metrics = f"{bino_repo}/binoculars/metrics.py"
fd_main = f"{fd_repo}/scripts/fast_detect_gpt.py"
fd_infer = f"{fd_repo}/scripts/local_infer.py"

parts = {
    "ce_loss_fn": assign(bino_metrics, "ce_loss_fn"),
    "softmax_fn": assign(bino_metrics, "softmax_fn"),
    "perplexity": segment(bino_metrics, "perplexity"),
    "entropy": segment(bino_metrics, "entropy"),
    "get_sampling_discrepancy_analytic": segment(fd_main, "get_sampling_discrepancy_analytic"),
    "compute_prob_norm": segment(fd_infer, "compute_prob_norm"),
}
hashes = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in parts.items()
          if k in ("perplexity", "entropy", "get_sampling_discrepancy_analytic", "compute_prob_norm")}

bino_licence = open(f"{bino_repo}/LICENSE.md", encoding="utf-8").read().rstrip()
fd_licence = open(f"{fd_repo}/LICENSE", encoding="utf-8").read().rstrip()

def as_comment(text):
    return "\n".join(("# " + line).rstrip() for line in text.splitlines())

header = f'''"""Official reference functions, copied unchanged, for checking detectors.py against them.

Nothing in this file was written for the thesis. The four functions below are copied
character by character from the official repositories of the two detectors, at the commits
named here. They are used for two things only:
  1. the unit tests and the check cells of notebook 05 compare the scores of detectors.py
     with what the official functions give on the same model outputs;
  2. notebook 05 stores, next to every Binoculars score, the value that the official
     functions give for the first 512 tokens.

Sources
  Binoculars       https://github.com/ahans30/Binoculars
                   commit {commit(bino_repo)}
                   file binoculars/metrics.py: ce_loss_fn, softmax_fn, perplexity, entropy
  Fast-DetectGPT   https://github.com/baoguangsheng/fast-detect-gpt
                   commit {commit(fd_repo)}
                   file scripts/fast_detect_gpt.py: get_sampling_discrepancy_analytic
                   file scripts/local_infer.py: compute_prob_norm

Both licences are reproduced in full below, as they require.
"""
# =====================================================================================
# Licence of Binoculars (applies to ce_loss_fn, softmax_fn, perplexity, entropy)
# =====================================================================================
{as_comment(bino_licence)}
#
# =====================================================================================
# Licence of Fast-DetectGPT (applies to get_sampling_discrepancy_analytic, compute_prob_norm)
# =====================================================================================
{as_comment(fd_licence)}
#
import numpy as np
import torch
import transformers
from scipy.stats import norm

BINOCULARS_COMMIT = "{commit(bino_repo)}"
FAST_DETECT_GPT_COMMIT = "{commit(fd_repo)}"

# SHA-256 of the source text of each copied function, taken when this file was built.
# tests/test_detectors.py recomputes them, so an edit to a copied function is noticed.
OFFICIAL_SOURCE_SHA256 = {{
'''
for k, v in hashes.items():
    header += f'    "{k}": "{v}",\n'
header += "}\n"

body = f'''

# -------------------------------------------------------------------------------------
# Binoculars, binoculars/metrics.py (unchanged)
# -------------------------------------------------------------------------------------
{parts["ce_loss_fn"]}
{parts["softmax_fn"]}


{parts["perplexity"]}


{parts["entropy"]}


# -------------------------------------------------------------------------------------
# Fast-DetectGPT, scripts/fast_detect_gpt.py (unchanged)
# -------------------------------------------------------------------------------------
{parts["get_sampling_discrepancy_analytic"]}


# -------------------------------------------------------------------------------------
# Fast-DetectGPT, scripts/local_infer.py (unchanged)
# -------------------------------------------------------------------------------------
# Considering balanced classification that p(D0) equals to p(D1), we have
#   p(D1|x) = p(x|D1) / (p(x|D1) + p(x|D0))
{parts["compute_prob_norm"]}
'''
open(out_path, "w", encoding="utf-8").write(header + body)
print("written", out_path)
for k, v in hashes.items():
    print(f"  {k}: {v[:16]}…")

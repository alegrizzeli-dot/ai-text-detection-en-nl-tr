"""Dry run of notebook 03b (the Dutch run) without the NOS file, without keys and without a GPU.

Usage: python3 dry_run_notebook_03b.py <package folder> <scratch folder> <mode> [<delivered code zip>]
mode: upload | drive | resume | resume_qc | wrong_nos | wrong_rows | no_code | old_code | mixed_run
      | break_off | real_path | real_path_stops

The delivered notebook is executed as it is. Only the settings cell gets extra lines at its end
(small numbers, the stand-in NOS file, the stand-in generators), the way a user would edit that cell.
The stand-ins are in tests/make_nos_standins.py; every text in a dry run is invented.

real_path and real_path_stops leave STANDIN_BACKENDS at False, so the notebook takes the branches of a real
run: the GPU check, the secrets, the test request to OpenAI, the access check for Llama, generate.OpenAIChat,
generate.LlamaLocal and the download at the end. The modules those branches import (google.colab, openai,
huggingface_hub, torch, transformers) are replaced by small doubles written by this tool, which answer with
the same invented texts. No key, no network and no GPU are involved.
"""
import json
import os
import re
import shutil
import sys
import zipfile

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

pkg, scratch, mode = sys.argv[1:4]
delivered_zip = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, os.path.join(pkg, "src"))
sys.path.insert(0, os.path.join(pkg, "tests"))
from make_nos_standins import make_nos_csv  # noqa: E402

N_SAMPLE, N_RESERVE, N_RESERVE_GEN = 40, 10, 6
LAST_CELL_TEXT = ""                      # what the last code cell of the latest run printed
shutil.rmtree(scratch, ignore_errors=True)
content = os.path.join(scratch, "content")
os.makedirs(content)
nos = make_nos_csv(os.path.join(scratch, "source", "nos-news.csv"), n_rows=1600, seed=7)
other_nos = make_nos_csv(os.path.join(scratch, "source_other", "nos-news.csv"), n_rows=300, seed=8)


def make_code_zip(path, without=(), appended=None):
    """The code package as a zip. without: files left out; appended: {file: text added at its end} (for a planted fault)."""
    appended = appended or {}
    if delivered_zip and not without and not appended:
        shutil.copy(delivered_zip, path)
        return
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("src", "tests", "notebooks", "tools"):
            for name in sorted(os.listdir(os.path.join(pkg, folder))):
                full, inside = os.path.join(pkg, folder, name), f"{folder}/{name}"
                if os.path.isfile(full) and inside not in without:
                    if inside in appended:
                        z.writestr(inside, open(full, encoding="utf-8").read() + appended[inside])
                    else:
                        z.write(full, inside)
        for name in ("VERSION", "README.md", "requirements.txt"):
            if os.path.exists(os.path.join(pkg, name)):
                z.write(os.path.join(pkg, name), name)


DOUBLES = {
    "google/__init__.py": "",
    "google/colab/__init__.py": "",
    "google/colab/userdata.py": """
def get(name):
    return 'stand-in-value-for-' + name.lower()          # not a key: the doubles accept only this text
""",
    "google/colab/files.py": """
import os
def download(path):
    print('double: the browser is offered', os.path.basename(path), 'of', os.path.getsize(path), 'bytes')
""",
    "openai.py": """
import os, sys, types
sys.path.insert(0, os.environ['DOUBLE_TESTS_DIR'])
from make_nos_standins import StandInChat

class AuthenticationError(Exception):
    pass

class _Completions:
    def __init__(self):
        self._standin = StandInChat('openai')
    def create(self, model, messages, max_tokens, temperature=1.0, top_p=1.0, seed=0):
        if os.environ.get('DOUBLE_OPENAI_FAILS'):
            raise AuthenticationError('double: the key is refused')
        res = self._standin.chat(messages[0]['content'], temperature, top_p, max_tokens, seed)
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content=res['text']), finish_reason=res['finish_reason'])
        usage = types.SimpleNamespace(prompt_tokens=res['tokens_in'], completion_tokens=res['tokens_out'])
        return types.SimpleNamespace(model=model, choices=[choice], usage=usage)

class OpenAI:
    def __init__(self, api_key=None, max_retries=2):
        assert api_key == 'stand-in-value-for-openai_api_key', 'the notebook passed something else than the secret'
        self.chat = types.SimpleNamespace(completions=_Completions())
""",
    "huggingface_hub.py": """
import os
def hf_hub_download(repo_id, filename, token=None):
    assert token == 'stand-in-value-for-hf_token', 'the notebook passed something else than the secret'
    if os.environ.get('DOUBLE_HF_FAILS'):
        raise PermissionError('double: no access to ' + repo_id)
    return '/nowhere/' + filename
""",
    "torch.py": """
import contextlib, os, types
bfloat16 = 'bfloat16'
last_seed = None
def manual_seed(seed):
    global last_seed
    last_seed = seed
@contextlib.contextmanager
def inference_mode():
    yield
cuda = types.SimpleNamespace(
    is_available=lambda: not os.environ.get('DOUBLE_NO_GPU'),
    get_device_name=lambda i: 'Stand-in GPU',
    get_device_properties=lambda i: types.SimpleNamespace(total_memory=float(os.environ.get('DOUBLE_GPU_GB', '40')) * 1e9),
    manual_seed_all=lambda seed: None)
""",
    "transformers.py": """
# Doubles of the tokenizer and the model, with only what generate.LlamaLocal uses.
import os, sys, types
import torch
sys.path.insert(0, os.environ['DOUBLE_TESTS_DIR'])
from make_nos_standins import StandInChat
EOS, EOT, FILL = 8, 7, 9
TEXTS = {}

class _Ids:                                   # stands for a tensor of token ids of shape (1, n)
    def __init__(self, tokens):
        self.tokens, self.shape = list(tokens), (1, len(tokens))
    def __getitem__(self, key):               # out[0, n:]
        row, part = key
        assert row == 0
        return self.tokens[part]

class _Encoding(dict):
    def to(self, device):
        return self

class AutoTokenizer:
    eos_token_id = EOS
    @classmethod
    def from_pretrained(cls, model, token=None):
        assert token == 'stand-in-value-for-hf_token'
        return cls()
    def convert_tokens_to_ids(self, token):
        return EOT
    def apply_chat_template(self, messages, add_generation_prompt, return_tensors, return_dict):
        assert add_generation_prompt and return_dict and return_tensors == 'pt'
        return _Encoding(input_ids=_Ids([1, 2, 3]), prompt=messages[0]['content'])
    def decode(self, tokens, skip_special_tokens):
        return TEXTS[tokens[0]]

class _Model:
    device = 'cpu'
    def __init__(self):
        self.generation_config = types.SimpleNamespace(max_length=20)
        self._standin = StandInChat('llama')
    def eval(self):
        return self
    def generate(self, input_ids, prompt, max_new_tokens, eos_token_id, pad_token_id, do_sample,
                 temperature=None, top_p=None, top_k=None):
        assert do_sample and top_k == 50 and EOT in eos_token_id and pad_token_id == EOS
        res = self._standin.chat(prompt, temperature, top_p, max_new_tokens, torch.last_seed)
        key = 100 + len(TEXTS)
        TEXTS[key] = res['text']
        new = [key] + [FILL] * (res['tokens_out'] - 2) + [EOT if res['finish_reason'] == 'stop' else FILL]
        return _Ids(input_ids.tokens + new)

class AutoModelForCausalLM:
    @classmethod
    def from_pretrained(cls, model, token=None, torch_dtype=None, device_map=None):
        assert token == 'stand-in-value-for-hf_token' and torch_dtype == 'bfloat16' and device_map == {'': 0}
        return _Model()
""",
}
DOUBLE_SWITCHES = ("DOUBLE_NO_GPU", "DOUBLE_GPU_GB", "DOUBLE_OPENAI_FAILS", "DOUBLE_HF_FAILS")
BASE_PYTHONPATH = os.environ.get("PYTHONPATH", "")


def write_doubles(folder):
    for name, source in DOUBLES.items():
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(source.lstrip("\n"))
    return folder


def run(content_dir, extra=(), label="", doubles=None, switches=None, then_last_cell=False):
    """doubles: folder with the doubles of the outside modules; then the notebook runs with STANDIN_BACKENDS = False.
    then_last_cell: after the cell that fails, the last cell is run on its own, as the notebook tells the user to."""
    overrides = [f"WORK_DIR = {content_dir!r}",
                 f"N_SAMPLE, N_RESERVE, N_RESERVE_GEN = {N_SAMPLE}, {N_RESERVE}, {N_RESERVE_GEN}",
                 f"NOS_FILE_URL = {'file://' + nos['path']!r}", f"NOS_FILE_SHA256 = {nos['sha256']!r}",
                 f"NOS_FILE_ROWS = {nos['rows']}", *([] if doubles else ["STANDIN_BACKENDS = True"]), *extra]
    for name in DOUBLE_SWITCHES:
        os.environ.pop(name, None)
    os.environ["PYTHONPATH"] = (doubles + os.pathsep + BASE_PYTHONPATH) if doubles else BASE_PYTHONPATH
    if doubles:
        os.environ["DOUBLE_TESTS_DIR"] = os.path.join(pkg, "tests")
        os.environ.update(switches or {})
    nb = nbformat.read(os.path.join(pkg, "notebooks", "03b_dutch_nos_generation.ipynb"), as_version=4)
    settings = [c for c in nb.cells if "settings" in c.metadata.get("tags", [])]
    assert len(settings) == 1
    settings[0].source += "\n\n# --- added for the dry run only ---\n" + "\n".join(overrides)
    client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": scratch}})
    error = None
    if not then_last_cell:
        try:
            client.execute()
        except CellExecutionError as e:
            error = e
    else:
        code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
        with client.setup_kernel():
            for i, cell in code_cells:
                try:
                    client.execute_cell(cell, i)
                except CellExecutionError as e:
                    error = e
                    break
            assert error is not None and i != code_cells[-1][0], "no cell failed before the last one"
            client.execute_cell(code_cells[-1][1], code_cells[-1][0])
    print(f"\n########## {label or mode} ##########")
    global LAST_CELL_TEXT
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        shown = []
        for out in cell.get("outputs", []):
            if out.output_type == "stream" and out.name == "stdout":
                shown.append(out.text.rstrip())
            elif out.output_type == "error":
                shown.append(f"[{out.ename}] {out.evalue}")
        LAST_CELL_TEXT = "\n".join(shown)
        if shown:
            print(f"----- code cell {i} -----")
            print("\n".join(shown))
    print("===== ", "stopped:" if error else "ran to the end", (str(error).strip().splitlines()[-1][:400] if error else ""))
    return error


def check_outputs(out_dir, content_dir, standin=True):
    """What a finished run must have left behind."""
    import dataset as ds
    import generate as gen
    import textprep as tp
    names = ["human_nl.jsonl", "headlines_nl.jsonl", "ai_nl_gpt-4o-mini.jsonl", "ai_nl_llama-3-8b.jsonl",
             "human_selection_report_nl.json", "generation_report_nl.json"]
    assert sorted(os.listdir(out_dir)) == sorted(names), sorted(os.listdir(out_dir))
    human = tp.read_jsonl(f"{out_dir}/human_nl.jsonl")
    assert len(human) == N_SAMPLE + N_RESERVE and all(re.fullmatch(r"nl_nos\d{6}", r["id"]) for r in human)
    todo = [r for r in human if r["role"] == "sample"] + [r for r in human if r["role"] == "reserve"][:N_RESERVE_GEN]
    heads = gen.JsonlStore(f"{out_dir}/headlines_nl.jsonl").done
    assert set(heads) == {r["id"] for r in todo} and all(h["headline"] for h in heads.values())
    rep = json.load(open(f"{out_dir}/generation_report_nl.json", encoding="utf-8"))
    assert rep["finished"] and rep["standin_generators"] is standin and rep["headlines"]["n"] == len(todo)
    regenerated = 0
    for g in ("gpt-4o-mini", "llama-3-8b"):
        store = gen.JsonlStore(f"{out_dir}/ai_nl_{g}.jsonl")
        mine = {r["id"] for r in todo if r["generator"] == g}
        assert set(store.done) == mine and rep["final"][g]["n"] == len(mine) == rep["expected"][g]
        assert all(row["headline"] == heads[i]["headline"] and row["attempt"] in (0, 1, 2) for i, row in store.done.items())
        regenerated += sum(row["attempt"] > 0 for row in store.done.values())
        assert rep["final"][g]["attempts"] == {str(a): sum(r["attempt"] == a for r in store.done.values()) for a in (0, 1, 2)}
    first = {g: rep["first_attempt"][g]["rejected"] for g in ("gpt-4o-mini", "llama-3-8b")}
    assert all(rep["first_attempt"][g]["n"] == rep["expected"][g] for g in first)
    assert sum(first.values()) > 0 and regenerated == sum(first.values()), (first, regenerated)
    assert all(rep["final"][g]["rejected_but_not_yet_generated_three_times"] == 0 for g in first)
    sel = rep["human_selection"]
    assert sel["rows"] == nos["rows"] and sel["nos_file"]["sha256"] == nos["sha256"] and sel["drawn"]["n"] == len(human)
    zips = [n for n in os.listdir(content_dir) if n.startswith("dutch_run_outputs__") and n.endswith(".zip")]
    assert zips, "no outputs zip"
    newest = max(zips, key=lambda n: os.path.getmtime(os.path.join(content_dir, n)))
    with zipfile.ZipFile(os.path.join(content_dir, newest)) as z:
        assert sorted(z.namelist()) == sorted(names)
        assert z.read("human_nl.jsonl") == open(f"{out_dir}/human_nl.jsonl", "rb").read()
    # the build of notebook 04 can read these files: all pairs of the small cells are found
    built = os.path.join(scratch, "build_check")
    shutil.rmtree(built, ignore_errors=True)
    shutil.copytree(out_dir, built)
    report = ds.build_dataset(built, languages=("nl",), pairs_per_cell=N_SAMPLE // 2, version="dryrun")
    print("build check:", json.dumps({k: v for k, v in report.items() if k in ("complete", "n_texts", "pairing")})[:600])
    assert report.get("complete") is True and os.path.exists(f"{built}/dataset_dryrun.jsonl")
    print(f"CHECKS PASSED: {len(human)} human texts, {len(heads)} headlines, first-pass rejects {first}, "
          f"regenerated {regenerated}, zip {newest}")
    return newest


if mode == "upload":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    assert run(content) is None
    check_outputs(os.path.join(content, "dutch_run"), content)
    assert os.path.getsize(os.path.join(content, "nos-news.csv")) == nos["bytes"]          # it was downloaded

elif mode == "drive":
    drive = os.path.join(scratch, "drive", "MyDrive", "thesis")
    os.makedirs(drive)
    make_code_zip(os.path.join(drive, "thesis_code_2026-11-20.zip"))
    shutil.copy(nos["path"], os.path.join(drive, "nos-news.csv"))                       # already there: no download
    assert run(content, extra=["USE_DRIVE = True", f"DRIVE_ROOT = {drive!r}", "NOS_FILE_URL = 'file:///nowhere/nos-news.csv'"]) is None
    check_outputs(os.path.join(drive, "data", "v1_1"), content)
    assert not os.path.exists(os.path.join(content, "nos-news.csv"))

elif mode == "resume":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    assert run(content, label="resume: first run, complete") is None
    first_zip = check_outputs(os.path.join(content, "dutch_run"), content)
    out1 = os.path.join(content, "dutch_run")
    kept_lines = open(f"{out1}/ai_nl_llama-3-8b.jsonl", encoding="utf-8").read().splitlines(keepends=True)[:10]
    # a new session after a break-off in the Llama step: only the code zip and a zip of what existed then
    content2 = os.path.join(scratch, "content2")
    os.makedirs(content2)
    make_code_zip(os.path.join(content2, "thesis_code_2026-11-20.zip"))
    first_gpt = [ln for ln in open(f"{out1}/ai_nl_gpt-4o-mini.jsonl", encoding="utf-8").read().splitlines(keepends=True)
                 if json.loads(ln)["attempt"] == 0]              # the state before the quality check: first attempts only
    with zipfile.ZipFile(os.path.join(content2, "dutch_run_outputs__nl-nos__code2026-11-20__broken.zip"), "w") as z:
        for name in ("human_nl.jsonl", "headlines_nl.jsonl", "human_selection_report_nl.json"):
            z.write(f"{out1}/{name}", name)
        z.writestr("ai_nl_gpt-4o-mini.jsonl", "".join(first_gpt))
        z.writestr("ai_nl_llama-3-8b.jsonl", "".join(kept_lines))
    assert run(content2, label="resume: second run, continues the broken one") is None
    out2 = os.path.join(content2, "dutch_run")
    check_outputs(out2, content2)
    for name in ("human_nl.jsonl", "headlines_nl.jsonl"):
        assert open(f"{out1}/{name}", "rb").read() == open(f"{out2}/{name}", "rb").read(), name       # nothing was made twice
    assert open(f"{out2}/ai_nl_gpt-4o-mini.jsonl", encoding="utf-8").read().startswith("".join(first_gpt))
    assert open(f"{out2}/ai_nl_llama-3-8b.jsonl", encoding="utf-8").read().startswith("".join(kept_lines))
    import generate as gen                                    # the continued run ends with the same texts as the unbroken one
    for g in ("gpt-4o-mini", "llama-3-8b"):
        a, b = gen.JsonlStore(f"{out1}/ai_nl_{g}.jsonl").done, gen.JsonlStore(f"{out2}/ai_nl_{g}.jsonl").done
        assert {i: (r["attempt"], r["seed"], r["text_raw"]) for i, r in a.items()} == {i: (r["attempt"], r["seed"], r["text_raw"]) for i, r in b.items()}, g
    r1 = json.load(open(f"{out1}/generation_report_nl.json")); r2 = json.load(open(f"{out2}/generation_report_nl.json"))
    assert r1["first_attempt"] == r2["first_attempt"] and r1["final"] == r2["final"]
    print("RESUME CHECKS PASSED: headlines and the kept Llama rows were reused, the rest was generated")

elif mode == "resume_qc":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    assert run(content, label="resume_qc: first run, complete") is None
    check_outputs(os.path.join(content, "dutch_run"), content)
    out1 = os.path.join(content, "dutch_run")
    # a new session after a break-off in the regeneration: GPT-4o-mini has its second attempts, Llama only one of them
    content2 = os.path.join(scratch, "content2")
    os.makedirs(content2)
    make_code_zip(os.path.join(content2, "thesis_code_2026-11-20.zip"))
    lines = {g: [(json.loads(ln)["attempt"], ln) for ln in open(f"{out1}/ai_nl_{g}.jsonl", encoding="utf-8").read().splitlines(keepends=True)]
             for g in ("gpt-4o-mini", "llama-3-8b")}
    kept = {"gpt-4o-mini": [ln for a, ln in lines["gpt-4o-mini"] if a <= 1],
            "llama-3-8b": [ln for a, ln in lines["llama-3-8b"] if a == 0] + [ln for a, ln in lines["llama-3-8b"] if a == 1][:1]}
    assert any(a == 2 for a, _ in lines["gpt-4o-mini"]) and sum(a == 1 for a, _ in lines["llama-3-8b"]) > 1
    with zipfile.ZipFile(os.path.join(content2, "dutch_run_outputs__nl-nos__code2026-11-20__broken.zip"), "w") as z:
        for name in ("human_nl.jsonl", "headlines_nl.jsonl", "human_selection_report_nl.json"):
            z.write(f"{out1}/{name}", name)
        for g in kept:
            z.writestr(f"ai_nl_{g}.jsonl", "".join(kept[g]))
    assert run(content2, label="resume_qc: second run, continues the regeneration") is None
    out2 = os.path.join(content2, "dutch_run")
    check_outputs(out2, content2)
    import generate as gen
    for g in kept:
        assert open(f"{out2}/ai_nl_{g}.jsonl", encoding="utf-8").read().startswith("".join(kept[g])), g      # nothing made twice
        a, b = gen.JsonlStore(f"{out1}/ai_nl_{g}.jsonl").done, gen.JsonlStore(f"{out2}/ai_nl_{g}.jsonl").done
        assert {i: (r["attempt"], r["seed"], r["text_raw"]) for i, r in a.items()} == {i: (r["attempt"], r["seed"], r["text_raw"]) for i, r in b.items()}, g
        n1 = sum(1 for _ in open(f"{out1}/ai_nl_{g}.jsonl", encoding="utf-8")); n2 = sum(1 for _ in open(f"{out2}/ai_nl_{g}.jsonl", encoding="utf-8"))
        assert n1 == n2, (g, n1, n2)                                                                       # no attempt was repeated
    r1 = json.load(open(f"{out1}/generation_report_nl.json")); r2 = json.load(open(f"{out2}/generation_report_nl.json"))
    assert r1["first_attempt"] == r2["first_attempt"] and r1["final"] == r2["final"]
    print("RESUME CHECKS PASSED: a run broken off during the regeneration ends with the same texts, and no attempt is made twice")

elif mode == "break_off":
    # 1. a session that breaks off in the Llama step after 9 texts; the user then runs the last cell on its own
    fault = """

_whole_chat = StandInChat.chat
def _chat_that_breaks_off(self, prompt, temperature, top_p, max_tokens, seed):
    if self.flavour == "llama" and self.calls >= 9:
        raise RuntimeError("stand-in: the session broke off")
    return _whole_chat(self, prompt, temperature, top_p, max_tokens, seed)
StandInChat.chat = _chat_that_breaks_off
"""
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"), appended={"tests/make_nos_standins.py": fault})
    error = run(content, label="break_off: the Llama step breaks off, then the last cell alone", then_last_cell=True)
    assert "the session broke off" in str(error)
    assert "NOT FINISHED" in LAST_CELL_TEXT and "do not send it yet" in LAST_CELL_TEXT and "ONE file to send" not in LAST_CELL_TEXT
    out1 = os.path.join(content, "dutch_run")
    rep1 = json.load(open(f"{out1}/generation_report_nl.json", encoding="utf-8"))
    assert rep1["finished"] is False and rep1["final"]["llama-3-8b"]["n"] == 9 and rep1["final"]["gpt-4o-mini"]["n"] == rep1["expected"]["gpt-4o-mini"]
    saved = [n for n in os.listdir(content) if n.startswith("dutch_run_outputs__")]
    assert len(saved) == 1
    with zipfile.ZipFile(os.path.join(content, saved[0])) as z:
        assert len(z.read("ai_nl_llama-3-8b.jsonl").decode("utf-8").splitlines()) == 9
    # 2. a new session with the sound code package and the saved zip
    content2 = os.path.join(scratch, "content2")
    os.makedirs(content2)
    make_code_zip(os.path.join(content2, "thesis_code_2026-11-20.zip"))
    shutil.copy(os.path.join(content, saved[0]), content2)
    assert run(content2, label="break_off: a new session continues from the saved zip") is None
    assert "DONE." in LAST_CELL_TEXT and "ONE file to send to the chat" in LAST_CELL_TEXT and "NOT FINISHED" not in LAST_CELL_TEXT
    out2 = os.path.join(content2, "dutch_run")
    check_outputs(out2, content2)
    # 3. a run that never broke off, for comparison
    content3 = os.path.join(scratch, "content3")
    os.makedirs(content3)
    make_code_zip(os.path.join(content3, "thesis_code_2026-11-20.zip"))
    assert run(content3, label="break_off: a run without a break-off, for comparison") is None
    out3 = os.path.join(content3, "dutch_run")
    import generate as gen
    for name in ("human_nl.jsonl",):
        assert open(f"{out2}/{name}", "rb").read() == open(f"{out3}/{name}", "rb").read()
    assert {i: h["headline"] for i, h in gen.JsonlStore(f"{out2}/headlines_nl.jsonl").done.items()} == \
           {i: h["headline"] for i, h in gen.JsonlStore(f"{out3}/headlines_nl.jsonl").done.items()}
    for g in ("gpt-4o-mini", "llama-3-8b"):
        a, b = gen.JsonlStore(f"{out2}/ai_nl_{g}.jsonl").done, gen.JsonlStore(f"{out3}/ai_nl_{g}.jsonl").done
        assert {i: (r["attempt"], r["seed"], r["text_raw"]) for i, r in a.items()} == {i: (r["attempt"], r["seed"], r["text_raw"]) for i, r in b.items()}, g
    r2 = json.load(open(f"{out2}/generation_report_nl.json")); r3 = json.load(open(f"{out3}/generation_report_nl.json"))
    assert r2["first_attempt"] == r3["first_attempt"] and r2["final"] == r3["final"]
    print("BREAK-OFF CHECKS PASSED: the last cell saved the unfinished run, and the continued run ends with the texts of a run that never broke off")

elif mode == "real_path":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    doubles = write_doubles(os.path.join(scratch, "doubles"))
    assert run(content, doubles=doubles) is None
    out = os.path.join(content, "dutch_run")
    check_outputs(out, content, standin=False)
    rep = json.load(open(f"{out}/generation_report_nl.json", encoding="utf-8"))
    import generate as gen
    assert rep["gpu"] == "Stand-in GPU" and rep["final"]["gpt-4o-mini"]["models_named_in_the_answers"] == [gen.OPENAI_MODEL]
    assert rep["final"]["llama-3-8b"]["models_named_in_the_answers"] == [gen.LLAMA_MODEL]
    rows = gen.JsonlStore(f"{out}/ai_nl_llama-3-8b.jsonl").rows()
    assert all(r["params"]["top_k"] == gen.LLAMA_TOP_K and r["params"]["temperature"] == 1.0 and r["params"]["top_p"] == 0.95
               and r["params"]["max_tokens"] == 512 for r in rows)
    everything = "".join(open(os.path.join(out, n), encoding="utf-8").read() for n in os.listdir(out))
    assert "stand-in-value" not in everything, "a secret reached an output file"
    print("CHECKS PASSED: the branches of a real run work from the first check to the download, and no secret is in any output file")

elif mode == "real_path_stops":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    doubles = write_doubles(os.path.join(scratch, "doubles"))
    cases = [({"DOUBLE_NO_GPU": "1"}, "No GPU in this session"),
             ({"DOUBLE_GPU_GB": "15.8"}, "is too small: Llama-3-8B fills about 16 GB"),
             ({"DOUBLE_OPENAI_FAILS": "1"}, "The OpenAI key does not work"),
             ({"DOUBLE_HF_FAILS": "1"}, "The Hugging Face token cannot read")]
    for switches, expected in cases:
        error = run(content, doubles=doubles, switches=switches, label=f"real_path_stops: {switches}")
        assert error is not None and "STOP. " in str(error) and expected in str(error), (switches, str(error)[-300:])
        assert os.listdir(os.path.join(content, "dutch_run")) == [], "something was written before the stop"
        assert not os.path.exists(os.path.join(content, "nos-news.csv")), "the NOS file was fetched before the stop"
    print(f"CHECKS PASSED: {len(cases)} missing things each stop the run with one instruction, before anything is fetched or generated")

elif mode == "wrong_nos":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    shutil.copy(other_nos["path"], os.path.join(content, "nos-news.csv"))               # another file under the same name
    error = run(content)
    assert error is not None and "not the NOS file that was examined" in str(error) and "Delete nos-news.csv" in str(error)
    assert not os.path.exists(os.path.join(content, "dutch_run", "human_nl.jsonl"))
    print("CHECKS PASSED: a wrong NOS file stops the run before anything is selected or generated")

elif mode == "wrong_rows":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    error = run(content, extra=[f"NOS_FILE_ROWS = {nos['rows'] + 1}"])       # the right file, read as another number of rows
    assert error is not None and f"read as {nos['rows']:,} articles instead of {nos['rows'] + 1:,}" in str(error)
    assert not os.path.exists(os.path.join(content, "dutch_run", "human_nl.jsonl"))
    print("CHECKS PASSED: a file read as another number of articles stops the run before anything is selected")

elif mode == "no_code":
    error = run(content)
    assert error is not None and "The code package is missing" in str(error)
    print("CHECKS PASSED: without the code package the run stops with one instruction")

elif mode == "old_code":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-17b.zip"), without=("src/nos_source.py",))
    error = run(content)
    assert error is not None and "The code package is missing" in str(error)
    print("CHECKS PASSED: an older code package is not taken for the new one")

elif mode == "mixed_run":
    make_code_zip(os.path.join(content, "thesis_code_2026-11-20.zip"))
    import nos_source as ns
    import textprep as tp
    rows, _ = ns.read_nos(nos["path"], expected_sha256=nos["sha256"])
    other_records, _ = ns.select_dutch_human(rows, n=N_SAMPLE, n_reserve=N_RESERVE, seed=99)
    os.makedirs(os.path.join(content, "dutch_run"))
    tp.write_jsonl(os.path.join(content, "dutch_run", "human_nl.jsonl"), other_records)
    error = run(content)
    assert error is not None and "belongs to another selection" in str(error)
    assert not os.path.exists(os.path.join(content, "dutch_run", "headlines_nl.jsonl"))
    print("CHECKS PASSED: files of another selection stop the run before any headline is made")

else:
    raise SystemExit("unknown mode")

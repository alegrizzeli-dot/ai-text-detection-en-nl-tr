# Versions, as the runs recorded them

Copied by script from the report files in `results/`; nothing is typed in. The thesis lists them in Appendix D.

## Generation of the Dutch texts (20 Nov 2026), from `generation_report_nl.json`

```json
{
 "versions": {
  "python": "3.13.16",
  "openai": "2.54.0",
  "transformers": "5.22.1",
  "torch": "2.14.1+cu130",
  "tokenizers": "0.23.3",
  "accelerate": "1.15.0",
  "huggingface_hub": "1.33.0",
  "lingua": "2.2.0",
  "pandas": "2.2.3",
  "numpy": "2.4.6"
 },
 "models": {
  "openai": "gpt-4o-mini-2024-07-18",
  "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
  "llama_snapshots": [
   "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
  ]
 },
 "gpu": "NVIDIA A100-SXM4-40GB"
}
```

## Generation of the Turkish texts (21 Nov 2026), from `dataset_report_v1_2.json`, key `turkish_run`

```json
{
 "versions": {
  "python": "3.13.16",
  "openai": "2.54.0",
  "transformers": "5.22.1",
  "torch": "2.14.1+cu130",
  "tokenizers": "0.23.3",
  "accelerate": "1.15.0",
  "huggingface_hub": "1.33.0",
  "lingua": "2.2.0",
  "pandas": "2.2.3",
  "numpy": "2.4.6"
 },
 "models": {
  "openai": "gpt-4o-mini-2024-07-18",
  "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
  "llama_snapshots": [
   "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
  ]
 },
 "gpu": "NVIDIA A100-SXM4-40GB"
}
```

## Generation of the English texts (14 and 15 Nov 2026)

The report of this run recorded no versions.

## Building the dataset (21 Nov 2026), from `dataset_report_v1_2.json`

```json
{
 "code_version": "2026-11-20",
 "options_version": "2026-11-21b",
 "dataset_version": "v1.2",
 "code": {
  "zip": "thesis_code_2026-11-21b.zip",
  "sha256": "1b0a7bf741148d8d647a86ef27eb71205093ef440c30b45699655e8b3c782259",
  "package_version": "2026-11-21b",
  "dataset_code_version": "2026-11-20",
  "options_version": "2026-11-21b",
  "nos_source_version": "2026-11-20",
  "tr_source_version": "2026-11-21",
  "cue_scan_version": "2026-11-20"
 },
 "dutch_selection_module_version": "2026-11-20",
 "versions": {
  "python": "3.13.18",
  "lingua": "2.2.0",
  "transformers": "5.22.1",
  "tokenizers": "0.23.3"
 }
}
```

## Detector run (21 Nov 2026), from the detector run report

```json
{
 "environment": {
  "python": "3.13.16",
  "platform": "Linux-6.6.159+-x86_64-with-glibc2.39",
  "numpy": "2.4.6",
  "torch": "2.14.1+cu130",
  "transformers": "5.22.1",
  "tokenizers": "0.23.3",
  "accelerate": "1.15.0",
  "safetensors": "0.8.0",
  "huggingface_hub": "1.33.0",
  "scipy": "1.16.3",
  "cuda_available": true,
  "gpu": "NVIDIA A100-SXM4-80GB",
  "gpu_memory_gb": 85.1,
  "cuda": "13.0"
 },
 "models": {
  "revisions_used": {
   "tiiuae/falcon-7b": "ec89142b67d748a1865ea4451372db8313ada0d8",
   "tiiuae/falcon-7b-instruct": "8782b5c5d8c9290412416618f36a133653e85285"
  },
  "how_the_version_is_known": {
   "tiiuae/falcon-7b": "asked for by its commit id; that version lies in the download folder",
   "tiiuae/falcon-7b-instruct": "asked for by its commit id; that version lies in the download folder"
  },
  "files_and_bytes": {
   "tiiuae/falcon-7b": {
    "config.json": 1048,
    "generation_config.json": 117,
    "model-00001-of-00002.safetensors": 9950994832,
    "model-00002-of-00002.safetensors": 4483408144,
    "model.safetensors.index.json": 17719,
    "special_tokens_map.json": 281,
    "tokenizer.json": 2734130,
    "tokenizer_config.json": 287
   },
   "tiiuae/falcon-7b-instruct": {
    "config.json": 1048,
    "generation_config.json": 117,
    "model-00001-of-00002.safetensors": 9950994832,
    "model-00002-of-00002.safetensors": 4483408144,
    "model.safetensors.index.json": 17719,
    "special_tokens_map.json": 281,
    "tokenizer.json": 2734130,
    "tokenizer_config.json": 1132
   }
  },
  "versions_in_the_download_folder": {
   "tiiuae/falcon-7b": [
    "ec89142b67d748a1865ea4451372db8313ada0d8"
   ],
   "tiiuae/falcon-7b-instruct": [
    "8782b5c5d8c9290412416618f36a133653e85285"
   ]
  },
  "seconds_to_load": 106.4,
  "run_key": "43979239ed41"
 }
}
```

## Evaluation (21 Nov 2026), from `results__v1_2__test__20261121-1531.json`

```json
{
 "python": "3.13.18",
 "numpy": "2.4.6",
 "pandas": "2.2.3",
 "scikit-learn": "1.6.1",
 "scipy": "1.16.3"
}
```

## Figures

Drawn with Matplotlib 3.11.2 under Python 3.13.18 by `thesis_scripts/make_thesis_figures.py` and `make_methods_figure.py`.

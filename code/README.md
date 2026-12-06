# Thesis code: AI-generated text detection across English, Dutch and Turkish

| Path | Purpose |
|---|---|
| `src/textprep.py` | Normalisation shared by human and AI texts; repairs of source formatting (link notes, missing spaces); filtering and sampling of human articles |
| `src/generate.py` | Headline derivation and article generation (OpenAI API, local Llama 3); resumable JSONL storage |
| `src/quality.py` | Checks on generated texts (language, length, refusals, repetition) |
| `src/nos_source.py` | Dutch human texts for dataset v1.1: reads the NOS news file (accepted only by its SHA-256), leaves out articles that are not plain article text, and hands the rest to `textprep.select_human` |
| `src/tr_source.py` | **Proposed on 21 Nov 2026** for dataset v1.2: Turkish human texts from the test and validation parts of trnews-64, with leave-out rules for opinion columns and leftovers of the source; the same rules as a check on generated texts and on final texts |
| `src/dataset.py` | Dataset building: repairs of source formatting (both classes), human–AI pairs, reserve replacement, pair-wise length matching (100–250 words), 40/20/40 split grouped by pair, descriptive statistics |
| `src/cue_scan.py` | Scan of a built dataset for surface differences between human and AI texts (characters, starts and ends, leftovers of markup and web pages, shared sentences, and how well single simple numbers separate the classes); its result holds numbers, character codes and token shapes, no word of a text |
| `src/detectors.py` | Detector scores: Binoculars and Fast-DetectGPT from one pass of Falcon-7B and Falcon-7B-Instruct per text; three values per token are stored, so the score of any window can be recomputed on a CPU |
| `src/official_reference.py` | **Third-party code:** four functions copied unchanged from the official Binoculars and Fast-DetectGPT repositories, with their licences; used only to check `detectors.py` and to store the official Binoculars value |
| `src/evalkit.py` | Evaluation: AUROC, thresholds, error rates, calibration, bootstrap intervals |
| `src/evaluation.py` | The evaluation plan as code (plan confirmed on 21 Nov 2026 at 15:31): thresholds and probability maps fitted on the training part; every result of the plan for the validation or the test part, with intervals from resampling pairs; the check on other divisions of the pairs. The test part is reached only with `open_test=True` |
| `src/stylometry.py` | The stylometric baseline (choice 7 of the evaluation plan, confirmed on 21 Nov 2026): 24 simple measures of a text in five groups, a Random Forest tuned by cross-validation that keeps pairs together, three reduced versions, permutation importance. The function-word lists are copied from the NLTK data collection (source and licence still to be verified) |
| `src/line_check.py` | **An addition made after the test results were seen** (decided on 21 Nov 2026 at 17:07; not part of the evaluation plan): for many other divisions of the pairs, made by the rule of the dataset build, the number of human texts on or above a line set for 5% on the human training texts. It reads scores of human texts only and uses the division rule and the line rule of `src/evaluation.py` |
| `src/demo_shifted_scores.py` | Simulation illustrating shifted score distributions across languages |
| `tests/` | Unit tests (`python -m pytest -q tests`); `tests/make_tiny_models.py` builds small stand-in models and an invented dataset for them; `tests/make_nos_standins.py` builds an invented NOS file and stand-in generators; `tests/make_build_standins.py` builds invented generation files in three languages; `tests/make_eval_standins.py` builds invented texts with a known difference in style and invented detector scores with a known shift between the languages |
| `tools/` | `build_official_reference.py` wrote `src/official_reference.py` from the official repositories; `dry_run_notebook_05.py` and `dry_run_notebook_05b.py` run notebooks 05 and 05b on a CPU with the stand-ins; `dry_run_notebook_03b.py` runs notebook 03b without the NOS file, keys or a GPU; `dry_run_notebook_04b.py` runs notebook 04b on invented data; `dry_run_notebook_04c.py` runs notebook 04c on an invented dataset; `dry_run_notebook_06.py` runs notebook 06 on invented texts and scores |
| `VERSION` | Version of the package as a whole (the file name of the zip carries it too) |
| `notebooks/01_turkish_pilot.ipynb` | Colab: prepare Turkish human texts, derive headlines, generate a 60-text pilot |
| `notebooks/02_turkish_pilot_settings.ipynb` | Colab: compare sampling settings after pilot 1 showed garbled Llama output |
| `notebooks/03_full_generation.ipynb` | Colab: human selection, headlines and AI texts for all three languages, with quality checks and regeneration |
| `notebooks/03b_dutch_nos_generation.ipynb` | Colab (A100 or L4 GPU): the Dutch run for dataset v1.1: selection of NOS articles, headlines, AI texts, quality check and regeneration; one zip of outputs |
| `notebooks/03c_turkish_generation.ipynb` | Colab (A100 or L4 GPU): a new Turkish run for dataset v1.2: selection from trnews-64 with leave-out rules, headlines, AI texts, quality check with the rules of the source, regeneration; one zip of outputs |
| `notebooks/04_build_dataset.ipynb` | Colab (CPU): builds the frozen dataset `dataset_v1.jsonl` and a numbers-only report |
| `notebooks/04b_build_dataset_v1_1.ipynb` | Colab (CPU): rebuilds v1.0 as a check, then builds dataset v1.1 (new Dutch texts; title lines and place openings removed; the Dutch source rules on both classes) under names of its own, with a numbers-only report |
| `notebooks/04d_build_dataset_v1_2.ipynb` | Colab (CPU): rebuilds v1.1 as a check, then builds dataset v1.2 (new Turkish texts drawn with leave-out rules; the same rules on both texts of a Turkish pair) under names of its own, compares English and Dutch with v1.1, and scans the new dataset |
| `notebooks/04c_cue_scan_v1_1.ipynb` | Colab (CPU): scans dataset v1.1 (checked by its SHA-256) for surface differences between the classes; writes a file without any word of a text, and the Turkish part of the dataset as a file of its own |
| `notebooks/05_detector_scores.ipynb` | Colab (A100 GPU): scored every text of dataset v1.0 with both detectors on 17 Nov 2026; writes scores, values per token and a run report, none of them with text. Kept unchanged |
| `notebooks/05b_run_detectors_v1_2.ipynb` | Colab (A100 GPU): the same run for the frozen dataset v1.2 (checked by its SHA-256), with the model files fixed to those of the run of 17 Nov and recorded in the report; the scoring cells and `src/detectors.py` are unchanged |
| `notebooks/06_evaluate_v1_2.ipynb` | Colab (CPU): the results for dataset v1.2 from the scores of the run of 21 Nov (both files checked by their SHA-256): stylometric baseline, fits on the training part, results for the validation part; the test part only with the switch `OPEN_TEST`. The plan was decided on 21 Nov 2026 at 15:31; that date stands in the notebook's settings cell and in every results file |
| `notebooks/07_check_five_percent_line.ipynb` | Colab (CPU, under a minute): the check of `src/line_check.py` on the scores of the run of 21 Nov (checked by its SHA-256), with the evaluation code checked byte for byte against the files that made the results. Named in its first lines and in its results file as an addition made after the test results were seen. Writes counts and rates only |

Data files are not part of this repository. MULTITuDE may not be re-shared; keep it out of version control.

**Versions.** `dataset.CODE_VERSION` names the dataset code: `2026-11-17` built the frozen dataset v1.0;
`2026-11-20` adds three rules that are switched off by default, so that it still builds v1.0 byte for byte, and
builds dataset v1.1 with them switched on (`dataset.RULES_V1_1`). `detectors.DETECTORS_VERSION` names the detector
code. `nos_source.MODULE_VERSION` (`2026-11-20`) names the code that selects the Dutch texts of dataset v1.1, and
`cue_scan.MODULE_VERSION` (`2026-11-20`) the scan for surface differences;
`tr_source.MODULE_VERSION` (`2026-11-21`) names the code that selects the Turkish texts of dataset v1.2, and
`dataset.OPTIONS_VERSION` (`2026-11-21b`) the optional rules of the dataset code that v1.2 uses;
`evaluation.MODULE_VERSION` and `stylometry.MODULE_VERSION` (both `2026-11-21b`; `2026-11-21` in the draft package
`2026-11-21d`) name the evaluation code;
`line_check.MODULE_VERSION` (`2026-11-21`) names the check of the 5% line that was added after the test results. The
package as a whole has its version in the file `VERSION` and in the name of its zip (`thesis_code_<version>.zip`).

## Changes of 16 Nov 2026 (code version `2026-11-16`)

Two defects in the version of 15 Nov affected the texts written by notebook 04. Both are fixed; notebook 04 has
to be run again, and the dataset built on 15 Nov must not be used. Nothing has to be generated again.

1. **Closing quotation marks and brackets were lost.** `textprep.split_sentences` removed the closing quote,
   parenthesis or square bracket that follows a full stop whenever another sentence came after it
   (`"We will not accept this." Officials said` became `"We will not accept this. Officials said`). Length matching
   joins the sentences again, so every text in the dataset could be affected, in both classes. A side effect:
   `was_cut` was true for texts that had only lost a quotation mark, so the shares of cut texts were too high.
   The splitter now removes nothing: joining its sentences gives back the text exactly.
2. **Unfinished last sentences could be cut inside a number or abbreviation.** `textprep.trim_incomplete_tail`
   cut at the last full stop of any kind, so a text could end in `... reached 3.` (from `3.5`) or `... by U.S.`.
   It now goes back to the last real sentence end.

Also new, numbers only, in `dataset_report.json`: `code_version`; `pair_word_gap_human_minus_ai` (which text of a
pair is the longer one, and how many pairs stay more than 20 words apart); per language and writer the share of
texts with a sentence end glued to the next sentence, the share ending without a final mark or on an abbreviation,
the share with an odd number of double quotes, the number of texts not in Unicode NFC form, the share with a leftover
markdown mark (`*`, `#` or a backtick), the share starting with a lower-case letter, and the square brackets
sorted by the shape of their content. Unit tests: 53 (45 before).

**Notebook 04 without Google Drive (added 16 Nov, late evening).** Colab sometimes cannot mount Drive
(`credential propagation was unsuccessful`, a fault in Google's sign-in). With `USE_DRIVE = False` in the first cell
the notebook works from files uploaded to the Colab session: `thesis_code.zip` and a zip of the folder
`thesis/data/v1`. The last cell packs the three result files for download. Nothing in `src/` changes, so the same
input files give the same dataset in both modes (checked on made-up data: identical SHA-256).

## Changes of 17 Nov 2026 (code version `2026-11-17`)

The report of the 16 Nov build showed two leftovers of the source web pages in the human texts of MULTITuDEv3 and in
almost no AI text: a sentence end glued to the next sentence ("... the deal.Officials said ...") in 89% of the English
and 98% of the Dutch human texts, and notes about links in square brackets ("[en - alle links]") in the Dutch human
texts. Both would mark the class in two of the three languages. Two repairs now run on **every text of both classes**
at the start of dataset building (`textprep.repair_formatting`, called from `dataset._try_pair`); the human selection
of notebook 03 is not repeated, so the sample, the headlines and the AI texts stay as they are.

1. **Link notes are removed** (`remove_link_notes`): a square bracket whose content contains the phrase "alle links",
   has the form "link - eng", or is a list of two-letter lower-case language codes ("en, ar", "ja/en"). "links" alone
   is not enough, because it also means "left" in Dutch. `[...]`, `[sic]` and words added inside quotations stay.
2. **Missing spaces are put back** (`insert_missing_spaces`): after a full stop, question mark or exclamation mark
   (plus closing quotation marks or brackets) that is directly followed by a capital letter starting a word, or by an
   opening bracket; and after a comma, semicolon or colon that stands between two letters. A one-letter word or a
   word in capitals counts only after a clear sentence end, so that "Ph.D", "U.S.A" and initials stay as they are.
   Nothing changes where a lower-case letter or a digit follows ("e.g.this", "3.5", "nr.5"), inside web and e-mail
   addresses, or at the semicolon of an HTML entity. A quotation mark between the full stop and the capital letter is
   given to the side that would otherwise hold an odd number of quotation marks; if that does not decide, it closes a
   quotation when one is open at that point and opens one otherwise. Only spaces are added: without its spaces the
   repaired text is identical to the original without its spaces (tested, also on random texts).

Consequences in the dataset files: `was_cut` and `n_words_before` now refer to the repaired text before length
matching; each text row has `n_link_notes_removed` and `n_spaces_inserted`. New in `dataset_report.json`, numbers
only: `rules.repairs`; `formatting_repairs` per language and writer (texts changed, notes removed, spaces inserted by
kind, places left alone); in the description `stuck_forms` (what is still stuck together after the repairs, by
pattern), the shares of texts with `*`, `#` and a backtick counted apart, and the share with the word "link" inside a
bracket. `dataset.build_dataset(..., repairs={...})` can switch each repair off, for a comparison with the unrepaired
texts. Notebook 04: section 4 shows repaired places on the screen; in upload mode `dataset_report.json` is written
next to the zip as a file of its own, and only that file is sent. Unit tests: 61 (53 before).

## Changes of 17 Nov 2026, afternoon (package version `2026-11-17b`: detector scores)

Nothing in the dataset code changed: `src/textprep.py`, `generate.py`, `quality.py`, `dataset.py`, `evalkit.py`,
`demo_shifted_scores.py`, their tests and notebooks 01–04 are the files of package `2026-11-17`, byte for byte.
A rebuild of the dataset gives the frozen file.

New: the detector step (`src/detectors.py`, version `2026-11-17`, and `notebooks/05_detector_scores.ipynb`).

1. **One pass, two detectors.** Both detectors use Falcon-7B (observer / sampling model) and Falcon-7B-Instruct
   (performer / scoring model), the default pair of both official codes, loaded in bfloat16 as in the official
   Binoculars code. For every position of a text three values are kept: the surprise at the real next token, the
   expected surprise, and its variance. Binoculars is the ratio of the first two (averaged); Fast-DetectGPT is their
   difference in units of the standard deviation (summed). Both follow from the same three values.
2. **Three windows from one run.** Each text is read in full (at most 1,024 tokens; the run stops if a text is
   longer). The scores are computed for the first 512 tokens (the official Binoculars window), the whole text (what
   the official Fast-DetectGPT script reads) and the first 100 words. The values per token are saved, so any other
   window can be computed later without a GPU.
3. **Checked against the official code.** `src/official_reference.py` holds the official functions unchanged
   (commits and licences inside). The unit tests compare `detectors.py` with them on made-up model outputs and on
   two small Falcon models with random weights. Notebook 05 compares 36 texts of the training part with the official
   way before the full run (check A), stores the official Binoculars value next to its own for every text (a text of
   more than 512 tokens is read a second time, cut at 512 tokens, for that), and repeats the 36 texts with the models
   in float16, the format of the official Fast-DetectGPT script (check B).
4. **Arithmetic.** The official Binoculars functions compute in the 16-bit format of the model outputs, which makes
   their result coarse. `detectors.py` computes in 32-bit numbers from the same model outputs; the official value is
   the column `binoculars_official_512`.
5. **What the step never does.** It writes no text and no token ids (ids can be turned back into the text), it
   computes no performance number (nothing per class, nothing per part of the split), and it runs no code downloaded
   with a model (`trust_remote_code=False`).

Notebook 05 accepts the dataset only by its SHA-256 (the frozen file) and finds code and data loose or inside any
uploaded zip. Output files, named by run: `detector_scores__<run>.csv`, `detector_token_values__<run>.npz`,
`detector_run_report__<run>.json`. Binoculars: a low score means AI-generated; Fast-DetectGPT: a high score does;
the sign is not flipped in the files.

Unit tests: 100 (61 before, 39 new in `tests/test_detectors.py`). The new tests need `torch`, `transformers` and
`tokenizers`; they run on a CPU in a few seconds. Not covered by any test here: the real Falcon models and tokenizer,
which need a GPU and access to Hugging Face; checks A and B of notebook 05 are the test for them.

## Changes of 20 Nov 2026 (package version `2026-11-20`: Dutch human texts from NOS, for dataset v1.1)

Every file of package `2026-11-17b` except this README and `VERSION` is in this package byte for byte. The selection of
the English and Turkish texts, the dataset code and the detector code are untouched; a rebuild of dataset v1.0 gives
the frozen file.

**Why.** All Dutch human texts of dataset v1.0 come from Global Voices (through MULTITuDEv3), whose Dutch site is a
volunteer translation project, so they are very likely translations; this was not checked text by text. For dataset
v1.1 the Dutch part is made again from news written in Dutch. The English and Turkish inputs stay as they are.

**The source.** Articles of the Dutch public broadcaster NOS (nos.nl), 1 Jan 2010 to 20 Mar 2022, from the Kaggle
dataset "Dutch News Articles" (`maxscheijen/dutch-news-articles`). The code reads a copy on Hugging Face
(`ebrigham/NOS-news`, file `nos-news.csv`: 414,457,874 bytes, 237,861 articles, columns `datetime`, `title`, `content`,
`category`, `url`) and accepts that file only by its SHA-256
(`1e75f482327a4cb48483ccdc679eadfc0e70b3f0f8700132e83221bfc1e016b0`), because the position of an article in the file is
part of its text id (`nl_nos` and six digits). Whether the copy is identical to the Kaggle file has not been compared
yet. The file is not part of this package.

**Texts are left out, not repaired** (`nos_source.leave_out_reason`). An article is left out as a whole when one of
these applies; the first one that applies is counted:

1. the title starts with "Wekdienst", "Video", "In beeld" or "Live" (daily briefings and media items);
2. the text opens with "Door " (a byline) or "Goedemorgen" (a briefing);
3. the text does not end on a full stop, question mark or exclamation mark (closing quotation marks and brackets may
   follow);
4. the text points to the web page ("bekijk", "hieronder", "hierboven", "onderstaand...", "klik...",
   "lees ook / meer / hier / verder", "zie ook / hier");
5. the text holds a web address or an @;
6. a colon is followed by a capitalised word (a label, a list or questions and answers; a quotation after a colon
   starts with a quotation mark and is not affected);
7. a sub-heading candidate: a short capitalised label after a sentence end, followed by a usual first word of a Dutch
   sentence. This rule is rough; it also leaves out plain texts (for example "... zegt hij. Volgens De Telegraaf ...").

Of 2,000 articles of 150-600 words drawn from the file on 20 Nov, 1,610 passed all seven rules. The kept articles then
go through the selection that chose the English texts (`textprep.select_human`, unchanged): 150-600 words, no repeat
of the first 200 characters, no run of four words in capitals, 700 texts and 100 reserves drawn with seed 42, the two
generators assigned in turn. Each record also carries the date, category, address and title of its article; the
later steps ignore these fields.

**Notebook 03b** does for Dutch what notebook 03 did for three languages, with the same prompts and settings: selection,
one headline per text, AI texts for the 700 sample texts and the first 60 reserves (380 per generator), quality check
and at most two regenerations. Differences in handling, none in method: it works from uploaded files by default
(`USE_DRIVE = False`); before anything is generated it checks the code package, the GPU (at least 20 GB), both keys
(one test request of one token to OpenAI, one small file of the Llama model) and the NOS file; every stop is one line
that starts with `STOP` and says what to do; it writes all outputs into one zip
(`dutch_run_outputs__nl-nos__code<version>__<UTC time>.zip`); a run that broke off is continued from that zip, and
every text keeps the seed it would have had. Rejections at the first attempt are counted from the first attempt of
every text (`dataset.first_attempt_rejections`), so a continued run reports the numbers of an unbroken one. Output
files, with the names notebook 04 reads: `human_nl.jsonl`, `headlines_nl.jsonl`, `ai_nl_gpt-4o-mini.jsonl`,
`ai_nl_llama-3-8b.jsonl`; reports with counts only: `human_selection_report_nl.json`, `generation_report_nl.json`
(counts, settings, package versions, GPU, minutes of the Llama step, the commit of the Llama files).

**Dry runs.** `python tools/dry_run_notebook_03b.py <package folder> <scratch folder> <mode>` executes the delivered
notebook on an invented NOS file with stand-in generators (`tests/make_nos_standins.py`); it needs `nbformat`,
`nbclient` and `ipykernel`. Modes: `upload`, `drive`, `resume` (broken off in the Llama step), `resume_qc` (broken off
during the regeneration), `break_off` (a planted failure, the save by the last cell, the continuation in a new session,
compared with an unbroken run), `wrong_nos`, `wrong_rows`, `no_code`, `old_code`, `mixed_run`, and `real_path` /
`real_path_stops`, which take the branches of a real run (GPU check, secrets, key tests, `generate.OpenAIChat`,
`generate.LlamaLocal`, the download) against small doubles of the outside modules. Unit tests: 159 (100 before): 53 for
`nos_source.py` and 6 for the delivered notebook.

## Changes of 20 Nov 2026, evening (package version `2026-11-20b`, dataset code `2026-11-20`: dataset v1.1)

Changed files: `src/textprep.py`, `src/quality.py`, `src/dataset.py`, this README and `VERSION`. New files:
`notebooks/04b_build_dataset_v1_1.ipynb`, `tests/test_rules_20nov.py`, `tests/test_notebook_04b.py`,
`tests/make_build_standins.py`, `tools/dry_run_notebook_04b.py`. Every other file is that of package `2026-11-20`.

**Why.** Reading the texts of the Dutch run of 20 Nov showed two leftovers of generation at the start of AI texts, and
one filter that had been applied to one class only:

1. **Title lines.** The models open with a headline of their own, which repeats the headline they were given.
   `textprep.clean_generated` dropped such a line only when it had at most 14 words and no final mark, quotation mark
   or bracket at its end. In the Dutch run the title stayed in 53 of 380 GPT-4o-mini texts and 52 of 380 Llama texts
   (longer titles, titles ending in a quotation mark, titles ending in a question mark, lines starting with "Titel:").
   The same rule cleaned every AI text of dataset v1.0.
2. **A place and a dash at the start** ("Amsterdam - ", "DEN HAAG - ", "Velsen, 12 oktober 2023 - "): in none of the
   700 NOS texts, in 60% of the GPT-4o-mini texts and 34% of the Llama texts of the Dutch part.
3. **The leave-out rules of the Dutch source** (`nos_source.leave_out_reason`) filtered the human articles before
   generation; no AI text was checked against them, although content checks have to be the same for both classes.

**Three rules, confirmed on 20 Nov 2026 (decisions D21 part a, D21 part b, D22). All are off by default.**

- `titles` (`textprep.clean_generated(..., headline=..., drop_title=True)`, `textprep.title_reason`): in an output of
  more than one line, every line before the first line of article text is dropped when it is a title: it starts with
  a label ("Titel:", "Title:", "Headline:", "Kop:", "Başlık:"), or it is the given headline (similarity of at least
  0.9, `difflib.SequenceMatcher`), or it has no final mark and at most 30 words. The last line of an output that was
  stopped by the token limit is never taken for a title. The rule of 14 Nov stays in force for all lines.
- `opening` (`textprep.find_opening`, `textprep.remove_opening`, `textprep.repair_formatting(..., opening=True)`):
  if a text opens with at most six words that are names, numbers, month names or small words such as "aan den", none
  of them ending a sentence, followed by a free-standing dash and a word that starts a sentence, the opening and the
  dash are removed. For every text of both classes, after the link notes and before the spacing repair. Known limit:
  two names around a free-standing dash ("Fenerbahçe - Galatasaray derbisi ...") look like a place line.
- `source_rules` (`dataset.source_rule`): the rules of the human source of a language that look at the text are
  applied to both final texts of a pair; a pair that is caught is dropped and replaced from the reserves. Only Dutch
  has such rules. Rejection reasons read `ai_final:source_rule:<rule>` or `human_final:source_rule:<rule>`.

`dataset.build_dataset(..., rules=dataset.RULES_V1_1, report_name=...)` switches them on; `rules=None` is
`dataset.NO_NEW_RULES`. With the rules on, the dataset rows carry two more numbers (`n_opening_words_removed`,
`n_title_words_removed`) and the report a section `rules_of_20_nov` (texts that lost an opening, by the number of its
words and three properties; AI texts that lost a title which the old rule had kept, by the reason). The first-attempt
check of the report uses the cleaning of the build. `report["rules"]["rules_of_20_nov"]` records the switches.

**With the rules off, nothing changed.** `tests/test_rules_20nov.py` builds an invented dataset and compares its
SHA-256 with the one that the unchanged package `2026-11-17b` gives for the same input. On the real Dutch files of
20 Nov the old code and the new code with the rules off write the same file. Notebook 04b repeats the check on the
real data: it rebuilds v1.0 from the files of 14-15 Nov and compares the SHA-256 with that of the frozen file
(`22a9b829...`); if only the token counts differ and the frozen file is among the uploads, it says so.

**Notebook 04b** builds dataset v1.1: English and Turkish generation files as they are, Dutch from the run of 20 Nov,
the three rules on; output names of its own (`dataset_v1_1.jsonl`, `pairs_v1_1.jsonl`, `dataset_report_v1_1.json`);
nothing of v1.0 is overwritten. The report also holds the checksums of all input files, the result of the v1.0 check,
a comparison of the English and Turkish texts with v1.0 (identical, changed with an opening removed, changed with a
title removed, changed only by the cut), and the reports of the Dutch run. One cell prints the removed openings and
the new beginnings of AI texts on the screen only. Only the report is sent to a chat: the dataset file holds English
texts made from MULTITuDE.

**Dry runs.** `python tools/dry_run_notebook_04b.py <package folder> <scratch folder> <mode>` executes the delivered
notebook on invented generation files in three languages (`tests/make_build_standins.py`: long titles and place lines
in the AI texts, place lines in a third of the English human texts). Modes: `upload`, `drive`, `sha_differs`,
`frozen_file`, `no_code`, `old_code`, `no_dutch`, `no_v1`, `v1_incomplete`, `dutch_unfinished`, `wrong_dutch`,
`real_inputs_guard`, `several_zips` (two code packages, two Dutch runs, the folder `v1` in two zips), and
`real_dutch_zip <zip>`, which reads the outputs zip of a real Dutch run with the real settings. Unit tests: 216 (159 before): 53 for the three rules and 4 for the delivered notebook.

## Changes of 20 Nov 2026, late evening (package version `2026-11-20c`: scan for surface differences)

New files: `src/cue_scan.py`, `notebooks/04c_cue_scan_v1_1.ipynb`, `tests/test_cue_scan.py`,
`tests/test_notebook_04c.py`, `tools/dry_run_notebook_04c.py`. Changed: this README and `VERSION`. Every other file
is that of package `2026-11-20b`. **The dataset code is unchanged** (`dataset.CODE_VERSION` is still `2026-11-20`),
so nothing here touches dataset v1.1; the scan only reads it.

**Why.** The build of dataset v1.1 (20 Nov, SHA-256 `5b6e7a75...`) removed a title line from 10-24% of the AI texts
of every language and generator, and a place line from many texts of both classes. Both leftovers were found by
reading the Dutch texts, the only ones that can be read outside the project: the English texts come from MULTITuDE
and may not be passed on. The scan looks at all three languages in a way that needs no reading: it counts, and what
it writes holds no word of a text.

**What `cue_scan.scan(rows)` returns** (per language and class; `rows` are the rows of a dataset file):

- `separation`: for each of about thirty simple numbers of a text (`cue_scan.text_properties`: words per sentence,
  shortest and longest sentence, characters per word, type-token ratio, capital letters, digits, numbers, years,
  each punctuation mark per 100 words, Falcon tokens per word, ...) the AUC of human against AI texts, the two
  medians and the number of pairs in which the AI text has the higher value. Per language and generator, on the
  pairs of the **training and validation parts only** (`cue_scan.SEPARATION_SPLITS`), so that the test part stays
  unopened. AUC 0.5: the number does not separate the classes; near 1 or 0: it separates them almost completely.
- `characters`: every character other than a-z, A-Z, 0-9 and the space, with the number and share of texts per
  class that hold it; characters found in one class only.
- `spacing_and_invisible`: texts with invisible or control characters, other space characters, double spaces.
- `position_shapes`: the *shapes* of the first token, the first three, the last token and the last three, with their
  share per class. `cue_scan.token_shape` keeps the form of a token and none of its letters: "Amsterdam" is `Aa`,
  "NOS" is `AA`, "2023" is `9`, "(AP)" is `(AA)`.
- `favourite_starts`: the share of a class that begins (or begins its last sentence) with the class's most frequent
  word or two words, and the share of the other classes that use the same start. Shares only.
- `shared_sentences`: sentences of five words or more that stand in more than one text of a class (a fixed line of
  a website, a formula of a model), and AI texts that share a sentence with a human text.
- `leftovers`: the number of texts that match fixed patterns (`cue_scan.LEFTOVER_PATTERNS`: asterisks, hash signs,
  brackets, tags, entities, numbered items, a first token in capitals, a dash or a colon near the start, a year of
  2023 or later, ...) and fixed phrase lists per language (`cue_scan.PHRASES`: the outlet naming itself, news
  agencies, credit and source labels, pointers to the page, remarks of a model about its task), and the number of
  texts that were shortened at the build.

Descriptions (everything except `separation`) cover every text, as the dataset report does. `cue_scan.for_screen`
returns the words behind the counts (favourite first words, shared sentences, a few places per pattern); it is
printed for the person who holds the data and is not stored.

**What the scan is not.** It is no detector and no baseline of the thesis: it trains nothing and combines nothing.
A number that separates the classes is a property of the writing (sentence length, digits) and is reported, not
removed; a character or a fixed line that only one class has is a leftover and a candidate for a cleaning rule.

**Notebook 04c** takes the code package and `dataset_v1_1_outputs.zip` (or the loose `dataset_v1_1.jsonl`), accepts
the dataset only by its SHA-256, runs the scan, prints its tables (numbers only), prints the words for the user's
own look in one section, and writes two files: `cue_scan_v1_1.json` (to send) and
`turkish_part_of_dataset_v1_1.jsonl` (the Turkish rows only: trnews-64 is published under CC BY 4.0 and the AI texts
are our own; it is not written if a Turkish human text has another source). The dataset file itself is never
offered for download.

**Dry runs.** `python tools/dry_run_notebook_04c.py <package folder> <scratch folder> <mode>` executes the delivered
notebook on an invented dataset that the package builds itself. Modes: `upload`, `loose_file`, `after_04b` (the
folder that notebook 04b leaves behind), `two_datasets` (the file with the right checksum is taken), `drive`,
`colab` (the download branch against a double), `wrong_sha`, `no_dataset`, `no_code`, `old_code`,
`other_scan_version`, `bad_zip`, `turkish_from_elsewhere`, `no_turkish_file`, and `real_dataset <file>`, which runs
on a real dataset file. Each run checks that the file written is the scan of the dataset and holds no word of a
text. Unit tests: 303 (216 before): 82 for the scan and 5 for the delivered notebook.

## Changes of 21 Nov 2026 (package version `2026-11-21`: a new Turkish selection, proposed for dataset v1.2)

**Everything in this section is a proposal.** It is used only if the new Turkish selection is approved.

New files: `src/tr_source.py`, `notebooks/03c_turkish_generation.ipynb`, `tests/test_tr_source.py`,
`tests/test_notebook_03c.py`, `tests/make_tr_standins.py`, `tools/dry_run_notebook_03c.py`. Changed:
`src/quality.py` and `src/dataset.py` (two optional arguments and one optional rule, all off by default), this
README and `VERSION`. **The dataset code still builds v1.0 and v1.1 as before** (`dataset.CODE_VERSION` is still
`2026-11-20`; `dataset.RULES_V1_1` is unchanged).

**Why.** On 21 Nov the Turkish texts of dataset v1.1 were read for the first time (the Turkish part may be passed
on: trnews-64 is published under CC BY 4.0, the AI texts are our own). trnews-64 holds "news articles and columns".
Of the 700 Turkish human texts about a third are opinion columns (first person, questions to the reader, trailing
dots) and about a third carry leftovers of the source (a space inside quotation marks, a suffix apart from its
word, sub-headings in capitals, the newspaper's name and the headline glued to the text, broken words). The AI
texts are plain news articles, because the prompt asks for one. Both differences separate the classes for reasons
that have nothing to do with who wrote the text.

**`src/tr_source.py`** reads the test and the validation part of trnews-64 (5,000 articles each), leaves out every
article that one of fourteen rules catches (`tr_source.RULES`, in a fixed order; an article is counted with the
first rule that applies), and hands the rest to `textprep.select_human` with the settings used for Turkish so far
(200-600 words, no repeats, seed 42, generators in alternation). Texts are left out, not repaired, as for the
Dutch source. The ids are new (`tr_t004028` for the test part, `tr_v000017` for the validation part), so a text of
the new selection cannot be mistaken for one of datasets v1.0 and v1.1 (`tr_004028`).

- Rules 2-10, leftovers of the source: the text starts with a word of five or more capitals; three or more words
  in capitals in a row; a space inside quotation marks; a suffix that stands apart from its word; a space before a
  comma or final mark; a backslash; a free-standing small letter other than "o"; a web address or @; an asterisk,
  bullet or square bracket. The rules are rough on purpose and also catch some plain news texts (one that begins
  with a long abbreviation such as BOTAŞ, for example); the same holds for both classes.
- Rules 11-14, signs of a column, looked for outside quotation marks: a first-person word or verb form; a question
  mark; an exclamation mark; three dots.
- Rule 1, for final texts only: the text does not end with a final mark.

**Where the rules apply, the same for both classes.**

1. To a whole text in the form in which the build uses it (`tr_source.whole_text_reason`): link notes and an opening
   place line removed, missing spaces put back, an unfinished last sentence dropped. This is done for a source
   article when the human texts are drawn, and for a generated text in the quality check of the Turkish run
   (`quality.check_generated(..., source_rule=tr_source.generation_rule)`): a caught text is generated again like
   any other rejected text. Rule 1 is left aside here, because the build never keeps the end of a whole text as it
   stands.
2. To both final texts of a Turkish pair at the build, all fourteen rules, when the build runs with
   `dataset.RULES_V1_2` (`RULES_V1_1` plus the optional key `source_rules_tr`). A final text is the start of a whole
   text, cut after a sentence, so a whole text that passes gives a final text that passes.

**Trial on the Turkish texts of dataset v1.1** (final texts, all rules): 357 of the 700 human texts pass, 334 of the
350 GPT-4o-mini texts and 307 of the 350 Llama texts.

**Notebook 03c** is notebook 03b with the cells for the source replaced: it takes the two parts of the corpus
(uploaded files, an uploaded archive, or the download of `trnews-64.tar.bz2` from Zenodo), prints how many articles
each rule leaves out, stops before anything is generated if fewer than 800 remain, and then runs headlines, both
generators, the quality check with at most two regenerations, and the report. Differences from the Dutch run:
headlines and AI texts are made for all 100 reserves (60 before); the quality check removes the title line first
(`drop_title=True`, as the build does since 20 Nov) and applies the rules of the source. The outputs zip holds
articles of trnews-64 and our own AI texts only.

**Not in this package yet:** the notebook that builds dataset v1.2 from the English files, the Dutch run of 20 Nov
and the new Turkish run.

**Dry runs.** `python tools/dry_run_notebook_03c.py <package folder> <scratch folder> <mode>` executes the delivered
notebook on an invented corpus (`tests/make_tr_standins.py`) with stand-in generators. Modes: `upload` (the archive
is fetched), `drive`, `archive_here` (an uploaded archive in which one part has another name), `resume`,
`resume_qc`, `break_off`, `wrong_corpus`, `missing_part` (an archive without one part, no archive, a broken
archive), `no_code`, `old_code`, `other_version`, `mixed_run`, `real_path` and `real_path_stops` (the branches of a real run against
doubles of the Colab, OpenAI and Hugging Face modules). A finished run is checked against the invented corpus: the
rules left out exactly the articles with something planted, articles with a place line or an unfinished end were
kept, and the build with `RULES_V1_2` loses no pair to a rule of the source. Unit tests: 409 (303 before): 97 for
the Turkish source and 9 for the delivered notebook.

## Changes of 21 Nov 2026, night (package version `2026-11-21b`: the build of dataset v1.2)

The new Turkish selection was confirmed on 21 Nov at 02:13 and 02:15 (decision D23): a new draw from trnews-64 with
the leave-out rules of `tr_source`, the same rules for the Turkish AI texts, both files of the corpus. The section
above describes it; what it calls a proposal is confirmed. The four small unifications below were confirmed on
21 Nov at 04:37 (decision D24).

New files: `notebooks/04d_build_dataset_v1_2.ipynb`, `tools/dry_run_notebook_04d.py`, `tests/test_notebook_04d.py`,
`tests/test_rules_21nov.py`. Changed: `src/textprep.py`, `src/dataset.py`, `tests/make_build_standins.py`,
`tests/test_tr_source.py`, this README and `VERSION`. `src/tr_source.py` is unchanged (`MODULE_VERSION`
`2026-11-21`), so a Turkish run made with package `2026-11-21` is built with the rules it was made with.

**Nothing changes for datasets v1.0 and v1.1.** `dataset.CODE_VERSION` stays `2026-11-20`; everything new sits behind
optional keys of the rule set that are absent from `RULES_V1_1`. `tests/test_rules_21nov.py` pins both builds of the
invented inputs to the checksums that package `2026-11-20b` gives (the package that built v1.1), and on the real
Dutch run this code and that package give the same Dutch dataset (checked in the workspace).
`dataset.OPTIONS_VERSION` (`2026-11-21b`) names the code behind the optional keys and is written into the report of
a build that uses one.

**The optional keys of a rule set** (`dataset.OPTIONAL_RULES`):

- `source_rules_tr` (in `RULES_V1_2`; D23). A Turkish AI text is checked as in the Turkish run (the quality check
  with `tr_source.generation_rule`), so a text that the run rejected three times is not used; then all fourteen rules
  of `tr_source` are applied to both final texts of a Turkish pair. Reasons in the report:
  `ai_generation:source_rule`, `human_final:source_rule:<rule>`, `ai_final:source_rule:<rule>`.
- `unify` (D24; not in `RULES_V1_2`, added by notebook 04d): four small unifications in `textprep.repair_formatting(..., unify=True)`,
  for every text of both classes: (1) characters that cannot be seen are removed (Unicode categories Cf and Cc);
  (2) every asterisk is removed; (3) two or three hyphens in a row become one hyphen, as every long dash since
  14 Nov; (4) the opening rule is repeated until it finds nothing (at most three more times). None changes a word.
  With it a row of the dataset gets two more fields, `n_characters_unified` and `n_openings_removed`, and the report
  the block `unifications`. On the real Dutch run it changes 2 of 1,400 final texts (an emphasised word in a
  GPT-4o-mini text, a control character in a human text), on the real Turkish run 3 of 1,400 (a date line behind
  the place line of three GPT-4o-mini texts); ids and splits stay the same.

`dataset.count_ends(rows)` counts how the texts of a dataset end. The trimming of an unfinished last sentence
accepts a closing quotation mark or bracket as an end, so a sentence that was cut off inside a quotation can stay;
the count shows how often (5 Turkish texts of v1.1; none in the Dutch texts).

**Notebook 04d** takes four zips (this package, the folder `v1` of 14-15 Nov, the Dutch run of 20 Nov, the new
Turkish run) and
1. rebuilds dataset v1.1 from the English and Turkish files of 14-15 Nov and the Dutch run with `RULES_V1_1`, and
   compares its SHA-256 with the build of 20 Nov (`5b6e7a75...`); if it differs and `dataset_v1_1_outputs.zip` was
   uploaded too, it compares row by row apart from the token counts;
2. builds dataset v1.2 from the English files, the Dutch run and the Turkish run with `RULES_V1_2` plus `unify`
   (the settings cell carries that decision), under names of its own;
3. compares English and Dutch with the rebuilt v1.1 (which texts changed, and by which unification), counts how
   the texts end, and adds the reports of the Turkish run and of its selection;
4. runs the scan of `cue_scan` on the new dataset and prints its main tables;
5. prints, for the user's eyes only: the openings that were removed, texts that still have a dash among the first
   eight words, how the Turkish texts begin, and the words behind the counts of the scan;
6. writes `dataset_report_v1_2.json` and `cue_scan_v1_2.json` (numbers only; to be sent),
   `turkish_part_of_dataset_v1_2.jsonl` (may be sent) and `dataset_v1_2_outputs.zip` (stays with the user).

It refuses a Turkish run that is unfinished, that has the ids of 14-15 Nov, that was made with another version of
the Turkish rules, or (with the real settings) that came from stand-in generators.

**Dry runs.** `python tools/dry_run_notebook_04d.py <package folder> <scratch folder> <mode>`. Modes: `upload`,
`unify` (the unifications on), `drive`, `sha_differs`, `file_of_20_nov`, `no_code`, `old_code`, `no_turkish`,
`turkish_unfinished`, `wrong_turkish`, `other_rules`, `no_dutch`, `no_v1`, `old_turkish_as_v1`, `real_inputs_guard`,
`several_zips`, `from_notebook_03c` (the Turkish run is made by executing notebook 03c itself) and
`real_runs <Dutch zip> <Turkish zip>` (real outputs zips, not part of the package). Every mode but `unify` and
`real_runs` switches the unifications off, so that the tool tests both ways. The invented inputs hold what
the unifications act on in every mode: with the unifications off, the English and Dutch rows must equal those of
the rebuilt v1.1; with them on, no asterisk, run of hyphens, invisible character or opening may be left. The
invented Turkish run holds, per generator, one text that still breaks a rule after three attempts and one that ends
in a bracket without a final mark; the build must drop both pairs and take reserves. Unit tests: 430 (409 before):
15 for the optional rules, 6 for the delivered notebook.

## Changes of 21 Nov 2026, morning (package version `2026-11-21c`: the detector run on dataset v1.2)

Dataset v1.2 was built with package `2026-11-21b` and frozen on 21 Nov 2026 (SHA-256
`6e520fe3b489868b1248bafbb535c1364c3e4495160af229fe4e3fce30d0d506`). This package adds the notebook that scores it.
**No file of `src/` changed:** every file of package `2026-11-21b` is in this package byte for byte, except
`README.md` and `VERSION`.

New files: `notebooks/05b_run_detectors_v1_2.ipynb`, `tools/dry_run_notebook_05b.py`, `tests/test_notebook_05b.py`.

**Notebook 05b** is notebook 05 (the run of 17 Nov on dataset v1.0) with three things changed:

1. **The dataset.** It looks for `dataset_v1_2.jsonl`, loose or inside `dataset_v1_2_outputs.zip`, and accepts only
   the file with the SHA-256 of the freeze. An earlier dataset uploaded instead is named in the message with which
   the notebook stops. Result files and folders carry the dataset version (`detector_scores__v1_2__...csv`,
   `scores/v1_2`), so that they cannot be confused with the results for v1.0; the notebook's own name shares no
   stem with them.
2. **The model files.** `REVISIONS` names the two commit ids that the run of 17 Nov loaded
   (`tiiuae/falcon-7b` at `ec89142b67d748a1865ea4451372db8313ada0d8`, `tiiuae/falcon-7b-instruct` at
   `8782b5c5d8c9290412416618f36a133653e85285`), so both runs read the texts with the same models. After loading,
   the notebook looks into the download folder of the session and writes into the report which version lies there
   and which files it holds. (The report of 17 Nov had no such entry: `detectors.model_commit` reads an attribute
   that the installed transformers version leaves empty. `detectors.py` is not changed for this; the notebook
   does the recording.)
3. **Texts for the user**: the introduction, the numbers to compare the token table with (from the build report of
   v1.2), and a last cell that says which two files go to the chat and which one is kept.

Unchanged, character by character: the cells of check A, the full run, saving and check B, and the settings of the
run (Falcon-7B and Falcon-7B-Instruct, bfloat16, limit 1,024 tokens, 3 check texts per cell). The notebook stops if
`src/detectors.py` is not the file of 17 Nov (SHA-256 starting `c9d01d57`).

**Dry runs.** `python tools/dry_run_notebook_05b.py <package folder> <scratch folder> <mode>`. Modes: `upload`,
`drive`, `resume` (a run that broke off after 20 texts); four that must stop before a model is loaded:
`wrong_dataset` (another build under the right name), `old_dataset` (only v1.0 and v1.1 uploaded), `no_code`,
`changed_code` (a changed `detectors.py`); three doubles of the real run, in which the stand-in models lie in a
made-up download folder under the real model names and commit ids and the session is offline: `pinned` (the
delivered settings: the notebook loads `tiiuae/falcon-7b` in the version it names and must find that version and
its files in the folder), `pinned_missing` (only another version lies there: the notebook stops with a plain
message) and `unpinned` (no version named: the notebook records the only version in the folder); and
`from_notebook_04d`, which takes its dataset from a dry run of notebook 04d, so that notebook 05b reads exactly
the zip that the build notebook writes. Every mode ends with `CHECKS PASSED` or an error. Unit tests: 440 (430
before): 10 for the delivered notebook.

**Not tested, because it cannot be here:** the real Falcon tokenizer and models, a GPU, and a download from
Hugging Face. Checks A and B of the notebook are the test for the first two, as on 17 Nov.

## Changes of 21 Nov 2026, afternoon (package version `2026-11-21d`: the evaluation of dataset v1.2, as proposed)

The detector run on dataset v1.2 was done on 21 Nov 2026 (scores file with SHA-256
`0e44c494366933bbb40f409f4432ecbf29a9829104e7a8c6ebfb56870060abfa`). This package adds the code that turns the scores
into results. **Status: the evaluation plan (nine choices) is PROPOSED and not yet decided.** The code follows the
plan as proposed; every choice is a named setting, so a decision that differs changes one line. Nothing here was
run on the real scores. No existing file of `src/` and no existing notebook changed. One existing test changed:
`tests/test_notebook_05b.py` now names the package that notebook 05b was delivered and run with (`2026-11-21c`)
as a fixed name; it used to read the name from `VERSION`, which fails in every later package.

New files: `src/evaluation.py`, `src/stylometry.py`, `notebooks/06_evaluate_v1_2.ipynb`,
`tools/build_notebook_06.py`, `tools/dry_run_notebook_06.py`, `tools/check_calibration_error_resampling.py`,
`tests/make_eval_standins.py`, `tests/test_evaluation.py`, `tests/test_stylometry.py`, `tests/test_notebook_06.py`.

**`src/evaluation.py`** (the plan in `evaluation.PLAN`)

- `oriented` turns the scores file into columns in which a higher score always means "more like AI" (Binoculars is
  multiplied by -1; its official value is kept as it is for the published thresholds).
- `prepare` fits on the **training part alone**: for each detector a line at 5% false positives set on English
  (`english_5`) and one per language (`own_5`), the line with the best macro-F1 per language (`best_f1`), a Platt
  map fitted on English (`english_map`) and one per language (`own_map`); and it applies the published lines as
  published (`as_shipped`).
- `evaluate` gives every number of the plan for one part: AUROC, error rates and macro-F1 at each line, calibration
  error and Brier score for each map, differences to English, numbers per generator (with the human texts of the
  same pairs), the three windows, confusion counts and error rates by group, score histograms for the figures. It
  refuses the test part unless `open_test=True`, and it refuses the training part.
- Intervals: the pairs of a language are drawn again with replacement (2,000 times, inside each generator), and the
  2.5th and 97.5th percentiles are taken. Two detectors are compared on the same draws, two languages on separate
  draws.
- **Calibration error.** It cannot be negative, so chance always adds to it, and its resampling interval leans
  upwards (on invented probabilities that are exactly right, for 560 texts, the estimate was 0.036 on average
  although the true error is 0, and it lay below its own interval in 18% of 300 trials:
  `tools/check_calibration_error_resampling.py`, numpy only). Therefore each error comes with
  `ece_if_perfectly_calibrated` (labels drawn from the probabilities themselves, 500 times: the mean and the 95th
  percentile of what chance alone gives), and the two maps are compared on the same texts
  (`calibration_english_map_minus_own_map`).
- `other_splits_check` repeats the recipe on 20 other divisions of the pairs (the rule of `dataset.assign_splits`
  with other seeds; seed 42 gives the frozen division) and compares the detectors with the corrected resampled
  t-test of Nadeau and Bengio, with Bonferroni correction.

**`src/stylometry.py`**: 24 measures in five groups: sentences (5, among them full stops per 100 words, which is
sentence length seen from the other side), marks (9), characters (4), vocabulary (4, on the first 100 words),
function words (2, on the first 100 words). Nothing counts years, names or topics. Random Forest with 300 trees;
18 settings tried by 5-fold cross-validation in which the two texts of a pair share a fold; quality measured as
AUROC inside each language, averaged. Reduced versions: without the sentence group, marks and characters only,
sentences only. A reduced version removes the direct measures of a group, not every trace of it (the share of
capital letters, for one, follows the number of sentences).

**Notebook 06 is a draft in this package.** Its settings cell has `PLAN_DECIDED_ON = None`, and with that it stops
in its second code cell, before a file is read: every method choice stays proposed until it is decided, and running
the code is no decision. The notebook is written by `tools/build_notebook_06.py`; once the nine choices are answered,
it is written again with the date of the decision in that line
(`python tools/build_notebook_06.py notebooks/06_evaluate_v1_2.ipynb thesis_code_<version>.zip "<date and time>"`),
and the test that expects a draft is changed to expect the date.

The notebook has one switch, `OPEN_TEST = False`. With the switch off, the rows of the test part are dropped
right after the files are read; the forest, the lines and the maps are fitted on the training part, and the
tables show the validation part. A training text carries the forest probability it got while it was held out in
the cross-validation. With the switch on, the notebook also computes the test results and the check on other
divisions. It finds its three files (code package, `dataset_v1_2_outputs.zip`, the zip of the detector run or its
scores file) loose, inside a zip, or inside a zip in a zip, and takes the dataset and the scores file by their
SHA-256 only. It writes `results__v1_2__<stage>__<time>.json` (numbers and names of measures; no text and no id
of a text) and two pictures per stage.

**Dry runs.** `python tools/dry_run_notebook_06.py <package folder> <scratch folder> <mode>`, on invented texts and
scores (`tests/make_eval_standins.py`: the classes differ in sentence length and commas; the scores rank equally
well in every language but are shifted in Dutch and Turkish). Modes: `draft` (the notebook exactly as it lies in
the package: it must stop before a file is read; every other mode adds the line that says the plan is decided),
`closed`, `opened`, `both`
(closed, then opened: everything fitted and every validation number must be identical), `per_language` (the other
branch of the stylometric model), `drive`, `scores_loose`, `nested` (a zip of zips); five that must stop before
anything is computed: `wrong_scores`, `wrong_dataset`, `scores_of_another_dataset`, `no_code`, `old_code`; and
`full_size` / `full_size_opened` (350 pairs per language and generator with the delivered settings, to measure the
time). Every mode ends with `CHECKS PASSED` or an error. Unit tests: 493 (440 before): 29 for the evaluation
code, 11 for the stylometric baseline, 13 for the delivered notebook.

**Not tested, because it cannot be here:** the real dataset and the real scores (by rule: no result is computed on
them before the plan is decided), and Colab itself. Checked on the ids of the real scores file, without loading a
score: every pair has one human and one AI text in one part, and the division rule with seed 42 gives the frozen
division.

## Changes of 21 Nov 2026, 15:31 (package version `2026-11-21e`: the evaluation plan is decided, notebook 06 unlocked)

Alexandros confirmed the nine choices of the evaluation plan on 21 Nov 2026 at 15:31 ("yes to all"), together with
the three changes of the same afternoon (24 measures; the chance value next to each calibration error; the optional
check inside one class). **No setting changed:** `evaluation.PLAN` and the settings of the notebook are those of
package `2026-11-21d`, and no line that computes anything changed.

Changed against `2026-11-21d` (54 of its 62 files are the same byte for byte; 8 changed, none new):

- `notebooks/06_evaluate_v1_2.ipynb`: written again by `tools/build_notebook_06.py` with
  `PLAN_DECIDED_ON = "21 Nov 2026, 15:31"`. The draft note is gone, the lock stays in the notebook, the first printed
  line and the results file name the date, and the notebook asks for the evaluation code `2026-11-21b` and names this
  package in its introduction.
- `src/evaluation.py`, `src/stylometry.py`: the first lines of their descriptions now say that the plan is
  confirmed, and `MODULE_VERSION` is `2026-11-21b`. With that the notebook takes this package and refuses the draft
  package, so one notebook belongs to one package.
- `tools/build_notebook_06.py` (the two version names, one printed line), `tools/dry_run_notebook_06.py` (version
  names are read from the code; two new modes), `tests/test_notebook_06.py` (the test that expected a draft now
  expects the date), `README.md`, `VERSION`.

**Dry runs.** Two new modes: `earlier_code` (only the draft package is uploaded: the notebook must stop and name
the version it found) and `two_packages` (the draft package lies next to this one: the notebook must use this one).
The mode `draft` now refuses, because the notebook is no draft any more. Unit tests: 493, as before.

## Changes of 21 Nov 2026, 17:07 (package version `2026-11-21f`: a check of the 5% line, added after the test results were seen)

**What this is.** In the results of 21 Nov a threshold that leaves 5% of the human training texts of a language on
or above it leaves 6.4% to 10.0% of the human test texts on or above it. Alexandros decided on 21 Nov 2026 at 17:07
(after he had sent the test results at 16:49) to add a small check of whether a random division of the pairs gives
that by chance. **It is not part of the evaluation plan and it changes no planned number.** Notebook, module and
results file all say that it was made after the test results were seen.

**Nothing that made the results changed.** All 62 files of package `2026-11-21e` are in this package; 59 are the
same byte for byte, among them every file in `src/` and every notebook. Changed: `README.md`, `VERSION`, and
`tests/test_notebook_06.py` (the name of the package that notebook 06 was run with is now written into the test as a
fixed name, because `VERSION` moved on; the notebook itself is unchanged). A new test nails the six source files
named in the results files to their checksums.

New (6 files):

- `src/line_check.py` (`MODULE_VERSION = "2026-11-21"`). `check(scores)` takes the scores file of the detector
  run. For the division of the thesis (seed 42) and for 1,000 other divisions (seeds 1 to 1001 without 42, made by
  `evaluation.other_split`) it sets, per detector and language, the line on the human training texts
  (`evaluation.threshold_for_rate`, target `evaluation.PLAN["target_false_positive_rate"]`) and counts the human
  validation and test texts on or above it. It returns the counts of the division of the thesis, the mean, the
  2.5th and 97.5th percentile, the lowest and the highest count of the other divisions, how many of them have a
  count at least as high as the division of the thesis, the same for the three languages added up, and the median
  and 95th percentile of the human scores per part. The stylometric baseline is left out: its forest would have to
  be fitted again for every division.
- `notebooks/07_check_five_percent_line.ipynb`, written by `tools/build_notebook_07.py`. It needs this package and
  the scores file of 21 Nov (alone or inside the zip of the detector run), not the dataset. It stops if the scores
  file is another one, if `evaluation.py` or `evalkit.py` are not byte for byte the files named in the results
  files, or if the rule with seed 42 does not give the division that stands in the scores file. It computes
  nothing by itself: every number comes from `line_check.check`. It writes `line_check__v1_2__<time>.json`.
- `tests/test_line_check.py` (13 tests on invented scores): a case small enough to do by hand; the lines and counts
  of the division of the thesis are those that `evaluation.prepare` and `evaluation.evaluate` report as `own_5`; on
  average the rule gives what it promises (the count expected from the rank argument: allowed texts divided by
  training texts plus one); an unlucky division is seen as unlucky and a lucky one as lucky; only whole-text scores
  of human texts are read; the result holds no id; the six source files behind the results are unchanged.
- `tests/test_notebook_07.py` (8 tests) and `tools/dry_run_notebook_07.py` (11 modes: `upload`, `scores_loose`,
  `nested`, `drive`, `two_packages`, `wrong_scores`, `no_code`, `old_code`, `changed_evaluation`, `other_division`,
  `full_size`). After a run the dry run calls `line_check.check` itself on the same invented scores and compares:
  the file must hold exactly those numbers.

Unit tests: 514 (493 before, 13 and 8 new).

# submission2_RL: the files for the final Gradescope submission

Assembled on 2026-12-11 with AI (Claude Code, model `claude-fable-5-2`). This file is not uploaded, and it is not
report text. The folder is on branch `code-data` since 2026-12-11, so that the team can refer to it.

## What to upload (`PROJECT.md`, "Submission")

| # | Item | File in this folder | State |
|---|---|---|---|
| 1 | `submission.json` | `submission.json` | Ready. The full evaluation of the final checkpoint `rl-gsm8k-math45x2` (IFEval 79.67, MATH-500 86.80, MBPP 75.88). The same bytes as `evaluation/submission.json` and as `code/extension_results.json`. |
| 2 | Report (PDF) | none | Written by the team by hand and exported: at most 5 pages of main content. It has to name the checkpoint of item 1 as the final checkpoint. The two paths for its CPS 575 table are in `code/checkpoints.json`. |
| 3 | Code (ZIP) | `code.zip` | Ready: the folder `code/`, zipped (30 files, 4.5 MB). |

## The two ZIPs: upload one

- **`code.zip`** = `code/`. What `PROJECT.md` asks of the ZIP and nothing else: the code, records and
  instructions for the SFT baseline and for the three RL stages that made the final checkpoint, both models'
  evaluation files (`sft_results.json`, `extension_results.json`), the checkpoint paths (`checkpoints.json`),
  the dependencies, and what is reused. Start with `code/README.md`.
- **`code_full.zip`** = `code_full/` (80 files, 5.4 MB). The same, plus the team's other experiments: the
  code-only SFT on OpenCodeInstruct, the RL run on every MATH level, the evaluations after steps 10, 20 and 30,
  the scripts that compute the paired differences and intervals, the script for the larger SFT file, the multitask SFT and its
  RL stages, and the evaluation files of the base model and of the GSM8K SFT. Its README has a table of every
  run and of every evaluation.

Which one: `code.zip` meets the requirement. Upload `code_full.zip` instead if the report keeps numbers from the
other runs (the evaluations after steps 10 to 30, `rl-math`, the code-only SFT, the multitask runs) or the paired
differences and intervals: only there do those numbers have a file behind them.

In neither: the code of Eva's GSM8K SFT run and the code of Monet's experiment of 2026-12-11 (neither is in the
team's repository); training files other than the SFT baseline's; Inspect's evaluation logs; the course's own
`PROJECT.md`, `README.md` and notebook.

## Data

One training file is in the ZIPs: `data/tulu_general/train.jsonl` (12 MB), the file the SFT baseline was trained on.
Its SHA-256 is in the baseline's receipt and in the preparation's summary. `PROJECT.md` does not ask for data in
the ZIP; the file is there because the staff check training data for overlap with the benchmarks. The RL stages
have no data file: the script downloads the training split at a fixed revision and screens it at every run.

## Before uploading

- `sft_results.json` gives the SFT baseline's IFEval score as 69.57. The other evaluation of the same checkpoint
  (`data/tulu_general/tulu_results.json`, 69.72) is in the folder too. The report should give the numbers of
  `sft_results.json`; otherwise the folder has to be rebuilt with the other file under that name.
- `README.md`, `checkpoints.json` and `SOURCES.txt` in the code folder were written with AI: read them before you
  submit them. Every other file is an unchanged copy; `SOURCES.txt` gives each file's source and SHA-256.
- After any change inside `code/`, build the ZIP again from this folder:

  ```bash
  rm -f code.zip && zip -r -X code.zip code -x '*.DS_Store' -x '*__pycache__*'
  ```

  If the changed file is `code/README.md`, its line in `code/SOURCES.txt` then holds the old SHA-256.

## Checks made on 2026-12-11

- `submission.json`, `code/extension_results.json` and `evaluation/submission.json` are the same file.
- Every copied file has the SHA-256 that `SOURCES.txt` lists.
- A scan of the whole folder for API keys, tokens, e-mail addresses, home paths and personal names found none in
  the code and the records. (The data file and the model answers in the result files contain 37 strings that
  look like e-mail addresses and 2 that look like names: text of the dataset or of the benchmarks. Line 5,642 of
  the training file has an `api_key` set to a 12-character string without digits: dataset text, not a Tinker
  key. A second scan, of the two ZIPs as built, gave the same result.)
- Both ZIPs were unpacked into a temporary folder. From the unpacked copies, offline and without a Tinker key:
  `rl_extension/test_train_rl.py` (24 tests) and `evaluation/test_train_and_publish.py` (10) passed in both; a
  dry run of stages 3 and 4 printed its plan and sent nothing to Tinker; in the full one,
  `test_compare_results.py` (13), `test_compare_steps.py` (12) and `test_prepare_opencodeinstruct.py` (24) passed
  as well, and both comparison scripts ran with `--no_logs`.
- Not checked: a rerun of any training stage or evaluation (they cost Tinker credits), and Gradescope itself.

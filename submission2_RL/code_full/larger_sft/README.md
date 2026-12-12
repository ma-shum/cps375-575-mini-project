# A larger instruction-following file for a second SFT run (tentative)

**Status, 2026-12-10:** the data file is prepared and checked. No model has been trained on it yet.

This file documents the code and was written with AI (see "Where the parts come from"). It is not
report text.

## Why

The team's SFT baseline, `tulu-general-epoch1`, was trained on 8,000 rows of the Tulu 3 mixture; 3,600
of them come from its instruction-following source. Monet's preparation took those 3,600 (and 900 more
for validation and test) out of 26,965 instruction-following rows that pass her topic and format
filter. On the public benchmarks, IFEval is where our checkpoints are furthest behind the class. This
folder prepares the baseline's file again with 16,000 instruction-following training rows and nothing
else changed, so that one SFT run can show whether more of this data helps.

## Files

| File | What it is |
|---|---|
| `run_tulu_only.py` | **Monet's script, reused unchanged.** Copied from the branch `tulu_only` of the team's repository at commit `3b6edc3` (git blob `51db2af99d06`). It prepared the baseline's data. Nothing in it was edited here. |
| `prepare_larger_file.py` | A short driver. It changes one number in her table of row counts (3,600 to 16,000) and then runs her command `prepare-general` with her default seed (375) and renderer (`role_colon`). |

## How to run it

From the root of the repository, in the project's environment:

```bash
python larger_sft/prepare_larger_file.py
```

It needs access to Hugging Face. It makes no call to Tinker and needs no API key. On 2026-12-10 it
took about 90 seconds. Options: `--n_instruction` (default 16000) and `--directory` (default
`data/tulu_general_16k`; the folder must not exist yet, because her script refuses to overwrite one).

## What it reads

- The **train split** of `allenai/tulu-3-sft-mixture`, streamed, at revision `b14afda60f1b` (the same
  revision as for the baseline). The mixture has no other split. Only the three sources of the table
  below are read.
- IFEval, MATH-500 and every split of MBPP (full and sanitized), **only as lists of text to keep out of
  the data**. No benchmark example is written to any file.

## What it wrote on 2026-12-10

The folder `data/tulu_general_16k/` (41 MB, not in git): `train.jsonl`, `validation.jsonl`,
`test.jsonl`, `split_ids.jsonl`, `excluded_overlap.jsonl` (ids only) and `summary.json`.

| Source | Train | Validation | Test | Tokens in train |
|---|---:|---:|---:|---:|
| instruction following (`personahub_ifdata_manual_seed_v3_29980`) | 16,000 | 450 | 450 | 5,523,498 |
| `no_robots_converted` | 2,800 | 350 | 350 | 766,197 |
| `flan_v2_converted` | 1,600 | 200 | 200 | 449,966 |
| **All** | **20,400** | **1,000** | **1,000** | **6,739,661** |

For comparison, the baseline's file has 8,000 training rows with 2,455,135 tokens. Tokens are counted
as her script counts them: the whole row as the `role_colon` renderer writes it. SHA-256 of
`train.jsonl`: `859c6fbb2d86a1ae1b715b5ae10df64587f55ccab1ad9f2a190dc5dc9cdd45a4`.

How her code chose the instruction-following rows: the source has 29,980 rows; her topic and format
filter removes 3,015; the remaining 26,965 are put in a fixed order (a hash of the seed and the row),
and 17,415 of them were looked at in that order. Of those, 499 are longer than 1,024 tokens, 12 are
duplicates and 4 share text with a benchmark; the other 16,900 were taken.

## Checks

1. **Her own check.** `verify_general` in her script reads the written files again: no row matches a
   benchmark, no prompt appears twice, no row is longer than 1,024 tokens, and the counts per source
   are the ones asked for.
2. **A second check with another method.** The functions `load_benchmark_texts` and `normalize` of
   `rl_extension/train_rl.py` give the 2,245 texts of IFEval, MATH-500 and MBPP (full and sanitized,
   every split) in lower case with single spaces. In the three files, no benchmark text is inside a
   prompt or an answer, and no prompt is inside a benchmark text.
3. **Against the baseline's file.** All 8,000 training rows of the baseline are in the new training
   file. The rows from `no_robots` and FLAN are the same rows in the same three files as before.

## What to know before using the file

- **The validation and test rows of the instruction-following source are not the baseline's.** Her
  code first takes the rows and then divides them, so with more rows the division moves. All 450 of
  the baseline's validation rows from this source, and 214 of its 450 test rows, are in the new
  *training* file. Every one of these rows comes from the mixture's train split, so the course's rule
  on splits is kept. But a held-out loss measured on the baseline's `validation.jsonl` would not be a
  fair number for a model trained on this file: use this folder's own `validation.jsonl`.
- The filter is lexical, as her script says. It finds copies and near copies of benchmark text. A
  reworded problem would pass it.
- One epoch on this file is 1,275 steps at batch size 16 and 6,739,661 training tokens, about $10 at
  Tinker's price for this model (a dry run of `evaluation/train_and_publish.py` says $10.39 with a
  held-out loss measured six times).
- The baseline was trained with the `train` command of her script. The repository's
  `evaluation/train_and_publish.py` does the same on this file when it gets her batch size, learning
  rate and rank: one epoch, a constant learning rate, the loss on the assistant's message only. Two
  things differ: the order of the rows (another seed) and Adam's epsilon (1e-8 there, Tinker's default
  of 1e-12 in her script). The repository's script also saves the training state and publishes the
  checkpoint; her command does neither.
- "A second SFT run" means a run from the base model on this file. All of the baseline's 8,000
  training rows are in it, so the run repeats the baseline with 12,400 more instruction-following
  rows.

## Where the parts come from

`run_tulu_only.py` is Monet's and is reused unchanged. `prepare_larger_file.py` and this README were
written by Claude (Claude Code, model `claude-fable-5-2`) on 2026-12-10, which also ran the
preparation and the checks above. None of this is report text.

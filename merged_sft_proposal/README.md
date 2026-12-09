# Merged SFT run: a tentative proposal

**Status: tentative.** This folder is a proposal for the team to discuss, not a decision. No run on Tinker
has been made with it. Which parts go in, how many rows of each, and the settings of a run are all open.

## What is here

| File | What it is |
|---|---|
| `merge_sft_data.py` | Merges the team's three training sets into one file for a single SFT run |
| `test_merge_sft_data.py` | 13 unit tests on made-up rows. They need no data, no download and no Tinker key |

The three parts, one per task of the project:

| Part | Where its rows come from |
|---|---|
| code | `data/opencodeinstruct/strict/train_8000.jsonl`, made by `data_preparation/prepare_opencodeinstruct.py` |
| math | `openai/gsm8k`, configuration `main`, split `train` (7,473 rows), with Eva's conversion from the branch `eva` |
| instruction | Monet's processed rows of `allenai/tulu-3-sft-mixture`, given with `--instruction_file` (not in the repository yet) |

## What the script does

1. **Read** the rows of every part. A row must be one user message and one assistant message.
2. **Screen**: drop a row that contains the text of an IFEval, MATH-500 or MBPP problem. The benchmarks are
   read only to remove rows. The screen finds copies, not reworded problems, so every part still has to
   arrive checked by whoever prepared it.
3. **Split**: set 100 rows of every part aside as held out. They are never trained on.
4. **Mix**: drop repeated prompts, take the asked number of rows of every part, shuffle all together.
5. **Write** `train_mix.jsonl`, `held_out_mix.jsonl` and `manifest.json` (every count) to `data/merged_sft/`.

Every random choice is a hash of a fixed seed and a row's id, so two runs on the same inputs write the same files.

## How to run it

From the repository root, with the virtual environment active:

```bash
python merged_sft_proposal/test_merge_sft_data.py
python merged_sft_proposal/merge_sft_data.py --instruction_file path/to/the_instruction_file.jsonl
python merged_sft_proposal/merge_sft_data.py --parts code math        # without the instruction part
python merged_sft_proposal/merge_sft_data.py --instruction_file FILE --n_math 2000 --n_code 4000
```

Then, what a run on the mix would train on and cost. This sends nothing to Tinker and spends nothing:

```bash
python -m evaluation.train_and_publish --train_file data/merged_sft/train_mix.jsonl \
    --eval_file data/merged_sft/held_out_mix.jsonl --eval_limit 300 \
    --batch_size 32 --lr 2.4e-4 --lr_schedule linear --dry_run
```

The first run of the merge downloads one file of GSM8K (its training split, 2.3 MB) and, unless they are
cached already, the three benchmarks.

## Related change in the training script

`evaluation/train_and_publish.py` now saves the training state next to the weights for sampling. A later
training stage, such as RL, continues from the training state
(`tinker.ServiceClient().create_training_client_from_state(path)`). `--no_save_state` leaves it out.

## AI use

This folder and the change in the training script were written by Claude (Claude Code, model
`claude-fable-5-2`) on 2026-12-09. The GSM8K conversion is Eva's. None of this is report text.

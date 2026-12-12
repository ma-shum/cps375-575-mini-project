# Code for the mini-project submission (CPS 575, Option A: reinforcement learning after SFT)

This file documents the code and was written with AI (Claude Code, model `claude-fable-5-2`) on 2026-12-11. It
is not report text: the report is written by the team by hand (`PROJECT.md`). The numbers in the tables were
filled in from the JSON files of this folder by a script, not typed. `SOURCES.txt` says where every file comes
from: apart from this file, `SOURCES.txt` and `checkpoints.json`, every file is an unchanged copy.

The folder holds what made the two checkpoints below, and their evaluations. The team's other experiments are
not part of the final checkpoint and are not in this folder.

## 1. The two checkpoints

Base model `Qwen/Qwen3.5-9B-Base`, LoRA rank 32, renderer `role_colon`.

| | SFT baseline | Extension, and the final checkpoint |
|---|---|---|
| Name | `tulu-general-epoch1` | `rl-gsm8k-math45x2` |
| Path | `tinker://7086dbdf-deb9-5fa1-acd2-2408bde4a1a5:train:0/sampler_weights/tulu-general-epoch1` | `tinker://8b63eb78-7588-5bc3-83a6-a0dca38995b8:train:0/sampler_weights/rl-gsm8k-math45x2` |
| IFEval (541 prompts) | 69.57% | 79.67% |
| MATH-500 (500 problems) | 63.60% (318 right) | 86.80% (434 right) |
| MBPP (257 problems) | 75.88% (195 right) | 75.88% (195 right) |
| Evaluation file | `sft_results.json` | `extension_results.json` |

`extension_results.json` is the file that is uploaded as `submission.json`. Both files were written by
`python -m evaluation.eval_all` with the same settings: temperature 0, top_p 1.0, at most 1,024 tokens per answer
for IFEval and 4,096 for MATH-500 and MBPP, every problem (no `--limit`). Each checkpoint was evaluated once for
these files. `data/tulu_general/tulu_results.json` is another evaluation of the baseline, made by its author
with the same settings: IFEval 69.72%, the other two scores the same.

`checkpoints.json` has the paths of every stage. `rl-gsm8k-math45x2` is published and has no expiry (its run record).
`tulu-general-epoch1` is published (the first RL stage started from it under another account); its author reports that
it has no expiry.

## 2. How the final checkpoint was made

Four training stages. Each starts from the stage before it. Stages 2 to 4 are the extension.

| Stage | Checkpoint | Script | Training data (training split only) | Size | Minutes | Estimated cost | Record |
|---|---|---|---|---|---|---|---|
| 1 | SFT baseline `tulu-general-epoch1` | `sft_baseline/run_tulu_only.py` | `allenai/tulu-3-sft-mixture`: 8,000 examples (`data/tulu_general/train.jsonl`, 2,455,135 tokens) | 1 epoch, batch 16, learning rate 0.0001, rank 32 | not recorded | not recorded | `data/tulu_general/tulu_checkpoint.json` |
| 2 | `rl-gsm8k` | `rl_extension/train_rl.py` | `openai/gsm8k`, GSM8K: 7,273 problems | 40 steps x 64 problems x 8 answers, at most 512 tokens per answer | 8.7 | $6.65 | `rl_extension/runs/rl-gsm8k_20261209-211507.json` |
| 3 | `rl-gsm8k-math45` | `rl_extension/train_rl.py` | `DigitalLearningGmbH/MATH-lighteval`, MATH, levels 4 and 5: 3,789 problems | 40 steps x 64 problems x 8 answers, at most 2,048 tokens per answer | 15.0 | $25.56 | `rl_extension/runs/rl-gsm8k-math45_20261210-211905.json` |
| 4 | `rl-gsm8k-math45x2` | `rl_extension/train_rl.py` | `DigitalLearningGmbH/MATH-lighteval`, MATH, levels 4 and 5: 3,789 problems | 40 steps x 64 problems x 8 answers, at most 2,048 tokens per answer | 19.1 | $30.91 | `rl_extension/runs/rl-gsm8k-math45x2_20261210-220346.json` |

| After stage | IFEval | MATH-500 | MBPP | Evaluation file | Accuracy on the problems that the stage set aside: before it, then after it |
|---|---|---|---|---|---|
| 1 | 69.57% | 63.60% (318 right) | 75.88% (195 right) | `sft_results.json` | |
| 2 | 78.29% | 81.80% (409 right) | 76.65% (197 right) | `rl_extension/results/rl_gsm8k_results.json` | 87.0%, then 92.5% (200 problems of GSM8K) |
| 3 | 78.98% | 83.80% (419 right) | 76.26% (196 right) | `rl_extension/results/rl_gsm8k_math45_results.json` | 62.5%, then 68.5% (200 problems of MATH, levels 4 and 5) |
| 4 | 79.67% | 86.80% (434 right) | 75.88% (195 right) | `extension_results.json` | 68.5%, then 75.0% (200 problems of MATH, levels 4 and 5) |

The three RL stages together: an estimated $63.12 and 42.8 minutes. The costs are the script's own
estimates from its token counts, not Tinker's bill. Every RL stage: learning rate 1e-5, format penalty 0.1,
loss `importance_sampling`, answers sampled at temperature 1.0, seed 575. A stage sets aside 200 problems of its
training split and never trains on them; the last column is the share of them that the model gets right with
one answer each at temperature 0. Stages 3 and 4 set aside the same 200 problems.

Stages 3 and 4 also trained on the same problems: the order of the problems is fixed by `--seed` and every run
starts at its beginning, so both drew the same 2,560 of the 3,789 problems, in the same order.

What a run of `train_rl.py` does is in the header of the script and in `rl_extension/README.md`. That README was
written on 2026-12-09 and 2026-12-10 for the team's repository. It describes stage 2 (`rl-gsm8k`) and a run that
is not part of the final checkpoint, and it names scripts and result files that are not in this folder. Stages 3
and 4 were made afterwards, with the commands below. Where that README says that `--levels` was not used and
that a training state had not been tried as a start, stages 3 and 4 are the later cases: both use `--levels 4 5`
and start from a training state.

Commands, from this folder:

```bash
python -m pip install -r requirements.txt     # Python 3.11. The SFT script's header also asks for datasets==4.8.5.
# A Tinker key has to be in the environment for the commands below. No key is in any file of this folder.

# Stage 1, the SFT baseline. data/tulu_general/ holds the files of the run that made the checkpoint, and the
# script does not overwrite them: name another --directory to prepare the data and train again.
python sft_baseline/run_tulu_only.py prepare-general --renderer role_colon --directory data/tulu_general_again
python sft_baseline/run_tulu_only.py train --directory data/tulu_general_again --rank 32 --batch-size 16 --learning-rate 0.0001

# Stage 2: RL on GSM8K's training split, from the published weights of stage 1
python rl_extension/train_rl.py --load_state "tinker://7086dbdf-deb9-5fa1-acd2-2408bde4a1a5:train:0/sampler_weights/tulu-general-epoch1" --lr 1e-5 --save_every 10 --checkpoint_name rl-gsm8k

# Stage 3: RL on MATH's training split, levels 4 and 5, from the training state of stage 2
python rl_extension/train_rl.py --dataset math --levels 4 5 --max_tokens 2048 --load_state "tinker://2dc20fd6-941b-5814-92d6-7fb845bad8af:train:0/weights/rl-gsm8k" --lr 1e-5 --num_steps 40 --save_every 10 --checkpoint_name rl-gsm8k-math45

# Stage 4: the same once more, from the training state of stage 3
python rl_extension/train_rl.py --dataset math --levels 4 5 --max_tokens 2048 --load_state "tinker://246e1feb-b028-52a6-b828-f15dbec621ae:train:0/weights/rl-gsm8k-math45" --lr 1e-5 --num_steps 40 --save_every 10 --checkpoint_name rl-gsm8k-math45x2

# Evaluation: the same command for both checkpoints
python -m evaluation.eval_all --checkpoint_path "tinker://7086dbdf-deb9-5fa1-acd2-2408bde4a1a5:train:0/sampler_weights/tulu-general-epoch1" --base_model Qwen/Qwen3.5-9B-Base --output_path sft_results.json
python -m evaluation.eval_all --checkpoint_path "tinker://8b63eb78-7588-5bc3-83a6-a0dca38995b8:train:0/sampler_weights/rl-gsm8k-math45x2" --base_model Qwen/Qwen3.5-9B-Base --output_path extension_results.json
```

The values of stage 1's `train` command are those of its receipt, `data/tulu_general/tulu_checkpoint.json`. That
command saves the weights and does not publish them; the checkpoint was published by its author afterwards.
The RL script publishes its checkpoint unless `--no_publish` is given. A new run gets a new run id, so its
paths differ from the ones above: a stage prints its training-state path and writes it to its record. A rerun
draws the same problems in the same order, but the answers are sampled anew on Tinker, so its weights and
scores will not be exactly the ones here.

Checks that need no Tinker key and spend nothing. The last test of `test_train_rl.py` loads the model's tokenizer
from Hugging Face and is skipped if it cannot; the dry run downloads the data files from Hugging Face:

```bash
python rl_extension/test_train_rl.py
python evaluation/test_train_and_publish.py
python rl_extension/train_rl.py --dry_run --dataset math --levels 4 5 --max_tokens 2048 --lr 1e-5    # the plan of stages 3 and 4; nothing is sent to Tinker
```

## 3. Reused code

| Part | Where it comes from |
|---|---|
| `evaluation/eval_all.py`, `eval_ifeval.py`, `eval_math.py`, `eval_code.py`, `math_scorer.py`, `renderer_utils.py`, `run_eval.sh`, `__init__.py`, and `requirements.txt` | The course's starter repository, unchanged. |
| `evaluation/train_and_publish.py`, `evaluation/test_train_and_publish.py` | The course's starter script (a toy SFT example), adapted to train on files; its header lists what was added, and the test file is for the additions. The RL script uses its functions for saving and publishing a checkpoint and its table of prices. It did not train the SFT baseline. |
| `rl_extension/train_rl.py`, `rl_extension/test_train_rl.py` | Written for this project. The loop and the layout of a training example follow Part 3 of the course's `tinker_tutorial.ipynb` and the Tinker cookbook's `recipes/rl_loop.py`. The shape of the reward (a small penalty when the format is missing) follows the cookbook's `rl/problem_env.py`. Reading an answer and comparing it with the reference answer use the evaluation's own functions (`evaluation/renderer_utils.py`, `inspect_evals`, `math_verify`). The cookbook's math RL recipe and its environments are **not** used: `PROJECT.md` warns that the recipe mixes MATH test problems into training. More in `rl_extension/README.md`, "Where the parts come from". |
| `sft_baseline/run_tulu_only.py` | Monet's script, an unchanged copy from her branch of the team's repository. It prepared the baseline's data and trained the baseline. |
| Libraries | `tinker`, `tinker-cookbook`, `inspect-ai`, `inspect-evals`, `math-verify`, `datasets` and what they install; the versions are in `requirements.txt`. |

AI use in the code: `rl_extension/train_rl.py`, its tests and its README, the additions to
`evaluation/train_and_publish.py` with their test file, and this file were written with AI (Claude Code, model
`claude-fable-5-2`); each says so in its header. For `sft_baseline/run_tulu_only.py`, see the report's AI usage
disclosure.

## 4. Training data and the course's data rules

- **Training splits only.** The Tulu 3 mixture has one split, `train`. The RL script downloads the file of the
  training split of GSM8K and of MATH at a fixed revision, which every run record names.
- **No IFEval, MATH-500 or MBPP example is in a training file or a training prompt.** The benchmarks are read
  only to remove rows:
  - SFT baseline: the rule and the counts are in `data/tulu_general/summary.json`. The training file itself is
    `data/tulu_general/train.jsonl`; its SHA-256 is in the summary and in the checkpoint's receipt.
  - RL: a problem is dropped if it shares its text with an IFEval, MATH-500 or MBPP problem, and for MATH also if
    it shares its text with a problem of MATH's test split, of which MATH-500 is a part. The file of the test
    split is read for this comparison only. Stage 2 (GSM8K): 7,473 problems read, 0 dropped, 200 set
    aside, 7,273 to train on. Stages 3 and 4 (MATH): 7,500 problems read, 2 left out because their
    solution has no answer in a box, 3,506 left out for their level, 3 dropped for shared text, 200
    set aside, 3,789 to train on.
  - The prompts of the RL runs are the script's own wordings, four for each dataset; every run record lists
    them. A unit test checks that none shares more than 4 words in a row with the evaluation's prompt.
- The RL data is not a file in this folder: every run downloads it and screens it again.

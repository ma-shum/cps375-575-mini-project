# Code for the mini-project submission (CPS 575, Option A: reinforcement learning after SFT)

This file documents the code and was written with AI (Claude Code, model `claude-fable-5-2`) on 2026-12-11. It
is not report text: the report is written by the team by hand (`PROJECT.md`). The tables were filled in from the
JSON files of this folder by a script, not typed. `SOURCES.txt` says where every file comes from: apart from
this file, `SOURCES.txt` and `checkpoints.json`, every file is an unchanged copy.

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
for IFEval and 4,096 for MATH-500 and MBPP, every problem (no `--limit`). `checkpoints.json` has the paths of
every stage. `rl-gsm8k-math45x2` is published and has no expiry (its run record). `tulu-general-epoch1` is published (the
first RL stage started from it under another account); its author reports that it has no expiry.

The same problems, pair by pair (the extension minus the baseline):

| Benchmark | Difference in points | 95% interval | Right in both | Only in the baseline | Only in the extension | In neither | Exact p |
|---|---|---|---|---|---|---|---|
| IFEval | +10.1 | +7.1 to +13.1 | 317 | 24 | 86 | 114 | below 0.001 |
| MATH-500 | +23.2 | +19.0 to +27.4 | 303 | 15 | 131 | 51 | below 0.001 |
| MBPP | +0.0 | -3.5 to +3.5 | 184 | 11 | 11 | 51 | 1.000 |

For IFEval the four counts are of prompts on which every instruction was followed (the strict rule), and the
difference is that of the score. The intervals come from 10,000 redraws of the benchmark's problems with
replacement (seed 575); the p-value is McNemar's exact test on the two "only" counts. Both are computed with
the functions of `rl_extension/compare_results.py`. Each checkpoint was evaluated once for these files.
`data/tulu_general/tulu_results.json` is another evaluation of the baseline, made by its author: IFEval 69.72%,
the other two scores the same.

## 2. How the final checkpoint was made

Four training stages. Each starts from the stage before it. Stages 2 to 4 are the extension.

| Stage | Result | Script | Training data (training split only) | Size | Minutes | Estimated cost | Record |
|---|---|---|---|---|---|---|---|
| 1 | SFT baseline `tulu-general-epoch1` | `sft_baseline/run_tulu_only.py` | `allenai/tulu-3-sft-mixture`: 8,000 examples (`data/tulu_general/train.jsonl`, 2,455,135 tokens) | 1 epoch, batch 16, learning rate 0.0001, rank 32 | not recorded | not recorded | `data/tulu_general/tulu_checkpoint.json` |
| 2 | `rl-gsm8k` | `rl_extension/train_rl.py` | `openai/gsm8k`, GSM8K: 7,273 problems, 200 more set aside | 40 steps x 64 problems x 8 answers, at most 512 tokens per answer | 8.7 | $6.65 | `rl_extension/runs/rl-gsm8k_20261209-211507.json` |
| 3 | `rl-gsm8k-math45` | `rl_extension/train_rl.py` | `DigitalLearningGmbH/MATH-lighteval`, MATH, levels 4 and 5: 3,789 problems, 200 more set aside | 40 steps x 64 problems x 8 answers, at most 2,048 tokens per answer | 15.0 | $25.56 | `rl_extension/runs/rl-gsm8k-math45_20261210-211905.json` |
| 4 | `rl-gsm8k-math45x2` | `rl_extension/train_rl.py` | `DigitalLearningGmbH/MATH-lighteval`, MATH, levels 4 and 5: 3,789 problems, 200 more set aside | 40 steps x 64 problems x 8 answers, at most 2,048 tokens per answer | 19.1 | $30.91 | `rl_extension/runs/rl-gsm8k-math45x2_20261210-220346.json` |

The three RL stages together: an estimated $63.12 and 42.8 minutes. The costs are the script's own
estimates from its token counts, not Tinker's bill. Every RL stage: learning rate 1e-5, format penalty 0.1,
loss `importance_sampling`, answers sampled at temperature 1.0, seed 575. Accuracy on the 200 problems that a
stage set aside, before and after it (one answer each at temperature 0): stage 2 87.0% to 92.5%, stage 3 62.5% to 68.5%, stage 4
68.5% to 75.0%. Stages 3 and 4 set aside the same 200 problems; stage 2's are GSM8K problems.

What a run of `train_rl.py` does is in the header of the script and in `rl_extension/README.md`. That README was
written on 2026-12-09 and 2026-12-10 and describes the first two runs (`rl-gsm8k`, which is stage 2, and
`rl-math`). Stages 3 and 4 were made afterwards, with the commands below. Where the README says that `--levels`
was not used and that a training state had not been tried as a start, stages 3 and 4 are the later cases: both
use `--levels 4 5` and start from a training state.

Stages 3 and 4 trained on the same problems: the order of the problems is fixed by `--seed` and every run starts
at its beginning, so both drew the same 2,560 of the 3,789 problems, in the same order.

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

Checks that need no Tinker key and spend nothing. The last test of `test_train_rl.py` loads the model's tokenizer from
Hugging Face and is skipped if it cannot; the dry run downloads the data files from Hugging Face:

```bash
python rl_extension/test_train_rl.py
python rl_extension/test_compare_results.py
python rl_extension/test_compare_steps.py
python data_preparation/test_prepare_opencodeinstruct.py
python evaluation/test_train_and_publish.py
python rl_extension/train_rl.py --dry_run --dataset math --levels 4 5 --max_tokens 2048 --lr 1e-5    # the plan of stages 3 and 4; nothing is sent to Tinker
```

## 3. Reused code

| Part | Where it comes from |
|---|---|
| `evaluation/eval_all.py`, `eval_ifeval.py`, `eval_math.py`, `eval_code.py`, `math_scorer.py`, `renderer_utils.py`, `run_eval.sh`, `__init__.py`, and `requirements.txt` | The course's starter repository, unchanged. |
| `evaluation/train_and_publish.py` | The course's starter script (a toy SFT example), adapted to train on files; its header lists what was added. It made the SFT runs of section 5, not the SFT baseline. |
| `rl_extension/train_rl.py` | Written for this project. The loop and the layout of a training example follow Part 3 of the course's `tinker_tutorial.ipynb` and the Tinker cookbook's `recipes/rl_loop.py`. The shape of the reward (a small penalty when the format is missing) follows the cookbook's `rl/problem_env.py`. Reading an answer and comparing it with the reference answer use the evaluation's own functions (`evaluation/renderer_utils.py`, `inspect_evals`, `math_verify`). Saving and publishing a checkpoint, and the prices per token, come from `evaluation/train_and_publish.py`. The cookbook's math RL recipe and its environments are **not** used: `PROJECT.md` warns that the recipe mixes MATH test problems into training. More in `rl_extension/README.md`, "Where the parts come from". |
| `sft_baseline/`, `tulu_multitask_sft/` | Monet's scripts, unchanged copies from her branch. `run_tulu_only.py` is in three folders as the same file (`sft_baseline/`, `tulu_multitask_sft/`, `larger_sft/`: one SHA-256 in `SOURCES.txt`); the driver in `larger_sft/` loads the copy next to it. |
| Libraries | `tinker`, `tinker-cookbook`, `inspect-ai`, `inspect-evals`, `math-verify`, `datasets` and what they install; the versions are in `requirements.txt`. |

AI use in the code: the files written with AI say so in their header or in their folder's README (Claude Code,
model `claude-fable-5-2`): everything in `rl_extension/` and `data_preparation/`, `exploration/profile_opencodeinstruct.py`,
the additions to `evaluation/train_and_publish.py` and its test file, `larger_sft/prepare_larger_file.py` with
its README, and this file. For the scripts in `sft_baseline/` and `tulu_multitask_sft/`, see the report's AI
usage disclosure.

## 4. Training data and the course's data rules

- **Training splits only.** Tulu 3 and OpenCodeInstruct have one split, `train`. The RL script downloads the
  file of the training split of GSM8K and of MATH at a fixed revision, which every run record names.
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
- The problems that an RL run sets aside are never trained on. They come from the training split as well.

## 5. Other experiments in this folder (not part of the final checkpoint)

| Experiment | Files |
|---|---|
| Code-only SFT on 8,000 rows of `nvidia/OpenCodeInstruct` (checkpoint `strict-train-8000`, not published) | `data_preparation/` (script and tests), `exploration/` (the profile of the dataset), `data/opencodeinstruct/strict/manifest.json` (every count behind the training file), `evaluation/train_and_publish.py`, `evaluation/training_runs/strict-train-*.json` |
| RL on MATH with every level, from the SFT baseline (`rl-math`) | `rl_extension/runs/rl-math_20261209-221332.json` |
| Scores after steps 10, 20 and 30 of the first two RL runs | `rl_extension/compare_steps.py`, `rl_extension/results/*step*`, `rl_extension/README.md` |
| A larger general SFT file (20,400 rows) and the GSM8K stage on it (`tulu-general-16k-epoch1`, `tulu16k-rl-gsm8k`) | `larger_sft/` (its README was written before the run and says that no model had been trained yet), `evaluation/training_runs/tulu-general-16k-epoch1_20261210-231719.json`, `rl_extension/runs/tulu16k-rl-gsm8k_20261210-233629.json` |
| Monet's multitask SFT file (16,000 rows; `tulu-multitask-16k-epoch1`) and the three RL stages on it | `tulu_multitask_sft/`, `data/tulu_multitask_16k/` (summary and receipt, not the data), `rl_extension/runs/multitask-*.json` |
| Eva's GSM8K SFT (`gsm8k_sft`) | `supporting_results/gsm8k_sft_results.json` only: her evaluation file. Its code is not in this folder. |

Every training run that left a record here, in the order the runs were started (Monet's two SFT runs have
receipts in `data/`, without a start time):

| Started | Checkpoint | Kind | Data | Started from | Size | Minutes | Estimated cost | Published | Record |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-07 18:44 | `strict-train-200` | SFT | `data/opencodeinstruct/strict/train_200.jsonl`: 200 examples | the base model | 50 steps, batch 4 | 2.4 | $0.30 | no | `evaluation/training_runs/strict-train-200_20261207-184657.json` |
| 2026-12-07 19:23 | `strict-train-8000` | SFT | `data/opencodeinstruct/strict/train_8000.jsonl`: 8,000 examples | the base model | 250 steps, batch 32 | 10.6 | $6.34 | no | `evaluation/training_runs/strict-train-8000_20261207-193439.json` |
| 2026-12-09 15:52 | `rl-trial` | RL | GSM8K | `tulu-general-epoch1` (weights for sampling) | 2 x 16 x 8 | 0.6 | $0.10 | no | `rl_extension/runs/rl-trial_20261209-155326.json` |
| 2026-12-09 21:06 | `rl-gsm8k` | RL | GSM8K | `tulu-general-epoch1` (weights for sampling) | 40 x 64 x 8 | 8.7 | $6.65 | yes | `rl_extension/runs/rl-gsm8k_20261209-211507.json` |
| 2026-12-09 21:48 | `rl-math-trial` | RL | MATH, every level | `tulu-general-epoch1` (weights for sampling) | 2 x 16 x 8 | 1.0 | $0.17 | no | `rl_extension/runs/rl-math-trial_20261209-215004.json` |
| 2026-12-09 21:53 | `rl-math` | RL | MATH, every level | `tulu-general-epoch1` (weights for sampling) | 40 x 64 x 8 | 19.4 | $17.24 | yes | `rl_extension/runs/rl-math_20261209-221332.json` |
| 2026-12-10 21:04 | `rl-gsm8k-math45` | RL | MATH, levels 4 and 5 | `rl-gsm8k` (training state) | 40 x 64 x 8 | 15.0 | $25.56 | yes | `rl_extension/runs/rl-gsm8k-math45_20261210-211905.json` |
| 2026-12-10 21:44 | `rl-gsm8k-math45x2` | RL | MATH, levels 4 and 5 | `rl-gsm8k-math45` (training state) | 40 x 64 x 8 | 19.1 | $30.91 | yes | `rl_extension/runs/rl-gsm8k-math45x2_20261210-220346.json` |
| 2026-12-10 22:35 | `tulu-general-16k-epoch1` | SFT | `data/tulu_general_16k/train.jsonl`: 20,400 examples | the base model | 1275 steps, batch 16 | 41.7 | $10.39 | yes | `evaluation/training_runs/tulu-general-16k-epoch1_20261210-231719.json` |
| 2026-12-10 23:20 | `tulu16k-rl-gsm8k` | RL | GSM8K | `tulu-general-16k-epoch1` (training state) | 40 x 64 x 8 | 16.2 | $6.54 | yes | `rl_extension/runs/tulu16k-rl-gsm8k_20261210-233629.json` |
| 2026-12-11 09:20 | `multitask-rl-gsm8k` | RL | GSM8K | `tulu-multitask-16k-epoch1` (weights for sampling) | 40 x 64 x 8 | 22.4 | $8.33 | yes | `rl_extension/runs/multitask-rl-gsm8k_20261211-094325.json` |
| 2026-12-11 09:47 | `multitask-rl-gsm8k-math45` | RL | MATH, levels 4 and 5 | `multitask-rl-gsm8k` (training state) | 40 x 64 x 8 | 25.9 | $26.44 | yes | `rl_extension/runs/multitask-rl-gsm8k-math45_20261211-101355.json` |
| 2026-12-11 10:18 | `multitask-rl-gsm8k-math45x2` | RL | MATH, levels 4 and 5 | `multitask-rl-gsm8k-math45` (training state) | 40 x 64 x 8 | 22.6 | $30.17 | yes | `rl_extension/runs/multitask-rl-gsm8k-math45x2_20261211-104105.json` |

Together an estimated $169.14. For RL the size is steps x problems x answers.

Every evaluation in this folder (`python -m evaluation.eval_all`, the settings of section 1; in parentheses the
number of problems right):

| What | Checkpoint | IFEval | MATH-500 | MBPP | File |
|---|---|---|---|---|---|
| Untrained base model | `Qwen/Qwen3.5-9B-Base` | 62.93% | 15.20% (76) | 71.98% (185) | `supporting_results/base_model_results.json` |
| Code-only SFT on OpenCodeInstruct | `strict-train-8000` | 62.80% | 14.60% (73) | 78.21% (201) | `evaluation/training_runs/strict-train-8000_eval.json` |
| GSM8K SFT (Eva's evaluation) | `gsm8k_sft` | 52.05% | 55.80% (279) | 2.33% (6) | `supporting_results/gsm8k_sft_results.json` |
| **SFT baseline** | `tulu-general-epoch1` | 69.57% | 63.60% (318) | 75.88% (195) | `sft_results.json` |
| SFT baseline, its author's own evaluation | `tulu-general-epoch1` | 69.72% | 63.60% (318) | 75.88% (195) | `data/tulu_general/tulu_results.json` |
| RL on GSM8K, after step 10 | `rl-gsm8k-step-10` | 74.45% | 76.60% (383) | 76.65% (197) | `rl_extension/results/rl_gsm8k_step10_results.json` |
| RL on GSM8K, after step 20 | `rl-gsm8k-step-20` | 76.63% | 78.80% (394) | 76.26% (196) | `rl_extension/results/rl_gsm8k_step20_results.json` |
| RL on GSM8K, after step 30 | `rl-gsm8k-step-30` | 78.85% | 80.40% (402) | 76.26% (196) | `rl_extension/results/rl_gsm8k_step30_results.json` |
| RL on GSM8K (stage 2) | `rl-gsm8k` | 78.29% | 81.80% (409) | 76.65% (197) | `rl_extension/results/rl_gsm8k_results.json` |
| RL on MATH, every level, after step 10 | `rl-math-step-10` | 74.28% | 78.40% (392) | 76.65% (197) | `rl_extension/results/rl_math_step10_results.json` |
| RL on MATH, every level, after step 20 | `rl-math-step-20` | 76.56% | 79.60% (398) | 75.88% (195) | `rl_extension/results/rl_math_step20_results.json` |
| RL on MATH, every level, after step 30 | `rl-math-step-30` | 78.32% | 81.20% (406) | 76.26% (196) | `rl_extension/results/rl_math_step30_results.json` |
| RL on MATH, every level | `rl-math` | 78.26% | 81.20% (406) | 77.43% (199) | `rl_extension/results/rl_math_results.json` |
| Stage 3 | `rl-gsm8k-math45` | 78.98% | 83.80% (419) | 76.26% (196) | `rl_extension/results/rl_gsm8k_math45_results.json` |
| **Stage 4: the extension and final checkpoint** | `rl-gsm8k-math45x2` | 79.67% | 86.80% (434) | 75.88% (195) | `extension_results.json` |
| Larger general SFT file | `tulu-general-16k-epoch1` | 75.40% | 64.00% (320) | 74.71% (192) | `rl_extension/results/tulu16k_sft_results.json` |
| GSM8K stage on it | `tulu16k-rl-gsm8k` | 79.09% | 82.60% (413) | 75.88% (195) | `rl_extension/results/tulu16k_rl_gsm8k_results.json` |
| Multitask SFT (Monet's evaluation) | `tulu-multitask-16k-epoch1` | 74.69% | 78.00% (390) | 75.10% (193) | `supporting_results/multitask_sft_results.json` |
| GSM8K stage on it | `multitask-rl-gsm8k` | 79.34% | 80.40% (402) | 76.65% (197) | `rl_extension/results/multitask_rl_gsm8k_results.json` |
| MATH levels 4 and 5 stage on that | `multitask-rl-gsm8k-math45` | 79.15% | 82.40% (412) | 76.65% (197) | `rl_extension/results/multitask_rl_gsm8k_math45_results.json` |
| The same stage once more | `multitask-rl-gsm8k-math45x2` | 79.15% | 85.40% (427) | 76.26% (196) | `rl_extension/results/multitask_rl_gsm8k_math45x2_results.json` |

Of these files, 21 record the renderer `role_colon` in their settings. `supporting_results/gsm8k_sft_results.json`
records no renderer, and `supporting_results/base_model_results.json` holds the scores without settings. `python rl_extension/compare_results.py --no_logs` and
`python rl_extension/compare_steps.py --no_logs` print the tables of `rl_extension/README.md` that come from the
result files and the run records. Without `--no_logs` both also read Inspect's logs of the evaluations
(`evaluation/inspect-logs/`), which are not in this folder.

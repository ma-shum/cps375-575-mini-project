# RL extension (tentative)

A reward-based training stage after SFT, for the CPS 575 part of the project (Option A in `PROJECT.md`:
"Reinforcement learning | A reward-based training stage after SFT").

**Status on 2026-12-09, late evening: two runs of full size have been made from the team's SFT checkpoint,
40 steps each: one on GSM8K's problems (published as `rl-gsm8k`) and one on MATH's training split (published
as `rl-math`). The SFT checkpoint and both RL checkpoints were then evaluated on IFEval, MATH-500 and MBPP
with the same code and settings: see "Benchmark evaluations" below.** The team has not decided which
checkpoint is the final one.

This file documents the code and was written with AI (Claude Code, model `claude-fable-5-2`). It is not
report text: the report is written by the team by hand (`PROJECT.md`).

## Files

| File | What it is |
|---|---|
| `train_rl.py` | The script. Its header says what a run does, step by step. |
| `test_train_rl.py` | 24 unit tests. No key, no credits: Tinker is replaced by stand-ins. One test needs the model's tokenizer and is skipped if it cannot be loaded. |
| `compare_results.py` | Reads what the evaluation wrote for several checkpoints (the result files and Inspect's logs) and prints the tables of "Benchmark evaluations" below. No key, no credits, no network. Its header says how each number is computed. |
| `test_compare_results.py` | 13 unit tests of `compare_results.py`. They need no Inspect logs. One reads the three result files and is skipped where they are missing. |
| `runs/` | Made by a run: one JSON record per run (settings, checkpoint paths, the numbers of every step). |
| `results/` | Made by the project's evaluation (`evaluation/eval_all.py` with `--output_path`): one JSON file per evaluated checkpoint, with its path, the settings, the scores and, for every problem, an id and right or wrong (no text). |

## What a run does

1. Reads the **training split** of one dataset, at a fixed version (`--dataset`):
   - `gsm8k` (the default): 7,473 word problems whose answer is a number. Only the file of the training
     split is downloaded.
   - `math`: the 7,500 problems of MATH's training split, from `DigitalLearningGmbH/MATH-lighteval`, the copy
     of MATH that the evaluation's task reads. An answer can be a number, a fraction, an expression, an
     interval or a word. `--levels 4 5` keeps the problems of MATH's two hardest levels only (any of the
     levels 1 to 5 can be named; the default is every level).

   Drops a problem that shares its text with an IFEval, MATH-500 or MBPP problem (no problem of either dataset
   does). With `math` it also drops a problem that shares its text with a problem of MATH's **test split**,
   of which MATH-500 is a part (4 of the 7,500 do), and leaves out 2 problems whose solution has a box with
   no answer in it. The file of the test split is read for this comparison only. Sets 200 problems aside.
2. Loads the model from a checkpoint of the SFT run (`--load_state`).
3. At every step: the model answers 64 problems 8 times each, at temperature 1.
4. Reward: **1** if the evaluation's own rule finds the right answer (the response must end with a line
   `ANSWER: ...`); **0** if that line is there with another answer; **-0.1** if there is no such line.
   With `gsm8k` the line has to give the reference number. With `math` it has to give the reference answer
   as the evaluation's scorer compares answers (the three checks of `evaluation/math_scorer.py`), so `0.5`
   is right where the reference answer is `\frac{1}{2}`.
5. Each answer's advantage is its reward minus the mean of its group of 8. One training step with Tinker's
   `importance_sampling` loss. A problem whose 8 answers got the same reward is skipped. The line printed for
   a step says on how many problems all 8 answers were right (too easy to learn from) and on how many none
   was, and which share of the answers was cut off before it ended.

The held-out accuracy (200 problems set aside, one answer each at temperature 0) is measured before the first
step, every 10 steps and at the end. The run ends by saving the weights (published, no expiry) and the
training state, and by writing its record to `runs/`.

## How to use it

From the repository root, with the virtual environment active:

```bash
python rl_extension/test_train_rl.py                        # the unit tests
python rl_extension/train_rl.py --dry_run                   # the plan and its estimated cost; nothing is sent
python rl_extension/train_rl.py --dry_run --dataset math    # the same for MATH's problems
```

With a Tinker key in the environment (these reach Tinker):

```bash
# does this checkpoint start a training run? loads it and stops; nothing is sampled or trained
python rl_extension/train_rl.py --load_state "tinker://<run>/weights/<name>" --only_load

# a trial of the plumbing on the base model: 2 small steps, not published, expires after 7 days
python rl_extension/train_rl.py --from_base --num_steps 2 --problems_per_step 8 --group_size 4 --held_out 20 --ttl_days 7 --no_publish

# the extension on GSM8K's problems, with the settings of the run of 2026-12-09
python rl_extension/train_rl.py --load_state "tinker://<run>/sampler_weights/<name>" --lr 1e-5 --save_every 10 --checkpoint_name rl-gsm8k

# the extension on MATH's problems, with the settings of the second run of 2026-12-09
# (add --levels 4 5 for the two hardest levels only; that was not used)
python rl_extension/train_rl.py --dataset math --load_state "tinker://<run>/sampler_weights/<name>" --lr 1e-5 --save_every 10 --checkpoint_name rl-math
```

Then evaluate the SFT baseline and the RL checkpoint with the same command and settings
(`python -m evaluation.eval_all --checkpoint_path ... --base_model Qwen/Qwen3.5-9B-Base --output_path
rl_extension/results/<name>.json`; without `--output_path` the result goes to `evaluation/submission.json`).
The folder `rl_extension/results/` has to exist. The evaluations of 2026-12-09 are in "Benchmark evaluations"
below.

Estimated cost from the dry runs:

| Problems | Steps x problems x answers | Answers | Estimate | At most |
|---|---|---|---|---|
| GSM8K | 40 x 64 x 8 (default) | 20,480 | $13.15 | $27.91 |
| GSM8K | 20 x 64 x 8 | 10,240 | $6.59 | $13.99 |
| GSM8K | 20 x 32 x 8 | 5,120 | $3.34 | $7.12 |
| GSM8K | 2 x 8 x 4 (trial) | 64 | $0.05 | $0.10 |
| MATH, every level | 40 x 64 x 8 (default) | 20,480 | $23.39 | $52.90 |
| MATH, levels 4 and 5 | 40 x 64 x 8 | 20,480 | $23.93 | $53.44 |
| MATH, every level | 2 x 16 x 8 (trial, 20 set aside) | 256 | $0.30 | $0.68 |

The estimate assumes 200 tokens per answer for GSM8K (its own solutions have 97 on average) and 400 for MATH
(a guess made before any run). "At most" is every answer running to the limit of 512 tokens for GSM8K and
1,024 for MATH. Both count every answer as trained on. The two runs of 2026-12-09 (40 x 64 x 8 each) came to
less than their estimates, because a problem whose answers all got the same reward is skipped:

| Run | Estimated cost of the run | Tokens per sampled answer | Answers trained on, of 20,480 |
|---|---|---|---|
| GSM8K | $6.65 | 171 | 7,616 |
| MATH, every level | $17.24 | 389 | 11,856 |

The MATH trial (2 x 16 x 8) came to an estimated $0.17. In the MATH run the answers grew from 252 tokens on
average in the first 10 steps to 466 in the last 10, so later steps cost more than early ones.

Prices per million tokens, from Tinker's pricing page on 2026-12-09: $0.30 for prompts, $0.807 for sampled
tokens, $1.463 for training. A prompt is counted once for every answer to it, which may be too high. The
costs here are the script's own estimates from its token counts, not Tinker's bill.

## Benchmark evaluations (2026-12-09)

The SFT baseline and the two RL checkpoints were each evaluated once, one after the other on the same evening,
with the project's evaluation and its fixed settings (temperature 0, top_p 1.0, renderer `role_colon`, at most
1,024 tokens per answer for IFEval and 4,096 for MATH-500 and MBPP):

```bash
python -m evaluation.eval_all --checkpoint_path "<path>" --base_model Qwen/Qwen3.5-9B-Base --output_path rl_extension/results/<name>.json --log_dir evaluation/inspect-logs/<folder>
```

`--log_dir` gives Inspect's logs of an evaluation a folder of their own. The tables of this section are printed
by `compare_results.py`, which reads the three result files and, for the counts further down, these logs:

```bash
python rl_extension/compare_results.py              # no key, no network; about 15 seconds
python rl_extension/compare_results.py --no_logs    # the scores and the pairs only, from the result files
python rl_extension/test_compare_results.py         # its unit tests
```

Which evaluations it compares is the table `EVALUATIONS` at its top. The first entry is the baseline.

| Checkpoint | IFEval (541 prompts) | MATH-500 (500 problems) | MBPP (257 problems) | Result file |
|---|---|---|---|---|
| SFT baseline, `tulu-general-epoch1` | 69.6% (1.9) | 63.6% (2.2): 318 right | 75.9% (2.7): 195 right | `results/sft_results.json` |
| RL on GSM8K, `rl-gsm8k` | 78.3% (1.8) | 81.8% (1.7): 409 right | 76.7% (2.6): 197 right | `results/rl_gsm8k_results.json` |
| RL on MATH, `rl-math` | 78.3% (1.8) | 81.2% (1.7): 406 right | 77.4% (2.6): 199 right | `results/rl_math_results.json` |
| Threshold in `PROJECT.md` | 58.0% | 45.0% | 70.0% | |

In parentheses: the standard error that the evaluation reports, in points. The three checkpoint paths are in
the result files and in the list "Tried on Tinker" below. IFEval's score is the mean of four accuracies
(prompts strict, prompts loose, instructions strict, instructions loose): 63.0, 66.9, 72.8 and 75.5 for the
baseline; 73.0, 76.3, 80.7 and 83.1 for `rl-gsm8k`; 73.2, 76.5, 80.3 and 83.0 for `rl-math`.

The same problems, compared with the SFT baseline pair by pair:

| Benchmark, checkpoint | Difference in points | 95% interval | Right in both | Only in the baseline | Only in the RL checkpoint | In neither |
|---|---|---|---|---|---|---|
| IFEval, `rl-gsm8k` | +8.7 | +5.9 to +11.5 | 319 | 22 | 76 | 124 |
| IFEval, `rl-math` | +8.7 | +5.9 to +11.4 | 319 | 22 | 77 | 123 |
| MATH-500, `rl-gsm8k` | +18.2 | +14.4 to +22.2 | 306 | 12 | 103 | 79 |
| MATH-500, `rl-math` | +17.6 | +13.8 to +21.4 | 305 | 13 | 101 | 81 |
| MBPP, `rl-gsm8k` | +0.8 | -2.7 to +4.3 | 185 | 10 | 12 | 50 |
| MBPP, `rl-math` | +1.6 | -1.9 to +5.1 | 186 | 9 | 13 | 49 |

For IFEval the four counts are of prompts on which every instruction was followed (the strict rule), and the
difference is that of the final score. The counts can be recounted from the result files. The intervals come
from drawing the benchmark's problems again with replacement 10,000 times, the same draw for both checkpoints
(`compare_results.py`, seed 575). It also prints an exact two-sided p-value for the two "only in" counts of
every row (McNemar's test): below 0.001 in the four rows of IFEval and MATH-500, 0.832 and 0.523 in the two
rows of MBPP.

How to read these numbers:

- On IFEval and on MATH-500 both RL checkpoints are above the SFT baseline by several standard errors. On
  MBPP the differences are inside the noise.
- The two RL checkpoints do not differ from each other by more than noise. On MATH-500, 394 problems are right
  in both, 15 only in `rl-gsm8k` and 12 only in `rl-math`; on IFEval's strict prompts 375, 20 and 21; on MBPP
  196, 1 and 3. The run on GSM8K cost an estimated $6.65, the run on MATH $17.24.
- Each checkpoint was evaluated once. How much a score moves from one evaluation to the next was not measured
  here; the baseline's three scores are within 0.1 points of its author's own evaluation (69.7, 63.6, 75.9).
- These are the three public benchmarks. Nothing here says how the checkpoints do on other benchmarks.
- The RL runs trained on training splits only, and every training problem was screened for copies of the
  IFEval, MATH-500 and MBPP problems (see "What a run does"). The prompt wordings of the RL runs are this
  script's own; what they share with the evaluation's prompt is the form of the last line, `ANSWER: ...`.

Counts from Inspect's logs of the three evaluations (`evaluation/inspect-logs/`, which is not in the
repository), made by `compare_results.py`. It takes numbers and labels from a log and prints counts only. It
prints more rows than are shown here: MATH-500 by subject, and IFEval by the number of instructions of a
prompt and by group of instructions:

| | SFT baseline | `rl-gsm8k` | `rl-math` |
|---|---|---|---|
| MATH-500: answers that ran to the limit of 4,096 tokens | 34 | 8 | 5 |
| MATH-500: answers in which the scorer finds no answer line (those at the limit included) | 39 | 8 | 5 |
| MATH-500: tokens per answer, median | 208 | 404 | 419 |
| MATH-500: answers shorter than 150 tokens | 154 | 12 | 9 |
| MATH-500: right among the 461 problems where the baseline ended with an answer line | 318 | 386 | 385 |
| MATH-500: right among the other 39 problems | 0 | 23 | 21 |
| MATH-500: right at level 1 (43 problems) | 39 | 41 | 41 |
| MATH-500: right at level 2 (90 problems) | 83 | 86 | 86 |
| MATH-500: right at level 3 (105 problems) | 80 | 99 | 98 |
| MATH-500: right at level 4 (128 problems) | 74 | 101 | 99 |
| MATH-500: right at level 5 (134 problems) | 42 | 82 | 82 |
| IFEval: answers that ran to the limit of 1,024 tokens | 60 | 12 | 13 |
| IFEval: strict passes among the 60 prompts where the baseline ran to the limit | 23 | 40 | 40 |
| IFEval: strict passes among the other 481 prompts | 318 | 355 | 356 |
| IFEval: tokens per answer, median | 169 | 212 | 206 |
| MBPP: tokens per answer, mean | 47 | 48 | 48 |

Each of the three evaluations sent 318,159 prompt tokens; they sampled 417,693, 419,685 and 414,716 tokens.
At the prices given above that is an estimated $0.43 each, $1.30 for the three.

## Where the parts come from

- The loop and the layout of a training example: Part 3 of the course's `tinker_tutorial.ipynb` and the Tinker
  cookbook's `recipes/rl_loop.py`. Learning rate 4e-5 is theirs as well.
- The shape of the reward (a small penalty when the format is missing): the cookbook's `rl/problem_env.py`.
- Reading a response: the evaluation's own `strip_thinking` (`evaluation/renderer_utils.py`) and
  `extract_answer` (`inspect_evals`, used by `evaluation/math_scorer.py`).
- For MATH, the reference answer of a problem: what stands in the last `\boxed{...}` of its solution, taken
  with the two functions that the evaluation's task uses (`last_boxed_only_string`, `remove_boxed`).
- For MATH, the comparison of an answer with the reference answer: the calls of `evaluation/math_scorer.py`
  in the same order (`parse` and `verify` of `math_verify`, then `is_equiv` and `is_equiv_sympy` of
  `inspect_evals`). A unit test asks that scorer itself and requires the same verdict.
- Saving and the price of training: `evaluation/train_and_publish.py`.
- Written for this project: loading the training split only, the screen against the benchmarks and against
  MATH's test split, the problems set aside, the four prompt wordings for each dataset, the comparison of
  numbers, the plan with its cost estimate, the held-out accuracy, the record of a run, and the tests.
- Not used: the cookbook's math RL recipe and its environments. `PROJECT.md` warns that the recipe mixes MATH
  test problems into training.

## Choices that the team may want to change

- **Task: math problems.** RL on code (reward from unit tests) would need generated code to be run safely.
- **Problems: GSM8K, or MATH's training split.** In the GSM8K run of 2026-12-09 little was left to learn from
  after the first steps: in its last 10 steps all 8 answers were right on 517 of 640 problems, and such a
  problem is skipped. MATH's problems are harder, and they are of the kind that MATH-500 asks: in the last 10
  steps of the MATH run all 8 answers were right on 326 of 640 problems, and 270 still gave signal.
  `--levels` narrows the problems to chosen levels; neither run used it.
- **Prompts: four wordings for each dataset, written for this script**, not the wording of the evaluation's
  prompt. A unit test checks that no wording shares more than 4 words in a row with it.
- **Reward with `gsm8k`: a plain number is required** after `ANSWER:` (`$` and commas are allowed).
  **With `math`: what the evaluation's scorer accepts**, which is more lenient: text or a unit around the
  right answer can pass there, and so it passes here.
- **Start: a checkpoint of the SFT run.** Tinker starts a run from weights saved for sampling
  (`/sampler_weights/` in the path), also from a published checkpoint of another account: both tried on
  2026-12-09 with `--only_load`, and the run of full size started from such a checkpoint. A training state
  (`/weights/` in the path) has not been tried with this script.
- **Sizes:** 40 steps x 64 problems x 8 answers; at most 512 tokens per answer for GSM8K and 1,024 for MATH.
- **Learning rate:** the default is 4e-5. The run of 2026-12-09 used 1e-5, which is the default of the
  cookbook's math RL recipe (only that number is taken from the recipe).
- **`--levels` and the problems set aside.** The 200 problems are set aside after the levels are chosen. The
  held-out accuracies of two runs with different `--levels`, or of a GSM8K run and a MATH run, are measured
  on different problems and cannot be compared with each other.

## What is checked, and what is not

Checked on 2026-12-09, offline and with an empty key:

- the 24 unit tests pass. They fail on each of 30 deliberately broken versions of the code for MATH (one of
  the three checks left out, the comparison not passed on to a step or to a held-out measurement, the levels
  ignored, a wording that copies the evaluation's prompt, and others). Earlier the same day the 17 tests of
  the first version failed on each of 18 broken versions, and the tests of the two counts added later
  (problems with every answer right, problems with none right) on each of 9;
- the unit test of the MATH comparison asks the project's own scorer about 29 made-up pairs of an answer and
  a reference answer, and requires the same verdict on every pair;
- with `gsm8k`, the reward grades GSM8K's own solution, written with a final `ANSWER:` line, as right for all
  7,473 problems; as "line, not right" when the number is changed; and finds no answer line in GSM8K's own
  layout;
- with `math`, the reward grades the reference answer, written on a final `ANSWER:` line, as right for all
  7,498 problems that have one (11 seconds in all). Given the reference answer of the next problem instead, it
  says "right" for 63 of the 7,498; for 55 of these the two reference answers are the same text (7
  milliseconds per answer);
- none of the 500 MATH-500 problems is in MATH's training split, and all 500 are in its test split. After the
  screen, no training problem has the text of a test-split problem;
- the dry runs above. The plan that a dry run prints for GSM8K is, line for line, the plan that the GSM8K run
  of 2026-12-09 printed before the MATH option was added;
- after the MATH trial and the MATH run, the project's own scorer graded again the 15 held-out answers that
  their records keep whole (a record keeps at most 2,000 characters of an answer): the same verdict as in
  the record for each of them.

Checked for `compare_results.py` on 2026-12-09, offline:

- its 13 unit tests pass, and they fail on each of 47 deliberately broken versions of the script (a count
  taken from the wrong column, redraws that are not paired, a 90% interval, a one-sided p-value, a limit that
  is off by one, a split made by another checkpoint than the baseline, and others);
- a run of it on the three evaluations prints the numbers of every table in "Benchmark evaluations": a script
  compared the 26 table rows that hold its numbers (all but the row of thresholds), and the numbers in the
  running text were compared by eye;
- the unit tests cover its stops: a result file whose samples do not give the score in the file, or that
  lacks a benchmark; two result files with different problems; a log that disagrees with the result file; a
  sample that failed in the evaluation. Not covered by a test: the reading of the log files themselves
  (`read_logs`), the printing, and the stop when two evaluations were made with different settings.

Tried on Tinker on 2026-12-09:

- the two `--only_load` checks named above;
- with GSM8K's problems, one trial of 2 steps (16 problems x 8 answers, 20 problems set aside, started from a
  published SFT checkpoint of another account; not published, expires after 7 days);
- with GSM8K's problems, one run of full size, with the third command above: 40 steps x 64 problems x 8
  answers, learning rate 1e-5, started from the team's published SFT checkpoint
  `tinker://7086dbdf-deb9-5fa1-acd2-2408bde4a1a5:train:0/sampler_weights/tulu-general-epoch1`. It took 8.7
  minutes; a step took about 13 seconds. Publishing, saving without an expiry and the checkpoints of
  `--save_every` worked. Its checkpoint:
  `tinker://2dc20fd6-941b-5814-92d6-7fb845bad8af:train:0/sampler_weights/rl-gsm8k` (published, no expiry).
  Its record: `runs/rl-gsm8k_20261209-211507.json`;
- with MATH's problems, one trial of 2 steps (16 problems x 8 answers, 20 problems set aside, from the same
  SFT checkpoint; not published, expires after 7 days). It was the first time that the script sampled and
  graded a model's answers to MATH problems. Its record: `runs/rl-math-trial_20261209-215004.json`;
- with MATH's problems, one run of full size, with the fourth command above: the same sizes, learning rate
  and SFT checkpoint as the GSM8K run, every level, at most 1,024 tokens per answer. It took 19.4 minutes; a
  step took about 29 seconds. Its checkpoint:
  `tinker://b90126f7-9f9c-5e17-9975-f80c8f28e7ee:train:0/sampler_weights/rl-math` (published, no expiry).
  Its record: `runs/rl-math_20261209-221332.json`.

Numbers of the GSM8K run, from its record:

| After step | 0 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| Held-out accuracy (200 GSM8K problems, temperature 0) | 87.0% | 92.5% | 93.5% | 93.5% | 92.5% |

| Steps | 1 to 10 | 11 to 20 | 21 to 30 | 31 to 40 |
|---|---|---|---|---|
| Sampled answers that were right (temperature 1) | 72.1% | 88.6% | 92.2% | 93.4% |
| Problems with signal, of 640 | 462 | 238 | 136 | 116 |
| Problems with all 8 answers right, of 640 | 156 | 396 | 494 | 517 |
| Tokens per sampled answer | 120 | 168 | 196 | 200 |

Numbers of the MATH run, from its record:

| After step | 0 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| Held-out accuracy (200 problems of MATH's training split, temperature 0) | 51.5% | 68.5% | 69.0% | 68.5% | 70.0% |
| Held-out answers with an answer line | 81.0% | 92.5% | 91.0% | 91.0% | 92.5% |
| Held-out answers cut off at 1,024 tokens | 10.5% | 7.0% | 9.0% | 9.0% | 8.5% |
| Tokens per held-out answer | 287 | 393 | 485 | 492 | 493 |

| Steps | 1 to 10 | 11 to 20 | 21 to 30 | 31 to 40 |
|---|---|---|---|---|
| Sampled answers that were right (temperature 1) | 41.7% | 63.8% | 65.8% | 71.9% |
| Sampled answers with an answer line | 93.7% | 96.9% | 95.7% | 95.8% |
| Sampled answers cut off at 1,024 tokens | 1.5% | 2.3% | 4.1% | 4.3% |
| Problems with signal, of 640 | 510 | 374 | 328 | 270 |
| Problems with all 8 answers right, of 640 | 55 | 212 | 267 | 326 |
| Tokens per sampled answer | 252 | 382 | 454 | 466 |

How to read these numbers:

- A held-out accuracy on 200 problems has a standard error of about 2 points at GSM8K's values and of about
  3.5 points at MATH's. The gain of the MATH run (from 51.5% to 70.0% on the same 200 problems) is several
  times that, and nearly all of it came in the first 10 steps. The gain of the GSM8K run (from 87.0% to
  92.5%) is not far above it.
- After step 10 the held-out accuracy no longer moves by more than 2 problems of 200 in the GSM8K run and by
  more than 3 of 200 in the MATH run. Of the steps' estimated cost, $1.84 of $6.48 (GSM8K) and $3.46 of $16.85
  (MATH) fell on the first 10 steps. Held-out accuracy was measured every 10 steps only, so the records do
  not say where within the first 10 steps the gain came. Whether the benchmark scores were reached as early
  is not known: the checkpoints saved after steps 10, 20 and 30 were not evaluated.
- The held-out problems of a run come from the training split of its own dataset. They are asked with this
  script's prompt wordings and with at most 512 or 1,024 tokens per answer. The benchmark asks other
  problems, with another prompt, and allows 4,096 tokens. In its author's evaluation the SFT checkpoint has
  63.6% on MATH-500, more than its 51.5% on these 200 problems before RL, so part of the gain may be the
  model getting used to this script's prompts. **What the runs did to IFEval, MATH-500 and MBPP, measured
  with the evaluation's own prompts, is in "Benchmark evaluations" above.**
- In the MATH run the answers became nearly twice as long, and more of them end with an answer line. Before
  RL 19% of the held-out answers had no answer line that the evaluation's rule finds. 10.5% were cut off at
  the token limit, so at least 8.5% ended on their own without the line (one answer in the trial's record
  gives its answer in a box instead).
- In the line that is printed for a step, "signal", "all right" and "all wrong" need not add up to the number
  of problems: a problem whose 8 answers are all wrong still has signal if some of them have an answer line
  and others have none.
- Once in the MATH run (while the answers of step 38 were graded) a comparison ran into the time limit of
  `math_verify`, the library of the scorer's first check, which then prints "Timeout during comparison".
  That check counts as a no, and the run went on.

Not tried: a second evaluation of any checkpoint; a run with `--levels`; a run with another learning rate or
another number of steps; a start from a training state (`/weights/`); how Tinker bills the prompt when
several answers are sampled. Sampling is not seeded, so two runs with the same settings differ.

The 200 problems set aside are kept out of RL. They are not necessarily new to the SFT model: an SFT run on
the same dataset may have trained on them. (The SFT checkpoint used on 2026-12-09 was trained on a Tulu mix
without math-like tasks, as its author describes it; that was not checked here.)

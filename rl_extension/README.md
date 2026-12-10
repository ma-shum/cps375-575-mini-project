# RL extension (tentative)

A reward-based training stage after SFT, for the CPS 575 part of the project (Option A in `PROJECT.md`:
"Reinforcement learning | A reward-based training stage after SFT").

**Status on 2026-12-09, evening: unit tests, dry runs, two load-only checks on Tinker and one trial of 2 steps
on Tinker. No run of full size has been made with it.** The team has not decided on it.

This file documents the code and was written with AI (Claude Code, model `claude-fable-5-2`). It is not
report text: the report is written by the team by hand (`PROJECT.md`).

## Files

| File | What it is |
|---|---|
| `train_rl.py` | The script. Its header says what a run does, step by step. |
| `test_train_rl.py` | 18 unit tests. No network, no key, no credits: Tinker is replaced by stand-ins. |
| `runs/` | Made by a run: one JSON record per run (settings, checkpoint paths, the numbers of every step). |

## What a run does

1. Reads GSM8K's **training split** (7,473 word problems; only that one file is downloaded, at a fixed
   version). Drops a problem that shares its text with an IFEval, MATH-500 or MBPP problem (none does).
   Sets 200 problems aside.
2. Loads the model from the training state of the SFT run (`--load_state`).
3. At every step: the model answers 64 problems 8 times each, at temperature 1.
4. Reward: **1** if the evaluation's own rule finds the right number (the response must end with a line
   `ANSWER: ...`); **0** if that line is there with another answer; **-0.1** if there is no such line.
5. Each answer's advantage is its reward minus the mean of its group of 8. One training step with Tinker's
   `importance_sampling` loss. A problem whose 8 answers got the same reward is skipped. The line printed for
   a step says on how many problems all 8 answers were right (too easy to learn from) and on how many none was.

The held-out accuracy (200 problems set aside, one answer each at temperature 0) is measured before the first
step, every 10 steps and at the end. The run ends by saving the weights (published, no expiry) and the
training state, and by writing its record to `runs/`.

## How to use it

From the repository root, with the virtual environment active:

```bash
python rl_extension/test_train_rl.py                 # the unit tests
python rl_extension/train_rl.py --dry_run            # the plan and its estimated cost; nothing is sent
```

With a Tinker key in the environment (these reach Tinker):

```bash
# does this checkpoint start a training run? loads it and stops; nothing is sampled or trained
python rl_extension/train_rl.py --load_state "tinker://<run>/weights/<name>" --only_load

# a trial of the plumbing on the base model: 2 small steps, not published, expires after 7 days
python rl_extension/train_rl.py --from_base --num_steps 2 --problems_per_step 8 --group_size 4 --held_out 20 --ttl_days 7 --no_publish

# the extension
python rl_extension/train_rl.py --load_state "tinker://<run>/weights/<name>" --checkpoint_name rl-math
```

Then evaluate the SFT baseline and the RL checkpoint with the same command and settings
(`python -m evaluation.eval_all --checkpoint_path ... --base_model Qwen/Qwen3.5-9B-Base`).

Estimated cost from the dry runs (200 tokens per answer assumed; GSM8K's own solutions have 97 on average):

| Steps x problems x answers | Answers | Estimate | At most (every answer 512 tokens) |
|---|---|---|---|
| 40 x 64 x 8 (default) | 20,480 | $13.15 | $27.91 |
| 20 x 64 x 8 | 10,240 | $6.59 | $13.99 |
| 20 x 32 x 8 | 5,120 | $3.34 | $7.12 |
| 2 x 8 x 4 (trial) | 64 | $0.05 | $0.10 |

Prices per million tokens, from Tinker's pricing page on 2026-12-09: $0.30 for prompts, $0.807 for sampled
tokens, $1.463 for training. A prompt is counted once for every answer to it, which may be too high.

## Where the parts come from

- The loop and the layout of a training example: Part 3 of the course's `tinker_tutorial.ipynb` and the Tinker
  cookbook's `recipes/rl_loop.py`. Learning rate 4e-5 is theirs as well.
- The shape of the reward (a small penalty when the format is missing): the cookbook's `rl/problem_env.py`.
- Reading a response: the evaluation's own `strip_thinking` (`evaluation/renderer_utils.py`) and
  `extract_answer` (`inspect_evals`, used by `evaluation/math_scorer.py`).
- Saving and the price of training: `evaluation/train_and_publish.py`.
- Written for this project: loading the training split only, the screen against the benchmarks, the problems
  set aside, the four prompt wordings, the comparison of numbers, the plan with its cost estimate, the
  held-out accuracy, the record of a run, and the tests.
- Not used: the cookbook's math RL recipe and its environments. `PROJECT.md` warns that the recipe mixes MATH
  test problems into training.

## Choices that the team may want to change

- **Task: math word problems.** RL on code (reward from unit tests) would need generated code to be run safely.
- **Prompts: four wordings written for this script**, not the wording of the evaluation's prompt. A unit test
  checks that no wording shares more than 4 words in a row with it.
- **Reward: a plain number is required** after `ANSWER:` (`$` and commas are allowed). MATH-500 answers are
  often expressions, so what this teaches about MATH-500 is the final line more than the content.
- **Start: a checkpoint of the SFT run.** Tinker starts a run from weights saved for sampling
  (`/sampler_weights/` in the path), also from a published checkpoint of another account: both tried on
  2026-12-09 with `--only_load`, which loads a path without sampling or training. A training state
  (`/weights/` in the path) has not been tried with this script.
- **Sizes:** 40 steps x 64 problems x 8 answers, at most 512 tokens per answer.

## What is checked, and what is not

Checked on 2026-12-09, offline and with an empty key:

- the 18 unit tests pass. The 17 tests of the first version failed on each of 18 deliberately broken versions
  of the script; the tests of the two counts added later (problems with every answer right, problems with
  none right) fail on each of 9 broken versions of that counting;
- the reward grades GSM8K's own solution, written with a final `ANSWER:` line, as right for all 7,473
  problems; as "line, not right" when the number is changed; and finds no answer line in GSM8K's own layout;
- the dry runs above.

Tried on Tinker on 2026-12-09: the two `--only_load` checks named above, and one trial of 2 steps (16 problems
x 8 answers, 20 problems set aside, started from a published SFT checkpoint of another account; not published,
expires after 7 days). Loading, sampling, the `importance_sampling` step, the held-out accuracy and saving ran
without an error; a step took 12 to 17 seconds.

Not tried: publishing, saving without an expiry, the checkpoints of `--save_every`, a run of full size and the
time of its steps, and how Tinker bills the prompt when several answers are sampled. Sampling is not seeded,
so two runs with the same settings differ.

The 200 problems set aside are kept out of RL. They are not necessarily new to the SFT model: an SFT run on
GSM8K may have trained on them.

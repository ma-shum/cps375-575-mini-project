"""
Reinforcement learning on math problems: a training stage after SFT (the CPS 575 extension).

TENTATIVE: prepared for the team to discuss. Tried on Tinker so far (2026-12-09): two load-only checks; with
GSM8K's problems one trial of 2 steps and one run of full size (40 steps of 64 problems with 8 answers each;
its checkpoint is published as "rl-gsm8k"); with --dataset math, which was added after that run, one trial of
2 steps and one run of the same full size (published as "rl-math"). Both checkpoints and the SFT baseline
were then evaluated on IFEval, MATH-500 and MBPP: see README.md, "Benchmark evaluations"; the result files
are in rl_extension/results/. After the MATH run only this header and one comment were changed.

What a run does, in five steps:

    1. Problems   The training split of one dataset (--dataset):
                    gsm8k   7,473 word problems whose answer is a number (the default);
                    math    the 7,500 problems of MATH's training split, whose answer can be a number, a
                            fraction, an expression, an interval or a word. --levels keeps the problems of
                            some of MATH's five levels of difficulty only.
                  A problem is dropped if it shares its text with an IFEval, MATH-500 or MBPP problem. With
                  math it is also dropped if it shares its text with a problem of MATH's test split, of
                  which MATH-500 is a part. --held_out problems are set aside and never trained on.
    2. Start      The model is loaded from a checkpoint of an SFT run (--load_state).
    3. Sample     At every step the current model answers --problems_per_step problems, each of them
                  --group_size times, with randomness (temperature 1).
    4. Reward     An answer gets 1 if the evaluation's own rule finds the right answer in it. That rule: the
                  response must end with a line "ANSWER: ...", and nothing may follow that line. With gsm8k
                  the line has to give the reference number. With math it has to give the reference answer
                  as the evaluation's scorer compares answers (the three checks of evaluation/
                  math_scorer.py), so that "0.5" is right where the reference answer is one half written
                  as a fraction. An answer gets 0 if the line is there with another answer, and -0.1
                  (--format_penalty) if the evaluation would find no answer at all.
    5. Learn      An answer's advantage is its reward minus the mean reward of its group. One training step
                  makes the answers with a positive advantage more likely and the others less likely. A
                  problem whose answers all got the same reward teaches nothing and is skipped.

Before the first step, after the last one and after every --eval_every steps, the model answers the problems
that were set aside, once each and without randomness. The share it gets right is the held-out accuracy.

Written at the end: the weights for sampling (published unless --no_publish), the training state, and a
record of the run in rl_extension/runs/ with the numbers of every step. evaluation/checkpoint_info.json,
which the SFT script writes, is left alone.

Usage, from the repository root with the virtual environment active:
    # What a run would do and cost. Sends nothing to Tinker and spends nothing.
    python rl_extension/train_rl.py --dry_run
    python rl_extension/train_rl.py --dry_run --dataset math

    # Can this checkpoint start a training run? Loads it and stops: no sampling, no training.
    python rl_extension/train_rl.py --load_state "tinker://<run>/weights/<name>" --only_load

    # A trial of the script itself on the base model: 2 small steps, nothing published, expires after 7 days
    python rl_extension/train_rl.py --from_base --num_steps 2 --problems_per_step 8 --group_size 4 \
        --held_out 20 --ttl_days 7 --no_publish

    # The extension: continue from a checkpoint of the SFT baseline, on GSM8K's problems
    python rl_extension/train_rl.py --load_state "tinker://<run>/weights/<name>" --checkpoint_name rl-gsm8k

    # The same on MATH's problems, which are harder; with --levels 4 5, on its two hardest levels only
    python rl_extension/train_rl.py --dataset math --load_state "tinker://<run>/weights/<name>" \
        --checkpoint_name rl-math

Where the parts come from:
    - The loop (sample, reward, advantage, Tinker's importance_sampling loss) and the layout of a training
      example follow Part 3 of the course's tinker_tutorial.ipynb and the Tinker cookbook's recipes/rl_loop.py.
    - The shape of the reward (right answer 1, and a small penalty when the format is missing) follows the
      cookbook's ProblemEnv (rl/problem_env.py), whose penalty is 0.1 as well.
    - The reward reads a response with the evaluation's own functions: strip_thinking (evaluation/
      renderer_utils.py) and extract_answer (inspect_evals, which evaluation/math_scorer.py uses).
    - For MATH, the reference answer of a problem is taken as the evaluation's task takes it (what stands in
      the last box of the solution), and an answer is compared with it by the calls of evaluation/
      math_scorer.py: math_verify's parse and verify, then is_equiv and is_equiv_sympy of inspect_evals. A
      unit test compares the result with that scorer's own verdict.
    - Saving, and the price of training, come from evaluation/train_and_publish.py.
    - Written for this project: loading the training split only, the screen against the benchmarks and
      against MATH's test split, the problems set aside, the wordings of the prompts, the comparison of
      numbers, the plan with its cost estimate, the held-out accuracy and the record of a run.

Course rules that this script is built around (PROJECT.md):
    1. Train only on a dataset's training split. Of GSM8K, only the file of the training split is downloaded.
       Of MATH, the file of the training split is the only one that problems are taken from.
    2. Never use an IFEval, MATH-500 or MBPP example in training, also not as a prompt for RL. Step 1 reads the
       benchmarks only to REMOVE problems, and it prints counts only. The same holds for the file of MATH's
       test split, which contains the MATH-500 problems. The prompts are worded for this script: the wording
       of the evaluation's prompt is not copied (a unit test compares them).
    3. Check the data of a recipe you reuse. The cookbook's math RL recipe, which mixes in MATH test problems,
       is not used: no environment and no dataset of the cookbook is loaded here.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-09.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY))  # lets the evaluation folder be imported when this file is run by its path

import tinker
import torch
from inspect_evals.math.utils import extract_answer  # how the evaluation finds the answer in a response
from inspect_evals.math.utils import last_boxed_only_string, remove_boxed  # how it takes a MATH problem's target
from inspect_evals.math.utils import is_equiv, is_equiv_sympy, normalize_final_answer  # two of the three checks
from math_verify import parse, verify                # of evaluation/math_scorer.py, and the third one
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.renderer_utils import strip_thinking  # how the evaluation removes thinking from a response
from evaluation.train_and_publish import MODEL, PRICE_PER_MILLION_TOKENS, evaluation_steps, save_checkpoints


# ---------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------

LOSS_FN = "importance_sampling"     # Tinker's loss for RL, as in the tutorial: a policy gradient
SAMPLING_TEMPERATURE = 1.0          # answers are drawn from the model's own distribution (the cookbook's loop
                                    # does the same; the tutorial samples at 0.7)
ASSUMED_TOKENS_PER_ANSWER = 200     # for the cost estimate before a run only; a run counts the real tokens
ASSUMED_TOKENS_PER_MATH_ANSWER = 400    # the same for --dataset math: a guess; the run of 2026-12-09 had 389
MAX_TOKENS = {"gsm8k": 512, "math": 1024}   # --max_tokens when it is not given: MATH solutions are longer
INTERMEDIATE_TTL_DAYS = 7           # a checkpoint saved during a run, or after a run that failed, expires
N_EXAMPLES_KEPT = 3                 # answers kept in the record at every held-out measurement, for reading

# Dollars per million tokens, from the "Models & Pricing" page of Tinker's documentation, read on 2026-12-09.
# Only the cost estimates use them.
PRICE_PROMPT = 0.30                         # tokens of a prompt that the model answers
PRICE_SAMPLED = 0.807                       # tokens that the model generates
PRICE_TRAINED = PRICE_PER_MILLION_TOKENS    # tokens of a training step

GSM8K_DATASET = "openai/gsm8k"
GSM8K_TRAIN_FILE = "main/train-00000-of-00001.parquet"         # configuration "main", split "train"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"    # the dataset's version on 2026-12-09
GSM8K_TRAIN_ROWS = 7473             # the size of the training split; any other number stops the script

# For --dataset math: the copy of the MATH dataset that the evaluation's task reads. MATH-500 is a part of its
# test split, so the file of the test split is read only to drop training problems, and never to train.
MATH_DATASET = "DigitalLearningGmbH/MATH-lighteval"
MATH_TRAIN_FILE = "data/train-00000-of-00001.parquet"          # split "train"
MATH_TEST_FILE = "data/test-00000-of-00001.parquet"            # split "test"
MATH_REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"     # the dataset's version on 2026-12-07
MATH_TRAIN_ROWS = 7500              # the size of the training split; any other number stops the script

# The project's benchmarks: (dataset, configuration, the column with a problem's text). Every split is read.
BENCHMARKS = (
    ("google/IFEval", None, "prompt"),
    ("HuggingFaceH4/MATH-500", None, "problem"),
    ("google-research-datasets/mbpp", "sanitized", "prompt"),
    ("google-research-datasets/mbpp", "full", "text"),
)

# Four ways to ask for the same thing, so that the model learns to follow the instruction and not one
# template. A problem always gets the same wording (see prompt_messages).
PROMPT_WORDINGS = (
    "Here is a word problem. Work it out one step at a time, and finish with a last line of the form "
    '"ANSWER: <number>", where <number> is the final answer as a plain number without units.\n\n{question}',
    "{question}\n\nShow your reasoning. Then give the final answer on the last line, written as "
    '"ANSWER: <number>": a plain number, without units. Write nothing after that line.',
    "Work through this problem and explain each step briefly.\n\n{question}\n\n"
    'End your reply with the line "ANSWER: <number>", giving only the number.',
    "Question: {question}\n\nThink it through carefully. When you are done, put the final answer alone on "
    'the last line, in the form "ANSWER: <number>".',
)

# The same four for --dataset math, where an answer can be a fraction, an expression, an interval or a word.
MATH_PROMPT_WORDINGS = (
    "Here is a math problem. Work it out one step at a time, and finish with a last line of the form "
    '"ANSWER: <answer>", where <answer> is the final answer by itself, in its simplest form.\n\n{question}',
    "{question}\n\nShow your reasoning. Then give the final answer on the last line, written as "
    '"ANSWER: <answer>": the answer by itself, simplified, with LaTeX where it is needed and without \\boxed. '
    "Write nothing after that line.",
    "Work through this problem and explain each step briefly.\n\n{question}\n\n"
    'End your reply with the line "ANSWER: <answer>", giving only the final answer in its simplest form.',
    "Problem: {question}\n\nThink it through carefully. When you are done, put the final answer alone on "
    'the last line, in the form "ANSWER: <answer>".',
)

RUN_DIR = Path(__file__).resolve().parent / "runs"


# ---------------------------------------------------------------------------------------------------------
# Step 1. Problems
# ---------------------------------------------------------------------------------------------------------

def gold_number_text(gsm8k_answer):
    """The final answer of a GSM8K row, which is the text after "####": "... #### 1,000" gives "1,000"."""
    return gsm8k_answer.split("####")[-1].strip()


def load_gsm8k_train():
    """GSM8K's training split as a list of {"id", "question", "gold"}; "gold" is the right answer as text.

    Only the file of the training split is read, at a fixed version of the dataset, so a problem of the test
    split cannot get in. The worked solutions of GSM8K are not used: RL needs the question and the final
    number only.
    """
    import pandas as pd                           # imported here so that the unit tests need neither
    from huggingface_hub import hf_hub_download   # the libraries nor a download

    path = hf_hub_download(repo_id=GSM8K_DATASET, repo_type="dataset", filename=GSM8K_TRAIN_FILE,
                           revision=GSM8K_REVISION)
    rows = pd.read_parquet(path).to_dict("records")
    if len(rows) != GSM8K_TRAIN_ROWS:
        sys.exit(f"GSM8K's training split has {GSM8K_TRAIN_ROWS} rows, but this file has {len(rows)}.")
    problems = [{"id": f"gsm8k-train-{position}", "question": row["question"], "gold": gold_number_text(row["answer"])}
                for position, row in enumerate(rows)]
    unusable = [problem["id"] for problem in problems
                if not problem["question"].strip() or to_number(problem["gold"]) is None]
    if unusable:
        sys.exit(f"{len(unusable)} GSM8K rows have no question or no number as their answer, first {unusable[0]}.")
    return problems


def boxed_answer(solution):
    """The final answer of a MATH solution: what stands in its last \\boxed{...}. The evaluation's task takes a
    problem's target with the same two functions. None if there is no box, or nothing in it."""
    try:
        answer = remove_boxed(last_boxed_only_string(solution))
    except (AssertionError, TypeError):     # no box at all, or one that is not closed
        return None
    return answer if answer.strip() else None


def math_level(text):
    """The level of a MATH problem as a number: "Level 3" gives 3. None where the dataset does not say."""
    digits = text.replace("Level", "").strip()
    return int(digits) if digits in {"1", "2", "3", "4", "5"} else None


def math_problems(rows, levels=None):
    """Rows of MATH as a list of problems {"id", "question", "gold", "level"}; "gold" is the reference answer.

    `levels` are the levels to keep (None: every level). Two counts are returned with the problems: the rows
    left out because they have no question or no answer in a box, and the rows left out for their level.
    A problem's id is its row's position in the file, so it does not change when other rows are left out.
    """
    problems, n_without_answer, n_other_level = [], 0, 0
    for position, row in enumerate(rows):
        gold, level = boxed_answer(row["solution"]), math_level(row["level"])
        if not row["problem"].strip() or gold is None:
            n_without_answer += 1
        elif levels is not None and level not in levels:
            n_other_level += 1
        else:
            problems.append({"id": f"math-train-{position}", "question": row["problem"], "gold": gold, "level": level})
    return problems, n_without_answer, n_other_level


def load_math_train(levels=None):
    """MATH's training split as problems and two counts (see math_problems).

    Only the file of the training split is read, at a fixed version of the dataset, so a problem of the test
    split cannot get in by this way. The worked solutions are used for one thing: the final answer in the box.
    """
    import pandas as pd                           # imported here for the same reason as in load_gsm8k_train
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=MATH_DATASET, repo_type="dataset", filename=MATH_TRAIN_FILE,
                           revision=MATH_REVISION)
    rows = pd.read_parquet(path).to_dict("records")
    if len(rows) != MATH_TRAIN_ROWS:
        sys.exit(f"MATH's training split has {MATH_TRAIN_ROWS} rows, but this file has {len(rows)}.")
    return math_problems(rows, levels)


def load_math_test_texts():
    """The text of every problem in MATH's test split, normalized. MATH-500 is a part of that split. Used only
    to drop training problems that share their text with a test problem: nothing of it is printed, nothing of
    it is written to a file, and nothing of it is trained on."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=MATH_DATASET, repo_type="dataset", filename=MATH_TEST_FILE,
                           revision=MATH_REVISION)
    texts = {normalize(text) for text in pd.read_parquet(path, columns=["problem"])["problem"]}
    texts.discard("")
    return texts


def normalize(text):
    """A text in lower case, with every run of white space as one space."""
    return " ".join(text.lower().split())


def load_benchmark_texts():
    """The text of every problem of the three benchmarks, normalized. Used only to drop problems: nothing of
    it is printed, and nothing of it is written to a file."""
    from datasets import load_dataset   # imported here for the same reason as in load_gsm8k_train

    texts = set()
    for name, configuration, column in BENCHMARKS:
        for split in load_dataset(name, configuration).values():
            texts.update(normalize(text) for text in split[column])
    texts.discard("")                   # an empty text would be found in every question
    return texts


def shares_text_with_benchmark(question, benchmark_texts):
    """True if the text of a benchmark problem is inside the question, or the question inside such a text.
    It finds copies; a reworded problem passes it."""
    question = normalize(question)
    return any(text in question or question in text for text in benchmark_texts)


def stable_number(seed, label, problem_id):
    """A number that depends only on the seed, a label and a problem's id: the same on every machine and run."""
    digest = hashlib.sha256(f"{seed}|{label}|{problem_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def in_fixed_order(problems, seed, label):
    """The problems in an order that looks random and is the same on every run; another label, another order."""
    return sorted(problems, key=lambda problem: (stable_number(seed, label, problem["id"]), problem["id"]))


def split_problems(problems, n_held_out, seed):
    """Two lists: the problems to train on, and n_held_out problems that are set aside."""
    ordered = in_fixed_order(problems, seed, "held out")
    return ordered[n_held_out:], ordered[:n_held_out]


def problem_batches(training_problems, problems_per_step, num_steps, seed):
    """For each step in turn, the problems of that step.

    A pass goes once through all the training problems, problems_per_step at a time; its last batch may be
    smaller. Every pass has its own order, which depends only on the seed and on the number of the pass.
    """
    step, pass_number = 0, 0
    while step < num_steps and training_problems:
        ordered = in_fixed_order(training_problems, seed, f"pass {pass_number}")
        for start in range(0, len(ordered), problems_per_step):
            if step == num_steps:
                return
            yield ordered[start:start + problems_per_step]
            step += 1
        pass_number += 1


def prompt_messages(problem, seed, wordings=PROMPT_WORDINGS):
    """The conversation that asks the model one problem: a single user message. Which of the wordings a
    problem gets depends only on the seed and on the problem's id."""
    wording = wordings[stable_number(seed, "wording", problem["id"]) % len(wordings)]
    return [{"role": "user", "content": wording.replace("{question}", problem["question"])}]


# ---------------------------------------------------------------------------------------------------------
# Step 4. Reward
# ---------------------------------------------------------------------------------------------------------

def to_number(text):
    """The number that a short text stands for, as an exact fraction; None if the text is not a plain number.

    "18", "18.0", "1,000", "$18", "3/4" and "18." are numbers. "18 dollars", "x = 18" and "**18**" are not.
    """
    cleaned = text.strip().replace(",", "").replace("$", "").strip()
    if cleaned.endswith("."):
        cleaned = cleaned[:-1]
    try:
        return Fraction(cleaned)
    except (ValueError, ZeroDivisionError):
        return None


def extracted_answer(response_text):
    """What the evaluation would grade in a response: the text after the last "ANSWER:", which has to be on
    the last line. Thinking between <think> tags is removed first. "" if there is no such line."""
    return extract_answer(strip_thinking(response_text))


def same_number(answer_text, gold):
    """True if the two texts are the same number: how an answer to a GSM8K problem is compared."""
    answer = to_number(answer_text)
    return answer is not None and answer == to_number(gold)


async def math_scorer_checks(answer, target):
    """The three checks of the evaluation's scorer (evaluation/math_scorer.py), with the same calls in the same
    order: True if one of them finds that `answer` is the answer `target`. Two of them are async functions,
    and so this one is too. The first and the third check work the answers out as mathematics; their
    libraries stop them after 5 seconds, and then the check counts as a no. The second compares two texts."""
    try:
        mv = bool(verify(parse(f"${target}$"), parse(f"${answer}$")))
    except Exception:
        mv = False
    return bool(mv or await is_equiv(answer, target)
                or await is_equiv_sympy(await normalize_final_answer(answer), await normalize_final_answer(target)))


_event_loop = None      # runs the async checks; made at the first MATH answer that is compared


def same_math_answer(answer_text, gold):
    """True if the evaluation would count answer_text as the answer `gold`: how an answer to a MATH problem is
    compared ("\\frac{1}{2}" and "0.5" are the same answer, for example).

    The script keeps one event loop of its own for the checks. asyncio.run would also do, but it makes a new
    loop at every call and leaves the main thread without a current loop. The time limits of the checks work
    with signals, so this function must be called from the main thread, as the script does.
    """
    global _event_loop
    if _event_loop is None:
        _event_loop = asyncio.new_event_loop()
    return _event_loop.run_until_complete(math_scorer_checks(answer_text, gold))


def grade(response_text, gold, same_answer=same_number):
    """Two facts about a response: whether the evaluation would find an answer in it at all, and whether
    that answer is `gold`. `same_answer` compares the two: same_number for GSM8K, same_math_answer for MATH."""
    answer_text = extracted_answer(response_text)
    return answer_text != "", answer_text != "" and same_answer(answer_text, gold)


def reward(has_answer_line, is_right, format_penalty):
    """1.0 for the right answer, 0.0 for an answer line with another answer, and -format_penalty for a
    response in which the evaluation would find no answer."""
    if is_right:
        return 1.0
    return 0.0 if has_answer_line else 0.0 - format_penalty


# ---------------------------------------------------------------------------------------------------------
# Step 5. Learn
# ---------------------------------------------------------------------------------------------------------

def advantages(rewards):
    """Each reward minus the mean of the rewards: how much better an answer did than its group."""
    mean = sum(rewards) / len(rewards)
    return [one_reward - mean for one_reward in rewards]


def rollout_to_datum(prompt, sampled_tokens, logprobs, advantage):
    """One sampled answer as a training example for Tinker's importance_sampling loss.

    The layout is the tutorial's and the cookbook's. The model reads the prompt and the answer without its
    last token, and at every position it predicts the next token. The positions that predict the prompt count
    for nothing (advantage 0); every position that predicts a token of the answer carries the answer's
    advantage, together with the log-probability that the token had when it was sampled.
    """
    sampled_tokens, logprobs = list(sampled_tokens), list(logprobs)
    n_prompt_positions = prompt.length - 1
    model_input = prompt
    if len(sampled_tokens) > 1:     # an answer of one token adds nothing to what the model reads
        model_input = prompt.append(types.EncodedTextChunk(tokens=sampled_tokens[:-1]))
    target_tokens = [0] * n_prompt_positions + sampled_tokens
    padded_logprobs = [0.0] * n_prompt_positions + logprobs
    padded_advantages = [0.0] * n_prompt_positions + [advantage] * len(sampled_tokens)
    assert model_input.length == len(target_tokens) == len(padded_logprobs) == len(padded_advantages)
    return types.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
            "logprobs": TensorData.from_torch(torch.tensor(padded_logprobs)),
            "advantages": TensorData.from_torch(torch.tensor(padded_advantages)),
        },
    )


# ---------------------------------------------------------------------------------------------------------
# One step, the held-out accuracy, and the loop
# ---------------------------------------------------------------------------------------------------------

def response_text(renderer, tokens):
    """The text of a sampled answer, read the way the evaluation reads it, and whether the answer ended by
    itself (False: it was cut off at --max_tokens, or its end is malformed)."""
    message, termination = renderer.parse_response(list(tokens))
    return renderers.get_text_content(message), bool(termination.is_clean)


def run_step(tc, sampling_client, renderer, problems, prompts, group_size, max_tokens, learning_rate,
             format_penalty, same_answer=same_number):
    """One RL step on some problems: sample, reward, learn. Returns the numbers of the step as a dict.

    `prompts` are the problems' prompts, in the same order. All sampling requests are sent before the first
    result is read, so that Tinker can work on them at the same time. `same_answer` compares an answer with
    the right one (see grade).

    Two of the numbers say why a problem gave no signal: on how many problems every sampled answer was right
    (the problem is too easy for the model), and on how many none was (too hard). A problem without a right
    answer still gives a signal if only some of its answers have an answer line.
    """
    sampling_params = types.SamplingParams(max_tokens=max_tokens, temperature=SAMPLING_TEMPERATURE,
                                           stop=renderer.get_stop_sequences())
    futures = [sampling_client.sample(prompt=prompt, num_samples=group_size, sampling_params=sampling_params)
               for prompt in prompts]

    examples, all_rewards = [], []
    n_right = n_answer_lines = n_ended = n_with_signal = sampled_tokens = trained_tokens = 0
    n_all_right = n_all_wrong = 0       # problems on which every sampled answer was right, or none was
    for problem, prompt, future in zip(problems, prompts, futures):
        sequences = future.result().sequences
        rewards = []
        n_right_here = 0
        for sequence in sequences:
            text, ended = response_text(renderer, sequence.tokens)
            has_answer_line, is_right = grade(text, problem["gold"], same_answer)
            rewards.append(reward(has_answer_line, is_right, format_penalty))
            n_right += is_right
            n_right_here += is_right
            n_answer_lines += has_answer_line
            n_ended += ended
            sampled_tokens += len(sequence.tokens)
        all_rewards.extend(rewards)
        if sequences:
            n_all_right += n_right_here == len(sequences)
            n_all_wrong += n_right_here == 0
        if len(set(rewards)) < 2:
            continue  # every answer of the group got the same reward: nothing to learn from this problem
        n_with_signal += 1
        for sequence, advantage in zip(sequences, advantages(rewards)):
            if len(sequence.tokens) == 0:
                continue  # an empty answer has no token to train on
            if sequence.logprobs is None:
                raise RuntimeError("Tinker returned a sampled answer without log-probabilities.")
            examples.append(rollout_to_datum(prompt, sequence.tokens, sequence.logprobs, advantage))
            trained_tokens += examples[-1].model_input.length

    if examples:
        adam_params = types.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
        fwd_bwd_future = tc.forward_backward(examples, loss_fn=LOSS_FN)
        optim_future = tc.optim_step(adam_params)
        fwd_bwd_future.result()
        optim_future.result()

    n_answers = len(all_rewards)
    share = lambda count: count / n_answers if n_answers else 0.0
    return {
        "problems": len(problems),
        "answers": n_answers,
        "mean_reward": share(sum(all_rewards)),
        "accuracy": share(n_right),
        "answer_line_share": share(n_answer_lines),
        "ended_share": share(n_ended),
        "problems_with_signal": n_with_signal,
        "problems_all_right": n_all_right,
        "problems_all_wrong": n_all_wrong,
        "answers_trained_on": len(examples),
        "prompt_tokens": sum(prompt.length for prompt in prompts) * group_size,
        "sampled_tokens": sampled_tokens,
        "trained_tokens": trained_tokens,
    }


def measure_held_out(sampling_client, renderer, problems, prompts, max_tokens, step, same_answer=same_number):
    """The accuracy on the problems that were set aside, after `step` steps: one answer per problem, without
    randomness (temperature 0, as in the evaluation). Nothing is learned from these answers. The first few
    answers are kept as they are, so that a person can read what the model wrote."""
    sampling_params = types.SamplingParams(max_tokens=max_tokens, temperature=0.0,
                                           stop=renderer.get_stop_sequences())
    futures = [sampling_client.sample(prompt=prompt, num_samples=1, sampling_params=sampling_params)
               for prompt in prompts]
    n_right = n_answer_lines = n_ended = sampled_tokens = 0
    examples = []
    for problem, future in zip(problems, futures):
        tokens = future.result().sequences[0].tokens
        text, ended = response_text(renderer, tokens)
        has_answer_line, is_right = grade(text, problem["gold"], same_answer)
        n_right += is_right
        n_answer_lines += has_answer_line
        n_ended += ended
        sampled_tokens += len(tokens)
        if len(examples) < N_EXAMPLES_KEPT:
            examples.append({"id": problem["id"], "gold": problem["gold"], "right": bool(is_right),
                             "extracted_answer": extracted_answer(text), "response": text[:2000]})
    result = {
        "step": step,
        "accuracy": n_right / len(problems),
        "answer_line_share": n_answer_lines / len(problems),
        "ended_share": n_ended / len(problems),
        "prompt_tokens": sum(prompt.length for prompt in prompts),
        "sampled_tokens": sampled_tokens,
        "examples": examples,
    }
    print(f"  Held-out accuracy after {step} steps: {result['accuracy']:.1%} "
          f"(an answer line in {result['answer_line_share']:.1%} of the answers)")
    return result


def train(tc, renderer, batches, prompts, held_out_problems, group_size, max_tokens, learning_rate,
          format_penalty, eval_every, save_every, checkpoint_name, progress, same_answer=same_number):
    """The RL loop. `batches` are the problems of every step; `prompts` gives a problem's prompt by its id.

    Before every step a sampling client is taken for the weights as they are at that moment, so every answer
    comes from the model that the step then updates.

    What happens is added to `progress` while it happens, so that it is kept if the run stops early:
    progress["steps"] gets the numbers of every step, progress["held_out"] the held-out accuracies, and
    progress["intermediate_checkpoints"] the checkpoints of --save_every.
    """
    num_steps = len(batches)
    eval_points = evaluation_steps(num_steps, eval_every) if held_out_problems else []
    held_out_prompts = [prompts[problem["id"]] for problem in held_out_problems]

    for step, problems in enumerate(batches):
        step_start = time.time()
        sampling_client = tc.save_weights_and_get_sampling_client().result()
        if step in eval_points:
            progress["held_out"].append(
                measure_held_out(sampling_client, renderer, held_out_problems, held_out_prompts, max_tokens, step,
                                 same_answer))
        if save_every > 0 and step > 0 and step % save_every == 0:
            ttl_seconds = INTERMEDIATE_TTL_DAYS * 24 * 3600
            path = tc.save_weights_for_sampler(name=f"{checkpoint_name}-step-{step}", ttl_seconds=ttl_seconds).result().path
            progress["intermediate_checkpoints"].append({"after_steps": step, "checkpoint_path": path})
            print(f"  Saved the weights after {step} steps (they expire after {INTERMEDIATE_TTL_DAYS} days): {path}")

        step_prompts = [prompts[problem["id"]] for problem in problems]
        numbers = run_step(tc, sampling_client, renderer, problems, step_prompts, group_size, max_tokens,
                           learning_rate, format_penalty, same_answer)
        numbers = {"step": step + 1, **numbers, "seconds": round(time.time() - step_start, 1)}
        progress["steps"].append(numbers)
        print(f"  Step {step + 1}/{num_steps} | mean reward {numbers['mean_reward']:.3f} "
              f"| right {numbers['accuracy']:.0%} | answer line {numbers['answer_line_share']:.0%} "
              f"| cut off {1 - numbers['ended_share']:.0%} "
              f"| signal in {numbers['problems_with_signal']}/{numbers['problems']} problems "
              f"(all right in {numbers['problems_all_right']}, all wrong in {numbers['problems_all_wrong']}) "
              f"| trained on {numbers['answers_trained_on']} answers | {numbers['seconds']:.0f} s")

    if num_steps in eval_points:
        sampling_client = tc.save_weights_and_get_sampling_client().result()
        progress["held_out"].append(
            measure_held_out(sampling_client, renderer, held_out_problems, held_out_prompts, max_tokens, num_steps,
                             same_answer))


# ---------------------------------------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------------------------------------

def estimate_cost(prompt_tokens, sampled_tokens, trained_tokens):
    """Dollars for some tokens, by kind. The prompt of a problem is counted once for every answer to it; the
    pricing page does not say whether Tinker charges it that often, so this may be too high, not too low."""
    return (prompt_tokens * PRICE_PROMPT + sampled_tokens * PRICE_SAMPLED + trained_tokens * PRICE_TRAINED) / 1e6


def planned_cost(prompt_tokens, n_answers, held_out_prompt_tokens, n_held_out_answers, tokens_per_answer):
    """The estimated cost of a run in which every answer has tokens_per_answer tokens and every problem gives
    a signal, so that every answer is trained on. `prompt_tokens` counts a prompt once for every answer."""
    sampled_tokens = (n_answers + n_held_out_answers) * tokens_per_answer
    trained_tokens = prompt_tokens + n_answers * tokens_per_answer
    return estimate_cost(prompt_tokens + held_out_prompt_tokens, sampled_tokens, trained_tokens)


# ---------------------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------------------

def read_arguments():
    parser = argparse.ArgumentParser(description="Reinforcement learning on math problems, after SFT")
    parser.add_argument("--dataset", choices=["gsm8k", "math"], default="gsm8k",
                        help="The problems: the training split of GSM8K (default) or the training split of MATH")
    parser.add_argument("--levels", type=int, nargs="+", choices=[1, 2, 3, 4, 5], default=None,
                        help="With --dataset math: keep only the problems of these levels, for example "
                             "--levels 4 5 (default: every level)")
    parser.add_argument("--load_state", type=str, default=None,
                        help="The training state of the SFT run to continue from: a tinker:// path with /weights/")
    parser.add_argument("--from_base", action="store_true",
                        help="Start from the base model with a new LoRA instead: for a trial of this script")
    parser.add_argument("--only_load", action="store_true",
                        help="Load --load_state and stop: a check that the path can start a training run. "
                             "Nothing is sampled and nothing is trained")
    parser.add_argument("--rank", type=int, default=32, help="LoRA rank, used with --from_base only (default 32)")
    parser.add_argument("--num_steps", type=int, default=40, help="Number of RL steps (default 40)")
    parser.add_argument("--problems_per_step", type=int, default=64, help="Problems in one step (default 64)")
    parser.add_argument("--group_size", type=int, default=8, help="Answers sampled for every problem (default 8)")
    parser.add_argument("--max_tokens", type=int, default=None,
                        help="An answer is cut off after this many tokens (default 512; with --dataset math 1024)")
    parser.add_argument("--lr", type=float, default=4e-5,
                        help="Learning rate (default 4e-5, as in the tutorial and the cookbook's loop)")
    parser.add_argument("--format_penalty", type=float, default=0.1,
                        help="Taken off the reward of an answer without a final ANSWER line (default 0.1, as in "
                             "the cookbook; 0: the reward is 1 for a right answer and 0 for every other)")
    parser.add_argument("--held_out", type=int, default=200,
                        help="Problems that are set aside for the held-out accuracy (default 200; 0: none)")
    parser.add_argument("--eval_every", type=int, default=10,
                        help="Measure the held-out accuracy after every N steps as well (default 10; "
                             "0: only before the first step and after the last)")
    parser.add_argument("--save_every", type=int, default=0,
                        help=f"Also save the weights after every N steps, for {INTERMEDIATE_TTL_DAYS} days "
                             "(default 0: only at the end)")
    parser.add_argument("--seed", type=int, default=575,
                        help="Seed of the split, of the order of the problems and of the wordings (default 575)")
    parser.add_argument("--checkpoint_name", type=str, default="rl-math", help="Checkpoint name (default rl-math)")
    parser.add_argument("--ttl_days", type=float, default=None,
                        help="Let the checkpoint expire after this many days, for trial runs "
                             "(default: it never expires, which a checkpoint for the report needs)")
    parser.add_argument("--no_publish", action="store_true", help="Skip publishing")
    parser.add_argument("--dry_run", action="store_true",
                        help="Prepare the problems, print the plan and its estimated cost, and stop before Tinker")
    args = parser.parse_args()

    if args.max_tokens is None:
        args.max_tokens = MAX_TOKENS[args.dataset]
    if args.levels and args.dataset != "math":
        parser.error("--levels is for --dataset math")
    if args.levels:
        args.levels = sorted(set(args.levels))
    if min(args.num_steps, args.problems_per_step, args.max_tokens, args.rank) < 1:
        parser.error("--num_steps, --problems_per_step, --max_tokens and --rank must be 1 or more")
    if args.group_size < 2:
        parser.error("--group_size must be 2 or more: an answer is compared with the others of its group")
    if min(args.held_out, args.eval_every, args.save_every) < 0:
        parser.error("--held_out, --eval_every and --save_every must be 0 or more")
    if args.lr <= 0:
        parser.error("--lr must be above 0")
    if not 0 <= args.format_penalty <= 1:
        parser.error("--format_penalty must be between 0 and 1")
    if args.ttl_days is not None and not 1 / 24 <= args.ttl_days <= 3650:
        parser.error("--ttl_days must be between 1 hour (0.042) and 10 years (3650)")
    if args.load_state and args.from_base:
        parser.error("give --load_state or --from_base, not both")
    if args.load_state and not args.load_state.startswith("tinker://"):
        parser.error("--load_state must be a tinker:// path")
    if args.only_load and not args.load_state:
        parser.error("--only_load needs --load_state")
    if not args.dry_run and not (args.load_state or args.from_base):
        parser.error("a run needs --load_state (the training state of the SFT run) or --from_base (a trial)")
    return args


def main():
    args = read_arguments()

    # Setup
    print(f"Model: {MODEL}")
    tokenizer = get_tokenizer(MODEL)
    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"Renderer: {renderer_name}")

    # Step 1. Problems
    print("Preparing the problems...")
    if args.dataset == "math":
        problems, n_without_answer, n_other_level = load_math_train(args.levels)
        benchmark_texts = load_benchmark_texts() | load_math_test_texts()
        wordings, same_answer, assumed_tokens = MATH_PROMPT_WORDINGS, same_math_answer, ASSUMED_TOKENS_PER_MATH_ANSWER
        data = {"dataset": MATH_DATASET, "file": MATH_TRAIN_FILE, "revision": MATH_REVISION, "split": "train",
                "problems_read": len(problems) + n_without_answer + n_other_level,
                "left_out_no_answer_in_a_box": n_without_answer,
                "levels": args.levels or "all", "left_out_for_their_level": n_other_level}
    else:
        problems = load_gsm8k_train()
        benchmark_texts = load_benchmark_texts()
        wordings, same_answer, assumed_tokens = PROMPT_WORDINGS, same_number, ASSUMED_TOKENS_PER_ANSWER
        data = {"dataset": GSM8K_DATASET, "file": GSM8K_TRAIN_FILE, "revision": GSM8K_REVISION, "split": "train",
                "problems_read": len(problems)}
    clean_problems = [problem for problem in problems
                      if not shares_text_with_benchmark(problem["question"], benchmark_texts)]
    n_dropped = len(problems) - len(clean_problems)
    training_problems, held_out_problems = split_problems(clean_problems, args.held_out, args.seed)
    if not training_problems:
        sys.exit("No problem is left to train on.")
    batches = list(problem_batches(training_problems, args.problems_per_step, args.num_steps, args.seed))
    prompts = {problem["id"]: renderer.build_generation_prompt(prompt_messages(problem, args.seed, wordings))
               for problem in [*held_out_problems, *(problem for batch in batches for problem in batch)]}
    print(f"  {data['problems_read']:,} problems read from the training split of {data['dataset']}")
    if args.dataset == "math":
        print(f"  {n_without_answer:,} left out: no answer in the box of the solution")
        if args.levels:
            print(f"  {n_other_level:,} left out: not of level {' or '.join(map(str, args.levels))}")
        print(f"  {n_dropped:,} dropped: they share text with an IFEval, MATH-500 or MBPP problem, or with a "
              f"problem of MATH's test split ({len(benchmark_texts):,} problem texts compared)")
        by_level = Counter(problem["level"] for problem in training_problems)
        levels_text = ", ".join(f"{by_level[level]:,} " + (f"of level {level}" if level else "without a level")
                                for level in sorted(by_level, key=str))
    else:
        print(f"  {n_dropped:,} dropped: they share text with an IFEval, MATH-500 or MBPP problem "
              f"({len(benchmark_texts):,} problem texts compared)")
    print(f"  {len(held_out_problems):,} set aside, {len(training_problems):,} to train on")
    if args.dataset == "math":
        print(f"    to train on: {levels_text}")

    # Plan the run
    lengths = [prompts[problem["id"]].length for batch in batches for problem in batch]
    n_answers = len(lengths) * args.group_size
    prompt_tokens = sum(lengths) * args.group_size
    eval_points = evaluation_steps(len(batches), args.eval_every) if held_out_problems else []
    held_out_prompt_tokens = len(eval_points) * sum(prompts[problem["id"]].length for problem in held_out_problems)
    n_held_out_answers = len(eval_points) * len(held_out_problems)
    plan = (prompt_tokens, n_answers, held_out_prompt_tokens, n_held_out_answers)
    cost_assumed = planned_cost(*plan, tokens_per_answer=assumed_tokens)
    cost_at_most = planned_cost(*plan, tokens_per_answer=args.max_tokens)
    if args.load_state:
        start = f"the training state {args.load_state}"
    elif args.from_base:
        start = f"the base model with a new LoRA of rank {args.rank} (a trial: this is not the extension)"
    else:
        start = "not given yet (--load_state)"

    print("\nPlan")
    print(f"  Start: {start}")
    if args.load_state and "/sampler_weights/" in args.load_state:
        print("    Note: this path holds weights for sampling (a training state has /weights/ in its path). "
              "Tinker starts a training run from such a path: tried on 2026-12-09, with a checkpoint of the "
              "same account and with a published checkpoint of another account.")
    print(f"  Steps: {len(batches)}, each on {args.problems_per_step} problems x {args.group_size} answers "
          f"({n_answers:,} answers in all; {len(lengths) / len(training_problems):.2f} passes over the problems)")
    print(f"  Learning rate: {args.lr} | loss: {LOSS_FN} | sampling temperature: {SAMPLING_TEMPERATURE} "
          f"| at most {args.max_tokens} tokens per answer | seed: {args.seed}")
    print(f"  Reward: 1 for the right answer, 0 for an answer line with another answer, "
          f"{0.0 - args.format_penalty:g} without an answer line")
    print(f"  Prompts: {sum(lengths) / len(lengths):.0f} tokens on average, {max(lengths)} at most; "
          f"{prompt_tokens:,} tokens when a prompt is counted once for every answer to it")
    if held_out_problems:
        print(f"  Held-out accuracy: measured {len(eval_points)} times on {len(held_out_problems)} problems")
    print(f"  Estimated cost: ${cost_assumed:.2f} if an answer has {assumed_tokens} tokens on average; "
          f"at most ${cost_at_most:.2f} (every answer runs to {args.max_tokens} tokens)")
    print(f"    per million tokens: ${PRICE_PROMPT} for prompts, ${PRICE_SAMPLED} for sampled tokens, "
          f"${PRICE_TRAINED} for training")
    expiry = "never expires" if args.ttl_days is None else f"expires after {args.ttl_days:g} days"
    print(f"  Checkpoint: '{args.checkpoint_name}', {expiry}, {'not published' if args.no_publish else 'published'}, "
          f"with its training state")
    if args.dry_run:
        print("\nDry run: nothing was sent to Tinker.")
        return

    # Step 2. Start
    sc = tinker.ServiceClient()
    if args.load_state:
        print(f"\nLoading the training state {args.load_state} ...")
        tc = sc.create_training_client_from_state(args.load_state).result()
    else:
        print(f"\nCreating a LoRA training client on the base model (rank={args.rank})...")
        tc = sc.create_lora_training_client(base_model=MODEL, rank=args.rank).result()
    print("  Training client ready")
    if args.only_load:
        print("\nOnly a check of the starting point: nothing was sampled, trained or saved.")
        return

    # Steps 3 to 5, once for every step of the run
    print(f"\nTraining for {len(batches)} steps...")
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    start_time = time.time()
    progress = {"steps": [], "held_out": [], "intermediate_checkpoints": []}
    failure = None
    try:
        train(tc, renderer, batches, prompts, held_out_problems, args.group_size, args.max_tokens, args.lr,
              args.format_penalty, args.eval_every, args.save_every, args.checkpoint_name, progress, same_answer)
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        print(f"\nThe run stopped after {len(progress['steps'])} steps: {failure}")
    minutes = (time.time() - start_time) / 60
    steps = progress["steps"]

    # Save. After a failure the weights so far are saved under another name, for a few days, and not published.
    name = args.checkpoint_name
    ttl_seconds = None if args.ttl_days is None else int(args.ttl_days * 24 * 3600)
    publish = not args.no_publish
    if failure:
        name = f"{args.checkpoint_name}-stopped-after-{len(steps)}-steps"
        ttl_seconds, publish = INTERMEDIATE_TTL_DAYS * 24 * 3600, False
    checkpoint_path = state_path = None
    published = False
    if failure and not steps:
        print("\nNo step was finished, so the weights are as they were at the start: nothing is saved.")
    else:
        print(f"\nSaving checkpoint '{name}'...")
        try:
            checkpoint_path, state_path = save_checkpoints(tc, name, ttl_seconds, with_state=True)
            print(f"  Checkpoint saved: {checkpoint_path}")
            if state_path:
                print(f"  Training state saved: {state_path}")
            if publish:
                print("\nPublishing checkpoint...")
                tinker.RestClient().publish_checkpoint_from_tinker_path(checkpoint_path).result()
                published = True
                print("  Published successfully!")
            else:
                print("\nSkipping publish.")
        except Exception as error:
            print(f"  Saving or publishing failed: {type(error).__name__}: {error}")
            failure = failure or f"saving or publishing failed: {type(error).__name__}: {error}"

    # The record of the run
    tokens = {
        "prompts": sum(step["prompt_tokens"] for step in steps) + sum(e["prompt_tokens"] for e in progress["held_out"]),
        "sampled": sum(step["sampled_tokens"] for step in steps) + sum(e["sampled_tokens"] for e in progress["held_out"]),
        "trained_on": sum(step["trained_tokens"] for step in steps),
    }
    record = {
        "kind": "reinforcement learning after SFT (the CPS 575 extension)",
        "checkpoint_path": checkpoint_path,
        "training_state_path": state_path,
        "started_from": args.load_state or f"the base model with a new LoRA of rank {args.rank}",
        "base_model": MODEL,
        "renderer_name": renderer_name,
        "training": {
            "steps_planned": len(batches),
            "steps_done": len(steps),
            "problems_per_step": args.problems_per_step,
            "group_size": args.group_size,
            "max_tokens": args.max_tokens,
            "learning_rate": args.lr,
            "format_penalty": args.format_penalty,
            "loss_fn": LOSS_FN,
            "sampling_temperature": SAMPLING_TEMPERATURE,
            "seed": args.seed,
        },
        "published": published,
        "checkpoint_name": name,
        "expires_after_days": None if ttl_seconds is None else round(ttl_seconds / 86400, 3),
        "data": {
            **data,
            "dropped_shares_text_with_a_benchmark": n_dropped,
            "held_out_problems": len(held_out_problems),
            "training_problems": len(training_problems),
            "prompt_wordings": list(wordings),
        },
        "tokens": tokens,
        "estimated_cost_dollars": round(estimate_cost(tokens["prompts"], tokens["sampled"], tokens["trained_on"]), 2),
        "started": started,
        "minutes": round(minutes, 1),
        "stopped_early": failure,
        "held_out": progress["held_out"],
        "intermediate_checkpoints": progress["intermediate_checkpoints"],
        "steps": steps,
    }
    os.makedirs(RUN_DIR, exist_ok=True)
    record_path = RUN_DIR / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"\nRecord of the run saved to {record_path}")
    print(f"Tokens: {tokens['prompts']:,} of prompts, {tokens['sampled']:,} sampled, {tokens['trained_on']:,} "
          f"trained on | estimated cost ${record['estimated_cost_dollars']:.2f}")

    if failure:
        sys.exit(f"\nThe run did not finish: {failure}")
    print("\nNext: evaluate this checkpoint and the SFT baseline with the same command and settings:")
    print(f"  python -m evaluation.eval_all --checkpoint_path \"{checkpoint_path}\" --base_model {MODEL}")


if __name__ == "__main__":
    main()

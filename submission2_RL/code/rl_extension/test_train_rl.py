"""
Unit tests for train_rl.py. They need no network, no API key and no credits: Tinker is replaced by stand-ins
that give scripted answers and note what was asked of them.

Run from the repository root with the virtual environment active:
    python rl_extension/test_train_rl.py

In these tests a token is one character (its code), so an answer can be written as a text. Only the last
test uses the model's real tokenizer and renderer; it is skipped where the tokenizer cannot be loaded.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-09.
"""

import asyncio
import contextlib
import io
import re
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tinker import types
from tinker_cookbook.renderers.base import ParseTermination

import train_rl as rl

STOP = "\n\nUser:"      # what ends an answer under the role_colon renderer
SEED = 575


# ---------------------------------------------------------------------------------------------------------
# Stand-ins for Tinker and for the renderer
# ---------------------------------------------------------------------------------------------------------

def as_tokens(text):
    return [ord(character) for character in text]


def as_text(tokens):
    return "".join(chr(token) for token in tokens)


class Future:
    """What a Tinker call returns: the value comes out of result(). Reading it can be noted in a log."""

    def __init__(self, value, log=None, label=None):
        self.value, self.log, self.label = value, log, label

    def result(self):
        if self.log is not None:
            self.log.append(f"read {self.label}")
        return self.value


class Sequence:
    """One sampled answer: its tokens and their log-probabilities."""

    def __init__(self, text, logprob=-0.5):
        self.tokens = as_tokens(text)
        self.logprobs = [logprob] * len(self.tokens)


class Response:
    def __init__(self, sequences):
        self.sequences = sequences


class Saved:
    def __init__(self, path):
        self.path = path


class StandInRenderer:
    """Stands in for the role_colon renderer: a prompt is the user's message, character by character."""

    def get_stop_sequences(self):
        return [STOP]

    def build_generation_prompt(self, messages):
        return types.ModelInput.from_ints(as_tokens(messages[0]["content"]))

    def parse_response(self, tokens):
        text = as_text(tokens)
        if text.endswith(STOP):
            return {"role": "assistant", "content": text[:-len(STOP)]}, ParseTermination.STOP_SEQUENCE
        return {"role": "assistant", "content": text}, ParseTermination.MALFORMED


class StandInSamplingClient:
    """Gives scripted answers: `answers` maps the text of a prompt to the answers that the model gives."""

    def __init__(self, answers, log):
        self.answers, self.log, self.requests = answers, log, []

    def sample(self, prompt, num_samples, sampling_params):
        prompt_text = as_text(prompt.to_ints())
        self.requests.append((prompt_text, num_samples, sampling_params))
        self.log.append("sample sent")
        return Future(Response([Sequence(text) for text in self.answers[prompt_text][:num_samples]]),
                      self.log, "sample")


class StandInTrainingClient:
    """Stands in for Tinker's training client and notes what was asked of it."""

    def __init__(self, answers):
        self.answers = answers
        self.log = []               # every call and every reading of a result, in order
        self.batches = []           # the training examples of every forward_backward
        self.loss_fns = []
        self.learning_rates = []    # one for every optim_step
        self.saved = []             # (name, ttl_seconds) of every save_weights_for_sampler
        self.sampling_clients = []

    def save_weights_and_get_sampling_client(self):
        self.log.append(f"sampling client after {len(self.learning_rates)} updates")
        self.sampling_clients.append(StandInSamplingClient(self.answers, self.log))
        return Future(self.sampling_clients[-1])

    def forward_backward(self, examples, loss_fn):
        self.batches.append(examples)
        self.loss_fns.append(loss_fn)
        self.log.append("forward_backward sent")
        return Future(None, self.log, "forward_backward")

    def optim_step(self, adam_params):
        self.learning_rates.append(adam_params.learning_rate)
        self.log.append("optim_step sent")
        return Future(None, self.log, "optim_step")

    def save_weights_for_sampler(self, name, ttl_seconds):
        self.saved.append((name, ttl_seconds))
        return Future(Saved(f"tinker://run/sampler_weights/{name}"))


# ---------------------------------------------------------------------------------------------------------
# Made-up problems and the answers that the stand-in model gives to them
# ---------------------------------------------------------------------------------------------------------

RENDERER = StandInRenderer()
MIXED = {"id": "mixed", "question": "What is 3 + 4?", "gold": "7"}            # its answers differ: a signal
ALL_RIGHT = {"id": "all-right", "question": "What is 2 + 3?", "gold": "5"}    # every answer right: no signal
ALL_WRONG = {"id": "all-wrong", "question": "What is 4 + 5?", "gold": "9"}    # every answer wrong: no signal
NO_LINE = {"id": "no-line", "question": "What is 6 + 6?", "gold": "12"}       # never an answer line


def prompt_text(problem):
    return rl.prompt_messages(problem, SEED)[0]["content"]


def prompt_of(problem):
    return RENDERER.build_generation_prompt(rl.prompt_messages(problem, SEED))


ANSWERS = {
    prompt_text(MIXED): ["3 + 4 = 7\nANSWER: 7" + STOP,     # right: reward 1
                         "3 + 4 = 8\nANSWER: 8" + STOP,     # an answer line with another number: reward 0
                         "It is seven, I think",            # cut off, without an answer line: reward -0.1
                         "ANSWER: 7" + STOP],               # right: reward 1
    prompt_text(ALL_RIGHT): ["ANSWER: 5" + STOP] * 4,
    prompt_text(ALL_WRONG): ["ANSWER: 1" + STOP] * 4,
    prompt_text(NO_LINE): ["I do not know"] * 4,
}


def close(a, b, tolerance=1e-6):
    return abs(a - b) <= tolerance


def all_close(numbers, expected):
    return len(numbers) == len(expected) and all(close(a, b) for a, b in zip(numbers, expected))


def empty_progress():
    return {"steps": [], "held_out": [], "intermediate_checkpoints": []}


# ---------------------------------------------------------------------------------------------------------
# The reward
# ---------------------------------------------------------------------------------------------------------

def test_a_text_is_read_as_a_number():
    for text, number in [("18", 18), ("18.0", 18), (" 1,000 ", 1000), ("$18", 18), ("$1,234.50", Fraction(2469, 2)),
                         ("3/4", Fraction(3, 4)), ("18.", 18), ("-5", -5), ("0.5", Fraction(1, 2))]:
        assert rl.to_number(text) == number, text
    for text in ["", ".", "18 dollars", "x = 18", "**18**", "eighteen", "1/0", "18%", "\\boxed{18}", "<number>", "nan"]:
        assert rl.to_number(text) is None, text
    assert rl.to_number("1,000") == rl.to_number("1000.00")


def test_the_answer_is_found_by_the_evaluations_rule():
    # the rule of the evaluation that this script was written against; if the library changes it, this fails
    from inspect_ai._util.pattern import ANSWER_PATTERN_LINE
    assert ANSWER_PATTERN_LINE == r"(?i)ANSWER\s*:\s*([^\n]+)\s*\Z"

    assert rl.extracted_answer("3 + 4 = 7\nANSWER: 7") == "7"
    assert rl.extracted_answer("3 + 4 = 7\nANSWER: 7\n") == "7"                # white space may follow the line
    assert rl.extracted_answer("3 + 4 = 7\nanswer: 7") == "7"                  # capitals do not matter
    assert rl.extracted_answer("ANSWER: 3\nNo, wait.\nANSWER: 7") == "7"       # the last line counts
    assert rl.extracted_answer("ANSWER: 7\nI hope that this helps!") == ""     # text after the line: no answer
    assert rl.extracted_answer("The answer is 7.") == ""
    assert rl.extracted_answer("<think>ANSWER: 1</think>\n3 + 4 = 7\nANSWER: 7") == "7"   # thinking is removed
    assert rl.extracted_answer("<think>never closed\nANSWER: 7") == ""         # as in the evaluation


def test_grade_and_reward():
    cases = [   # the response, the right answer, (has an answer line, is right), the reward
        ("3 + 4 = 7\nANSWER: 7", "7", (True, True), 1.0),
        ("ANSWER: 1,000", "1000", (True, True), 1.0),
        ("ANSWER: $7.00", "7", (True, True), 1.0),
        ("ANSWER: 8", "7", (True, False), 0.0),
        ("ANSWER: 7 apples", "7", (True, False), 0.0),          # the number must stand alone
        ("The answer is 7.", "7", (False, False), -0.1),
        ("ANSWER: 7\nI hope that this helps!", "7", (False, False), -0.1),
        ("", "7", (False, False), -0.1),
    ]
    for response, gold, facts, expected in cases:
        assert rl.grade(response, gold) == facts, response
        assert close(rl.reward(*facts, format_penalty=0.1), expected), response
    # without a penalty the reward is 1 for a right answer and 0 for every other one
    assert rl.reward(False, False, format_penalty=0.0) == 0.0 and str(rl.reward(False, False, 0.0)) == "0.0"
    assert rl.reward(True, True, format_penalty=0.0) == 1.0


def test_advantages_are_rewards_minus_the_group_mean():
    advantages = rl.advantages([1.0, 0.0, -0.1, 1.0])
    assert all_close(advantages, [0.525, -0.475, -0.575, 0.525])
    assert close(sum(advantages), 0.0)
    assert rl.advantages([1.0, 1.0]) == [0.0, 0.0]


# ---------------------------------------------------------------------------------------------------------
# The training example
# ---------------------------------------------------------------------------------------------------------

def test_a_sampled_answer_becomes_a_training_example():
    prompt = types.ModelInput.from_ints([11, 12, 13])
    datum = rl.rollout_to_datum(prompt, [21, 22, 23, 24], [-0.1, -0.2, -0.3, -0.4], advantage=0.5)
    # the model reads the prompt and the answer without its last token
    assert datum.model_input.to_ints() == [11, 12, 13, 21, 22, 23]
    # at the prompt's last position it predicts the answer's first token, and so on; the two positions
    # before that predict the prompt and count for nothing
    assert datum.loss_fn_inputs["target_tokens"].tolist() == [0, 0, 21, 22, 23, 24]
    assert all_close(datum.loss_fn_inputs["logprobs"].tolist(), [0, 0, -0.1, -0.2, -0.3, -0.4])
    assert all_close(datum.loss_fn_inputs["advantages"].tolist(), [0, 0, 0.5, 0.5, 0.5, 0.5])
    assert prompt.to_ints() == [11, 12, 13]                     # the prompt itself is not changed

    # an answer of a single token
    datum = rl.rollout_to_datum(prompt, [21], [-0.1], advantage=-0.25)
    assert datum.model_input.to_ints() == [11, 12, 13]
    assert datum.loss_fn_inputs["target_tokens"].tolist() == [0, 0, 21]
    assert all_close(datum.loss_fn_inputs["advantages"].tolist(), [0, 0, -0.25])


# ---------------------------------------------------------------------------------------------------------
# Problems and prompts
# ---------------------------------------------------------------------------------------------------------

def test_problems_are_split_and_batched_the_same_way_every_time():
    problems = [{"id": f"p{number}", "question": f"Question {number}?", "gold": str(number)} for number in range(50)]
    training, held_out = rl.split_problems(problems, 10, seed=SEED)
    assert len(training) == 40 and len(held_out) == 10
    assert not {problem["id"] for problem in training} & {problem["id"] for problem in held_out}
    assert (training, held_out) == rl.split_problems(list(reversed(problems)), 10, seed=SEED)   # input order: no matter
    assert held_out != rl.split_problems(problems, 10, seed=1)[1]                               # another seed, another split
    assert rl.split_problems(problems, 0, seed=SEED)[1] == []

    batches = list(rl.problem_batches(training, 16, 5, seed=SEED))
    assert [len(batch) for batch in batches] == [16, 16, 8, 16, 16]     # a pass of 40 problems, then the next pass
    first_pass = [problem["id"] for batch in batches[:3] for problem in batch]
    second_pass = [problem["id"] for batch in batches[3:] for problem in batch]
    assert sorted(first_pass) == sorted(problem["id"] for problem in training)      # every problem once in a pass
    assert second_pass != first_pass[:32]                                           # every pass has its own order
    assert batches == list(rl.problem_batches(training, 16, 5, seed=SEED))
    assert list(rl.problem_batches(training, 16, 0, seed=SEED)) == []
    assert list(rl.problem_batches([], 16, 5, seed=SEED)) == []
    held_out_ids = {problem["id"] for problem in held_out}
    assert not any(problem["id"] in held_out_ids for batch in batches for problem in batch)


def test_a_prompt_asks_one_problem_in_one_of_the_wordings():
    for wording in rl.PROMPT_WORDINGS:
        assert wording.count("{question}") == 1 and '"ANSWER: <number>"' in wording
    for wording in rl.MATH_PROMPT_WORDINGS:
        assert wording.count("{question}") == 1 and '"ANSWER: <answer>"' in wording
    problem = {"id": "p1", "question": "A {tricky} question with 100% of {question} in it?", "gold": "1"}
    messages = rl.prompt_messages(problem, SEED)
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert problem["question"] in messages[0]["content"]            # the question is put in as it is
    assert messages == rl.prompt_messages(problem, SEED)            # a problem always gets the same wording
    used = {rl.prompt_messages({"id": f"p{number}", "question": "Q", "gold": "1"}, SEED)[0]["content"]
            for number in range(200)}
    assert len(used) == len(rl.PROMPT_WORDINGS)                     # every wording is used

    # a MATH problem is asked in the wordings for MATH, and its LaTeX is put in as it is
    problem = {"id": "m1", "question": "Simplify $\\frac{x^{2}}{x}$ for $x \\neq 0$.", "gold": "x", "level": 1}
    messages = rl.prompt_messages(problem, SEED, rl.MATH_PROMPT_WORDINGS)
    assert len(messages) == 1 and problem["question"] in messages[0]["content"]
    used_for_math = {rl.prompt_messages({"id": f"m{number}", "question": "Q", "gold": "1"}, SEED,
                                        rl.MATH_PROMPT_WORDINGS)[0]["content"] for number in range(200)}
    assert len(used_for_math) == len(rl.MATH_PROMPT_WORDINGS) and not used_for_math & used
    assert all('"ANSWER: <answer>"' in content for content in used_for_math)


def longest_shared_run(text, other):
    """The length, in words, of the longest run of words that the two texts share."""
    a, b = (re.findall(r"[a-z0-9$<>\\]+", one.lower()) for one in (text, other))
    longest = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            longest = max(longest, k)
    return longest


def test_the_wordings_are_not_the_evaluations_prompt():
    from inspect_evals.math.math import USER_PROMPT_TEMPLATE    # the wording that the MATH-500 evaluation uses
    assert longest_shared_run("one two three four five", "zero two three four six") == 3
    for wording in rl.PROMPT_WORDINGS + rl.MATH_PROMPT_WORDINGS:
        assert longest_shared_run(wording, USER_PROMPT_TEMPLATE) <= 4, wording


def test_copies_of_benchmark_problems_are_found():
    benchmark_texts = {rl.normalize("The quick brown fox\n  counts seven lazy dogs.")}     # a made-up text
    assert rl.shares_text_with_benchmark("Please read: the QUICK brown fox counts seven lazy dogs. Thanks", benchmark_texts)
    assert rl.shares_text_with_benchmark("counts seven lazy dogs", benchmark_texts)   # the question inside the text
    assert not rl.shares_text_with_benchmark("Tom has 3 apples and eats one. How many are left?", benchmark_texts)
    assert rl.gold_number_text("3 + 4 = <<3+4=7>>7\n#### 7") == "7"
    assert rl.gold_number_text("It is a thousand.\n#### 1,000 ") == "1,000"


# ---------------------------------------------------------------------------------------------------------
# One step, the held-out accuracy and the loop, with the stand-ins
# ---------------------------------------------------------------------------------------------------------

def test_one_step_samples_rewards_and_learns():
    tc = StandInTrainingClient(ANSWERS)
    sampling_client = tc.save_weights_and_get_sampling_client().result()
    problems = [MIXED, ALL_RIGHT, ALL_WRONG]
    prompts = [prompt_of(problem) for problem in problems]
    numbers = rl.run_step(tc, sampling_client, RENDERER, problems, prompts, group_size=4, max_tokens=64,
                          learning_rate=4e-5, format_penalty=0.1)

    # asked of the sampler: every problem once, 4 answers each, with randomness, ending at the stop sequence
    assert [request[0] for request in sampling_client.requests] == [prompt_text(problem) for problem in problems]
    for _, num_samples, params in sampling_client.requests:
        assert num_samples == 4 and params.temperature == 1.0 and params.max_tokens == 64 and params.stop == [STOP]

    # the numbers of the step
    assert numbers["problems"] == 3 and numbers["answers"] == 12
    assert close(numbers["accuracy"], 6 / 12)
    assert close(numbers["answer_line_share"], 11 / 12) and close(numbers["ended_share"], 11 / 12)
    assert close(numbers["mean_reward"], (1 + 0 - 0.1 + 1 + 4 * 1 + 4 * 0) / 12)
    assert numbers["problems_with_signal"] == 1 and numbers["answers_trained_on"] == 4
    assert numbers["problems_all_right"] == 1 and numbers["problems_all_wrong"] == 1

    # one update with Tinker's loss for RL, on the four answers of the one problem whose answers differ
    assert len(tc.batches) == 1 and tc.loss_fns == ["importance_sampling"] and tc.learning_rates == [4e-5]
    assert len(tc.batches[0]) == 4
    n_prompt_positions = prompts[0].length - 1
    expected_advantages = [1 - 0.475, 0 - 0.475, -0.1 - 0.475, 1 - 0.475]     # reward minus the group's mean
    for datum, answer, advantage in zip(tc.batches[0], ANSWERS[prompt_text(MIXED)], expected_advantages):
        assert datum.loss_fn_inputs["target_tokens"].tolist()[n_prompt_positions:] == as_tokens(answer)
        assert all_close(datum.loss_fn_inputs["advantages"].tolist(),
                         [0.0] * n_prompt_positions + [advantage] * len(answer))
        assert all_close(datum.loss_fn_inputs["logprobs"].tolist(), [0.0] * n_prompt_positions + [-0.5] * len(answer))

    # every sampling request is sent before the first answer is read, and the two requests of the update are
    # sent before either result is read
    assert tc.log == (["sampling client after 0 updates"] + ["sample sent"] * 3 + ["read sample"] * 3
                      + ["forward_backward sent", "optim_step sent", "read forward_backward", "read optim_step"])

    # the tokens that the cost is computed from
    assert numbers["prompt_tokens"] == 4 * sum(prompt.length for prompt in prompts)
    assert numbers["sampled_tokens"] == sum(len(answer) for problem in problems for answer in ANSWERS[prompt_text(problem)])
    assert numbers["trained_tokens"] == sum(prompts[0].length + len(answer) - 1 for answer in ANSWERS[prompt_text(MIXED)])


def test_a_step_without_signal_makes_no_update():
    tc = StandInTrainingClient(ANSWERS)
    sampling_client = tc.save_weights_and_get_sampling_client().result()
    problems = [ALL_RIGHT, ALL_WRONG]
    numbers = rl.run_step(tc, sampling_client, RENDERER, problems, [prompt_of(problem) for problem in problems],
                          group_size=4, max_tokens=64, learning_rate=4e-5, format_penalty=0.1)
    assert tc.batches == [] and tc.learning_rates == []
    assert numbers["problems_with_signal"] == 0 and numbers["answers_trained_on"] == 0
    assert numbers["problems_all_right"] == 1 and numbers["problems_all_wrong"] == 1
    assert numbers["trained_tokens"] == 0 and close(numbers["accuracy"], 0.5)


def test_the_format_penalty_tells_wrong_answers_apart():
    problem = {"id": "format", "question": "What is 6 + 7?", "gold": "13"}
    answers = {prompt_text(problem): ["ANSWER: 12" + STOP, "It is twelve"]}     # both wrong; one has the line
    for penalty, n_updates in [(0.1, 1), (0.0, 0)]:
        tc = StandInTrainingClient(answers)
        sampling_client = tc.save_weights_and_get_sampling_client().result()
        rl.run_step(tc, sampling_client, RENDERER, [problem], [prompt_of(problem)], group_size=2, max_tokens=64,
                    learning_rate=4e-5, format_penalty=penalty)
        assert len(tc.batches) == n_updates
    # with the penalty, the answer that has the line is the one that is made more likely
    tc = StandInTrainingClient(answers)
    rl.run_step(tc, tc.save_weights_and_get_sampling_client().result(), RENDERER, [problem], [prompt_of(problem)],
                group_size=2, max_tokens=64, learning_rate=4e-5, format_penalty=0.1)
    with_line, without_line = (datum.loss_fn_inputs["advantages"].tolist()[-1] for datum in tc.batches[0])
    assert close(with_line, 0.05) and close(without_line, -0.05)


def test_a_step_counts_the_problems_with_all_answers_right_and_with_none_right():
    wrong_two_ways = {"id": "wrong-two-ways", "question": "What is 6 + 7?", "gold": "13"}
    answers = {**ANSWERS, prompt_text(wrong_two_ways): ["ANSWER: 12" + STOP, "It is twelve"] * 2}
    problems = [MIXED, ALL_RIGHT, ALL_WRONG, NO_LINE, wrong_two_ways]
    prompts = [prompt_of(problem) for problem in problems]
    # Every answer is right on one problem, and no answer is right on three. With the format penalty one of
    # the three still gives a signal, because only some of its answers have an answer line: it is counted as
    # all wrong all the same. The two counts do not depend on the penalty.
    for penalty, n_with_signal in [(0.1, 2), (0.0, 1)]:
        tc = StandInTrainingClient(answers)
        numbers = rl.run_step(tc, tc.save_weights_and_get_sampling_client().result(), RENDERER, problems, prompts,
                              group_size=4, max_tokens=64, learning_rate=4e-5, format_penalty=penalty)
        assert numbers["problems"] == 5 and numbers["problems_with_signal"] == n_with_signal
        assert numbers["problems_all_right"] == 1 and numbers["problems_all_wrong"] == 3


def test_held_out_accuracy():
    tc = StandInTrainingClient(ANSWERS)
    sampling_client = tc.save_weights_and_get_sampling_client().result()
    problems = [MIXED, ALL_RIGHT, ALL_WRONG, NO_LINE]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        result = rl.measure_held_out(sampling_client, RENDERER, problems, [prompt_of(problem) for problem in problems],
                                     max_tokens=64, step=10)
    assert result["step"] == 10 and close(result["accuracy"], 2 / 4)
    assert close(result["answer_line_share"], 3 / 4) and close(result["ended_share"], 3 / 4)
    assert "50.0%" in printed.getvalue()
    # one answer per problem, without randomness
    for _, num_samples, params in sampling_client.requests:
        assert num_samples == 1 and params.temperature == 0.0 and params.max_tokens == 64 and params.stop == [STOP]
    assert tc.batches == [] and tc.learning_rates == []             # nothing is learned from these answers
    assert result["sampled_tokens"] == sum(len(ANSWERS[prompt_text(problem)][0]) for problem in problems)
    # the first answers are kept for reading
    assert len(result["examples"]) == rl.N_EXAMPLES_KEPT == 3
    assert result["examples"][0] == {"id": "mixed", "gold": "7", "right": True, "extracted_answer": "7",
                                     "response": "3 + 4 = 7\nANSWER: 7"}
    assert result["examples"][2]["right"] is False and result["examples"][2]["extracted_answer"] == "1"


def test_the_loop():
    tc = StandInTrainingClient(ANSWERS)
    batches = [[MIXED], [ALL_RIGHT], [MIXED], [ALL_WRONG], [MIXED]]
    held_out = [ALL_RIGHT, ALL_WRONG]
    prompts = {problem["id"]: prompt_of(problem) for problem in [MIXED, ALL_RIGHT, ALL_WRONG]}
    progress = empty_progress()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        rl.train(tc, RENDERER, batches, prompts, held_out, group_size=4, max_tokens=64, learning_rate=4e-5,
                 format_penalty=0.1, eval_every=2, save_every=2, checkpoint_name="trial", progress=progress)

    # the line printed for a step says why a problem gave no signal: every answer right, or none
    step_lines = [line for line in printed.getvalue().splitlines() if line.strip().startswith("Step ")]
    assert len(step_lines) == 5
    assert "signal in 1/1 problems (all right in 0, all wrong in 0)" in step_lines[0]
    assert "signal in 0/1 problems (all right in 1, all wrong in 0)" in step_lines[1]
    assert "signal in 0/1 problems (all right in 0, all wrong in 1)" in step_lines[3]
    # and the share of the answers that did not end by themselves: one of the four in step 1, none in step 2
    assert "| cut off 25% |" in step_lines[0] and "| cut off 0% |" in step_lines[1]

    # a new sampling client before every step, and one for the last measurement, each from the weights of
    # that moment: steps 1, 3 and 5 have a signal and update the weights
    clients = [entry for entry in tc.log if entry.startswith("sampling client")]
    assert clients == [f"sampling client after {n} updates" for n in (0, 1, 1, 2, 2, 3)]
    assert [numbers["step"] for numbers in progress["steps"]] == [1, 2, 3, 4, 5]
    assert [numbers["answers_trained_on"] for numbers in progress["steps"]] == [4, 0, 4, 0, 4]
    assert tc.learning_rates == [4e-5] * 3

    # the held-out accuracy: before the first step, after every 2 steps, and after the last step
    assert [entry["step"] for entry in progress["held_out"]] == [0, 2, 4, 5]
    assert all(close(entry["accuracy"], 0.5) for entry in progress["held_out"])

    # --save_every 2: the weights after 2 and after 4 steps, which expire after 7 days
    assert tc.saved == [("trial-step-2", 7 * 24 * 3600), ("trial-step-4", 7 * 24 * 3600)]
    assert progress["intermediate_checkpoints"] == [
        {"after_steps": 2, "checkpoint_path": "tinker://run/sampler_weights/trial-step-2"},
        {"after_steps": 4, "checkpoint_path": "tinker://run/sampler_weights/trial-step-4"}]

    # with no problem set aside and without --save_every: one sampling client per step, and nothing else
    tc = StandInTrainingClient(ANSWERS)
    progress = empty_progress()
    with contextlib.redirect_stdout(io.StringIO()):
        rl.train(tc, RENDERER, batches[:2], prompts, [], group_size=4, max_tokens=64, learning_rate=4e-5,
                 format_penalty=0.1, eval_every=1, save_every=0, checkpoint_name="trial", progress=progress)
    assert len(tc.sampling_clients) == 2 and progress["held_out"] == [] and tc.saved == []
    assert len(progress["steps"]) == 2


# ---------------------------------------------------------------------------------------------------------
# MATH problems (--dataset math)
# ---------------------------------------------------------------------------------------------------------

def test_the_reference_answer_is_what_stands_in_the_last_box():
    assert rl.boxed_answer("So $x = \\boxed{\\frac{3}{4}}$.") == "\\frac{3}{4}"
    assert rl.boxed_answer("First $\\boxed{1}$, and then in all $\\boxed{2x + \\sqrt{5}}$.") == "2x + \\sqrt{5}"
    assert rl.boxed_answer("The answer is $\\boxed 7$.") == "7"         # a box without braces
    assert rl.boxed_answer("The answer is 7.") is None                  # no box
    assert rl.boxed_answer("The answer is $\\boxed{}$.") is None        # nothing in the box
    assert rl.boxed_answer("The answer is $\\boxed{7$.") is None        # a box that is not closed
    # the evaluation's task takes the target of a problem in the same way
    from inspect_evals.math.utils import record_to_sample
    row = {"problem": "What is $1 + 1$?", "level": "Level 1", "type": "Algebra", "solution": "It is $\\boxed{2}$."}
    assert record_to_sample(row).target == rl.boxed_answer(row["solution"]) == "2"
    assert [rl.math_level(text) for text in ("Level 1", "Level 5", "Level ?", "")] == [1, 5, None, None]


def test_math_rows_become_problems():
    rows = [    # made up for this test
        {"problem": "What is $1 + 1$?", "level": "Level 1", "type": "Algebra", "solution": "It is $\\boxed{2}$."},
        {"problem": "What is $2 + 2$?", "level": "Level 4", "type": "Algebra", "solution": "No box here."},
        {"problem": "Halve $3$.", "level": "Level 5", "type": "Prealgebra", "solution": "$\\boxed{\\frac{3}{2}}$"},
        {"problem": "What is $5 - 2$?", "level": "Level ?", "type": "Algebra", "solution": "$\\boxed{3}$"},
        {"problem": "  ", "level": "Level 2", "type": "Algebra", "solution": "$\\boxed{3}$"},
    ]
    problems, n_without_answer, n_other_level = rl.math_problems(rows)
    assert problems == [
        {"id": "math-train-0", "question": "What is $1 + 1$?", "gold": "2", "level": 1},
        {"id": "math-train-2", "question": "Halve $3$.", "gold": "\\frac{3}{2}", "level": 5},
        {"id": "math-train-3", "question": "What is $5 - 2$?", "gold": "3", "level": None}]
    assert (n_without_answer, n_other_level) == (2, 0)      # the row without a box and the row without a question
    # with levels: those levels only, and a problem keeps the id that it has without them
    problems, n_without_answer, n_other_level = rl.math_problems(rows, levels=[4, 5])
    assert [problem["id"] for problem in problems] == ["math-train-2"]
    assert (n_without_answer, n_other_level) == (2, 2)


def scorer_says_right(answer, gold):
    """What the project's own scorer (evaluation/math_scorer.py) says about a response that ends with this
    answer line. The scorer reads two things, which stand-ins give it: the response and the target."""
    from inspect_ai.scorer import CORRECT
    from evaluation.math_scorer import math_answer_match
    state = SimpleNamespace(output=SimpleNamespace(completion=f"Some work.\nANSWER: {answer}"))
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(math_answer_match()(state, SimpleNamespace(text=gold))).value == CORRECT
    finally:
        loop.close()


def test_math_answers_are_compared_as_the_evaluation_compares_them():
    same = [("\\frac{1}{2}", "\\frac{1}{2}"), ("0.5", "\\frac{1}{2}"), ("\\dfrac{1}{2}", "\\frac{1}{2}"),
            ("x^2+1", "1+x^2"), ("(1, 2)", "(1,2)"), ("1,000", "1000"), ("$\\frac{3}{4}$", "\\frac{3}{4}"),
            ("5 apples", "5"), ("3 \\le x", "x \\ge 3"),                    # only the first check says yes
            ("]1, 2[", "]1,2["), ("\\{\\}", "\\{ \\}"),                         # only the second
            ("\\frac{x}{2}+\\frac{x}{2}", "x"), ("10 dollars", "10")]       # only the third
    different = [("7", "8"), ("-3", "3"), ("\\frac{1}{3}", "\\frac{1}{2}"), ("garbage {{{", "5"), ("x+1", "x-1")]
    for answer, gold in same:
        assert rl.same_math_answer(answer, gold) is True, (answer, gold)
    for answer, gold in different:
        assert rl.same_math_answer(answer, gold) is False, (answer, gold)
    # the verdict is the one of the project's scorer, whatever it is
    others = [("\\boxed{5}", "5"), ("x = 3", "3"), ("\\text{odd}", "odd"), ("[0, 1)", "[0,1)"), ("10\\%", "10"),
              ("\\sqrt{2}", "1.41421356"), ("12 \\text{ cm}", "12"), ("\\frac{2}{4}", "\\frac{1}{2}"),
              ("1\\frac{1}{2}", "\\frac{3}{2}"), ("\\text{yes}", "\\text{Yes}"), ("2", "2.0000001")]
    for answer, gold in same + different + others:
        assert rl.same_math_answer(answer, gold) == scorer_says_right(answer, gold), (answer, gold)
    # the script's own event loop does the work: the current loop of the main thread is left as it is
    mine = asyncio.new_event_loop()
    asyncio.set_event_loop(mine)
    try:
        assert rl.same_math_answer("1", "1") and asyncio.get_event_loop() is mine
    finally:
        asyncio.set_event_loop(None)
        mine.close()


def test_grade_with_math_answers():
    cases = [   # the response, the reference answer, (has an answer line, is right)
        ("Half of it.\nANSWER: \\frac{1}{2}", "\\frac{1}{2}", (True, True)),
        ("Half of it.\nANSWER: 0.5", "\\frac{1}{2}", (True, True)),            # the same answer in another form
        ("ANSWER: \\frac{1}{3}", "\\frac{1}{2}", (True, False)),
        ("It is $\\boxed{\\frac{1}{2}}$.", "\\frac{1}{2}", (False, False)),     # right, but not on an answer line
        ("ANSWER: \\frac{1}{2}\nI hope that this helps!", "\\frac{1}{2}", (False, False)),
        ("<think>ANSWER: \\frac{1}{2}</think>", "\\frac{1}{2}", (False, False)),
        ("", "\\frac{1}{2}", (False, False)),
    ]
    for response, gold, facts in cases:
        assert rl.grade(response, gold, rl.same_math_answer) == facts, response
    # without an answer line the comparison is not asked at all
    asked = []
    assert rl.grade("no line", "1", lambda answer, gold: asked.append(answer) or True) == (False, False)
    assert asked == []
    # the comparison of GSM8K reads plain numbers only, which is why MATH needs its own
    assert rl.grade("ANSWER: \\frac{1}{2}", "\\frac{1}{2}") == (True, False)
    assert rl.grade("ANSWER: 7", "7", rl.same_math_answer) == rl.grade("ANSWER: 7", "7") == (True, True)


HALF = {"id": "half", "question": "What is half of $1$?", "gold": "\\frac{1}{2}", "level": 1}
THIRD = {"id": "third", "question": "What is a third of $1$?", "gold": "\\frac{1}{3}", "level": 2}


def math_prompt_of(problem):
    return RENDERER.build_generation_prompt(rl.prompt_messages(problem, SEED, rl.MATH_PROMPT_WORDINGS))


MATH_ANSWERS = {
    as_text(math_prompt_of(HALF).to_ints()): ["ANSWER: \\frac{1}{2}" + STOP,       # right: reward 1
                                              "ANSWER: 0.5" + STOP,                # right in another form: reward 1
                                              "ANSWER: \\frac{1}{3}" + STOP,       # another answer: reward 0
                                              "It is $\\boxed{\\frac{1}{2}}$"],    # no answer line: reward -0.1
    as_text(math_prompt_of(THIRD).to_ints()): ["A third.\nANSWER: \\dfrac{1}{3}" + STOP] * 4,
}


def test_one_step_on_math_problems():
    tc = StandInTrainingClient(MATH_ANSWERS)
    numbers = rl.run_step(tc, tc.save_weights_and_get_sampling_client().result(), RENDERER, [HALF, THIRD],
                          [math_prompt_of(HALF), math_prompt_of(THIRD)], group_size=4, max_tokens=64,
                          learning_rate=1e-5, format_penalty=0.1, same_answer=rl.same_math_answer)
    assert close(numbers["accuracy"], 6 / 8) and close(numbers["mean_reward"], (1 + 1 + 0 - 0.1 + 4) / 8)
    assert numbers["problems_with_signal"] == 1 and numbers["problems_all_right"] == 1
    assert numbers["answers_trained_on"] == 4 and tc.learning_rates == [1e-5]
    advantages = [datum.loss_fn_inputs["advantages"].tolist()[-1] for datum in tc.batches[0]]
    assert all_close(advantages, [1 - 0.475, 1 - 0.475, 0 - 0.475, -0.1 - 0.475])     # reward minus the group's mean

    # with the comparison of GSM8K, which run_step uses when it is given none, no fraction would count as right
    tc = StandInTrainingClient(MATH_ANSWERS)
    numbers = rl.run_step(tc, tc.save_weights_and_get_sampling_client().result(), RENDERER, [HALF, THIRD],
                          [math_prompt_of(HALF), math_prompt_of(THIRD)], group_size=4, max_tokens=64,
                          learning_rate=1e-5, format_penalty=0.1)
    assert numbers["accuracy"] == 0.0 and numbers["problems_all_wrong"] == 2


def test_the_loop_uses_the_comparison_that_it_is_given():
    prompts = {problem["id"]: math_prompt_of(problem) for problem in (HALF, THIRD)}
    for same_answer, step_accuracy, held_out_accuracy in [(rl.same_math_answer, 0.5, 1.0), (rl.same_number, 0.0, 0.0)]:
        tc = StandInTrainingClient(MATH_ANSWERS)
        progress = empty_progress()
        with contextlib.redirect_stdout(io.StringIO()):
            rl.train(tc, RENDERER, [[HALF]], prompts, [THIRD], group_size=4, max_tokens=64, learning_rate=1e-5,
                     format_penalty=0.1, eval_every=0, save_every=0, checkpoint_name="trial", progress=progress,
                     same_answer=same_answer)
        assert close(progress["steps"][0]["accuracy"], step_accuracy)
        # the held-out accuracy before the step and after it
        assert [entry["accuracy"] for entry in progress["held_out"]] == [held_out_accuracy] * 2


# ---------------------------------------------------------------------------------------------------------
# Cost and the command line
# ---------------------------------------------------------------------------------------------------------

def test_cost_estimates():
    million = 1_000_000
    assert close(rl.estimate_cost(million, 0, 0), rl.PRICE_PROMPT)
    assert close(rl.estimate_cost(0, million, 0), rl.PRICE_SAMPLED)
    assert close(rl.estimate_cost(0, 0, million), rl.PRICE_TRAINED)
    # 10 answers to prompts of 1,000 tokens in all, and 2 held-out answers to prompts of 100 tokens in all
    cost = rl.planned_cost(1000, 10, 100, 2, tokens_per_answer=50)
    sampled, trained, prompts = (10 + 2) * 50, 1000 + 10 * 50, 1000 + 100
    assert close(cost, rl.estimate_cost(prompts, sampled, trained)) and cost > 0
    assert rl.planned_cost(1000, 10, 100, 2, tokens_per_answer=500) > cost


def arguments(*words):
    """The arguments as read_arguments() returns them for a command line; None if it refuses the command line."""
    old_argv, sys.argv = sys.argv, ["train_rl.py", *words]
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return rl.read_arguments()
    except SystemExit:
        return None
    finally:
        sys.argv = old_argv


def test_the_command_line():
    state = "tinker://run/weights/sft"
    defaults = arguments("--dry_run")       # a dry run needs no starting point
    assert (defaults.num_steps, defaults.problems_per_step, defaults.group_size) == (40, 64, 8)
    assert defaults.ttl_days is None and not defaults.no_publish        # never expires, published
    assert arguments("--load_state", state).load_state == state
    assert arguments("--from_base").from_base
    assert arguments("--load_state", state, "--only_load").only_load

    assert arguments() is None                                          # a run needs a starting point
    assert arguments("--load_state", state, "--from_base") is None      # and only one
    assert arguments("--load_state", "sft") is None                     # not a tinker:// path
    assert arguments("--from_base", "--only_load") is None
    assert arguments("--from_base", "--group_size", "1") is None        # nothing to compare an answer with
    assert arguments("--from_base", "--num_steps", "0") is None
    assert arguments("--from_base", "--format_penalty", "2") is None
    assert arguments("--from_base", "--lr", "0") is None
    assert arguments("--from_base", "--ttl_days", "0.01") is None       # under an hour

    # the problems are GSM8K's unless --dataset math, which lets an answer be longer and can keep some levels only
    assert (defaults.dataset, defaults.max_tokens, defaults.levels) == ("gsm8k", 512, None)
    math = arguments("--dry_run", "--dataset", "math")
    assert (math.dataset, math.max_tokens, math.levels) == ("math", 1024, None)
    assert arguments("--dry_run", "--dataset", "math", "--max_tokens", "300").max_tokens == 300
    assert arguments("--dry_run", "--max_tokens", "300").max_tokens == 300
    assert arguments("--dry_run", "--dataset", "math", "--levels", "5", "4", "4").levels == [4, 5]
    assert arguments("--dry_run", "--levels", "4") is None              # levels are for MATH only
    assert arguments("--dry_run", "--dataset", "math", "--levels", "6") is None
    assert arguments("--dry_run", "--dataset", "aqua") is None
    assert arguments("--dry_run", "--dataset", "math", "--max_tokens", "0") is None


# ---------------------------------------------------------------------------------------------------------
# With the model's real tokenizer and renderer
# ---------------------------------------------------------------------------------------------------------

def test_with_the_real_renderer():
    try:
        tokenizer = rl.get_tokenizer(rl.MODEL)
        renderer = rl.renderers.get_renderer(rl.model_info.get_recommended_renderer_name(rl.MODEL), tokenizer)
    except Exception as error:
        print(f"        (skipped: the tokenizer could not be loaded, {type(error).__name__})")
        return
    assert renderer.get_stop_sequences() == [STOP]
    prompt = renderer.build_generation_prompt(rl.prompt_messages(MIXED, SEED))

    # an answer that ends by itself after the answer line
    tokens = tokenizer.encode(" 3 + 4 = 7\nANSWER: 7" + STOP, add_special_tokens=False)
    text, ended = rl.response_text(renderer, tokens)
    assert text == "3 + 4 = 7\nANSWER: 7" and ended
    assert rl.grade(text, MIXED["gold"]) == (True, True)
    datum = rl.rollout_to_datum(prompt, tokens, [-0.1] * len(tokens), advantage=0.5)
    assert datum.model_input.length == prompt.length + len(tokens) - 1
    assert datum.loss_fn_inputs["target_tokens"].tolist()[-len(tokens):] == tokens

    # an answer that goes on after the answer line until it is cut off: the evaluation finds no answer in it
    tokens = tokenizer.encode(" 3 + 4 = 7\nANSWER: 7\n\nLet me check that once more", add_special_tokens=False)
    text, ended = rl.response_text(renderer, tokens)
    assert not ended and rl.grade(text, MIXED["gold"]) == (False, False)


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for name, test in tests:
        test()
        print(f"passed  {name}")
    print(f"All {len(tests)} tests passed.")

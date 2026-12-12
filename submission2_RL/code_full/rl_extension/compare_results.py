"""
Compare evaluated checkpoints with the SFT baseline, problem by problem (the CPS 575 extension).

It reads what the project's evaluation wrote and prints the tables of rl_extension/README.md, "Benchmark
evaluations". It needs no network, no API key and no credits, and it changes no file.

What it prints, in four parts:

    1. Scores     For every checkpoint its three scores, with the standard error that the evaluation
                  reports, IFEval's four accuracies and the checkpoint's path. From the result files
                  (rl_extension/results/), which evaluation/eval_all.py writes with --output_path.
    2. Pairs      Every other checkpoint against the baseline on the same problems: the difference of the
                  two scores, an interval for it, and the number of problems that are right in both, in
                  one of the two only, and in neither. From the result files.
                    - The interval: the benchmark's problems are drawn again with replacement, --draws
                      times, the same draw for both checkpoints, and the difference of the two scores is
                      computed on every draw. The interval runs from the 2.5th to the 97.5th percentile
                      of these differences (a paired bootstrap).
                    - "exact p": if two checkpoints were equally good, every problem that only one of
                      them gets right would be a coin toss. The p-value is the chance of a split at
                      least as uneven as the one seen (McNemar's test in its exact form, two-sided).
                    - For IFEval the score is the mean of its four accuracies, and "right" in the counts
                      means that every instruction of the prompt was followed (the strict rule).
    3. Logs       Counts from Inspect's logs of the same evaluations: how long the answers are, how many
                  run to the token limit, how many end with an answer line, and the right answers by
                  MATH's levels and subjects and by IFEval's groups of instructions.
    4. Tokens     The tokens of every evaluation and what they cost at Tinker's prices (an estimate).

Parts 3 and 4 need Inspect's logs (evaluation/inspect-logs/). They are not in the repository: an evaluation
writes them. Where a folder is missing, the two parts are left out.

Course rule that this script is built around (PROJECT.md): no IFEval, MATH-500 or MBPP example may be used in
training. Inspect's logs hold the benchmarks' problems and the model's answers to them. This script takes
numbers and labels from a log and nothing else (see facts_of), and it prints counts only, so that no text of
a benchmark is displayed or written anywhere.

Usage, from the repository root with the virtual environment active:
    python rl_extension/compare_results.py
    python rl_extension/compare_results.py --no_logs        # parts 1 and 2 only
    python rl_extension/compare_results.py --draws 1000     # faster, with coarser intervals

To compare other evaluations, change EVALUATIONS below. Its first entry is the baseline.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-09.
"""

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from inspect_ai.log import read_eval_log
from inspect_ai.scorer import CORRECT

REPOSITORY = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------

# The evaluations to compare: the name shown in the tables, the result file, the folder of Inspect's logs.
# The first entry is the baseline that the others are compared with.
EVALUATIONS = (
    ("SFT baseline", "rl_extension/results/sft_results.json", "evaluation/inspect-logs/sft_baseline"),
    ("rl-gsm8k", "rl_extension/results/rl_gsm8k_results.json", "evaluation/inspect-logs/rl_gsm8k"),
    ("rl-math", "rl_extension/results/rl_math_results.json", "evaluation/inspect-logs/rl_math"),
)

BENCHMARKS = ("ifeval", "math500", "mbpp")      # their keys in a result file
SHOWN_AS = {"ifeval": "IFEval", "math500": "MATH-500", "mbpp": "MBPP"}
SCORE_METRIC = {"ifeval": "google/IFEval/final_acc", "math500": "math500/accuracy", "mbpp": "mbpp/accuracy"}
STDERR_METRIC = {"ifeval": "google/IFEval/final_stderr", "math500": "math500/stderr", "mbpp": "mbpp/stderr"}
LOG_TASK = {"ifeval": "ifeval", "math500": "math", "mbpp": "mbpp"}      # the end of the task's name in a log

DRAWS = 10_000          # --draws: how often the problems are drawn again for an interval
SEED = 575              # --seed: fixes the redraws, so that a second run prints the same intervals
CONFIDENCE = 0.95       # the share of the redraws that an interval holds
SHORT_ANSWER = 150      # tokens: a MATH-500 answer below this length is counted as short

# Dollars per million tokens, as in train_rl.py (Tinker's "Models & Pricing" page, read on 2026-12-09).
PRICE_PROMPT = 0.30     # tokens of a prompt that the model answers
PRICE_SAMPLED = 0.807   # tokens that the model generates


# ---------------------------------------------------------------------------------------------------------
# Parts 1 and 2: from the result files
# ---------------------------------------------------------------------------------------------------------

def ifeval_accuracies(samples):
    """IFEval's four accuracies: prompts strict, prompts loose, instructions strict, instructions loose.

    A prompt counts if all of its instructions were followed. An instruction-level accuracy is the share of
    all instructions that were followed. "Loose" also accepts an answer that follows an instruction after a
    small change, such as leaving out its first or its last line (the benchmark's own rule).
    """
    n_prompts = len(samples)
    n_instructions = sum(s["num_instructions"] for s in samples)
    return (sum(s["prompt_strict"] for s in samples) / n_prompts,
            sum(s["prompt_loose"] for s in samples) / n_prompts,
            sum(s["inst_strict"] for s in samples) / n_instructions,
            sum(s["inst_loose"] for s in samples) / n_instructions)


def score(benchmark, samples):
    """A benchmark's score, between 0 and 1: the mean of IFEval's four accuracies, else the share right."""
    if benchmark == "ifeval":
        return sum(ifeval_accuracies(samples)) / 4
    return sum(s["correct"] for s in samples) / len(samples)


def is_right(benchmark, sample):
    """Right or wrong, for counting problems. IFEval: every instruction of the prompt followed (strict)."""
    return bool(sample["prompt_strict"] if benchmark == "ifeval" else sample["correct"])


def load_results(path):
    """One result file of evaluation/eval_all.py. Stops if a benchmark is missing in it or did not finish."""
    with open(REPOSITORY / path) as f:
        results = json.load(f)
    for benchmark in BENCHMARKS:
        part = results.get(benchmark, {})
        if "samples" not in part:
            sys.exit(f"{path}: no samples of {SHOWN_AS[benchmark]} ({part.get('error', 'it was not evaluated')})")
        # Everything below is computed from the samples, so they have to give the score that the evaluation wrote.
        if abs(score(benchmark, part["samples"]) - part["metrics"][SCORE_METRIC[benchmark]]) > 1e-9:
            sys.exit(f"{path}: the samples of {SHOWN_AS[benchmark]} do not give the score in the file")
    return results


def pairs_of(benchmark, first, second):
    """The two samples of every problem, (first's, second's), in the order of the problems' ids."""
    first_by_id = {s["id"]: s for s in first[benchmark]["samples"]}
    second_by_id = {s["id"]: s for s in second[benchmark]["samples"]}
    if first_by_id.keys() != second_by_id.keys():
        sys.exit(f"{SHOWN_AS[benchmark]}: the two result files do not hold the same problems")
    return [(first_by_id[i], second_by_id[i]) for i in sorted(first_by_id, key=str)]


def pair_counts(benchmark, pairs):
    """The number of problems that are right in both, in the first only, in the second only, in neither."""
    counts = Counter((is_right(benchmark, a), is_right(benchmark, b)) for a, b in pairs)
    return counts[True, True], counts[True, False], counts[False, True], counts[False, False]


def exact_p(only_first, only_second):
    """Two-sided p-value of McNemar's test in its exact form.

    Only the problems that one of the two gets right and the other does not can tell them apart. If the two
    were equally good, each such problem would go either way with probability one half. The p-value is the
    chance that the smaller of the two counts would be as small as it is or smaller, times two for either
    direction, and at most 1.
    """
    n = only_first + only_second
    smaller = min(only_first, only_second)
    tail = sum(math.comb(n, k) for k in range(smaller + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def interval(benchmark, pairs, draws, seed):
    """An interval for (the second's score - the first's score), from redraws of the problems.

    One redraw takes as many problems as the benchmark has, with replacement, and keeps the two samples of
    every drawn problem together. The scores of both are computed on it as on the benchmark itself. The
    interval leaves out the same share of the redraws' differences at either end.
    """
    rng = random.Random(seed)
    n = len(pairs)
    differences = []
    for _ in range(draws):
        drawn = [pairs[rng.randrange(n)] for _ in range(n)]
        differences.append(score(benchmark, [b for a, b in drawn]) - score(benchmark, [a for a, b in drawn]))
    differences.sort()
    left_out = (1 - CONFIDENCE) / 2
    return differences[round(draws * left_out)], differences[round(draws * (1 - left_out)) - 1]


# ---------------------------------------------------------------------------------------------------------
# Parts 3 and 4: from Inspect's logs
# ---------------------------------------------------------------------------------------------------------

def facts_of(benchmark, sample):
    """The numbers and labels that parts 3 and 4 use of one sample of an Inspect log.

    Nothing else is taken from a log: not the problem, not the model's answer, not the reference solution. Of
    the answer that MATH-500's scorer extracts, only whether there is one.
    """
    if sample.error is not None:
        sys.exit(f"A sample of {SHOWN_AS[benchmark]} failed in the evaluation: evaluate again before comparing")
    result = next(iter(sample.scores.values()))      # every task of the evaluation has one scorer
    facts = {"prompt_tokens": sample.output.usage.input_tokens, "tokens": sample.output.usage.output_tokens}
    if benchmark == "ifeval":
        facts["right"] = bool(result.value["prompt_level_strict"])
        ids = sample.metadata["instruction_id_list"]     # such as "keywords:frequency": the group, then the kind
        facts["instructions"] = len(ids)
        facts["groups"] = sorted({i.split(":")[0] for i in ids})
    else:
        facts["right"] = result.value == CORRECT
    if benchmark == "math500":
        facts["answer_line"] = bool((result.answer or "").strip())      # did the scorer find an answer at all?
        facts["level"] = str(sample.metadata["level"])
        facts["subject"] = str(sample.metadata["subject"])
    return facts


def read_logs(folder):
    """facts_of every sample of one evaluation: {benchmark: {problem id: facts}}."""
    logs = {}
    for path in sorted((REPOSITORY / folder).glob("*.eval")):
        log = read_eval_log(str(path))
        task = log.eval.task.split("/")[-1]
        if task in logs:
            sys.exit(f"{folder}: two logs of the task {task}. Keep the log of one evaluation only in a folder")
        logs[task] = log
    all_facts = {}
    for benchmark in BENCHMARKS:
        if LOG_TASK[benchmark] not in logs:
            sys.exit(f"{folder}: no log of the task {LOG_TASK[benchmark]}")
        all_facts[benchmark] = {s.id: facts_of(benchmark, s) for s in logs[LOG_TASK[benchmark]].samples}
    return all_facts


def check_logs(name, results, facts):
    """Stops unless the logs are those of the evaluation in the result file: same problems, same verdicts."""
    for benchmark in BENCHMARKS:
        in_file = {s["id"]: is_right(benchmark, s) for s in results[benchmark]["samples"]}
        in_log = {i: sample["right"] for i, sample in facts[benchmark].items()}
        if in_file != in_log:
            sys.exit(f"{name}: Inspect's log of {SHOWN_AS[benchmark]} does not agree with the result file")


def log_rows(all_facts, max_tokens):
    """The rows of part 3 as texts: a label, then one number for every evaluation.

    all_facts holds what read_logs returns for every evaluation, the baseline's first. max_tokens gives the
    longest answer that the evaluation allowed for each benchmark (from the result file's settings).
    """
    base = all_facts[0]
    rows = []

    def how_many(label, benchmark, test, among=None):
        """One row: in every evaluation, the number of answers that pass a test, among some problems or all."""
        ids = list(base[benchmark]) if among is None else among
        rows.append([label] + [str(sum(1 for i in ids if test(facts[benchmark][i]))) for facts in all_facts])

    def typical(label, benchmark, summary):
        """One row: in every evaluation, the median or the mean of the answers' lengths in tokens."""
        rows.append([label] + [f"{summary([s['tokens'] for s in facts[benchmark].values()]):.0f}"
                               for facts in all_facts])

    def problems(benchmark, test):
        """The ids of the problems whose answer by the baseline passes a test."""
        return [i for i, sample in base[benchmark].items() if test(sample)]

    def right(sample):
        return sample["right"]

    math_limit = max_tokens["math500"]
    how_many(f"MATH-500: answers that ran to the limit of {math_limit:,} tokens", "math500",
             lambda s: s["tokens"] >= math_limit)
    how_many("MATH-500: answers in which the scorer finds no answer line", "math500", lambda s: not s["answer_line"])
    typical("MATH-500: tokens per answer, median", "math500", statistics.median)
    how_many(f"MATH-500: answers shorter than {SHORT_ANSWER} tokens", "math500", lambda s: s["tokens"] < SHORT_ANSWER)
    with_line = problems("math500", lambda s: s["answer_line"])
    without_line = problems("math500", lambda s: not s["answer_line"])
    how_many(f"MATH-500: right among the {len(with_line)} problems where the baseline ended with an answer line",
             "math500", right, with_line)
    how_many(f"MATH-500: right among the other {len(without_line)} problems", "math500", right, without_line)
    for key, called in (("level", "at level"), ("subject", "in")):
        for label in sorted({s[key] for s in base["math500"].values()}):
            among = problems("math500", lambda s: s[key] == label)
            how_many(f"MATH-500: right {called} {label} ({len(among)} problems)", "math500", right, among)

    ifeval_limit = max_tokens["ifeval"]
    how_many(f"IFEval: answers that ran to the limit of {ifeval_limit:,} tokens", "ifeval",
             lambda s: s["tokens"] >= ifeval_limit)
    at_limit = problems("ifeval", lambda s: s["tokens"] >= ifeval_limit)
    below_limit = problems("ifeval", lambda s: s["tokens"] < ifeval_limit)
    how_many(f"IFEval: strict passes among the {len(at_limit)} prompts where the baseline ran to the limit",
             "ifeval", right, at_limit)
    how_many(f"IFEval: strict passes among the other {len(below_limit)} prompts", "ifeval", right, below_limit)
    typical("IFEval: tokens per answer, median", "ifeval", statistics.median)
    for n in sorted({s["instructions"] for s in base["ifeval"].values()}):
        among = problems("ifeval", lambda s: s["instructions"] == n)
        how_many(f"IFEval: strict passes among the {len(among)} prompts with {n} instruction(s)", "ifeval", right, among)
    for group in sorted({g for s in base["ifeval"].values() for g in s["groups"]}):
        among = problems("ifeval", lambda s: group in s["groups"])
        how_many(f"IFEval: strict passes among the {len(among)} prompts with an instruction of the group {group}",
                 "ifeval", right, among)

    typical("MBPP: tokens per answer, mean", "mbpp", statistics.mean)
    return rows


def tokens_and_cost(facts):
    """Prompt tokens and sampled tokens of one evaluation, and their estimated cost in dollars."""
    samples = [sample for benchmark in BENCHMARKS for sample in facts[benchmark].values()]
    prompt_tokens = sum(s["prompt_tokens"] for s in samples)
    sampled_tokens = sum(s["tokens"] for s in samples)
    return prompt_tokens, sampled_tokens, (prompt_tokens * PRICE_PROMPT + sampled_tokens * PRICE_SAMPLED) / 1e6


# ---------------------------------------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------------------------------------

def print_table(rows):
    """Prints rows of texts in columns of equal width. The first row is the heading."""
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("   " + "   ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())


def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def read_arguments():
    parser = argparse.ArgumentParser(description="Compare evaluated checkpoints with the SFT baseline.")
    parser.add_argument("--draws", type=int, default=DRAWS, help="redraws of the problems for every interval")
    parser.add_argument("--seed", type=int, default=SEED, help="fixes the redraws")
    parser.add_argument("--no_logs", action="store_true", help="leave out parts 3 and 4 (Inspect's logs)")
    args = parser.parse_args()
    if args.draws < 100:
        parser.error("--draws must be 100 or more")
    return args


def main():
    args = read_arguments()
    names = [name for name, _, _ in EVALUATIONS]
    results = [load_results(path) for _, path, _ in EVALUATIONS]
    base_name, base = names[0], results[0]
    settings = base["settings"]
    for name, result in zip(names, results):
        if result["settings"] != settings:
            sys.exit(f"{name} was not evaluated with the settings of {base_name}: the comparison would not be fair")

    # ---- Part 1
    print("1. Scores, with the standard error that the evaluation reports, in points")
    print(f"   Every evaluation: renderer {settings['renderer_name']}, temperature {settings['temperature']}, "
          f"top_p {settings['top_p']}, at most "
          + ", ".join(f"{settings['max_tokens'][b]:,} tokens for {SHOWN_AS[b]}" for b in BENCHMARKS) + ".\n")
    rows = [["checkpoint"] + [f"{SHOWN_AS[b]} ({len(base[b]['samples'])} problems)" for b in BENCHMARKS]]
    for name, result in zip(names, results):
        row = [name]
        for b in BENCHMARKS:
            samples = result[b]["samples"]
            cell = f"{100 * score(b, samples):.1f}% ({100 * result[b]['metrics'][STDERR_METRIC[b]]:.1f})"
            if b != "ifeval":
                cell += f", {sum(is_right(b, s) for s in samples)} right"
            row.append(cell)
        rows.append(row)
    print_table(rows)
    print("\n   IFEval's score is the mean of four accuracies:")
    rows = [["checkpoint", "prompts strict", "prompts loose", "instructions strict", "instructions loose"]]
    for name, result in zip(names, results):
        rows.append([name] + [f"{100 * accuracy:.1f}%" for accuracy in ifeval_accuracies(result["ifeval"]["samples"])])
    print_table(rows)
    print("\n   Checkpoint paths:")
    print_table([[name, result["checkpoint_path"]] for name, result in zip(names, results)])

    # ---- Part 2
    print(f"\n2. The same problems, compared with the {base_name} pair by pair")
    print(f"   Difference of the scores in points, with a {CONFIDENCE:.0%} interval from {args.draws:,} redraws of the "
          f"problems (seed {args.seed}).")
    print("   Then the number of problems that are right in both, in one only, in neither. For IFEval: prompts on")
    print("   which every instruction was followed (the strict rule).\n")
    rows = [["benchmark", "checkpoint", "difference", f"{CONFIDENCE:.0%} interval", "both", "only the baseline",
             "only the checkpoint", "neither", "exact p"]]
    for b in BENCHMARKS:
        for name, result in zip(names[1:], results[1:]):
            pairs = pairs_of(b, base, result)
            difference = score(b, [second for first, second in pairs]) - score(b, [first for first, second in pairs])
            low, high = interval(b, pairs, args.draws, args.seed)
            both, only_base, only_other, neither = pair_counts(b, pairs)
            rows.append([SHOWN_AS[b], name, f"{100 * difference:+.1f}", f"{100 * low:+.1f} to {100 * high:+.1f}",
                         str(both), str(only_base), str(only_other), str(neither),
                         p_text(exact_p(only_base, only_other))])
    print_table(rows)
    others = list(zip(names, results))[1:]
    for (name_1, result_1), (name_2, result_2) in combinations(others, 2):
        print(f"\n   {name_1} and {name_2}, compared with each other:")
        rows = [["benchmark", "right in both", f"only in {name_1}", f"only in {name_2}", "in neither", "exact p"]]
        for b in BENCHMARKS:
            both, only_1, only_2, neither = pair_counts(b, pairs_of(b, result_1, result_2))
            rows.append([SHOWN_AS[b], str(both), str(only_1), str(only_2), str(neither), p_text(exact_p(only_1, only_2))])
        print_table(rows)

    # ---- Parts 3 and 4
    folders = [folder for _, _, folder in EVALUATIONS]
    missing = [folder for folder in folders if not (REPOSITORY / folder).is_dir()]
    if args.no_logs or missing:
        why = "--no_logs was given" if args.no_logs else f"Inspect's logs are not in {missing[0]}"
        print(f"\nParts 3 and 4 are left out: {why}.")
        return
    all_facts = [read_logs(folder) for folder in folders]
    for name, result, facts in zip(names, results, all_facts):
        check_logs(name, result, facts)

    print("\n3. Counts from Inspect's logs of these evaluations (numbers only: no text of a benchmark)\n")
    print_table([[""] + names] + log_rows(all_facts, settings["max_tokens"]))

    print("\n4. Tokens of every evaluation, and their cost at Tinker's prices (an estimate, not Tinker's bill)\n")
    rows = [["checkpoint", "prompt tokens", "sampled tokens", "estimated cost"]]
    total = 0.0
    for name, facts in zip(names, all_facts):
        prompt_tokens, sampled_tokens, dollars = tokens_and_cost(facts)
        rows.append([name, f"{prompt_tokens:,}", f"{sampled_tokens:,}", f"${dollars:.2f}"])
        total += dollars
    print_table(rows)
    print(f"\n   All of them together: ${total:.2f}")


if __name__ == "__main__":
    main()

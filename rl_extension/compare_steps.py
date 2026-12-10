"""
Compare the checkpoints that an RL run saved along the way, step by step (the CPS 575 extension).

compare_results.py compares finished checkpoints with the SFT baseline. This script asks where within a run
the change came. It also reads the evaluations of the checkpoints saved after steps 10, 20 and 30, puts all
evaluations of a run in the order of its steps, and prints the tables of rl_extension/README.md, "Benchmark
scores along the RL runs". It needs no network, no API key and no credits, and it changes no file.

What it prints, in five parts:

    1. Scores     For each run, the three scores after every evaluated step. Step 0 is the SFT checkpoint
                  that the run started from. Beside them two numbers from the run's own record
                  (rl_extension/runs/): the held-out accuracy that the run measured after that step, and
                  the estimated cost of the training steps since the step in the row above.
    2. Steps      One step against a later step on the same problems: every step with the next one, then
                  every step with the last one. The difference of the two scores, an interval for it, the
                  number of problems that are right at both steps, at one of them only and at neither, an
                  exact p-value, and the estimated cost of the training steps between the two.
    3. Runs       The runs against each other at the same step.
    4. Logs       Counts from Inspect's logs of the same evaluations, step by step.
    5. Tokens     The tokens of every evaluation and what they cost at Tinker's prices (an estimate).

Every score, interval, p-value and count is computed by the functions of compare_results.py. Its header says
how: the interval (a paired bootstrap), the exact p-value (McNemar's test), IFEval's score and its strict
rule, and what is taken from a log (numbers and labels, never text of a benchmark, as PROJECT.md requires).

Two checks are made before anything is printed, and the script stops if one fails:

    - every evaluation was made with the same settings;
    - every result file is the evaluation of the checkpoint that the run's record names for its step, so
      that no score can stand at a wrong step.

Parts 4 and 5 need Inspect's logs (evaluation/inspect-logs/). They are not in the repository: an evaluation
writes them. Where a folder is missing, the two parts are left out.

Usage, from the repository root with the virtual environment active:
    python rl_extension/compare_steps.py
    python rl_extension/compare_steps.py --no_logs        # parts 1 to 3 only
    python rl_extension/compare_steps.py --draws 1000     # faster, with coarser intervals

To follow other runs or other steps, change RUNS below.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-10.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))    # compare_results.py lies beside this script

import compare_results as cr


# ---------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------

# The evaluation of the SFT checkpoint that both runs started from: its result file, the folder of its logs.
SFT = ("rl_extension/results/sft_results.json", "evaluation/inspect-logs/sft_baseline")

# The runs to follow: the name shown in the tables, the run's record, and for every step whose checkpoint was
# evaluated the result file and the folder of Inspect's logs. Step 0 is the checkpoint that the run started from.
RUNS = (
    ("RL on GSM8K", "rl_extension/runs/rl-gsm8k_20261209-211507.json", {
        0: SFT,
        10: ("rl_extension/results/rl_gsm8k_step10_results.json", "evaluation/inspect-logs/rl_gsm8k_step10"),
        20: ("rl_extension/results/rl_gsm8k_step20_results.json", "evaluation/inspect-logs/rl_gsm8k_step20"),
        30: ("rl_extension/results/rl_gsm8k_step30_results.json", "evaluation/inspect-logs/rl_gsm8k_step30"),
        40: ("rl_extension/results/rl_gsm8k_results.json", "evaluation/inspect-logs/rl_gsm8k"),
    }),
    ("RL on MATH", "rl_extension/runs/rl-math_20261209-221332.json", {
        0: SFT,
        10: ("rl_extension/results/rl_math_step10_results.json", "evaluation/inspect-logs/rl_math_step10"),
        20: ("rl_extension/results/rl_math_step20_results.json", "evaluation/inspect-logs/rl_math_step20"),
        30: ("rl_extension/results/rl_math_step30_results.json", "evaluation/inspect-logs/rl_math_step30"),
        40: ("rl_extension/results/rl_math_results.json", "evaluation/inspect-logs/rl_math"),
    }),
)

# Dollars per million tokens of a training step, as in train_rl.py (which takes the number from
# evaluation/train_and_publish.py). The prices of prompt tokens and of sampled tokens are in compare_results.py.
PRICE_TRAINED = 1.463


# ---------------------------------------------------------------------------------------------------------
# A run: its record and the evaluations of its steps
# ---------------------------------------------------------------------------------------------------------

def read_record(path):
    """What this script uses of a run's record, which train_rl.py writes at the end of a run.

        checkpoints     by step, the path of the checkpoint after that step: step 0 is the checkpoint that
                        the run started from, the last step is the run's final checkpoint, and the steps
                        between are the checkpoints saved on the way (--save_every)
        held_out        by step, the held-out accuracy that the run measured after that step (0 to 1)
        cost_of_step    by step, the estimated cost in dollars of that one training step: its prompt tokens,
                        its sampled tokens and the tokens it trained on, at Tinker's prices
        cost_of_run     the estimated cost in dollars that the record gives for the whole run, which also
                        counts the held-out measurements
    """
    with open(cr.REPOSITORY / path) as f:
        record = json.load(f)
    checkpoints = {saved["after_steps"]: saved["checkpoint_path"] for saved in record["intermediate_checkpoints"]}
    checkpoints[0] = record["started_from"]
    checkpoints[record["training"]["steps_done"]] = record["checkpoint_path"]
    cost_of_step = {step["step"]: (step["prompt_tokens"] * cr.PRICE_PROMPT + step["sampled_tokens"] * cr.PRICE_SAMPLED
                                   + step["trained_tokens"] * PRICE_TRAINED) / 1e6
                    for step in record["steps"]}
    return {"checkpoints": checkpoints,
            "held_out": {measured["step"]: measured["accuracy"] for measured in record["held_out"]},
            "cost_of_step": cost_of_step,
            "cost_of_run": record["estimated_cost_dollars"]}


def cost_between(cost_of_step, earlier, later):
    """The estimated cost in dollars of the training steps after the step `earlier`, up to the step `later`."""
    return sum(cost for step, cost in cost_of_step.items() if earlier < step <= later)


def check_steps(name, checkpoints, results):
    """Stops unless every result file is the evaluation of the checkpoint that the record names for its step.

    results holds the content of a result file for every evaluated step. Without this check, a result file
    that is entered at a wrong step in RUNS would move its scores to that step unnoticed.
    """
    for step, result in results.items():
        if step not in checkpoints:
            sys.exit(f"{name}: the run's record names no checkpoint after step {step}")
        if result["checkpoint_path"] != checkpoints[step]:
            sys.exit(f"{name}: the result file at step {step} is the evaluation of another checkpoint than the "
                     f"one that the run's record names for that step")


def load_run(name, record_path, evaluated, loaded):
    """One run with everything that the tables need: its record and the result files of its steps, checked.

    evaluated is the run's table in RUNS: {step: (result file, folder of Inspect's logs)}. loaded keeps the
    result files that were read already, by path, so that a file that two runs share is read once.
    """
    if len(evaluated) < 2:
        sys.exit(f"{name}: the evaluations of two steps or more are needed")
    for path, _ in evaluated.values():
        if path not in loaded:
            loaded[path] = cr.load_results(path)
    run = {"name": name,
           "record_path": record_path,
           "steps": sorted(evaluated),
           "results": {step: loaded[path] for step, (path, _) in evaluated.items()},
           "files": {step: path for step, (path, _) in evaluated.items()},
           "folders": {step: folder for step, (_, folder) in evaluated.items()}}
    run.update(read_record(record_path))
    check_steps(name, run["checkpoints"], run["results"])
    return run


def check_settings(runs):
    """Stops unless every evaluation of every run was made with the same settings. Returns these settings."""
    settings = runs[0]["results"][runs[0]["steps"][0]]["settings"]
    for run in runs:
        for step in run["steps"]:
            if run["results"][step]["settings"] != settings:
                sys.exit(f"{run['name']}, step {step}: the evaluation was not made with the settings of the others: "
                         f"the comparison would not be fair")
    return settings


def step_pairs(steps):
    """Which steps are compared: every step with the next one, then every step with the last one.

    For the steps 0, 10, 20, 30 and 40: 0 to 10, 10 to 20, 20 to 30 and 30 to 40, then 0 to 40, 10 to 40 and
    20 to 40 (30 to 40 is in the list already).
    """
    with_the_next = list(zip(steps, steps[1:]))
    with_the_last = [(step, steps[-1]) for step in steps[:-2]]
    return with_the_next + with_the_last


# ---------------------------------------------------------------------------------------------------------
# The rows of the tables, as texts
# ---------------------------------------------------------------------------------------------------------

def score_rows(results, held_out, cost_of_step):
    """Part 1 for one run: after every evaluated step the three scores, the held-out accuracy and the cost.

    results holds the content of a result file for every evaluated step. A score is followed by the standard
    error that the evaluation reports, in parentheses, and by the number of problems that are right.
    """
    steps = sorted(results)
    first = results[steps[0]]
    rows = [["after step"]
            + [f"{cr.SHOWN_AS[b]} ({len(first[b]['samples'])} problems)" for b in cr.BENCHMARKS]
            + ["held-out accuracy", "cost of the steps since the row above"]]
    for position, step in enumerate(steps):
        row = [str(step)]
        for b in cr.BENCHMARKS:
            samples = results[step][b]["samples"]
            row.append(f"{100 * cr.score(b, samples):.1f}% "
                       f"({100 * results[step][b]['metrics'][cr.STDERR_METRIC[b]]:.1f}), "
                       f"{sum(cr.is_right(b, s) for s in samples)} right")
        row.append(f"{100 * held_out[step]:.1f}%" if step in held_out else "not measured")
        row.append("" if position == 0 else f"${cost_between(cost_of_step, steps[position - 1], step):.2f}")
        rows.append(row)
    return rows


def ifeval_rows(results):
    """Part 1 for one run: IFEval's four accuracies after every evaluated step."""
    rows = [["after step", "prompts strict", "prompts loose", "instructions strict", "instructions loose"]]
    for step in sorted(results):
        accuracies = cr.ifeval_accuracies(results[step]["ifeval"]["samples"])
        rows.append([str(step)] + [f"{100 * accuracy:.1f}%" for accuracy in accuracies])
    return rows


def step_rows(results, cost_of_step, draws, seed):
    """Part 2 for one run: a later step against an earlier one on the same problems, for every pair of step_pairs.

    The difference and its interval are the later step's score minus the earlier step's score, in points.
    """
    rows = [["benchmark", "steps", "difference", f"{cr.CONFIDENCE:.0%} interval", "both", "only the earlier step",
             "only the later step", "neither", "exact p", "cost of the steps between"]]
    for b in cr.BENCHMARKS:
        for earlier, later in step_pairs(sorted(results)):
            pairs = cr.pairs_of(b, results[earlier], results[later])      # (the earlier step's sample, the later's)
            difference = (cr.score(b, [at_later for at_earlier, at_later in pairs])
                          - cr.score(b, [at_earlier for at_earlier, at_later in pairs]))
            low, high = cr.interval(b, pairs, draws, seed)
            both, only_earlier, only_later, neither = cr.pair_counts(b, pairs)
            rows.append([cr.SHOWN_AS[b], f"{earlier} to {later}", f"{100 * difference:+.1f}",
                         f"{100 * low:+.1f} to {100 * high:+.1f}", str(both), str(only_earlier), str(only_later),
                         str(neither), cr.p_text(cr.exact_p(only_earlier, only_later)),
                         f"${cost_between(cost_of_step, earlier, later):.2f}"])
    return rows


def run_rows(name_1, results_1, name_2, results_2):
    """Part 3 for two runs: their two checkpoints of the same step, problem by problem.

    Only a step that was evaluated in both runs can be compared. A step at which both runs have the same
    checkpoint is left out: that is the checkpoint both started from.
    """
    rows = [["benchmark", "after step", "right in both", f"only in {name_1}", f"only in {name_2}", "in neither",
             "exact p"]]
    steps = [step for step in sorted(results_1)
             if step in results_2 and results_1[step]["checkpoint_path"] != results_2[step]["checkpoint_path"]]
    for b in cr.BENCHMARKS:
        for step in steps:
            both, only_1, only_2, neither = cr.pair_counts(b, cr.pairs_of(b, results_1[step], results_2[step]))
            rows.append([cr.SHOWN_AS[b], str(step), str(both), str(only_1), str(only_2), str(neither),
                         cr.p_text(cr.exact_p(only_1, only_2))])
    return rows


# ---------------------------------------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------------------------------------

def read_arguments():
    parser = argparse.ArgumentParser(description="Compare the checkpoints that an RL run saved along the way.")
    parser.add_argument("--draws", type=int, default=cr.DRAWS, help="redraws of the problems for every interval")
    parser.add_argument("--seed", type=int, default=cr.SEED, help="fixes the redraws")
    parser.add_argument("--no_logs", action="store_true", help="leave out parts 4 and 5 (Inspect's logs)")
    args = parser.parse_args()
    if args.draws < 100:
        parser.error("--draws must be 100 or more")
    return args


def main():
    args = read_arguments()
    loaded = {}
    runs = [load_run(name, record_path, evaluated, loaded) for name, record_path, evaluated in RUNS]
    settings = check_settings(runs)

    # ---- Part 1
    print("1. Scores after every evaluated step, with the standard error that the evaluation reports, in points")
    print("   Step 0 is the checkpoint that the run started from. \"right\" for IFEval: prompts on which every")
    print("   instruction was followed (the strict rule). The last two columns are from the run's record: the")
    print("   accuracy that the run measured on the problems it had set aside, and the estimated cost of the")
    print("   training steps since the row above.")
    print(f"   Every evaluation: renderer {settings['renderer_name']}, temperature {settings['temperature']}, "
          f"top_p {settings['top_p']}, at most "
          + ", ".join(f"{settings['max_tokens'][b]:,} tokens for {cr.SHOWN_AS[b]}" for b in cr.BENCHMARKS) + ".")
    for run in runs:
        first, last = run["steps"][0], run["steps"][-1]
        print(f"\n   {run['name']} (its record: {run['record_path']})")
        cr.print_table(score_rows(run["results"], run["held_out"], run["cost_of_step"]))
        print(f"   The training steps {first + 1} to {last} together: "
              f"${cost_between(run['cost_of_step'], first, last):.2f}. With its held-out measurements the record "
              f"gives ${run['cost_of_run']:.2f} for the run.")
        print("\n   IFEval's score is the mean of four accuracies:")
        cr.print_table(ifeval_rows(run["results"]))
        print("\n   Checkpoint paths:")
        cr.print_table([[f"after step {step}", run["results"][step]["checkpoint_path"]] for step in run["steps"]])

    # ---- Part 2
    print("\n2. One step against a later step, on the same problems")
    print("   Difference of the scores in points (the later step minus the earlier one), "
          f"with a {cr.CONFIDENCE:.0%} interval")
    print(f"   from {args.draws:,} redraws of the problems (seed {args.seed}). "
          "Then the number of problems that are right at")
    print("   both steps, at one only, at neither (for IFEval: the strict rule), the exact p-value of the two \"only\"")
    print("   counts, and the estimated cost of the training steps between the two.")
    for run in runs:
        print(f"\n   {run['name']}")
        cr.print_table(step_rows(run["results"], run["cost_of_step"], args.draws, args.seed))

    # ---- Part 3
    print("\n3. The runs against each other at the same step")
    for run_1, run_2 in combinations(runs, 2):
        print(f"\n   {run_1['name']} and {run_2['name']}:")
        cr.print_table(run_rows(run_1["name"], run_1["results"], run_2["name"], run_2["results"]))

    # ---- Parts 4 and 5
    folders = sorted({folder for run in runs for folder in run["folders"].values()})
    missing = [folder for folder in folders if not (cr.REPOSITORY / folder).is_dir()]
    if args.no_logs or missing:
        why = "--no_logs was given" if args.no_logs else f"Inspect's logs are not in {missing[0]}"
        print(f"\nParts 4 and 5 are left out: {why}.")
        return
    facts = {folder: cr.read_logs(folder) for folder in folders}
    for run in runs:
        for step in run["steps"]:
            cr.check_logs(f"{run['name']}, step {step}", run["results"][step], facts[run["folders"][step]])

    print("\n4. Counts from Inspect's logs of these evaluations, step by step (numbers only: no text of a benchmark)")
    print("   \"The baseline\" in a row's label is step 0, the checkpoint that the run started from.")
    for run in runs:
        print(f"\n   {run['name']}")
        cr.print_table([[""] + [f"step {step}" for step in run["steps"]]]
                       + cr.log_rows([facts[run["folders"][step]] for step in run["steps"]], settings["max_tokens"]))

    print("\n5. Tokens of every evaluation, and their cost at Tinker's prices (an estimate, not Tinker's bill)\n")
    rows = [["result file of the evaluation", "prompt tokens", "sampled tokens", "estimated cost"]]
    total = 0.0
    listed = set()
    for run in runs:
        for step in run["steps"]:
            folder = run["folders"][step]
            if folder in listed:        # an evaluation that two runs share is listed and counted once
                continue
            listed.add(folder)
            prompt_tokens, sampled_tokens, dollars = cr.tokens_and_cost(facts[folder])
            rows.append([Path(run["files"][step]).name, f"{prompt_tokens:,}", f"{sampled_tokens:,}", f"${dollars:.2f}"])
            total += dollars
    cr.print_table(rows)
    print(f"\n   All of them together: ${total:.2f}")


if __name__ == "__main__":
    main()

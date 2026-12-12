"""
Unit tests for compare_steps.py. They need no network, no API key, no credits and no Inspect logs.

Run from the repository root with the virtual environment active:
    python rl_extension/test_compare_steps.py

A score, an interval, a p-value and a count are computed by the functions of compare_results.py, which
test_compare_results.py tests. The tests here cover what compare_steps.py adds: reading a run's record, the
two checks that are made before anything is printed, which steps are compared, and the rows of its tables.

The last test reads the two run records and the nine result files in rl_extension/ and checks numbers that
README.md gives for them. It is skipped where the files are missing.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-10.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_results as cr
import compare_steps as cs

SETTINGS = {"renderer_name": "role_colon", "temperature": 0.0, "top_p": 1.0,
            "max_tokens": {"ifeval": 1024, "math500": 4096, "mbpp": 4096}, "limit": None}


def stops(function, *arguments):
    """True if the function stops the program (sys.exit) instead of returning."""
    try:
        function(*arguments)
    except SystemExit:
        return True
    return False


def flags(text):
    """ "1101" gives [True, True, False, True]: right or wrong, problem by problem."""
    return [character == "1" for character in text]


def result_file(checkpoint_path, ifeval, math, mbpp, stderr=(0.011, 0.022, 0.033), settings=SETTINGS):
    """The content of a result file. ifeval, math and mbpp say what is right, problem by problem (see flags).

    Every IFEval prompt has one instruction here and passes loosely exactly when it passes strictly, so that
    IFEval's score is the share of the prompts that pass.
    """
    def share(text):
        return sum(flags(text)) / len(text)

    return {
        "checkpoint_path": checkpoint_path,
        "settings": settings,
        "ifeval": {"metrics": {"google/IFEval/final_acc": share(ifeval), "google/IFEval/final_stderr": stderr[0]},
                   "samples": [{"id": i, "prompt_strict": flag, "prompt_loose": flag, "num_instructions": 1,
                                "inst_strict": int(flag), "inst_loose": int(flag)}
                               for i, flag in enumerate(flags(ifeval))]},
        "math500": {"metrics": {"math500/accuracy": share(math), "math500/stderr": stderr[1]},
                    "samples": [{"id": f"m{i}", "correct": flag} for i, flag in enumerate(flags(math))]},
        "mbpp": {"metrics": {"mbpp/accuracy": share(mbpp), "mbpp/stderr": stderr[2]},
                 "samples": [{"id": i, "correct": flag} for i, flag in enumerate(flags(mbpp))]},
    }


# ---------------------------------------------------------------------------------------------------------
# A made-up run: it stopped after 4 of 6 planned steps, and its checkpoints after steps 0, 2 and 4 are evaluated
# ---------------------------------------------------------------------------------------------------------

START = "tinker://sft/sampler_weights/start"
MIDDLE = "tinker://run/sampler_weights/rl-step-2"
FINAL = "tinker://run/sampler_weights/rl"

RECORD = {
    "started_from": START,
    "checkpoint_path": FINAL,
    "training": {"steps_planned": 6, "steps_done": 4},
    "estimated_cost_dollars": 9.87,
    "intermediate_checkpoints": [{"after_steps": 2, "checkpoint_path": MIDDLE}],
    "held_out": [{"step": 0, "accuracy": 0.5, "answer_line_share": 0.9},
                 {"step": 2, "accuracy": 0.625, "answer_line_share": 0.95},
                 {"step": 4, "accuracy": 0.75, "answer_line_share": 1.0}],
    # a million tokens of one kind in each of the first three steps: the cost of such a step is that kind's price
    "steps": [{"step": 1, "prompt_tokens": 1_000_000, "sampled_tokens": 0, "trained_tokens": 0},
              {"step": 2, "prompt_tokens": 0, "sampled_tokens": 1_000_000, "trained_tokens": 0},
              {"step": 3, "prompt_tokens": 0, "sampled_tokens": 0, "trained_tokens": 1_000_000},
              {"step": 4, "prompt_tokens": 2_000_000, "sampled_tokens": 1_000_000, "trained_tokens": 1_000_000}],
}

RESULTS = {
    0: result_file(START, ifeval="1100", math="1111100000", mbpp="10000"),
    2: result_file(MIDDLE, ifeval="1110", math="1111011100", mbpp="11000"),
    4: result_file(FINAL, ifeval="0111", math="1111111110", mbpp="01110", stderr=(0.012, 0.023, 0.034)),
}

COST_OF_STEP = {1: 1.0, 2: 2.0, 3: 4.0, 4: 8.0}        # dollars: no two sets of steps cost the same


# ---------------------------------------------------------------------------------------------------------
# A run's record, and the two checks
# ---------------------------------------------------------------------------------------------------------

def test_a_record_gives_checkpoints_accuracy_and_cost_by_step():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "record.json"
        path.write_text(json.dumps(RECORD))
        record = cs.read_record(str(path))
    assert record["checkpoints"] == {0: START, 2: MIDDLE, 4: FINAL}     # the final checkpoint: after the steps done
    assert record["held_out"] == {0: 0.5, 2: 0.625, 4: 0.75}
    costs = record["cost_of_step"]
    assert sorted(costs) == [1, 2, 3, 4]
    # dollars per million tokens: 0.30 for prompts, 0.807 for sampled tokens, 1.463 for training
    assert abs(costs[1] - 0.30) < 1e-12 and abs(costs[2] - 0.807) < 1e-12 and abs(costs[3] - 1.463) < 1e-12
    assert abs(costs[4] - (2 * 0.30 + 0.807 + 1.463)) < 1e-12
    assert record["cost_of_run"] == 9.87


def test_cost_between_counts_the_steps_after_the_earlier_one_up_to_the_later_one():
    assert cs.cost_between(COST_OF_STEP, 0, 2) == 3.0       # steps 1 and 2
    assert cs.cost_between(COST_OF_STEP, 2, 4) == 12.0      # steps 3 and 4: step 2 is not counted again
    assert cs.cost_between(COST_OF_STEP, 0, 4) == 15.0
    assert cs.cost_between(COST_OF_STEP, 1, 3) == 6.0
    assert cs.cost_between(COST_OF_STEP, 2, 2) == 0


def test_a_result_file_has_to_stand_at_its_own_step():
    checkpoints = {0: START, 2: MIDDLE, 4: FINAL}
    assert not stops(cs.check_steps, "run", checkpoints, RESULTS)
    assert not stops(cs.check_steps, "run", checkpoints, {0: RESULTS[0], 4: RESULTS[4]})     # a step not evaluated
    assert stops(cs.check_steps, "run", checkpoints, {0: RESULTS[0], 2: RESULTS[4], 4: RESULTS[2]})     # two swapped
    assert stops(cs.check_steps, "run", checkpoints, {0: RESULTS[2], 4: RESULTS[4]})     # not the checkpoint at the start
    assert stops(cs.check_steps, "run", checkpoints, {0: RESULTS[0], 3: RESULTS[4]})     # no checkpoint after step 3


def test_load_run():
    with tempfile.TemporaryDirectory() as folder:

        def written(name, content):
            path = Path(folder) / name
            path.write_text(json.dumps(content))
            return str(path)

        record_path = written("record.json", RECORD)
        evaluated = {4: (written("step4.json", RESULTS[4]), "logs/step4"),
                     0: (written("step0.json", RESULTS[0]), "logs/step0"),
                     2: (written("step2.json", RESULTS[2]), "logs/step2")}
        loaded = {}
        run = cs.load_run("made-up run", record_path, evaluated, loaded)
        assert run["name"] == "made-up run" and run["record_path"] == record_path
        assert run["steps"] == [0, 2, 4]                    # in the order of the steps, not of the table
        assert run["results"] == RESULTS
        assert run["files"] == {step: path for step, (path, _) in evaluated.items()}
        assert run["folders"] == {0: "logs/step0", 2: "logs/step2", 4: "logs/step4"}
        assert run["checkpoints"] == {0: START, 2: MIDDLE, 4: FINAL} and run["held_out"][4] == 0.75
        assert run["cost_of_step"].keys() == {1, 2, 3, 4} and run["cost_of_run"] == 9.87

        # a result file that two runs share is read once: the second run gets what the first one read
        second = cs.load_run("second run", record_path, {0: evaluated[0], 4: evaluated[4]}, loaded)
        assert second["results"][0] is run["results"][0] and second["results"][4] is run["results"][4]
        assert sorted(loaded) == sorted(path for path, _ in evaluated.values())

        # two result files entered at each other's step
        assert stops(cs.load_run, "swapped", record_path, {0: evaluated[0], 2: evaluated[4], 4: evaluated[2]}, {})
        # one evaluated step: nothing to compare
        assert stops(cs.load_run, "one step", record_path, {0: evaluated[0]}, {})
        assert not stops(cs.load_run, "two steps", record_path, {0: evaluated[0], 4: evaluated[4]}, {})


def test_every_evaluation_needs_the_same_settings():
    run = {"name": "run", "steps": [0, 2, 4], "results": RESULTS}
    assert cs.check_settings([run]) == SETTINGS and cs.check_settings([run, run]) == SETTINGS
    sampled = result_file(MIDDLE, "1110", "1111011100", "11000", settings={**SETTINGS, "temperature": 1.0})
    changed = {"name": "changed", "steps": [0, 2], "results": {0: RESULTS[0], 2: sampled}}
    assert stops(cs.check_settings, [changed])              # within a run
    assert stops(cs.check_settings, [run, changed])         # in a later run
    first_differs = {"name": "first differs", "steps": [2, 4], "results": {2: sampled, 4: RESULTS[4]}}
    assert stops(cs.check_settings, [first_differs])


# ---------------------------------------------------------------------------------------------------------
# Which steps are compared, and the rows of the tables
# ---------------------------------------------------------------------------------------------------------

def test_step_pairs():
    assert cs.step_pairs([0, 10, 20, 30, 40]) == [(0, 10), (10, 20), (20, 30), (30, 40),
                                                  (0, 40), (10, 40), (20, 40)]
    assert cs.step_pairs([0, 2, 4]) == [(0, 2), (2, 4), (0, 4)]
    assert cs.step_pairs([0, 40]) == [(0, 40)]      # one pair, and not a second time as "with the last one"


def test_score_rows():
    held_out = {0: 0.5, 2: 0.625}       # this run measured nothing after step 4
    rows = cs.score_rows(RESULTS, held_out, COST_OF_STEP)
    assert rows == [
        ["after step", "IFEval (4 problems)", "MATH-500 (10 problems)", "MBPP (5 problems)", "held-out accuracy",
         "cost of the steps since the row above"],
        ["0", "50.0% (1.1), 2 right", "50.0% (2.2), 5 right", "20.0% (3.3), 1 right", "50.0%", ""],
        ["2", "75.0% (1.1), 3 right", "70.0% (2.2), 7 right", "40.0% (3.3), 2 right", "62.5%", "$3.00"],
        ["4", "75.0% (1.2), 3 right", "90.0% (2.3), 9 right", "60.0% (3.4), 3 right", "not measured", "$12.00"],
    ]
    # the rows are in the order of the steps, in whatever order the steps were entered
    assert cs.score_rows({4: RESULTS[4], 0: RESULTS[0], 2: RESULTS[2]}, held_out, COST_OF_STEP) == rows
    # with a step left out, the cost is that of all steps since the row above: steps 1 to 4
    assert cs.score_rows({0: RESULTS[0], 4: RESULTS[4]}, held_out, COST_OF_STEP)[2][-1] == "$15.00"


def test_ifeval_rows():
    # four prompts with 8 instructions in all. Prompts: 1 passes by the strict rule, 2 by the loose one.
    # Instructions: 3 are followed by the strict rule, 6 by the loose one.
    samples = [{"id": 1, "prompt_strict": True, "prompt_loose": True, "num_instructions": 1, "inst_strict": 1, "inst_loose": 1},
               {"id": 2, "prompt_strict": False, "prompt_loose": True, "num_instructions": 3, "inst_strict": 1, "inst_loose": 3},
               {"id": 3, "prompt_strict": False, "prompt_loose": False, "num_instructions": 2, "inst_strict": 1, "inst_loose": 1},
               {"id": 4, "prompt_strict": False, "prompt_loose": False, "num_instructions": 2, "inst_strict": 0, "inst_loose": 1}]
    results = {5: RESULTS[2], 0: {"ifeval": {"samples": samples}}}
    assert cs.ifeval_rows(results) == [
        ["after step", "prompts strict", "prompts loose", "instructions strict", "instructions loose"],
        ["0", "25.0%", "50.0%", "37.5%", "75.0%"],
        ["5", "75.0%", "75.0%", "75.0%", "75.0%"],
    ]


def test_step_rows():
    rows = cs.step_rows(RESULTS, COST_OF_STEP, draws=100, seed=7)
    assert rows[0] == ["benchmark", "steps", "difference", "95% interval", "both", "only the earlier step",
                       "only the later step", "neither", "exact p", "cost of the steps between"]
    without_the_interval = [row[:3] + row[4:] for row in rows[1:]]
    assert without_the_interval == [
        ["IFEval", "0 to 2", "+25.0", "2", "0", "1", "1", "1.000", "$3.00"],
        ["IFEval", "2 to 4", "+0.0", "2", "1", "1", "0", "1.000", "$12.00"],
        ["IFEval", "0 to 4", "+25.0", "1", "1", "2", "0", "1.000", "$15.00"],
        # MATH-500 from step 0 to step 2: 5 right, then 7. One problem is lost and three are won, so the
        # difference is the later step minus the earlier one, and "only the earlier step" is the 1.
        ["MATH-500", "0 to 2", "+20.0", "4", "1", "3", "2", "0.625", "$3.00"],
        ["MATH-500", "2 to 4", "+20.0", "7", "0", "2", "1", "0.500", "$12.00"],
        ["MATH-500", "0 to 4", "+40.0", "5", "0", "4", "1", "0.125", "$15.00"],
        ["MBPP", "0 to 2", "+20.0", "1", "0", "1", "3", "1.000", "$3.00"],
        ["MBPP", "2 to 4", "+20.0", "1", "1", "2", "1", "1.000", "$12.00"],
        ["MBPP", "0 to 4", "+40.0", "0", "1", "3", "1", "0.625", "$15.00"],
    ]
    # the steps are compared in their order, in whatever order they were entered
    assert cs.step_rows({4: RESULTS[4], 0: RESULTS[0], 2: RESULTS[2]}, COST_OF_STEP, draws=100, seed=7) == rows


def test_step_rows_take_their_interval_from_the_given_redraws():
    # 60 problems, of which the earlier step gets 20 right and the later step 35 (15 of the same and 20 more).
    # With few redraws the interval moves from seed to seed, so the seed that was used shows in the row.
    earlier = result_file(START, "1100", "1" * 20 + "0" * 40, "10000")
    later = result_file(FINAL, "1110", "1" * 15 + "0" * 5 + "1" * 20 + "0" * 20, "11000")
    pairs = cr.pairs_of("math500", earlier, later)      # (the earlier step's sample, the later step's)
    cells = set()
    for seed in range(8):
        rows = cs.step_rows({0: earlier, 4: later}, COST_OF_STEP, draws=100, seed=seed)
        (cell,) = [row[3] for row in rows if row[0] == "MATH-500"]
        low, high = cr.interval("math500", pairs, draws=100, seed=seed)
        assert cell == f"{100 * low:+.1f} to {100 * high:+.1f}"
        assert low < 0.25 < high        # the difference itself: (35 - 20) / 60, the later step minus the earlier
        cells.add(cell)
    assert len(cells) > 1


def test_run_rows():
    # the first run, with its steps entered from the last to the first, and one more step that only it has
    first = {6: RESULTS[4], 4: RESULTS[4], 2: RESULTS[2], 0: RESULTS[0]}
    second = {0: RESULTS[0],    # the same checkpoint as the first run at step 0: there is nothing to compare
              2: result_file("tinker://other/sampler_weights/rl-step-2", ifeval="0110", math="1101110000", mbpp="11100"),
              3: result_file("tinker://other/sampler_weights/rl-step-3", ifeval="1111", math="1111111111", mbpp="11111"),
              4: result_file("tinker://other/sampler_weights/rl", ifeval="1011", math="0111111011", mbpp="11010")}
    # step 6 was evaluated in the first run only and step 3 in the second only: steps 2 and 4 are compared
    assert cs.run_rows("first", first, "second", second) == [
        ["benchmark", "after step", "right in both", "only in first", "only in second", "in neither", "exact p"],
        ["IFEval", "2", "2", "1", "0", "1", "1.000"],
        ["IFEval", "4", "2", "1", "1", "0", "1.000"],
        ["MATH-500", "2", "4", "3", "1", "2", "0.625"],
        ["MATH-500", "4", "7", "2", "1", "0", "1.000"],
        ["MBPP", "2", "2", "0", "1", "2", "1.000"],
        ["MBPP", "4", "2", "1", "1", "1", "1.000"],
    ]


# ---------------------------------------------------------------------------------------------------------
# The two run records of 2026-12-09 and the nine result files of 2026-12-09 and 2026-12-10
# ---------------------------------------------------------------------------------------------------------

def test_the_records_and_result_files_of_the_two_runs():
    needed = [record_path for _, record_path, _ in cs.RUNS]
    needed += [path for _, _, evaluated in cs.RUNS for path, _ in evaluated.values()]
    if not all((cr.REPOSITORY / path).exists() for path in needed):
        print("        (skipped: the records or the result files are not there)")
        return
    loaded = {}
    gsm8k, math = [cs.load_run(name, record_path, evaluated, loaded) for name, record_path, evaluated in cs.RUNS]
    assert len(loaded) == 9         # the SFT checkpoint once, then four steps of each run
    assert gsm8k["steps"] == math["steps"] == [0, 10, 20, 30, 40]
    cs.check_settings([gsm8k, math])

    def right(run, benchmark):
        return [sum(cr.is_right(benchmark, s) for s in run["results"][step][benchmark]["samples"])
                for step in run["steps"]]

    def scores(run, benchmark):
        return [round(100 * cr.score(benchmark, run["results"][step][benchmark]["samples"]), 1) for step in run["steps"]]

    # the table of scores in README.md
    assert right(gsm8k, "ifeval") == [341, 369, 386, 398, 395] and right(math, "ifeval") == [341, 371, 384, 396, 396]
    assert right(gsm8k, "math500") == [318, 383, 394, 402, 409] and right(math, "math500") == [318, 392, 398, 406, 406]
    assert right(gsm8k, "mbpp") == [195, 197, 196, 196, 197] and right(math, "mbpp") == [195, 197, 195, 196, 199]
    assert scores(gsm8k, "ifeval") == [69.6, 74.4, 76.6, 78.9, 78.3]
    assert scores(math, "ifeval") == [69.6, 74.3, 76.6, 78.3, 78.3]
    assert scores(gsm8k, "math500") == [63.6, 76.6, 78.8, 80.4, 81.8]
    assert scores(math, "math500") == [63.6, 78.4, 79.6, 81.2, 81.2]
    assert scores(gsm8k, "mbpp") == [75.9, 76.7, 76.3, 76.3, 76.7]
    assert scores(math, "mbpp") == [75.9, 76.7, 75.9, 76.3, 77.4]

    # from the records: the held-out accuracy, and the estimated cost of every 10 steps
    assert [gsm8k["held_out"][step] for step in gsm8k["steps"]] == [0.87, 0.925, 0.935, 0.935, 0.925]
    assert [math["held_out"][step] for step in math["steps"]] == [0.515, 0.685, 0.69, 0.685, 0.7]
    assert [f"{cs.cost_between(gsm8k['cost_of_step'], step - 10, step):.2f}" for step in (10, 20, 30, 40)] \
        == ["1.84", "1.65", "1.54", "1.45"]
    assert [f"{cs.cost_between(math['cost_of_step'], step - 10, step):.2f}" for step in (10, 20, 30, 40)] \
        == ["3.46", "4.20", "4.76", "4.43"]

    # both, only the earlier step, only the later step, neither: the table of steps in README.md
    expected = {
        ("gsm8k", "ifeval", 0, 10): (316, 25, 53, 147), ("gsm8k", "ifeval", 10, 20): (354, 15, 32, 140),
        ("gsm8k", "ifeval", 20, 30): (373, 13, 25, 130), ("gsm8k", "ifeval", 30, 40): (383, 15, 12, 131),
        ("gsm8k", "ifeval", 10, 40): (352, 17, 43, 129),
        ("gsm8k", "math500", 0, 10): (301, 17, 82, 100), ("gsm8k", "math500", 10, 20): (356, 27, 38, 79),
        ("gsm8k", "math500", 20, 30): (381, 13, 21, 85), ("gsm8k", "math500", 30, 40): (391, 11, 18, 80),
        ("gsm8k", "math500", 10, 40): (364, 19, 45, 72),
        ("math", "ifeval", 0, 10): (321, 20, 50, 150), ("math", "ifeval", 10, 20): (351, 20, 33, 137),
        ("math", "ifeval", 20, 30): (370, 14, 26, 131), ("math", "ifeval", 30, 40): (380, 16, 16, 129),
        ("math", "ifeval", 10, 40): (348, 23, 48, 122),
        ("math", "math500", 0, 10): (301, 17, 91, 91), ("math", "math500", 10, 20): (373, 19, 25, 83),
        ("math", "math500", 20, 30): (390, 8, 16, 86), ("math", "math500", 30, 40): (394, 12, 12, 82),
        ("math", "math500", 10, 40): (376, 16, 30, 78),
    }
    for (run_name, benchmark, earlier, later), counts in expected.items():
        results = (gsm8k if run_name == "gsm8k" else math)["results"]
        assert cr.pair_counts(benchmark, cr.pairs_of(benchmark, results[earlier], results[later])) == counts

    # the two runs at the same step, on MATH-500: right in both, only in the GSM8K run, only in the MATH run, in neither
    rows = cs.run_rows(gsm8k["name"], gsm8k["results"], math["name"], math["results"])
    assert [row[1:6] for row in rows if row[0] == "MATH-500"] == [
        ["10", "359", "24", "33", "84"], ["20", "371", "23", "27", "79"],
        ["30", "389", "13", "17", "81"], ["40", "394", "15", "12", "79"],
    ]


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for name, test in tests:
        test()
        print(f"passed  {name}")
    print(f"All {len(tests)} tests passed.")

"""
Unit tests for compare_results.py. They need no network, no API key, no credits and no Inspect logs.

Run from the repository root with the virtual environment active:
    python rl_extension/test_compare_results.py

The last test reads the three result files of 2026-12-09 in rl_extension/results/ and checks the counts that
README.md gives for them. It is skipped where the files are missing.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-09.
"""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_results as cr

MAX_TOKENS = {"ifeval": 1024, "math500": 4096, "mbpp": 4096}


def ifeval_sample(problem_id, strict, loose, n_instructions, followed_strict, followed_loose):
    return {"id": problem_id, "prompt_strict": strict, "prompt_loose": loose, "num_instructions": n_instructions,
            "inst_strict": followed_strict, "inst_loose": followed_loose}


def results_of(flags):
    """The content of a result file in which the problems of MATH-500 are right or wrong as the flags say."""
    return {"math500": {"samples": [{"id": name, "correct": flag} for name, flag in flags.items()]}}


def stops(function, *arguments):
    """True if the function stops the program (sys.exit) instead of returning."""
    try:
        function(*arguments)
    except SystemExit:
        return True
    return False


# ---------------------------------------------------------------------------------------------------------
# Parts 1 and 2
# ---------------------------------------------------------------------------------------------------------

def test_ifeval_score_is_the_mean_of_four_accuracies():
    # two prompts: one with 1 instruction, followed; one with 3 instructions, 1 followed strictly, 3 loosely
    samples = [ifeval_sample(1, True, True, 1, 1, 1), ifeval_sample(2, False, True, 3, 1, 3)]
    assert cr.ifeval_accuracies(samples) == (0.5, 1.0, 0.5, 1.0)    # instructions strict: 2 of the 4 instructions
    assert cr.score("ifeval", samples) == 0.75
    assert [cr.is_right("ifeval", s) for s in samples] == [True, False]     # counted by the strict rule


def test_the_other_scores_are_the_share_right():
    samples = [{"id": 1, "correct": True}, {"id": 2, "correct": False}, {"id": 3, "correct": True},
               {"id": 4, "correct": True}]
    assert cr.score("math500", samples) == 0.75 and cr.score("mbpp", samples) == 0.75


def test_pairs_keep_the_two_samples_of_a_problem_together():
    first = results_of({"a": True, "b": True, "c": True, "d": False, "e": False, "f": False, "g": False})
    second = results_of({"g": False, "f": False, "e": False, "d": True, "c": False, "b": False, "a": True})
    pairs = cr.pairs_of("math500", first, second)       # the second file has the problems in another order
    assert [a["id"] for a, b in pairs] == [b["id"] for a, b in pairs] == ["a", "b", "c", "d", "e", "f", "g"]
    assert cr.pair_counts("math500", pairs) == (1, 2, 1, 3)     # both, first only, second only, neither


def test_pairs_need_the_same_problems():
    assert stops(cr.pairs_of, "math500", results_of({"a": True, "b": True}), results_of({"a": True, "c": True}))
    assert not stops(cr.pairs_of, "math500", results_of({"a": True}), results_of({"a": False}))


def test_a_result_file_has_to_give_its_own_scores():
    ifeval = [ifeval_sample(1, True, True, 1, 1, 1), ifeval_sample(2, False, True, 3, 1, 3)]
    math = [{"id": "a", "correct": True}, {"id": "b", "correct": False}]
    mbpp = [{"id": 7, "correct": True}, {"id": 8, "correct": True}]
    content = {"ifeval": {"metrics": {"google/IFEval/final_acc": 0.75}, "samples": ifeval},
               "math500": {"metrics": {"math500/accuracy": 0.5}, "samples": math},
               "mbpp": {"metrics": {"mbpp/accuracy": 1.0}, "samples": mbpp}}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "results.json"

        def written(changed):
            path.write_text(json.dumps({**content, **changed}))
            return str(path)

        assert cr.load_results(written({}))["math500"]["samples"] == math
        # a sample that was changed after the evaluation no longer gives the score in the file
        assert stops(cr.load_results, written({"mbpp": {"metrics": {"mbpp/accuracy": 1.0},
                                                        "samples": [mbpp[0], {"id": 8, "correct": False}]}}))
        # a benchmark that failed in the evaluation has an error in place of its samples
        assert stops(cr.load_results, written({"math500": {"error": "the task failed"}}))


def test_exact_p():
    assert cr.exact_p(0, 0) == 1.0              # the two never differ: nothing tells them apart
    assert cr.exact_p(3, 3) == 1.0              # an even split
    assert cr.exact_p(0, 5) == cr.exact_p(5, 0) == 2 / 32           # five coin tosses, all on one side
    assert cr.exact_p(1, 9) == 2 * (1 + 10) / 1024                  # ten tosses: at most one on the rarer side
    assert cr.exact_p(12, 103) < 1e-15


def test_interval():
    # 100 problems: the first gets 50 right, the second the same 50 and 20 more, so the difference is 0.20.
    # In a redraw the difference is the share of drawn problems among those 20: a binomial count of 100 draws
    # with probability 0.2, divided by 100. Its 2.5th percentile is 0.12 and its 97.5th is 0.28 (a 90% interval
    # would run from 0.14 to 0.27).
    pairs = [({"id": i, "correct": i < 50}, {"id": i, "correct": i < 70}) for i in range(100)]
    low, high = cr.interval("mbpp", pairs, draws=2000, seed=575)
    assert 0.115 < low < 0.135 and 0.275 < high < 0.295
    # the seed fixes the redraws: with few redraws the interval moves from seed to seed, never for one seed
    rough = {seed: cr.interval("mbpp", pairs, draws=100, seed=seed) for seed in range(8)}
    assert rough == {seed: cr.interval("mbpp", pairs, draws=100, seed=seed) for seed in range(8)}
    assert len(set(rough.values())) > 1
    # two checkpoints with the same answers: every redraw gives the difference 0
    assert cr.interval("mbpp", [(a, a) for a, b in pairs], draws=200, seed=575) == (0.0, 0.0)
    # with fewer pairs the interval is wider: 10 problems with the same shares
    few = [({"id": i, "correct": i < 5}, {"id": i, "correct": i < 7}) for i in range(10)]
    low_few, high_few = cr.interval("mbpp", few, draws=2000, seed=575)
    assert high_few - low_few > high - low


# ---------------------------------------------------------------------------------------------------------
# Parts 3 and 4: stand-ins for the samples of an Inspect log, with text where a real sample has text
# ---------------------------------------------------------------------------------------------------------

def log_sample(value, answer, metadata, prompt_tokens=120, tokens=300):
    return SimpleNamespace(error=None, scores={"scorer": SimpleNamespace(value=value, answer=answer)},
                           output=SimpleNamespace(usage=SimpleNamespace(input_tokens=prompt_tokens,
                                                                        output_tokens=tokens)),
                           metadata=metadata)


def test_facts_are_numbers_and_labels_only():
    math = log_sample("C", "42", {"level": "5", "subject": "algebra", "solution": "TEXT OF THE SOLUTION"})
    assert cr.facts_of("math500", math) == {"prompt_tokens": 120, "tokens": 300, "right": True,
                                            "answer_line": True, "level": "5", "subject": "algebra"}
    no_line = log_sample("I", "", {"level": "1", "subject": "geometry", "solution": "TEXT OF THE SOLUTION"})
    assert cr.facts_of("math500", no_line)["answer_line"] is False and cr.facts_of("math500", no_line)["right"] is False

    ifeval = log_sample({"prompt_level_strict": False, "prompt_level_loose": True}, "TEXT OF THE ANSWER",
                        {"prompt": "TEXT OF THE PROMPT", "kwargs": [{}],
                         "instruction_id_list": ["keywords:frequency", "keywords:existence", "startend:quotation"]})
    assert cr.facts_of("ifeval", ifeval) == {"prompt_tokens": 120, "tokens": 300, "right": False,
                                             "instructions": 3, "groups": ["keywords", "startend"]}

    mbpp = log_sample("C", "TEXT OF THE ANSWER", {"prompt": "TEXT OF THE PROMPT", "code": "TEXT OF THE CODE"})
    assert cr.facts_of("mbpp", mbpp) == {"prompt_tokens": 120, "tokens": 300, "right": True}

    for benchmark, sample in (("math500", math), ("ifeval", ifeval), ("mbpp", mbpp)):
        assert "TEXT" not in str(cr.facts_of(benchmark, sample))

    failed = log_sample("C", "42", {"level": "5", "subject": "algebra"})
    failed.error = "the sample failed"
    assert stops(cr.facts_of, "math500", failed)


def facts(tokens, right, **more):
    return {"prompt_tokens": 100, "tokens": tokens, "right": right, **more}


BASELINE = {
    "math500": {"p1": facts(4096, False, answer_line=False, level="5", subject="algebra"),      # ran to the limit
                "p2": facts(100, True, answer_line=True, level="1", subject="algebra"),
                "p3": facts(150, False, answer_line=True, level="5", subject="geometry")},      # not "shorter than 150"
    "ifeval": {1: facts(1024, False, instructions=2, groups=["keywords", "startend"]),          # ran to the limit
               2: facts(50, True, instructions=1, groups=["keywords"])},
    "mbpp": {7: facts(40, True), 8: facts(50, False), 9: facts(90, True)},
}
OTHER = {
    "math500": {"p1": facts(500, True, answer_line=True, level="5", subject="algebra"),
                "p2": facts(300, True, answer_line=True, level="1", subject="algebra"),
                "p3": facts(400, False, answer_line=True, level="5", subject="geometry")},
    "ifeval": {1: facts(300, True, instructions=2, groups=["keywords", "startend"]),
               2: facts(60, True, instructions=1, groups=["keywords"])},
    "mbpp": {7: facts(40, True), 8: facts(60, True), 9: facts(110, False)},
}


def test_log_rows():
    rows = {row[0]: row[1:] for row in cr.log_rows([BASELINE, OTHER], MAX_TOKENS)}
    assert rows["MATH-500: answers that ran to the limit of 4,096 tokens"] == ["1", "0"]
    assert rows["MATH-500: answers in which the scorer finds no answer line"] == ["1", "0"]
    assert rows["MATH-500: tokens per answer, median"] == ["150", "400"]
    assert rows["MATH-500: answers shorter than 150 tokens"] == ["1", "0"]
    # the split is made by the baseline's answers, and both evaluations are counted on the same problems
    assert rows["MATH-500: right among the 2 problems where the baseline ended with an answer line"] == ["1", "1"]
    assert rows["MATH-500: right among the other 1 problems"] == ["0", "1"]
    assert rows["MATH-500: right at level 1 (1 problems)"] == ["1", "1"]
    assert rows["MATH-500: right at level 5 (2 problems)"] == ["0", "1"]
    assert rows["MATH-500: right in algebra (2 problems)"] == ["1", "2"]
    assert rows["MATH-500: right in geometry (1 problems)"] == ["0", "0"]
    assert rows["IFEval: answers that ran to the limit of 1,024 tokens"] == ["1", "0"]
    assert rows["IFEval: strict passes among the 1 prompts where the baseline ran to the limit"] == ["0", "1"]
    assert rows["IFEval: strict passes among the other 1 prompts"] == ["1", "1"]
    assert rows["IFEval: tokens per answer, median"] == ["537", "180"]
    assert rows["IFEval: strict passes among the 1 prompts with 1 instruction(s)"] == ["1", "1"]
    assert rows["IFEval: strict passes among the 1 prompts with 2 instruction(s)"] == ["0", "1"]
    # a prompt is counted in every group of which it holds an instruction
    assert rows["IFEval: strict passes among the 2 prompts with an instruction of the group keywords"] == ["1", "2"]
    assert rows["IFEval: strict passes among the 1 prompts with an instruction of the group startend"] == ["0", "1"]
    assert rows["MBPP: tokens per answer, mean"] == ["60", "70"]         # the medians are 50 and 60


def test_logs_have_to_agree_with_the_result_file():
    results = {"ifeval": {"samples": [ifeval_sample(1, False, True, 2, 1, 2), ifeval_sample(2, True, True, 1, 1, 1)]},
               "math500": {"samples": [{"id": "p1", "correct": False}, {"id": "p2", "correct": True},
                                       {"id": "p3", "correct": False}]},
               "mbpp": {"samples": [{"id": 7, "correct": True}, {"id": 8, "correct": False},
                                    {"id": 9, "correct": True}]}}
    assert not stops(cr.check_logs, "baseline", results, BASELINE)
    assert stops(cr.check_logs, "other", results, OTHER)       # the logs of another evaluation


def test_tokens_and_cost():
    prompt_tokens, sampled_tokens, dollars = cr.tokens_and_cost(BASELINE)
    assert (prompt_tokens, sampled_tokens) == (800, 4096 + 100 + 150 + 1024 + 50 + 40 + 50 + 90)
    assert abs(dollars - (800 * 0.30 + 5600 * 0.807) / 1e6) < 1e-12


def test_p_text():
    assert cr.p_text(0.0004) == "<0.001" and cr.p_text(0.004) == "0.004" and cr.p_text(0.8321) == "0.832"


# ---------------------------------------------------------------------------------------------------------
# The result files of 2026-12-09
# ---------------------------------------------------------------------------------------------------------

def test_the_result_files_of_2026_12_09():
    paths = [path for _, path, _ in cr.EVALUATIONS]
    if not all((cr.REPOSITORY / path).exists() for path in paths):
        print("        (skipped: the result files are not there)")
        return
    baseline, gsm8k, math = [cr.load_results(path) for path in paths]
    assert baseline["settings"] == gsm8k["settings"] == math["settings"]
    right = {b: [sum(cr.is_right(b, s) for s in r[b]["samples"]) for r in (baseline, gsm8k, math)]
             for b in cr.BENCHMARKS}
    assert right == {"ifeval": [341, 395, 396], "math500": [318, 409, 406], "mbpp": [195, 197, 199]}
    ifeval_scores = [round(100 * cr.score("ifeval", r["ifeval"]["samples"]), 1) for r in (baseline, gsm8k, math)]
    assert ifeval_scores == [69.6, 78.3, 78.3]
    # both, only the baseline, only the checkpoint, neither: the table in README.md
    expected = {("ifeval", "rl-gsm8k"): (319, 22, 76, 124), ("ifeval", "rl-math"): (319, 22, 77, 123),
                ("math500", "rl-gsm8k"): (306, 12, 103, 79), ("math500", "rl-math"): (305, 13, 101, 81),
                ("mbpp", "rl-gsm8k"): (185, 10, 12, 50), ("mbpp", "rl-math"): (186, 9, 13, 49)}
    for (benchmark, name), counts in expected.items():
        other = gsm8k if name == "rl-gsm8k" else math
        assert cr.pair_counts(benchmark, cr.pairs_of(benchmark, baseline, other)) == counts
    assert cr.pair_counts("math500", cr.pairs_of("math500", gsm8k, math)) == (394, 15, 12, 79)


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for name, test in tests:
        test()
        print(f"passed  {name}")
    print(f"All {len(tests)} tests passed.")

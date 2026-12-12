"""
Unit tests for prepare_opencodeinstruct.py: small made-up inputs with known answers.

Run from the repository root with the virtual environment active:
    python data_preparation/test_prepare_opencodeinstruct.py

The tests need no data, no download and no Tinker key. They cover Parts A, B and C, the prompt builder, the
comparison with MBPP and the file writer. The "MBPP problems" in them are made up here; nothing is taken from MBPP.
Not covered: TokenCounter and load_mbpp_reference, which need files from Hugging Face.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-06.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import prepare_opencodeinstruct as prep

GOOD_ANSWER = "```python\ndef add(a, b):\n    return a + b\n```"
GOOD_JUDGEMENT = {"requirement_conformance": {"score": 5}, "logical_correctness": {"score": 5},
                  "edge_case_consideration": {"score": 4}}


def make_row(row_id="row", problem="Write a function `add` that adds two numbers.", answer=GOOD_ANSWER,
             tests=("assert add(1, 2) == 3", "assert add(0, 0) == 0"), judgement=GOOD_JUDGEMENT, score=1.0):
    """A row shaped like the dataset's rows. With its default values it passes all twelve rules."""
    return {"id": row_id, "input": problem, "output": answer, "domain": "generic",
            "generation_algorithm": "self-instruct", "llm_judgement": json.dumps(judgement),
            "unit_tests": json.dumps(list(tests)), "average_test_score": score}


def make_table(rows):
    """The table that Part A would build from these rows."""
    lines = [prep.describe_row(row, file_number=0, position=position) for position, row in enumerate(rows)]
    return pd.DataFrame(lines).astype(prep.TABLE_TYPES)


# ---------------------------------------------------------------------------------------------------- Part A

def test_stable_fraction_never_changes():
    assert prep.hash_to_integer("abc") == 13436514500253700074          # computed once, on 2026-12-06
    assert prep.stable_fraction("abc", "sample") == 0.6075196822728839  # the same on every run and machine
    assert prep.stable_fraction("abc", "cap") != prep.stable_fraction("abc", "sample")   # one number per decision
    numbers = [prep.stable_fraction(f"row{number}", "sample") for number in range(2000)]
    assert all(0 <= number < 1 for number in numbers)
    assert 0.45 < sum(numbers) / len(numbers) < 0.55                    # spread evenly between 0 and 1


def test_extract_code():
    assert prep.extract_code(GOOD_ANSWER) == ("def add(a, b):\n    return a + b\n", 1, 0)
    code, n_blocks, outside_chars = prep.extract_code("Here it is:\n" + GOOD_ANSWER + "\nDone.")
    assert (n_blocks, outside_chars) == (1, len("Here it is:\n\nDone."))
    assert prep.extract_code(GOOD_ANSWER + "\n```python\nx = 1\n```")[1] == 2    # two blocks; the first is kept
    assert prep.extract_code("no code here") == ("", 0, 12)
    assert prep.extract_code("```py\nx = 1\n```")[1] == 0     # the scorer's pattern needs ```python and a new line


def test_describe_code():
    facts = prep.describe_code("def add(a, b):\n    return a + b\n")
    assert facts["defined_names"] == {"add"}
    assert (facts["n_functions"], facts["n_classes"], facts["top_level_calls"]) == (1, 0, 0)
    assert not (facts["main_guard"] or facts["reads_keyboard"] or facts["nonstandard_import"])

    assert prep.describe_code("def f():\n    return 1\n\nprint(f())\n")["top_level_calls"] == 1
    assert prep.describe_code("MOD = 10**9 + 7\n\ndef f():\n    return MOD\n")["top_level_calls"] == 0
    assert prep.describe_code('"""A docstring."""\n\ndef f():\n    return 1\n')["top_level_calls"] == 0
    assert prep.describe_code('def f():\n    return 1\n\nif __name__ == "__main__":\n    f()\n')["main_guard"]
    assert prep.describe_code("def f():\n    return int(input())\n")["reads_keyboard"]
    assert prep.describe_code("import sys\n\ndef f():\n    return sys.stdin.read()\n")["reads_keyboard"]
    assert prep.describe_code("import numpy as np\n")["nonstandard_import"]
    assert prep.describe_code("from . import helpers\n")["nonstandard_import"]
    assert not prep.describe_code("import math\nfrom collections import Counter\n")["nonstandard_import"]
    assert prep.describe_code("class Stack:\n    pass\n")["n_classes"] == 1
    assert prep.describe_code("def f(:\n") is None            # not valid Python


def test_find_tested_name():
    assert prep.find_tested_name(["assert add(1, 2) == 3"], {"add"}) == "add"
    assert prep.find_tested_name(["assert len(add([1], [2])) == 2"], {"add"}) == "add"   # len is not defined by the answer
    assert prep.find_tested_name(["assert plus(1, 2) == 3"], {"add"}) == ""
    assert prep.find_tested_name(["assert a(1)", "assert b(1)", "assert c(1)", "assert add(1, 2)"], {"add"}) == ""  # first three only


def test_expects_none():
    for test in ("assert f(1) == None", "assert f(1) is None", "assert None == f(1)", "  assert f('a.csv')==None\n",
                 "assert f(1) is None, 'a message'"):
        assert prep.expects_none(test), test
    for test in ("assert f(1) == 2", "assert f(1) is not None", "assert f(1) != None", "assert f(None) == 1",
                 "assert f(1) == [None]", "assert f(1) == 'None'", "assert f(1)", "print(None)", "None of this is python"):
        assert not prep.expects_none(test), test


def test_describe_row():
    line = prep.describe_row(make_row(row_id="abc"), file_number=3, position=7)
    assert (line["file"], line["row"], line["id"]) == (3, 7, "abc")
    assert line["all_tests_pass"] and line["valid_python"] and line["name_in_problem"]
    assert (line["judge_requirement"], line["judge_logic"], line["judge_edge"]) == (5, 5, 4)
    assert (line["n_blocks"], line["outside_chars"], line["code_lines"], line["n_functions"]) == (1, 0, 2, 1)
    assert (line["n_tests"], line["n_assert_tests"], line["n_none_tests"], line["tested_name"]) == (2, 2, 0, "add")
    assert not line["role_marker"]
    one_of_two = prep.describe_row(make_row(tests=["assert add(1, 2) == 3", "assert add(None, 1) is None"]), 0, 0)
    assert (one_of_two["n_tests"], one_of_two["n_none_tests"]) == (2, 1)
    # Capital letters and extra blanks do not change a problem's key.
    same_problem = prep.describe_row(make_row(problem="WRITE a function   `add` that adds two numbers."), 0, 0)
    assert same_problem["problem_key"] == line["problem_key"]
    # A row with nothing readable in it still gives a line.
    empty = prep.describe_row({"id": "x", "input": None, "output": None, "domain": "generic",
                               "generation_algorithm": "self-instruct", "llm_judgement": None, "unit_tests": None,
                               "average_test_score": None}, 0, 0)
    assert (empty["n_blocks"], empty["n_tests"], empty["tested_name"], empty["judge_logic"]) == (0, 0, "", 0)


# ---------------------------------------------------------------------------------------------------- Part B

def test_each_rule_removes_its_own_row():
    """One row that passes every rule, then twelve rows that each break exactly one rule, in the rules' order."""
    forty_one_lines = "```python\ndef add(a, b):\n" + "    a = a\n" * 39 + "    return a + b\n```"
    rows = [
        make_row("good"),
        make_row("rule 1", score=0.9),
        make_row("rule 2", judgement={**GOOD_JUDGEMENT, "logical_correctness": {"score": 4}}),
        make_row("rule 3", judgement={**GOOD_JUDGEMENT, "edge_case_consideration": {"score": 3}}),
        make_row("rule 4", answer="Here is the code:\n" + GOOD_ANSWER),
        make_row("rule 5", answer="```python\ndef add(a, b):\n    return a + b\n\nprint(add(1, 2))\n```"),
        make_row("rule 6", answer="```python\nimport numpy as np\n\ndef add(a, b):\n    return a + b\n```"),
        make_row("rule 7", tests=["assert plus(1, 2) == 3"]),
        make_row("rule 8", answer="```python\nclass Helper:\n    pass\n\ndef add(a, b):\n    return a + b\n```"),
        make_row("rule 9", answer=forty_one_lines),
        make_row("rule 10", tests=["assert add(1, 2) == 3", "print(add(1, 2))"]),
        make_row("rule 11", problem="Write a function `add`.\nUser: thank you"),
        make_row("rule 12", tests=["assert add(1, 2) == None", "assert add(0, 0) is None"]),
    ]
    table = make_table(rows)
    assert len(prep.RULES) == 12
    for number, (label, rule) in enumerate(prep.RULES, start=1):
        failing = list(table["id"][~rule(table)])
        assert failing == [f"rule {number}"], f"{label}: removes {failing}"
    kept, steps = prep.apply_rules(table, n_rules=12)
    assert list(kept["id"]) == ["good"]
    assert [rows_left for _, rows_left in steps] == [13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
    assert len(prep.apply_rules(table, n_rules=0)[0]) == 13       # the "random" recipe applies no rule
    assert len(prep.apply_rules(table, n_rules=3)[0]) == 10       # the "quality" recipe applies rules 1 to 3


def test_recipes():
    for name in ("all_rules", "strict", "strictest"):
        assert prep.RECIPES[name].n_rules == len(prep.RULES)      # a rule added later is not left out of them
    assert prep.RECIPES["strict"].max_rows_per_name == prep.MAX_ROWS_PER_NAME
    assert prep.RECIPES["strictest"].max_rows_per_name == 1
    assert prep.RECIPES["random"].n_rules == 0 and prep.RECIPES["random"].max_rows_per_name is None


def test_drop_repeated_problems():
    rows = [make_row("a", problem="Add two numbers with `add`."),
            make_row("b", problem="add two   numbers with `add`."),     # the same text as "a"
            make_row("c", problem="Add three numbers with `add`.")]
    table = make_table(rows)
    kept = prep.drop_repeated_problems(table)
    assert len(kept) == 2 and "c" in set(kept["id"])
    # Which copy stays depends on the ids and not on the order of the rows.
    kept_from_reversed_table = prep.drop_repeated_problems(table.iloc[::-1])
    assert set(kept["id"]) == set(kept_from_reversed_table["id"])


def test_cap_rows_per_name():
    rows = [make_row(f"add{number}", problem=f"Add, version {number}, with `add`.") for number in range(10)]
    rows += [make_row(f"sub{number}", problem=f"Subtract, version {number}, with `sub`.",
                      answer="```python\ndef sub(a, b):\n    return a - b\n```", tests=["assert sub(3, 1) == 2"])
             for number in range(2)]
    table = make_table(rows)
    kept = prep.cap_rows_per_name(table, limit=3)
    assert dict(kept["tested_name"].value_counts()) == {"add": 3, "sub": 2}
    assert set(kept["id"]) == set(prep.cap_rows_per_name(table.iloc[::-1], limit=3)["id"])   # not by position
    one_per_name = prep.cap_rows_per_name(table, limit=1)
    assert dict(one_per_name["tested_name"].value_counts()) == {"add": 1, "sub": 1}
    assert set(one_per_name["id"]) <= set(kept["id"])     # the "strictest" pool is inside the "strict" pool


def test_choose_pool_reports_every_step():
    rows = [make_row(f"add{number}", problem=f"Add, version {number}, with `add`.") for number in range(5)]
    rows += [make_row("copy", problem="Add, version 0, with `add`."), make_row("failed", score=0.5)]
    pool, steps, mix = prep.choose_pool(make_table(rows), prep.RECIPES["strict"])
    assert [rows_left for _, rows_left in steps] == [7] + [6] * 12 + [5, 3]   # rules, then repeats, then the cap
    assert mix["before_the_cap"]["rows"] == 5 and mix["after_the_cap"]["rows"] == 3
    assert mix["after_the_cap"]["domain"] == {"generic": 3}
    assert len(prep.choose_pool(make_table(rows), prep.RECIPES["random"])[0]) == 7
    assert len(prep.choose_pool(make_table(rows), prep.RECIPES["strictest"])[0]) == 1   # every row tests `add`


# ---------------------------------------------------------------------------------------------------- Part C

def test_held_out_names():
    table = pd.DataFrame({"tested_name": [f"name{number}" for number in range(5000)] + ["", ""]})
    held_out = prep.find_held_out_names(table)
    assert 0.01 < len(held_out) / 5000 < 0.03                 # about HELD_OUT_SHARE of the names
    assert "" not in held_out                                 # a row without a tested name is never held out
    assert held_out == prep.find_held_out_names(table.iloc[::-1])


def test_length_group():
    groups = prep.length_group(pd.Series([1, 12, 13, 20, 21, 40, 400]))
    assert list(groups) == ["short", "short", "medium", "medium", "long", "long", "long"]


def test_planned_group_sizes():
    strict, random = prep.RECIPES["strict"], prep.RECIPES["random"]
    assert prep.planned_group_sizes(200, strict) == {"short": 66, "medium": 68, "long": 66}
    assert prep.planned_group_sizes(8000, strict) == {"short": 2666, "medium": 2668, "long": 2666}
    assert prep.planned_group_sizes(200, random) == {"all": 200}


def test_files_are_nested_and_exact():
    pool = pd.DataFrame({"id": [f"row{number}" for number in range(3000)],
                         "code_lines": [5 + number % 30 for number in range(3000)]})
    for recipe in (prep.RECIPES["strict"], prep.RECIPES["random"]):
        candidates = prep.pick_candidates(pool, recipe, largest_size=300)
        assert len(candidates) == sum(-(-size * 5 // 4) for size in prep.planned_group_sizes(300, recipe).values())
        assert candidates["id"].is_unique
        # Pretend that Parts D and E dropped every seventh candidate.
        examples = candidates.reset_index(drop=True)
        examples["drop_reason"] = ["dropped" if number % 7 == 0 else "" for number in range(len(examples))]
        small = prep.take_planned_rows(examples, 30, recipe)
        large = prep.take_planned_rows(examples, 300, recipe)
        assert (len(small), len(large)) == (30, 300)
        assert set(small["id"]) <= set(large["id"])                       # the small file is inside the large one
        assert not (large["drop_reason"] != "").any()
        if recipe.equal_length_groups:
            assert dict(large["length_group"].value_counts()) == {"short": 100, "medium": 100, "long": 100}
        # The same candidates come out when the pool's rows are in another order.
        assert set(prep.pick_candidates(pool.iloc[::-1], recipe, 300)["id"]) == set(candidates["id"])
        # Draw 2 is another sample of the same size from the same pool. Without the argument, draw 1 is taken.
        second_draw = prep.pick_candidates(pool, recipe, 300, draw=2)
        assert len(second_draw) == len(candidates) and set(second_draw["id"]) != set(candidates["id"])
        assert dict(second_draw["sampling_group"].value_counts()) == dict(candidates["sampling_group"].value_counts())
        assert set(prep.pick_candidates(pool, recipe, 300, draw=1)["id"]) == set(candidates["id"])


# ---------------------------------------------------------------------------------------------------- Part D

def test_build_messages():
    code = "def add(a, b):\n    return a + b\n"
    tests = ["\nassert add(1, 2) == 3\n", "assert add(0, 0) == 0", "assert add(-1, 1) == 0", "assert add(5, 5) == 10"]
    plain = prep.build_messages("  Add two numbers.\n", code, tests, show_tests=False)
    assert [message["role"] for message in plain] == ["user", "assistant"]
    assert plain[0]["content"] == "Add two numbers."
    assert plain[1]["content"] == "```python\ndef add(a, b):\n    return a + b\n```"
    assert prep.extract_code(plain[1]["content"]) == (code, 1, 0)        # the scorer's pattern finds the code again

    with_tests = prep.build_messages("Add two numbers.", code, tests, show_tests=True)
    assert with_tests[0]["content"] == ("Add two numbers.\n\nYour code will be checked with tests like these:\n"
                                        "```python\nassert add(1, 2) == 3\nassert add(0, 0) == 0\n"
                                        "assert add(-1, 1) == 0\n```")
    assert with_tests[1] == plain[1]                                      # the answer is the same in both variants


def test_shows_tests():
    assert all(prep.shows_tests(f"row{number}", name_in_problem=False) for number in range(200))
    shown = sum(prep.shows_tests(f"row{number}", name_in_problem=True) for number in range(2000))
    assert 0.45 < shown / 2000 < 0.55                                     # SHARE_WITH_TESTS of them


# ---------------------------------------------------------------------------------------------------- Part E

MADE_UP_REFERENCE = [
    {"label": "made-up/1", "text": "Write a function to double a number.",
     "tests": ["assert double(12) == 24", "assert double(50) == 100", "assert double(2) == 4", "assert double(0) == 0"]},
    {"label": "made-up/2", "text": "Write a python function to reverse the words of a sentence.",
     "tests": ["assert reverse_words('a b') == 'b a'", "assert reverse_words('') == ''"]},
]


def test_test_pairs():
    assert prep.test_pairs("assert f([1, 2], 'a')==3") == [("[1, 2], 'a'", "3")]
    assert prep.test_pairs('\nassert  g( [1,2], "a" ) == 3\n') == [("[1, 2], 'a'", "3")]   # name, spacing, quotes
    assert prep.test_pairs("assert 3 == f(1, key=2)") == [("1, key=2", "3")]
    assert prep.test_pairs("assert f(3) == set([1, 2])") == [("3", "set([1, 2])")]
    assert prep.test_pairs("assert f(1) == 2, 'a message'") == [("1", "2")]
    assert prep.test_pairs("assert f(1)") == []
    assert prep.test_pairs("assert not f(1)") == []
    assert prep.test_pairs("assert f(1) != 2") == []
    assert prep.test_pairs("this is not python") == []


def test_is_specific():
    small = [None, True, False, 0, 9, -9, 2.5, "", "a", [], (), {}, set()]
    not_small = [10, -10, 9.5, "ab", [0], (1,), {"a": 1}, {1}, 3 + 4j]
    assert all(prep.is_small_value(value) for value in small)
    assert not any(prep.is_small_value(value) for value in not_small)
    for small_pair in (("2", "1"), ("'', 0", "[]"), ("", "True"), ("n=2", "1")):   # f(2) == 1, f('', 0) == [], ...
        assert not prep.is_specific(small_pair), small_pair
    for specific_pair in (("12", "24"), ("2", "'II'"), ("[1, 2]", "3"), ("3", "set([1, 2])"), ("x", "1")):
        assert prep.is_specific(specific_pair), specific_pair      # one value that is not small is enough


def test_most_shared_tests():
    pair_index = prep.index_test_pairs(MADE_UP_REFERENCE)
    assert ("12", "24") in pair_index and ("2", "4") not in pair_index    # a small case is not in the index
    same_cases_other_name = ["assert times_two(50) == 100", "assert times_two(12)==24", "assert times_two(7) == 14"]
    assert prep.most_shared_tests(same_cases_other_name, pair_index) == ("made-up/1", 2)
    assert prep.most_shared_tests(["assert triple(12) == 36"], pair_index) == ("", 0)
    assert prep.most_shared_tests(["assert times_two(12) == 24"], pair_index) == ("made-up/1", 1)
    # Two cases that made-up/1 also has, both small: they count for nothing.
    assert prep.most_shared_tests(["assert square(2) == 4", "assert square(0) == 0"], pair_index) == ("", 0)


def test_text_similarity():
    assert prep.content_words("Write a function to double a number.") == {"double", "number"}
    reference_words = [(problem["label"], prep.content_words(problem["text"])) for problem in MADE_UP_REFERENCE]
    problem = "Reverse the order of the words in a sentence.\n\n**Sample Input:**\nhello world"
    row_words = prep.content_words(prep.short_text(problem, "flip"))
    assert row_words == {"reverse", "order", "words", "sentence", "flip"}       # the first paragraph, and the name
    assert prep.closest_mbpp_text(row_words, reference_words) == ("made-up/2", 1.0, 3)   # all 3 words of made-up/2
    assert prep.closest_mbpp_text({"sort", "list"}, reference_words) == ("", 0.0, 0)
    # With equal similarity, the sentence with more words is the closer one.
    two_sentences = [("two words", {"double", "number"}), ("three words", {"reverse", "words", "sentence"})]
    assert prep.closest_mbpp_text(row_words | {"double", "number"}, two_sentences) == ("three words", 1.0, 3)


def make_examples():
    """Four examples as Part D hands them to Part E."""
    return pd.DataFrame([
        {"id": "twin", "problem": "Return twice the given value.", "tested_name": "times_two",
         "tests": ["assert times_two(50) == 100", "assert times_two(12) == 24"], "drop_reason": ""},
        {"id": "small", "problem": "Square a number.", "tested_name": "square",
         "tests": ["assert square(2) == 4", "assert square(0) == 0"], "drop_reason": ""},
        {"id": "other", "problem": "Count the vowels of a string.", "tested_name": "count_vowels",
         "tests": ["assert count_vowels('abc') == 1"], "drop_reason": ""},
        {"id": "long", "problem": "Double a number.", "tested_name": "double",
         "tests": ["assert double(12) == 24", "assert double(50) == 100"], "drop_reason": "longer than 1024 tokens"},
    ])


def test_mark_near_duplicates():
    marked = prep.mark_near_duplicates(make_examples(), MADE_UP_REFERENCE).set_index("id")
    assert marked.loc["twin", "drop_reason"] == "MBPP: shares 2 test cases with made-up/1"
    assert marked.loc["small", "drop_reason"] == ""      # it has two of made-up/1's cases, and both are small
    assert marked.loc["other", "drop_reason"] == ""
    assert marked.loc["long", "drop_reason"] == "longer than 1024 tokens"      # an earlier reason is kept
    assert marked.loc["long", "mbpp_text_similarity"] == 1.0                    # reported, and by default not used
    dropped = prep.describe_dropped(marked.reset_index())
    assert dropped["dropped"] == {"longer than 1024 tokens": 1, "resembles an MBPP problem": 1}
    assert dropped["dropped_as_mbpp_near_duplicates"] == [{"id": "twin", "reason": "MBPP: shares 2 test cases with made-up/1"}]
    nothing_dropped = prep.describe_dropped(pd.DataFrame({"id": ["a", "b"], "drop_reason": ["", ""]}))
    assert nothing_dropped == {"candidates_examined": 2, "dropped": {}, "dropped_as_mbpp_near_duplicates": []}


def test_write_closest_pairs():
    examples = prep.mark_near_duplicates(make_examples(), MADE_UP_REFERENCE)
    path = Path(__file__).parent / "written_by_the_unit_test.txt"
    try:
        prep.write_closest_pairs(examples, MADE_UP_REFERENCE, path)
        part_1, part_2 = path.read_text(encoding="utf-8").split("PART 2.")
    finally:
        path.unlink(missing_ok=True)
    # Part 1: the rows that share two specific test cases with a made-up problem, next to that problem.
    assert "training row twin" in part_1 and "training row long" in part_1
    assert "training row small" not in part_1 and "training row other" not in part_1
    assert part_1.count("made-up/1: Write a function to double a number.") == 2
    # Part 2: every example with its closest made-up sentence, the closest pair first.
    assert part_2.count("training row") == 4
    assert part_2.index("training row long") < part_2.index("training row other")


# ---------------------------------------------------------------------------------------------------- Part F

def test_write_jsonl():
    examples = pd.DataFrame([{"id": f"row{number}", "messages": prep.build_messages("Add.", "x = 1\n", [], False),
                              "n_tokens": 20, "n_answer_tokens": 8, "domain": "generic",
                              "generation_algorithm": "self-instruct", "tested_name": "add", "length_group": "short",
                              "prompt_variant": "plain", "tests": ["assert add(1, 2) == 3"]} for number in range(20)])
    path = Path(__file__).parent / "written_by_the_unit_test.jsonl"
    try:
        prep.write_jsonl(examples, path)
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        prep.write_jsonl(examples.iloc[::-1], path, with_tests=True)
        lines_again = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    finally:
        path.unlink(missing_ok=True)
    assert len(lines) == 20 and {line["id"] for line in lines} == set(examples["id"])
    assert [line["id"] for line in lines] != list(examples["id"])                       # the lines are shuffled ...
    assert [line["id"] for line in lines] == [line["id"] for line in lines_again]       # ... the same way every time
    assert lines[0]["source"] == "nvidia/OpenCodeInstruct" and lines[0]["messages"][0] == {"role": "user", "content": "Add."}
    assert "tests" not in lines[0] and lines_again[0]["tests"] == ["assert add(1, 2) == 3"]


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for name, test in tests:
        test()
        print(f"passed  {name}")
    print(f"All {len(tests)} tests passed.")

"""
Unit tests for merge_sft_data.py: small made-up inputs with known answers.

Run from the repository root with the virtual environment active:
    python merged_sft_proposal/test_merge_sft_data.py

The tests need no data, no download and no Tinker key. The GSM8K-shaped examples and the "benchmark problem"
in them are made up here; nothing is taken from GSM8K or from a benchmark. Not covered: load_gsm8k_train and
load_benchmark_texts, which need files from Hugging Face, and main, which calls them.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-09.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import merge_sft_data as merge

MADE_UP_BENCHMARK_PROBLEM = "Made-up benchmark problem: what is 2 + 2?"


def messages(prompt, answer="an answer"):
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def records(name, n):
    """n made-up records of one part. Their ids differ, and so do their prompts."""
    return [{"id": f"{name}-{i}", "messages": messages(f"{name} question number {i}.", f"{name} answer {i}")}
            for i in range(n)]


def raises(function, *arguments):
    """The message of the ValueError that the call raises, or None if it raises none."""
    try:
        function(*arguments)
    except ValueError as error:
        return str(error)
    return None


def made_up_parts():
    """Three parts of 30 rows each. The math part has one more row, which holds the "benchmark problem". The
    instruction part has one more row too, with the prompt of a code row. Ten code rows are held out already."""
    math = records("math", 30) + [{"id": "leak", "messages": messages("Solve it. " + MADE_UP_BENCHMARK_PROBLEM)}]
    instruction = records("instruction", 30) + [{"id": "repeat", "messages": messages("code question number 7.")}]
    parts = {"code": merge.to_rows("code", records("code", 30), "made up"),
             "math": merge.to_rows("math", math, "made up"),
             "instruction": merge.to_rows("instruction", instruction, "made up")}
    given_held_out = {"code": merge.to_rows("code", records("held-out code", 10), "made up")}
    benchmark_texts = {merge.normalize(MADE_UP_BENCHMARK_PROBLEM)}
    return parts, given_held_out, benchmark_texts


# ---------------------------------------------------------------------------------------------------------
# Step 1. Read
# ---------------------------------------------------------------------------------------------------------

def test_read_jsonl():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rows.jsonl"
        path.write_text('{"id": 1}\n\n{"id": 2}\n', encoding="utf-8")
        assert merge.read_jsonl(path) == [{"id": 1}, {"id": 2}]                # the empty line is skipped
        path.write_text('{"id": 1}\n{"id": 2\n', encoding="utf-8")
        assert "line 2" in raises(merge.read_jsonl, path)                     # the broken line is named


def test_check_messages():
    assert raises(merge.check_messages, messages("a question"), "here") is None
    not_accepted = [
        [{"role": "user", "content": "a question"}],                           # no answer
        [{"role": "system", "content": "be brief"}] + messages("a question"),  # three messages
        list(reversed(messages("a question"))),                                # the answer comes first
        messages("a question", answer="   "),                                  # an answer without text
        messages("a question", answer=None),
        [{"role": "user"}, {"role": "assistant", "content": "an answer"}],     # a message without content
        None,
        "user: a question",
    ]
    for case in not_accepted:
        assert "here" in (raises(merge.check_messages, case, "here") or ""), case


def test_to_rows():
    given = [{"id": 7, "messages": messages("first"), "n_tokens": 12},
             {"messages": [{"role": "user", "content": "second", "name": "x"},
                           {"role": "assistant", "content": "an answer"}]}]
    assert merge.to_rows("math", given, "a file") == [
        {"part": "math", "id": "7", "messages": messages("first")},            # the other fields are left out
        {"part": "math", "id": "math-1", "messages": messages("second")},      # no id: its place in the source
    ]
    assert "record 2" in raises(merge.to_rows, "math", [given[0], {"messages": []}], "a file")
    assert "comes twice" in raises(merge.to_rows, "math", [given[0], given[0]], "a file")
    assert "record 1" in raises(merge.to_rows, "math", ["not an object"], "a file")


def test_gsm8k_to_messages():
    example = {"question": "Ana has 3 bags with 4 apples in each. How many apples does she have?",
               "answer": "Ana has 3*4 = <<3*4=12>>12 apples.\n#### 12"}
    assert merge.gsm8k_to_messages(example) == [
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": "Ana has 3*4 = 12 apples.\nANSWER: 12"},
    ]
    two_steps = {"question": "a question", "answer": "First 2+3 = <<2+3=5>>5.\nThen 5*2 = <<5*2=10>>10.\n#### 10"}
    assert merge.gsm8k_to_messages(two_steps)[1]["content"] == "First 2+3 = 5.\nThen 5*2 = 10.\nANSWER: 10"


# ---------------------------------------------------------------------------------------------------------
# Step 2. Screen against the benchmarks
# ---------------------------------------------------------------------------------------------------------

def test_normalize():
    assert merge.normalize("  Write a\n\tFUNCTION  ") == "write a function"


def test_contains_benchmark_text():
    benchmark_texts = {merge.normalize("Write a function that adds two made-up numbers.")}
    in_the_prompt = {"messages": messages("Solve this task.\nWrite a function that adds   two MADE-UP numbers.")}
    in_the_answer = {"messages": messages("something else", "Write a function that adds two made-up numbers. Done")}
    reworded = {"messages": messages("Write a function that adds three made-up numbers.")}
    assert merge.contains_benchmark_text(in_the_prompt, benchmark_texts)       # capitals and spacing do not hide it
    assert merge.contains_benchmark_text(in_the_answer, benchmark_texts)
    assert not merge.contains_benchmark_text(reworded, benchmark_texts)        # the screen finds copies only
    assert not merge.contains_benchmark_text(in_the_prompt, set())


# ---------------------------------------------------------------------------------------------------------
# Steps 3 and 4. Split and mix
# ---------------------------------------------------------------------------------------------------------

def test_in_fixed_order():
    rows = merge.to_rows("code", records("code", 20), "made up")
    order = merge.in_fixed_order(rows, "split")
    assert sorted(row["id"] for row in order) == sorted(row["id"] for row in rows)   # the same rows
    assert order != rows                                                            # in another order
    assert order == merge.in_fixed_order(list(reversed(rows)), "split")             # however they came in
    assert order != merge.in_fixed_order(rows, "mix")                               # another label, another order


def test_drop_seen_prompts():
    rows = [{"messages": messages(prompt)} for prompt in ["one", "two", "ONE ", "three"]]
    seen = {"three"}
    kept = merge.drop_seen_prompts(rows, seen)
    assert [row["messages"][0]["content"] for row in kept] == ["one", "two"]
    assert seen == {"one", "two", "three"}


def test_take():
    rows = list("abcde")
    assert merge.take(rows, None, "math") == rows
    assert merge.take(rows, 2, "math") == ["a", "b"]
    assert "--n_math 6" in raises(merge.take, rows, 6, "math")


def test_build_mix():
    parts, given_held_out, benchmark_texts = made_up_parts()
    train, held_out, counts = merge.build_mix(parts, given_held_out, {"math": 10}, 5, benchmark_texts)

    # the row with the benchmark problem is in neither file, and it is counted
    assert "leak" not in {row["id"] for row in train + held_out}
    assert counts["math"]["dropped_benchmark_text"] == 1 and counts["code"]["dropped_benchmark_text"] == 0

    # five held-out rows per part; those of the code part are the first five of its own held-out rows
    assert [counts[part]["rows_held_out"] for part in merge.PARTS] == [5, 5, 5] and len(held_out) == 15
    assert {row["id"] for row in held_out if row["part"] == "code"} == {f"held-out code-{i}" for i in range(5)}

    # no prompt comes twice in the two files together: one of the two rows with the same prompt is gone
    prompts = [merge.normalize(row["messages"][0]["content"]) for row in train + held_out]
    assert len(prompts) == len(set(prompts))
    assert counts["code"]["dropped_repeated_prompt"] + counts["instruction"]["dropped_repeated_prompt"] == 1

    # the numbers of rows: 10 math rows as asked, out of the 25 that are left; all rows of the other two parts
    by_part = {part: sum(row["part"] == part for row in train) for part in merge.PARTS}
    assert by_part == {part: counts[part]["rows_in_train_mix"] for part in merge.PARTS}
    assert by_part["math"] == 10 and counts["math"]["rows_available"] == 25
    assert by_part["code"] + by_part["instruction"] == 30 + (31 - 5) - 1
    assert len(train) == 65

    # the parts are shuffled together: the first 30 rows hold all three
    assert {row["part"] for row in train[:30]} == set(merge.PARTS)


def test_build_mix_is_the_same_on_every_run():
    parts, given_held_out, benchmark_texts = made_up_parts()
    first = merge.build_mix(parts, given_held_out, {}, 5, benchmark_texts)
    turned_around = {part: list(reversed(rows)) for part, rows in parts.items()}
    assert merge.build_mix(turned_around, given_held_out, {}, 5, benchmark_texts) == first


def test_build_mix_without_a_part():
    parts, given_held_out, benchmark_texts = made_up_parts()
    del parts["instruction"]
    train, held_out, counts = merge.build_mix(parts, given_held_out, {}, 5, benchmark_texts)
    assert set(counts) == {"code", "math"} and {row["part"] for row in train} == {"code", "math"}
    assert len(train) == 30 + 25 and len(held_out) == 10
    # asking for more rows than a part has stops the script
    assert "--n_math 26" in raises(merge.build_mix, parts, given_held_out, {"math": 26}, 5, benchmark_texts)


# ---------------------------------------------------------------------------------------------------------
# Step 5. Write
# ---------------------------------------------------------------------------------------------------------

def test_write_jsonl():
    rows = [{"part": "math", "id": "a", "messages": messages("What is 2 + 2?\nAnswer in one line.", "ANSWER: 4")},
            {"part": "code", "id": "b", "messages": messages("Écris une fonction λ.", "def f():\n    return 'é'")}]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rows.jsonl"
        merge.write_jsonl(rows, path)
        assert len(path.read_text(encoding="utf-8").splitlines()) == 2         # one line per row, whatever its text
        assert merge.read_jsonl(path) == rows                                  # and nothing is lost
        assert len(merge.sha256_of(path)) == 64 and merge.sha256_of(path) == merge.sha256_of(path)


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for name, test in tests:
        test()
        print(f"passed  {name}")
    print(f"All {len(tests)} tests passed.")

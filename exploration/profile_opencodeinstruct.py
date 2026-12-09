"""
Profile the OpenCodeInstruct training data (nvidia/OpenCodeInstruct: 5,000,000 rows in 50 parquet files).

EXPLORATION ONLY. The script reads the data and prints counts and distributions that help decide how
to filter it. It writes no training data and calls no API, so running it costs nothing.

Written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-06 as an exploration step for the
mini-project. It is not the data-preparation script. "The report" in this file means the text that this
script prints (a saved copy is exploration/profile_output.txt), not the course report. Section 8 of it
and the --row-id option were added the same day: they give numbers that a second implementation, the
data-preparation script (data_preparation/prepare_opencodeinstruct.py), should reproduce.

Usage, from the repository root with the virtual environment active:
    python exploration/profile_opencodeinstruct.py /path/to/OpenCodeInstruct/data
    python exploration/profile_opencodeinstruct.py /path/to/OpenCodeInstruct/data --files 2    # quick check
    python exploration/profile_opencodeinstruct.py /path/to/OpenCodeInstruct/data --row-id ID  # one row's features

What it measures for every row (see FEATURES below):
    - the dataset's own quality labels: unit tests passed, and the three LLM-judge scores;
    - the shape of the answer: one code block or several, text outside the block, valid Python,
      what is defined at the top level, whether it reads keyboard input, which imports it uses;
    - size and a rough difficulty measure: characters, code lines, number of branches and loops;
    - repetition: identical problem texts, and how often the same function name is tested.
"""

import argparse
import ast
import glob
import hashlib
import json
import os
import re
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq

# The MBPP scorer extracts an answer with this same pattern and keeps only the first match.
CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
CALLED_NAME = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
STANDARD_LIBRARY = set(sys.stdlib_module_names)
JUDGE_CRITERIA = ("requirement_conformance", "logical_correctness", "edge_case_consideration")
BRANCHING = (ast.If, ast.For, ast.While, ast.Try, ast.IfExp, ast.comprehension, ast.BoolOp)
COLUMNS = ["input", "output", "domain", "generation_algorithm", "llm_judgement", "unit_tests", "tests_execution_status",
           "average_test_score"]
# The course's chat format writes "User: ..." and "Assistant: ..." and stops generating at a line that starts with "User:".
ROLE_MARKER = re.compile(r"^(User|Assistant):", re.MULTILINE)

# One record of features per training example. Small integer types keep 5,000,000 records in memory.
FEATURES = np.dtype([
    ("algorithmic", "?"),          # domain is "algorithmic" (otherwise "generic")
    ("evol", "?"),                 # generation_algorithm is "evol-instruct" (otherwise "self-instruct")
    ("n_tests", "i1"),             # unit tests attached to the row
    ("assert_tests", "i1"),        # how many of them are plain assert statements
    ("tests_passed", "i1"),        # how many of them passed, from tests_execution_status
    ("judge_req", "i1"),           # LLM-judge scores, 1 to 5 (0 if unreadable)
    ("judge_logic", "i1"),
    ("judge_edge", "i1"),
    ("input_chars", "i4"),
    ("output_chars", "i4"),
    ("n_blocks", "i1"),            # number of ```python blocks in the answer
    ("outside_chars", "i4"),       # characters of the answer outside its first code block
    ("parses", "?"),               # the first code block is valid Python
    ("code_lines", "i2"),          # non-blank lines in the first code block
    ("branches", "i2"),            # ifs, loops, try blocks, comprehensions, and/or: a rough difficulty measure
    ("functions", "i1"),           # functions defined at the top level
    ("classes", "i1"),             # classes defined at the top level
    ("top_level_calls", "i1"),     # top-level statements that call something, so they run on import
    ("calls_follow_defs", "?"),    # ... and all of them come after the last definition (example usage)
    ("main_guard", "?"),          # has `if __name__ == "__main__":`
    ("reads_stdin", "?"),          # calls input() or uses sys.stdin
    ("third_party", "?"),          # imports a module outside the standard library
    ("tests_call_defined", "?"),   # the tests call a name that the code defines
    ("name_in_problem", "?"),      # ... and the problem text mentions that name
    ("problem_hash", "u8"),        # hash of the problem text, to count identical problems
    ("name_hash", "u8"),           # hash of the tested name, to count repeated tasks (0 if none)
    ("score_is_one", "?"),         # the dataset's average_test_score column equals 1.0
    ("role_marker", "?"),          # the problem or the answer has a line that starts with "User:" or "Assistant:"
])


# ----------------------------------------------------------------------------------------------------
# Step 1: turn one row into one record of features
# ----------------------------------------------------------------------------------------------------

def short_hash(text):
    """A 64-bit hash, used only to count repeated texts without keeping the texts in memory."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=8).digest(), "little")


def read_json(text, default):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def judge_score(judgement, criterion):
    try:
        return int(judgement[criterion]["score"])
    except (KeyError, TypeError, ValueError):
        return 0


def split_answer(output):
    """Return (first code block, number of code blocks, characters of text outside the first block)."""
    blocks = list(CODE_BLOCK.finditer(output))
    if not blocks:
        return "", 0, len(output.strip())
    first = blocks[0]
    outside = output[: first.start()] + output[first.end():]
    return first.group(1), len(blocks), len(outside.strip())


def describe_code(code):
    """Facts about a solution, read from its syntax tree. Returns None when the code is not valid Python."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

    facts = {"defined": set(), "functions": 0, "classes": 0, "top_level_calls": 0, "main_guard": False,
             "reads_stdin": False, "third_party": False, "branches": 0, "calls_follow_defs": False}

    # Top level: what does running this code do, apart from defining things?
    last_definition, first_call = -1, None
    for position, node in enumerate(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            facts["functions"] += 1
            facts["defined"].add(node.name)
            last_definition = position
        elif isinstance(node, ast.ClassDef):
            facts["classes"] += 1
            facts["defined"].add(node.name)
            last_definition = position
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            pass
        elif isinstance(node, ast.If) and "__name__" in ast.dump(node.test):
            facts["main_guard"] = True
        elif position == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            pass  # a module docstring
        elif any(isinstance(inner, ast.Call) for inner in ast.walk(node)):
            facts["top_level_calls"] += 1
            if first_call is None:
                first_call = position
    # Example usage: every top-level call comes after the last definition, so cutting the tail off leaves definitions only.
    facts["calls_follow_defs"] = first_call is not None and first_call > last_definition

    # Whole tree: imports, keyboard input, and a count of branches and loops.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""] if node.level == 0 else ["."]
        else:
            if isinstance(node, BRANCHING):
                facts["branches"] += 1
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input":
                facts["reads_stdin"] = True
            elif isinstance(node, ast.Attribute) and node.attr == "stdin":
                facts["reads_stdin"] = True
            continue
        if any(module.split(".")[0] not in STANDARD_LIBRARY for module in modules):
            facts["third_party"] = True
    return facts


def describe_row(problem, output, domain, generation, judgement_text, tests_text, status_text, average_score):
    """Return (record of features, tested name) for one row of the dataset."""
    code, n_blocks, outside_chars = split_answer(output)
    facts = describe_code(code) if n_blocks else None

    statuses = read_json(status_text, [])
    tests = [test for test in read_json(tests_text, []) if isinstance(test, str)]
    judgement = read_json(judgement_text, {})

    # Which name do the tests call? Take the first called name that the code defines.
    called = CALLED_NAME.findall(" ".join(tests[:3]))
    defined = facts["defined"] if facts else set()
    tested_name = next((name for name in called if name in defined), "")

    record = (
        domain == "algorithmic",
        generation == "evol-instruct",
        min(len(statuses), 127),
        min(sum(1 for test in tests if test.strip().startswith("assert")), 127),
        min(statuses.count("pass"), 127),
        judge_score(judgement, "requirement_conformance"),
        judge_score(judgement, "logical_correctness"),
        judge_score(judgement, "edge_case_consideration"),
        len(problem),
        len(output),
        min(n_blocks, 127),
        outside_chars,
        facts is not None,
        min(sum(1 for line in code.split("\n") if line.strip()), 32767),
        min(facts["branches"], 32767) if facts else 0,
        min(facts["functions"], 127) if facts else 0,
        min(facts["classes"], 127) if facts else 0,
        min(facts["top_level_calls"], 127) if facts else 0,
        facts["calls_follow_defs"] if facts else False,
        facts["main_guard"] if facts else False,
        facts["reads_stdin"] if facts else False,
        facts["third_party"] if facts else False,
        bool(tested_name),
        bool(tested_name) and tested_name in problem,
        short_hash(" ".join(problem.lower().split())),
        short_hash(tested_name) if tested_name else 0,
        average_score == 1.0,
        bool(ROLE_MARKER.search(problem) or ROLE_MARKER.search(output)),
    )
    return record, tested_name


def profile_file(path):
    """Read one parquet file in small batches and return its feature records."""
    warnings.simplefilter("ignore")  # ast warns about odd escape sequences in the code it parses
    records, name_counts = [], Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=5000, columns=COLUMNS):
        columns = batch.to_pydict()
        for values in zip(*(columns[name] for name in COLUMNS)):
            record, tested_name = describe_row(*values)
            records.append(record)
            if tested_name:
                name_counts[tested_name] += 1
    # Keep the spelling of names that repeat, so that the report can show the most common ones.
    common_names = {short_hash(name): name for name, count in name_counts.items() if count >= 5}
    return np.array(records, dtype=FEATURES), common_names


# ----------------------------------------------------------------------------------------------------
# Step 2: print the report
# ----------------------------------------------------------------------------------------------------

def pct(mask):
    """Share of True values, as text."""
    return f"{100 * float(np.mean(mask)):5.1f}%" if len(mask) else "   n/a"


def percentiles(values):
    points = np.percentile(values, [5, 25, 50, 75, 95, 99]) if len(values) else [0] * 6
    return "  ".join(f"{int(point):>6,}" for point in points)


def report(f, names, rows_per_file):
    n = len(f)
    generic, algorithmic = ~f["algorithmic"], f["algorithmic"]
    self_instruct, evol = ~f["evol"], f["evol"]
    all_pass = (f["n_tests"] > 0) & (f["tests_passed"] == f["n_tests"])
    none_pass = f["tests_passed"] == 0
    judge_all_5 = (f["judge_req"] == 5) & (f["judge_logic"] == 5) & (f["judge_edge"] == 5)

    print(f"\nROWS PROFILED: {n:,} in {len(rows_per_file)} files")

    print("\n1. COMPOSITION")
    for label, mask in [("generic, self-instruct", generic & self_instruct), ("generic, evol-instruct", generic & evol),
                        ("algorithmic, self-instruct", algorithmic & self_instruct), ("algorithmic, evol-instruct", algorithmic & evol)]:
        print(f"   {label:<28} {int(mask.sum()):>10,}  {pct(mask)}")
    starts = np.cumsum([0] + rows_per_file)
    evol_by_file = [float(f["evol"][a:b].mean()) for a, b in zip(starts[:-1], starts[1:])]
    algo_by_file = [float(f["algorithmic"][a:b].mean()) for a, b in zip(starts[:-1], starts[1:])]
    print(f"   The files are not shuffled. Share of evol-instruct rows per file: {min(evol_by_file):.0%} to {max(evol_by_file):.0%};"
          f" algorithmic: {min(algo_by_file):.0%} to {max(algo_by_file):.0%}.")

    print("\n2. UNIT TESTS (written and run by the dataset's authors)")
    print("   tests per row:", dict(sorted(Counter(f["n_tests"].tolist()).items())))
    print(f"   rows whose tests are all plain assert statements: {pct((f['n_tests'] > 0) & (f['assert_tests'] == f['n_tests']))}")
    print("   tests passed     all rows   generic   algorithmic   self-instruct   evol-instruct")
    for label, mask in [("0", f["tests_passed"] == 0), ("1 to 5", (f["tests_passed"] >= 1) & (f["tests_passed"] <= 5)),
                        ("6 to 9", (f["tests_passed"] >= 6) & ~all_pass), ("all", all_pass)]:
        print(f"   {label:<16} {pct(mask):>8}  {pct(mask[generic]):>8}  {pct(mask[algorithmic]):>12}"
              f"  {pct(mask[self_instruct]):>14}  {pct(mask[evol]):>14}")

    print("\n3. LLM JUDGE (scores 1 to 5; 0 = unreadable)")
    print("   criterion                    0       1       2       3       4       5")
    for criterion, column in zip(JUDGE_CRITERIA, ("judge_req", "judge_logic", "judge_edge")):
        shares = "  ".join(pct(f[column] == score) for score in range(6))
        print(f"   {criterion:<24} {shares}")
    print("                                   all rows   all tests pass   no test passes   generic   algorithmic   self-instruct   evol-instruct")
    for label, mask in [("all three scores = 5", judge_all_5), ("logical_correctness = 5", f["judge_logic"] == 5),
                        ("requirement_conformance = 5", f["judge_req"] == 5), ("edge_case_consideration = 5", f["judge_edge"] == 5)]:
        print(f"   {label:<30} {pct(mask):>8}  {pct(mask[all_pass]):>14}  {pct(mask[none_pass]):>15}  {pct(mask[generic]):>8}"
              f"  {pct(mask[algorithmic]):>12}  {pct(mask[self_instruct]):>14}  {pct(mask[evol]):>14}")
    print(f"   all tests pass: {pct(all_pass[judge_all_5])} of rows the judge gave three 5s, {pct(all_pass[~judge_all_5])} of the others")

    print("\n4. SHAPE OF THE ANSWER                               all rows   all tests pass   no test passes   generic   algorithmic")
    shape = [
        ("exactly one ```python block", f["n_blocks"] == 1),
        ("text outside the first block", f["outside_chars"] > 0),
        ("first block is valid Python", f["parses"]),
        ("defines exactly one top-level function", (f["functions"] == 1) & (f["classes"] == 0)),
        ("defines two or more top-level functions", (f["functions"] >= 2) & (f["classes"] == 0)),
        ("defines a class", f["classes"] > 0),
        ("top-level calls (code that runs on import)", f["top_level_calls"] > 0),
        ("... all after the last definition (examples)", f["calls_follow_defs"]),
        ("has an `if __name__ == '__main__'` guard", f["main_guard"]),
        ("reads keyboard input (input() or sys.stdin)", f["reads_stdin"]),
        ("imports outside the standard library", f["third_party"]),
        ("tests call a name the code defines", f["tests_call_defined"]),
        ("... and the problem text mentions that name", f["name_in_problem"]),
    ]
    for label, mask in shape:
        print(f"   {label:<48} {pct(mask):>8}  {pct(mask[all_pass]):>14}  {pct(mask[none_pass]):>15}  {pct(mask[generic]):>8}  {pct(mask[algorithmic]):>12}")

    print("\n5. SIZE AND DIFFICULTY                 percentile:     5th    25th    50th    75th    95th    99th")
    total_chars = f["input_chars"].astype(np.int64) + f["output_chars"]
    for label, values in [("characters in the problem", f["input_chars"]), ("characters in the answer", f["output_chars"]),
                          ("characters, problem + answer", total_chars), ("code lines (non-blank)", f["code_lines"]),
                          ("branches and loops", f["branches"])]:
        for group, mask in [("all", np.ones(n, bool)), ("generic", generic), ("algorithmic", algorithmic)]:
            print(f"   {label:<28} {group:<12}  {percentiles(values[mask])}")
    # Tokens are not measured here. The line below ASSUMES 3.5 characters per token, so read it as a rough guide only.
    print(f"   Rows longer than about 512 / 1,024 / 2,048 tokens (ASSUMING 3.5 characters per token): "
          f"{pct(total_chars > 1792)} / {pct(total_chars > 3584)} / {pct(total_chars > 7168)}")
    print("   Quality labels by answer length    share of rows   all tests pass   judge gives three 5s")
    for label, mask in [("10 code lines or fewer", f["code_lines"] <= 10), ("11 to 20", (f["code_lines"] > 10) & (f["code_lines"] <= 20)),
                        ("21 to 30", (f["code_lines"] > 20) & (f["code_lines"] <= 30)), ("31 to 50", (f["code_lines"] > 30) & (f["code_lines"] <= 50)),
                        ("more than 50", f["code_lines"] > 50)]:
        print(f"   {label:<34} {pct(mask):>13}  {pct(all_pass[mask]):>14}  {pct(judge_all_5[mask]):>21}")

    print("\n6. REPETITION")
    _, first_index = np.unique(f["problem_hash"], return_index=True)
    first_occurrence = np.zeros(n, bool)
    first_occurrence[first_index] = True
    print(f"   distinct problem texts: {int(first_occurrence.sum()):,}; rows that repeat an earlier text: {int((~first_occurrence).sum()):,}")
    has_name = f["name_hash"] != 0
    name_values, name_inverse, name_counts = np.unique(f["name_hash"][has_name], return_inverse=True, return_counts=True)
    uses_of_own_name = name_counts[name_inverse]
    print(f"   distinct tested names: {len(name_values):,} across {int(has_name.sum()):,} rows that have one")
    print(f"   rows whose tested name is used by at least 10 rows: {pct(uses_of_own_name >= 10)}; by at least 100 rows: {pct(uses_of_own_name >= 100)}")
    top = np.argsort(name_counts)[::-1][:15]
    print("   most common tested names:", ", ".join(f"{names.get(int(name_values[i]), '?')} ({int(name_counts[i]):,})" for i in top))

    print("\n7. FILTER FUNNEL (each line adds one condition to the ones above it)")
    print("   condition                                                              rows kept   of all   generic   algorithmic")
    funnel = [
        ("all rows", np.ones(n, bool)),
        ("all unit tests pass", all_pass),
        ("judge: requirement_conformance = 5 and logical_correctness = 5", (f["judge_req"] == 5) & (f["judge_logic"] == 5)),
        ("judge: edge_case_consideration is 4 or 5", f["judge_edge"] >= 4),
        ("one valid python block and nothing outside it", (f["n_blocks"] == 1) & (f["outside_chars"] == 0) & f["parses"]),
        ("definitions only: no input(), no top-level calls, no main guard", ~f["reads_stdin"] & (f["top_level_calls"] == 0) & ~f["main_guard"]),
        ("standard-library imports only", ~f["third_party"]),
        ("tests call a name the code defines", f["tests_call_defined"]),
        ("functions only, no class", f["classes"] == 0),
        ("at most 40 code lines and 1,500 problem characters", (f["code_lines"] <= 40) & (f["input_chars"] <= 1500)),
        ("first row with its problem text (exact repeats dropped)", first_occurrence),
    ]
    keep = np.ones(n, bool)
    for label, mask in funnel:
        keep &= mask
        print(f"   {label:<68} {int(keep.sum()):>10,}  {pct(keep):>7}  {int((keep & generic).sum()):>8,}  {int((keep & algorithmic).sum()):>12,}")
    print(f"   Among the rows kept: evol-instruct {pct(f['evol'][keep])}; code lines at the 5th/25th/50th/75th/95th/99th percentile: {percentiles(f['code_lines'][keep])}")
    kept_names = f["name_hash"][keep]
    print(f"   Distinct tested names among the rows kept: {len(np.unique(kept_names)):,}; the problem text mentions the tested name in {pct(f['name_in_problem'][keep])} of them")
    print(f"   Characters, problem + answer, among the rows kept (5th/25th/50th/75th/95th/99th percentile): {percentiles(total_chars[keep])}")
    kept_values, kept_counts = np.unique(kept_names, return_counts=True)
    for cap in (1, 5, 20):
        print(f"   Rows left if at most {cap} per tested name were kept: {int(np.minimum(kept_counts, cap).sum()):,}")
    top_kept = np.argsort(kept_counts)[::-1][:10]
    print("   Most common tested names among the rows kept:", ", ".join(f"{names.get(int(kept_values[i]), '?')} ({int(kept_counts[i]):,})" for i in top_kept))
    kept_by_file = [int(keep[a:b].sum()) for a, b in zip(starts[:-1], starts[1:])]
    print(f"   Rows kept per file: {min(kept_by_file):,} to {max(kept_by_file):,}, so draw from all files and not from the first ones")
    # A variant of the "definitions only" condition: keep rows whose only top-level calls are trailing example usage.
    alternative = ~f["reads_stdin"] & ((f["top_level_calls"] == 0) | f["calls_follow_defs"]) & ~f["main_guard"]
    for label, mask in funnel:
        if not label.startswith("definitions only"):
            alternative &= mask
    print(f"   If trailing example usage were cut off instead of dropping those rows, the funnel would keep {int(alternative.sum()):,} rows")

    print("\n   The same conditions one at a time (share of all rows that pass each):")
    for label, mask in funnel[1:]:
        print(f"   {label:<68} {pct(mask)}")

    print("\n8. NUMBERS FOR THE DATA-PREPARATION SPEC (a second implementation should reproduce them)")
    print(f"   rows where (average_test_score == 1.0) disagrees with (every test status is 'pass'): {int((f['score_is_one'] != all_pass).sum()):,}")
    print(f"   rows with a line that starts with 'User:' or 'Assistant:' in the problem or the answer: {int(f['role_marker'].sum()):,}")
    # Section 7 drops a row when an EARLIER row has the same problem text, even if that earlier row fails a condition.
    # A script that filters first and drops repeats afterwards keeps a few more rows, so that order is counted here.
    survivors = np.ones(n, bool)
    for label, mask in funnel[:-1]:
        survivors &= mask
    print(f"   {'every condition of section 7 except the repeats line':<68} {int(survivors.sum()):>10,}")
    for label, mask in [("all ten tests are plain assert statements", f["assert_tests"] == f["n_tests"]),
                        ("no line starts with 'User:' or 'Assistant:'", ~f["role_marker"])]:
        survivors &= mask
        print(f"   {label:<68} {int(survivors.sum()):>10,}")
    survivor_rows = np.flatnonzero(survivors)
    _, first_survivor = np.unique(f["problem_hash"][survivor_rows], return_index=True)
    pool = np.sort(survivor_rows[first_survivor])  # one row per problem text: the first one, in file order
    print(f"   {'one row per problem text, counted among those rows (the pool)':<68} {len(pool):>10,}")

    line_limits = (8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40)

    def by_code_lines(rows):
        lines = f["code_lines"][rows]
        return ", ".join(f"{limit}: {int((lines <= limit).sum()):,}" for limit in line_limits)

    pool_names = f["name_hash"][pool]
    name_values, name_counts = np.unique(pool_names, return_counts=True)
    print(f"   pool: {len(name_values):,} distinct tested names; the problem text mentions the tested name in {pct(f['name_in_problem'][pool])} of rows")
    print(f"   pool: evol-instruct {pct(f['evol'][pool])}, algorithmic {pct(f['algorithmic'][pool])}")
    print(f"   pool: characters, problem + answer (5th/25th/50th/75th/95th/99th percentile): {percentiles(total_chars[pool])}; largest {int(total_chars[pool].max()):,}")
    print(f"   pool: rows with at most N code lines -> {by_code_lines(pool)}")
    for cap in (1, 2, 3, 5, 10):
        print(f"   pool: rows left at no more than {cap} per tested name: {int(np.minimum(name_counts, cap).sum()):,}")

    def rows_per_name(limit, tie_break):
        """Rows of the pool left when each tested name keeps its `limit` rows with the smallest tie_break value."""
        order = np.lexsort((tie_break, pool_names))  # by name first, then by tie_break
        sorted_names = pool_names[order]
        group_start = np.flatnonzero(np.r_[True, sorted_names[1:] != sorted_names[:-1]])
        rank_in_group = np.arange(len(order)) - np.repeat(group_start, np.diff(np.r_[group_start, len(order)]))
        return pool[order[rank_in_group < limit]]

    # Which rows a cap keeps is a choice, and the files are sorted by type. Two choices are compared: the first three
    # rows of each name in file order, and three rows picked by the hash of the problem text (in effect at random).
    # They give almost the same mix, so the change of mix in the table below comes from the cap, not from the file order.
    for label, tie_break in [("first three in file order", np.arange(len(pool))), ("three picked by a hash", f["problem_hash"][pool])]:
        capped = rows_per_name(3, tie_break)
        print(f"   3 per tested name, {label}: evol-instruct {pct(f['evol'][capped])}, algorithmic {pct(f['algorithmic'][capped])},"
              f" problem mentions the tested name {pct(f['name_in_problem'][capped])}")
        print(f"   3 per tested name, {label}: rows with at most N code lines -> {by_code_lines(capped)}")

    # What the cap does to the pool: which names fill it, which kind of row repeats names, and the mix at each limit.
    most_common = np.argsort(name_counts)[::-1]
    print("   pool: most common tested names: "
          + ", ".join(f"{names.get(int(name_values[i]), '?')} ({int(name_counts[i]):,})" for i in most_common[:12]))
    print("   pool: rows held by the 10 / 100 / 1,000 / 10,000 most common tested names: "
          + " / ".join(f"{int(name_counts[most_common[:k]].sum()):,}" for k in (10, 100, 1000, 10000)))
    rows_of_own_name = name_counts[np.searchsorted(name_values, pool_names)]
    for label, mask in [("evol-instruct rows", f["evol"][pool]), ("other rows", ~f["evol"][pool])]:
        print(f"   pool, {label}: {int(mask.sum()):,}, with {len(np.unique(pool_names[mask])):,} distinct tested names;"
              f" {pct(rows_of_own_name[mask] > 3)} of them test a name that more than 3 rows of the pool test")

    def mix(rows):
        lines = f["code_lines"][rows]
        short, medium = int((lines <= 12).sum()), int(((lines > 12) & (lines <= 20)).sum())
        return (f"{len(rows):>8,} rows; evol-instruct {pct(f['evol'][rows])}, algorithmic {pct(f['algorithmic'][rows])},"
                f" problem mentions the tested name {pct(f['name_in_problem'][rows])};"
                f" short / medium / long {short:,} / {medium:,} / {len(rows) - short - medium:,}")

    print("   pool, by the limit on rows per tested name (rows picked by a hash; short = 12 code lines or fewer, long = 21 to 40):")
    for limit in (1, 2, 3, 5, 10, 20, 50, len(pool)):
        label = "no limit" if limit == len(pool) else f"at most {limit}"
        print(f"      {label:<11} {mix(rows_per_name(limit, f['problem_hash'][pool]))}")


def show_row(data_dir, row_id):
    """Print the features of one row, to compare with what another script computes for the same row."""
    for path in sorted(glob.glob(os.path.join(data_dir, "train-*.parquet"))):
        ids = pq.read_table(path, columns=["id"])["id"].to_pylist()
        if row_id not in ids:
            continue
        position = ids.index(row_id)
        row = pq.read_table(path, columns=COLUMNS).slice(position, 1).to_pydict()
        record, tested_name = describe_row(*(row[name][0] for name in COLUMNS))
        print(f"{row_id} is row {position:,} of {os.path.basename(path)} (rows are counted from 0)")
        for name, value in zip(FEATURES.names, record):
            print(f"   {name:<20} {value}")
        print(f"   {'tested name':<20} {tested_name or '(none)'}")
        return
    sys.exit(f"No row with id {row_id}")


def main():
    parser = argparse.ArgumentParser(description="Profile the OpenCodeInstruct training data (read-only).")
    parser.add_argument("data_dir", help="folder that holds train-*.parquet")
    parser.add_argument("--files", type=int, default=None, help="read only the first N files (quick check)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="parallel processes")
    parser.add_argument("--row-id", default=None, help="print the features of the row with this id, then stop")
    args = parser.parse_args()

    if args.row_id:
        show_row(args.data_dir, args.row_id)
        return

    paths = sorted(glob.glob(os.path.join(args.data_dir, "train-*.parquet")))[: args.files]
    if not paths:
        sys.exit(f"No train-*.parquet files in {args.data_dir}")

    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(profile_file, paths))
    features = np.concatenate([records for records, _ in results])
    names = {}
    for _, common_names in results:
        names.update(common_names)
    print(f"Read {len(paths)} files with {args.workers} processes in {time.time() - started:.0f} seconds.")
    report(features, names, [len(records) for records, _ in results])


if __name__ == "__main__":
    main()

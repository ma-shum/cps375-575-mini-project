"""
Prepare training files from nvidia/OpenCodeInstruct for the CS 575 mini-project.

The dataset has 5,000,000 rows (a problem, an answer, ten unit tests, an LLM judge's scores) in 50 parquet
files. This script chooses rows from it and writes them as chat examples that a training script can read:

    data/opencodeinstruct/<recipe>/train_200.jsonl, train_2000.jsonl, train_8000.jsonl
    data/opencodeinstruct/<recipe>/manifest.json     every count behind those files
    data/opencodeinstruct/held_out_500.jsonl         the same file for every recipe; never trained on

A recipe is one way of choosing rows (see RECIPES below): "strict" applies every rule, "random" applies none.
The smaller training files are contained in the larger ones, so a larger file differs only by added rows.
--draw 2 writes another random sample of the same recipe to <recipe>_draw2/, for repeat runs.

How it works, in six parts:
    A. Scan     read every row once and keep one line of facts about it in a table (no texts)
    B. Choose   apply the recipe's rules to the table, drop repeated problems, cap the rows per function name
    C. Sample   set 2% of the function names aside as held out; put the other rows in a fixed random order
    D. Text     fetch the texts of the rows that come first, build the two chat messages, count their tokens
    E. MBPP     drop rows that resemble an MBPP problem (MBPP is used to REMOVE rows, never to add or rank any)
    F. Write    the .jsonl files and the manifest

Usage, from the repository root with the virtual environment active:
    python data_preparation/prepare_opencodeinstruct.py /path/to/OpenCodeInstruct/data
    python data_preparation/prepare_opencodeinstruct.py /path/to/OpenCodeInstruct/data --recipe random
    python data_preparation/prepare_opencodeinstruct.py /path/to/OpenCodeInstruct/data --recipe strict --draw 2
    python data_preparation/prepare_opencodeinstruct.py /path/to/OpenCodeInstruct/data --count-only
    python data_preparation/prepare_opencodeinstruct.py /path/to/OpenCodeInstruct/data --files 2 --count-only

The first run scans all 50 files (about 5 minutes on 8 processes) and saves the table; later runs load it.
Parts D and E need files from Hugging Face on first use: the tokenizer of the base model, and the MBPP data.
Neither needs a Tinker key, and nothing in this script spends Tinker credits.

Course rules that this script is built around (PROJECT.md):
    1. Train only on a dataset's training split. OpenCodeInstruct has one split, "train".
    2. Never use an IFEval, MATH-500 or MBPP example in training. Part E reads MBPP only to remove rows.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-06, from the design in
exploration/data_prep_spec.md. Disclose it in the report.
"""

import argparse
import ast
import glob
import hashlib
import json
import math
import os
import re
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ====================================================================================================
# SETTINGS: every choice the script makes is one of these values
# ====================================================================================================

SEED = 575                         # every random choice is a hash of this seed, a label and a row id

DATASET_NAME = "nvidia/OpenCodeInstruct"
MBPP_DATASET = "google-research-datasets/mbpp"   # the dataset that the course's MBPP evaluation loads
BASE_MODEL = "Qwen/Qwen3.5-9B-Base"              # its tokenizer counts the tokens
RENDERER_NAME = "role_colon"                     # the chat format that the course requires

# Rules (Part B)
MIN_JUDGE_REQUIREMENT = 5          # LLM judge, 1 to 5: does the answer do what the problem asks?
MIN_JUDGE_LOGIC = 5                # LLM judge, 1 to 5: is the logic correct?
MIN_JUDGE_EDGE = 4                 # LLM judge, 1 to 5: are edge cases handled?
MAX_CODE_LINES = 40                # longest answer, in non-blank lines of code
MAX_PROBLEM_CHARS = 1500           # longest problem text, in characters
MAX_ROWS_PER_NAME = 3              # rows that may test the same function name

# Sampling (Part C)
HELD_OUT_SHARE = 0.02              # share of the function names that is set aside
MOST_LINES_SHORT = 12              # an answer of at most 12 code lines is "short"
MOST_LINES_MEDIUM = 20             # one of 13 to 20 lines is "medium", and a longer one is "long"
LENGTH_GROUPS = ("short", "medium", "long")
SUBSET_SIZES = (200, 2000, 8000)   # training files written, in examples; add sizes freely, they stay nested
HELD_OUT_SIZE = 500                # examples in the held-out file
SPARE_CANDIDATES = 0.25            # extra rows examined, to replace the ones that Parts D and E drop

# Prompts (Part D)
SHARE_WITH_TESTS = 0.5             # share of the prompts that show tests, among rows whose problem names the function
TESTS_SHOWN = 3                    # how many of the row's ten tests such a prompt shows
TESTS_SENTENCE = "Your code will be checked with tests like these:"
MAX_TOKENS = 1024                  # an example longer than this is dropped, never cut

# MBPP near-duplicates (Part E)
MIN_SHARED_TESTS = 2               # drop a row that shares this many test cases with one MBPP problem
LARGEST_SMALL_NUMBER = 9           # a test case made only of small values, like f(2) == 1, does not count as shared
MIN_TEXT_SIMILARITY = None        # None = report the closest pairs, drop nothing; 0.9 = drop a row at 0.9 or above

# Cost estimate in the manifest. From Tinker's pricing page as reported to Claude; not verified.
TRAIN_PRICE_PER_MILLION_TOKENS = 1.463

REPOSITORY = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPOSITORY / "data" / "opencodeinstruct"


@dataclass(frozen=True)
class Recipe:
    """One way of choosing rows. Comparing two recipes shows what the difference between them is worth."""
    description: str
    n_rules: int                    # apply the first n_rules entries of RULES (0 = no rule)
    one_row_per_problem: bool       # drop the rows that repeat a problem text
    max_rows_per_name: int | None   # cap on the rows that test the same function name (None = no cap)
    equal_length_groups: bool       # True: one third short, medium and long answers. False: a plain random sample


RECIPES = {
    "random": Recipe("a plain random sample of all rows; no rule is applied", 0, False, None, False),
    "tests_pass": Recipe("rule 1 only: the answer passes its ten unit tests", 1, False, None, False),
    "quality": Recipe("rules 1 to 3: the tests pass and the LLM judge's scores are high", 3, False, None, False),
    "all_rules": Recipe("all twelve rules and one row per problem; a plain random sample", 12, True, None, False),
    "strict": Recipe(f"all twelve rules, one row per problem, at most {MAX_ROWS_PER_NAME} rows per function name, "
                     "equal thirds by length", 12, True, MAX_ROWS_PER_NAME, True),
    "strictest": Recipe("the same as strict, with one row per function name", 12, True, 1, True),
}

# The MBPP scorer finds the code of an answer with this pattern and keeps the first match (find_code in
# inspect_evals/mbpp/mbpp.py). Using the same pattern here means the script sees what the scorer would see.
CODE_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
CALLED_NAME = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
# The course's chat format writes turns as "User: ..." and "Assistant: ...", and generation stops at a blank line
# followed by "User:" (tinker_cookbook/renderers/role_colon.py). A row with such a line teaches a wrong stop.
ROLE_MARKER = re.compile(r"^(User|Assistant):", re.MULTILINE)
STANDARD_LIBRARY = set(sys.stdlib_module_names)

DATA_COLUMNS = ["id", "input", "output", "domain", "generation_algorithm", "llm_judgement", "unit_tests",
                "average_test_score"]

# The columns of the table: one line of facts per row of the dataset.
TABLE_TYPES = {
    "file": "int16",                # the file's number: 17 for train-00017-of-00050.parquet
    "row": "int32",                 # the row's position in that file, counted from 0
    "id": "str",                    # the dataset's id of the row (32 characters, unique)
    "domain": "str",                # "generic" or "algorithmic"
    "generation_algorithm": "str",  # "self-instruct" or "evol-instruct"
    "all_tests_pass": "bool",       # the answer passed its ten unit tests (average_test_score is 1.0)
    "judge_requirement": "int8",    # the LLM judge's three scores, 1 to 5 (0 = unreadable)
    "judge_logic": "int8",
    "judge_edge": "int8",
    "n_blocks": "int16",            # ```python blocks in the answer
    "outside_chars": "int32",       # characters of the answer outside its first block
    "valid_python": "bool",         # the first block is valid Python
    "code_lines": "int32",          # non-blank lines in the first block
    "n_functions": "int16",         # functions defined at the top level
    "n_classes": "int16",           # classes defined at the top level
    "top_level_calls": "int16",     # top-level statements that call something: they run when the block runs
    "main_guard": "bool",           # has `if __name__ == "__main__":`
    "reads_keyboard": "bool",       # calls input() or uses sys.stdin
    "nonstandard_import": "bool",   # imports a module outside the standard library
    "n_tests": "int16",             # unit tests attached to the row
    "n_assert_tests": "int16",      # how many of them are plain assert statements
    "n_none_tests": "int16",        # how many of them expect None: assert f(x) == None, or assert f(x) is None
    "tested_name": "str",          # the name the tests call ("" if they call nothing the answer defines)
    "name_in_problem": "bool",      # the problem text contains that name
    "problem_chars": "int32",
    "answer_chars": "int32",
    "problem_key": "uint64",        # a hash of the problem text: equal texts have equal keys
    "role_marker": "bool",          # the problem or the answer has a line that starts with "User:" or "Assistant:"
}


# ====================================================================================================
# PART A. Scan: one line of facts per row
# ====================================================================================================

def hash_to_integer(text):
    """A 64-bit number computed from a text. The same text gives the same number on every run and machine.
    (Python's built-in hash() does not: it changes from one run to the next.)"""
    digest = hashlib.sha256(text.encode("utf-8", "ignore")).digest()
    return int.from_bytes(digest[:8], "big")


def stable_fraction(text, salt):
    """A number from 0 to 1 that stands in for a random number and never changes between runs.

    `salt` names the decision: "repeat", "cap", "heldout", "sample" ("sample, draw 2" for a second sample),
    "prompt" or "order". Every decision has its own salt, so its numbers are independent of the others. With
    one shared number per row, the cap would keep each common name's three smallest numbers, and exactly
    those rows would come first in the sampling order.
    """
    return hash_to_integer(f"{SEED}|{salt}|{text}") / 2**64


def stable_fractions(texts, salt):
    """stable_fraction for every text of a column."""
    return np.array([stable_fraction(text, salt) for text in texts], dtype=float)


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


def extract_code(answer):
    """Return (the code of the first ```python block, the number of blocks, the characters outside the first)."""
    blocks = list(CODE_BLOCK.finditer(answer))
    if not blocks:
        return "", 0, len(answer.strip())
    first = blocks[0]
    outside = answer[: first.start()] + answer[first.end():]
    return first.group(1), len(blocks), len(outside.strip())


def describe_code(code):
    """Facts about an answer's code, read from its syntax tree. Returns None when the code is not valid Python."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

    facts = {"defined_names": set(), "n_functions": 0, "n_classes": 0, "top_level_calls": 0,
             "main_guard": False, "reads_keyboard": False, "nonstandard_import": False}

    # Top level: what does running this code do, apart from defining things?
    for position, statement in enumerate(tree.body):
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            facts["n_functions"] += 1
            facts["defined_names"].add(statement.name)
        elif isinstance(statement, ast.ClassDef):
            facts["n_classes"] += 1
            facts["defined_names"].add(statement.name)
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            pass
        elif isinstance(statement, ast.If) and "__name__" in ast.dump(statement.test):
            facts["main_guard"] = True
        elif position == 0 and isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            pass  # a module docstring
        elif any(isinstance(node, ast.Call) for node in ast.walk(statement)):
            facts["top_level_calls"] += 1   # for example print(solve(3)): it runs before the tests do
        # anything else, such as MOD = 10**9 + 7, is harmless

    # Whole tree: which modules are imported, and is the keyboard read?
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""] if node.level == 0 else ["."]   # a relative import is not standard
        else:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input":
                facts["reads_keyboard"] = True   # the scorer would wait for input until its 30-second timeout
            elif isinstance(node, ast.Attribute) and node.attr == "stdin":
                facts["reads_keyboard"] = True
            continue
        if any(module.split(".")[0] not in STANDARD_LIBRARY for module in modules):
            facts["nonstandard_import"] = True
    return facts


def find_tested_name(tests, defined_names):
    """The name that the tests call: the first called name in the first three tests that the answer defines.
    Returns "" when there is none."""
    called_names = CALLED_NAME.findall(" ".join(tests[:3]))
    return next((name for name in called_names if name in defined_names), "")


def expects_none(test):
    """True for a test that compares a result with None: `assert f(x) == None` or `assert f(x) is None`.
    Any function that returns nothing passes such a test, so it does not check what the function computes."""
    if "None" not in test:
        return False   # the answer for almost every test, without parsing it
    try:
        statement = ast.parse(test.strip()).body[0]
    except (SyntaxError, ValueError, IndexError, RecursionError, MemoryError):
        return False
    if not (isinstance(statement, ast.Assert) and isinstance(statement.test, ast.Compare)):
        return False
    comparison = statement.test
    if len(comparison.ops) != 1 or not isinstance(comparison.ops[0], (ast.Eq, ast.Is)):
        return False
    sides = (comparison.left, comparison.comparators[0])
    return any(isinstance(side, ast.Constant) and side.value is None for side in sides)


def describe_row(row, file_number, position):
    """One line of the table: the facts about one row of the dataset, without its texts."""
    problem, answer = row["input"] or "", row["output"] or ""
    code, n_blocks, outside_chars = extract_code(answer)
    facts = describe_code(code) if n_blocks else None
    tests = [test for test in read_json(row["unit_tests"], []) if isinstance(test, str)]
    judgement = read_json(row["llm_judgement"], {})
    tested_name = find_tested_name(tests, facts["defined_names"]) if facts else ""
    return {
        "file": file_number,
        "row": position,
        "id": row["id"],
        "domain": row["domain"],
        "generation_algorithm": row["generation_algorithm"],
        "all_tests_pass": row["average_test_score"] == 1.0,
        "judge_requirement": judge_score(judgement, "requirement_conformance"),
        "judge_logic": judge_score(judgement, "logical_correctness"),
        "judge_edge": judge_score(judgement, "edge_case_consideration"),
        "n_blocks": n_blocks,
        "outside_chars": outside_chars,
        "valid_python": facts is not None,
        "code_lines": sum(1 for line in code.split("\n") if line.strip()),
        "n_functions": facts["n_functions"] if facts else 0,
        "n_classes": facts["n_classes"] if facts else 0,
        "top_level_calls": facts["top_level_calls"] if facts else 0,
        "main_guard": facts["main_guard"] if facts else False,
        "reads_keyboard": facts["reads_keyboard"] if facts else False,
        "nonstandard_import": facts["nonstandard_import"] if facts else False,
        "n_tests": len(tests),
        "n_assert_tests": sum(1 for test in tests if test.strip().startswith("assert")),
        "n_none_tests": sum(1 for test in tests if expects_none(test)),
        "tested_name": tested_name,
        "name_in_problem": bool(tested_name) and tested_name in problem,   # a plain substring test
        "problem_chars": len(problem),
        "answer_chars": len(answer),
        "problem_key": hash_to_integer(" ".join(problem.lower().split())),  # lower case, blanks collapsed
        "role_marker": bool(ROLE_MARKER.search(problem) or ROLE_MARKER.search(answer)),
    }


def describe_file(path):
    """The table for one parquet file."""
    file_number = int(Path(path).name.split("-")[1])   # 17 for train-00017-of-00050.parquet
    lines = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # ast.parse warns about odd escape sequences in the answers it reads
        for batch in pq.ParquetFile(path).iter_batches(batch_size=5000, columns=DATA_COLUMNS):
            for row in batch.to_pylist():
                lines.append(describe_row(row, file_number, position=len(lines)))
    return pd.DataFrame(lines).astype(TABLE_TYPES)


def scan_file(path, saved_path):
    """Describe one file and save its table. Runs in a worker process."""
    temporary_path = f"{saved_path}.partial"
    describe_file(path).to_parquet(temporary_path, index=False)
    os.replace(temporary_path, saved_path)   # an interrupted run never leaves half a file under the final name


def make_cache_folder(output_dir):
    """The folder for the saved table. It tells git to ignore it: the table is large and can be rebuilt."""
    folder = Path(output_dir) / "cache"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitignore").write_text("# Written by prepare_opencodeinstruct.py: this folder can be rebuilt.\n*\n")
    return folder


def build_table(data_dir, cache_dir, n_files, workers, rescan):
    """Part A. Scan the parquet files (or load the tables saved by an earlier run) and join them into one table.
    After a change to Part A, pass rescan=True (--rescan): a saved table does not know that the code changed."""
    paths = sorted(glob.glob(os.path.join(data_dir, "train-*.parquet")))[:n_files]
    if not paths:
        sys.exit(f"No train-*.parquet file in {data_dir}")
    saved_paths = [cache_dir / f"table-{Path(path).name.split('-')[1]}.parquet" for path in paths]
    to_scan = [(path, saved) for path, saved in zip(paths, saved_paths) if rescan or not saved.exists()]
    if to_scan:
        print(f"Scanning {len(to_scan)} files with {workers} processes ...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(scan_file, *zip(*to_scan)))
    table = pd.concat([pd.read_parquet(saved) for saved in saved_paths], ignore_index=True)
    if list(table.columns) != list(TABLE_TYPES):
        sys.exit("The saved table was made by another version of Part A. Run again with --rescan.")
    print(f"Table: {len(table):,} rows from {len(paths)} files")
    return table


# ====================================================================================================
# PART B. Choose: rules, repeated problems, cap per function name
# ====================================================================================================
# Each rule takes the table and returns one True or False per row: keep the row or not.
# Rules 1 to 3 are about quality. Rules 4 to 11 are about fit with how MBPP is scored and with the chat format.
# Rule 12 is about the tests themselves: it was added after a report of bad unit tests on the dataset's page
# (huggingface.co/datasets/nvidia/OpenCodeInstruct/discussions/1). A new rule goes at the end of the list, so
# that the counts after the earlier rules stay comparable with earlier runs.

def rule_all_tests_pass(table):
    """1. The dataset's authors ran ten unit tests on every answer. Keep the rows where all ten passed."""
    return table["all_tests_pass"]


def rule_judge_requirement_and_logic(table):
    """2. The LLM judge's scores for meeting the requirements and for correct logic are high enough
    (with the settings above: both are 5, the top score)."""
    return (table["judge_requirement"] >= MIN_JUDGE_REQUIREMENT) & (table["judge_logic"] >= MIN_JUDGE_LOGIC)


def rule_judge_edge_cases(table):
    """3. The LLM judge's score for the handling of edge cases is high enough (with the settings above: 4 or 5)."""
    return table["judge_edge"] >= MIN_JUDGE_EDGE


def rule_one_code_block(table):
    """4. The answer is one ```python block of valid Python with no text around it."""
    return (table["n_blocks"] == 1) & (table["outside_chars"] == 0) & table["valid_python"]


def rule_definitions_only(table):
    """5. Running the answer only defines things: no example calls, no main guard, no keyboard input.
    The MBPP task tells the model to output just the function, and the scorer runs the whole block."""
    return (table["top_level_calls"] == 0) & ~table["main_guard"] & ~table["reads_keyboard"]


def rule_standard_library_only(table):
    """6. The answer imports nothing outside the standard library, as the MBPP task demands."""
    return ~table["nonstandard_import"]


def rule_tests_call_the_answer(table):
    """7. The tests call a name that the answer defines, so the answer is what gets tested."""
    return table["tested_name"] != ""


def rule_functions_only(table):
    """8. The answer defines no class. MBPP asks for functions."""
    return table["n_classes"] == 0


def rule_size(table):
    """9. The answer and the problem are short enough."""
    return (table["code_lines"] <= MAX_CODE_LINES) & (table["problem_chars"] <= MAX_PROBLEM_CHARS)


def rule_plain_tests(table):
    """10. Every test is a plain assert statement, like MBPP's tests."""
    return (table["n_tests"] > 0) & (table["n_assert_tests"] == table["n_tests"])


def rule_no_role_marker(table):
    """11. No line starts with "User:" or "Assistant:" (see ROLE_MARKER)."""
    return ~table["role_marker"]


def rule_tests_check_a_value(table):
    """12. At least one test expects something other than None (see expects_none). When every test is
    `assert f(x) == None`, the tests pass for any function that returns nothing, and "all ten unit tests
    pass" (rule 1) says nothing about the answer."""
    return table["n_none_tests"] < table["n_tests"]


RULES = [
    ("1. all ten unit tests pass", rule_all_tests_pass),
    (f"2. judge: requirements at least {MIN_JUDGE_REQUIREMENT}, logic at least {MIN_JUDGE_LOGIC}",
     rule_judge_requirement_and_logic),
    (f"3. judge: edge cases at least {MIN_JUDGE_EDGE}", rule_judge_edge_cases),
    ("4. one valid python block, nothing outside it", rule_one_code_block),
    ("5. definitions only", rule_definitions_only),
    ("6. standard library only", rule_standard_library_only),
    ("7. the tests call a name the answer defines", rule_tests_call_the_answer),
    ("8. functions only, no class", rule_functions_only),
    (f"9. at most {MAX_CODE_LINES} code lines, {MAX_PROBLEM_CHARS:,} problem characters", rule_size),
    ("10. every test is a plain assert", rule_plain_tests),
    ("11. no line starts with User: or Assistant:", rule_no_role_marker),
    ("12. not every test expects None", rule_tests_check_a_value),
]


def apply_rules(table, n_rules):
    """Apply the first n_rules rules in order. Returns the rows that pass, and the rows left after each rule."""
    keep = pd.Series(True, index=table.index)
    steps = [("all rows", len(table))]
    for name, rule in RULES[:n_rules]:
        keep &= rule(table)
        steps.append((name, int(keep.sum())))
    return table[keep], steps


def drop_repeated_problems(pool):
    """Keep one row per problem text: the one with the smallest stable_fraction(id, "repeat").
    Run this AFTER the rules. Before them, a copy that fails a rule could knock out a copy that passes."""
    random_number = pd.Series(stable_fractions(pool["id"], "repeat"), index=pool.index)
    first_of_each_problem = random_number.sort_values(kind="stable").index
    kept = pool.loc[first_of_each_problem].drop_duplicates("problem_key", keep="first")
    return kept.sort_index()


def cap_rows_per_name(pool, limit):
    """Among the rows that test the same function name, keep the `limit` rows with the smallest
    stable_fraction(id, "cap"). Without a cap, the 100 commonest names are a third of the pool.
    It compares identical names only: is_palindrome and check_palindrome count as different."""
    random_number = pd.Series(stable_fractions(pool["id"], "cap"), index=pool.index)
    rank_within_name = random_number.groupby(pool["tested_name"]).rank(method="first")   # 1 = smallest of its name
    return pool[(rank_within_name <= limit) | (pool["tested_name"] == "")]


def describe_mix(rows):
    """How many rows there are of each domain and of each generation algorithm."""
    return {"rows": len(rows),
            "domain": count_values(rows["domain"]),
            "generation_algorithm": count_values(rows["generation_algorithm"])}


def count_values(column):
    """How often each value occurs in a column, as a dictionary sorted by value."""
    return {str(value): int(count) for value, count in column.value_counts().sort_index().items()}


def choose_pool(table, recipe):
    """Part B in one call. Returns the pool, the rows left after each step, and the mix before and after the cap."""
    pool, steps = apply_rules(table, recipe.n_rules)
    if recipe.one_row_per_problem:
        pool = drop_repeated_problems(pool)
        steps.append(("one row per problem text", len(pool)))
    mix_before_cap = describe_mix(pool)
    if recipe.max_rows_per_name is not None:
        pool = cap_rows_per_name(pool, recipe.max_rows_per_name)
        rows = "row" if recipe.max_rows_per_name == 1 else "rows"
        steps.append((f"at most {recipe.max_rows_per_name} {rows} per tested name", len(pool)))
    return pool, steps, {"before_the_cap": mix_before_cap, "after_the_cap": describe_mix(pool)}


# ====================================================================================================
# PART C. Sample: held-out names, length groups, a fixed random order
# ====================================================================================================

def find_held_out_names(table):
    """The function names that are set aside: about 2% of them, chosen by a hash of the name.

    The split is by name and not by row. With a split by row, `factorial` would sit on both sides and a
    held-out loss would flatter the model. The set is the same for every recipe.
    """
    names = table["tested_name"].unique()
    return {name for name in names if name and stable_fraction(name, "heldout") < HELD_OUT_SHARE}


def length_group(code_lines):
    """The length group of every answer in a column of code-line counts: "short", "medium" or "long"."""
    groups = np.where(code_lines <= MOST_LINES_SHORT, "short",
                      np.where(code_lines <= MOST_LINES_MEDIUM, "medium", "long"))
    return pd.Series(groups, index=code_lines.index)


def planned_group_sizes(size, recipe):
    """How many rows a file of `size` examples takes from each sampling group.
    With equal length groups: a third from each, for example 66, 68 and 66 for 200. Otherwise one group, "all"."""
    if not recipe.equal_length_groups:
        return {"all": size}
    equal_share = size // len(LENGTH_GROUPS)
    sizes = {group: equal_share for group in LENGTH_GROUPS}
    sizes["medium"] += size - equal_share * len(LENGTH_GROUPS)   # the one or two rows left over
    return sizes


def pick_candidates(pool, recipe, largest_size, draw=1):
    """The rows that may enter a file, in the order in which files take them.

    Inside each sampling group the rows are ordered by a random number, stable_fraction(id, "sample"). A file
    takes the first rows of each group, so the 200-example file is inside the 2,000-example file, and so on.
    A few more rows than the largest file needs are returned (SPARE_CANDIDATES), because Parts D and E drop some.

    `draw` says which random numbers to use. Draw 1 is the standard sample. Draws 2, 3, ... are other samples
    of the same pool: training on two draws shows how much a result moves when only the sample changes.
    Two draws are independent of each other, so they can have a few rows in common.
    """
    salt = "sample" if draw == 1 else f"sample, draw {draw}"
    random_number = pd.Series(stable_fractions(pool["id"], salt), index=pool.index)
    group_of_row = length_group(pool["code_lines"])
    candidates = []
    for group, rows_needed in planned_group_sizes(largest_size, recipe).items():
        numbers_of_group = random_number if group == "all" else random_number[group_of_row == group]
        if len(numbers_of_group) < rows_needed:
            sys.exit(f"Sampling group '{group}' has {len(numbers_of_group):,} rows; {rows_needed:,} are needed.")
        first_rows = numbers_of_group.nsmallest(math.ceil(rows_needed * (1 + SPARE_CANDIDATES)))
        candidates.append(pool.loc[first_rows.index].assign(sampling_group=group))
    candidates = pd.concat(candidates)
    candidates["length_group"] = length_group(candidates["code_lines"])   # recorded for every recipe
    return candidates


def take_planned_rows(examples, size, recipe):
    """The content of one file: the first rows of each sampling group that survived Parts D and E."""
    usable = examples[examples["drop_reason"] == ""]
    parts = []
    for group, rows_needed in planned_group_sizes(size, recipe).items():
        rows_of_group = usable[usable["sampling_group"] == group].head(rows_needed)
        if len(rows_of_group) < rows_needed:
            sys.exit(f"Only {len(rows_of_group):,} usable rows in sampling group '{group}'; {rows_needed:,} are "
                     f"needed. Raise SPARE_CANDIDATES.")
        parts.append(rows_of_group)
    return pd.concat(parts)


# ====================================================================================================
# PART D. Text: fetch the chosen rows, build the messages, count the tokens
# ====================================================================================================

def fetch_texts(candidates, data_dir):
    """Read the problem, the answer and the tests of the chosen rows from the parquet files."""
    parts = []
    for file_number, rows in candidates.groupby("file"):
        path = glob.glob(os.path.join(data_dir, f"train-{file_number:05d}-of-*.parquet"))[0]
        texts = pq.read_table(path, columns=["id", "input", "output", "unit_tests"]).take(rows["row"].to_numpy())
        texts = texts.to_pydict()
        if texts["id"] != list(rows["id"]):
            sys.exit(f"{path}: the rows read are not the rows chosen. Run again with --rescan.")
        parts.append(rows.assign(problem=texts["input"], answer=texts["output"], unit_tests=texts["unit_tests"]))
    return pd.concat(parts).loc[candidates.index]   # back in the candidates' order


def shows_tests(row_id, name_in_problem):
    """Does this row's prompt show some of its tests?

    Always when the problem text does not contain the function's name: nothing else in the prompt would fix
    the name, and the answer's choice of name would be arbitrary. Otherwise for SHARE_WITH_TESTS of the rows.
    MBPP always shows its tests; other benchmarks may not, so both kinds of prompt are in the data.
    """
    if not name_in_problem:
        return True
    return stable_fraction(row_id, "prompt") < SHARE_WITH_TESTS


def build_messages(problem, code, tests, show_tests):
    """The two chat messages of one training example.

    Nothing from MBPP goes in here: not a problem, not a test, and not the worked examples of the evaluation
    prompt (PROJECT.md, rule 2). There is no system message, because the MBPP evaluation sends none, and no
    <think> text, because the evaluation removes it before grading.
    """
    question = problem.strip()
    if show_tests:
        shown_tests = "\n".join(test.strip() for test in tests[:TESTS_SHOWN])
        question += f"\n\n{TESTS_SENTENCE}\n```python\n{shown_tests}\n```"
    answer = "```python\n" + code.strip("\n").rstrip() + "\n```"   # the same wrapper around every answer
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


class TokenCounter:
    """Counts the tokens of an example exactly as training will see it: same tokenizer, same chat format."""

    def __init__(self):
        # Imported here and not at the top of the file, so that the scan's worker processes do not load them.
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self.renderer = renderers.get_renderer(RENDERER_NAME, get_tokenizer(BASE_MODEL))
        self.train_on = renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES

    def count(self, messages):
        """Return (tokens of the whole example, tokens of the answer). The loss is computed on the answer's
        tokens, which are the ones with a weight above zero."""
        model_input, weights = self.renderer.build_supervised_example(messages, train_on_what=self.train_on)
        return model_input.length, sum(1 for weight in weights.tolist() if weight > 0)


def build_examples(rows, counter):
    """Turn chosen rows (with their texts) into examples: messages, prompt variant, token counts.
    An example that cannot be used gets a `drop_reason`; it stays in the table so that it can be counted."""
    examples = []
    for row in rows.to_dict("records"):
        code = extract_code(row["answer"] or "")[0]
        tests = [test for test in read_json(row["unit_tests"], []) if isinstance(test, str)]
        show_tests = bool(tests) and shows_tests(row["id"], row["name_in_problem"])
        messages = build_messages(row["problem"] or "", code, tests, show_tests)
        n_tokens, n_answer_tokens = counter.count(messages)
        if row["n_blocks"] == 0:
            drop_reason = "the answer has no code block"
        elif n_tokens > MAX_TOKENS:
            drop_reason = f"longer than {MAX_TOKENS} tokens"
        else:
            drop_reason = ""
        examples.append({**row, "tests": tests, "messages": messages,
                         "prompt_variant": "with_tests" if show_tests else "plain",
                         "n_tokens": n_tokens, "n_answer_tokens": n_answer_tokens, "drop_reason": drop_reason})
    return pd.DataFrame(examples)


# ====================================================================================================
# PART E. MBPP near-duplicates: used only to REMOVE rows
# ====================================================================================================
# Three rules for this part:
#   1. MBPP only removes rows. Closeness to MBPP never chooses, ranks, weights or orders what stays.
#   2. Nothing from MBPP is written to a training file.
#   3. It runs on every file that is written. Run it again on any later, combined file.

def load_mbpp_reference():
    """Every MBPP problem, from both configurations and all of their splits: a label, the sentence, the tests.

    The graded problems are the split "test" of "sanitized", and the three worked examples of the evaluation
    prompt come from the split "prompt" of "full". Taking every split is the widest reading of "MBPP".
    """
    from datasets import load_dataset   # imported here for the same reason as in TokenCounter

    reference = []
    for configuration, text_field in (("full", "text"), ("sanitized", "prompt")):
        for split_name, split in load_dataset(MBPP_DATASET, configuration).items():
            for problem in split:
                tests = list(problem["test_list"]) + list(problem.get("challenge_test_list") or [])
                reference.append({"label": f"{configuration}/{split_name}/{problem['task_id']}",
                                  "text": problem[text_field], "tests": tests})
    return reference


def test_pairs(test):
    """The (arguments, expected value) pairs that a test checks, as normalised text without the function's name.

    `assert f([1, 2], 'a')==3` and `assert  g( [1,2], "a" ) == 3` both give ("[1, 2], 'a'", "3").
    When both sides are calls, as in `assert f(3) == set([1, 2])`, the left one is taken as the tested call.
    A test of another shape (assert f(x), assert not f(x), math.isclose(...)) gives no pair.
    """
    try:
        tree = ast.parse(test.strip())
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    pairs = []
    for statement in tree.body:
        if not (isinstance(statement, ast.Assert) and isinstance(statement.test, ast.Compare)):
            continue
        comparison = statement.test
        if len(comparison.ops) != 1 or not isinstance(comparison.ops[0], ast.Eq):
            continue
        left, right = comparison.left, comparison.comparators[0]
        if isinstance(left, ast.Call):
            call, expected = left, right
        elif isinstance(right, ast.Call):
            call, expected = right, left
        else:
            continue
        arguments = [ast.unparse(argument) for argument in call.args]
        arguments += [f"{keyword.arg}={ast.unparse(keyword.value)}" for keyword in call.keywords]
        pairs.append((", ".join(arguments), ast.unparse(expected)))   # unparse removes spacing and quote style
    return pairs


def is_small_value(value):
    """True for a value that unrelated tests have in common by chance: None, True, False, a number from -9 to 9,
    a text of at most one character, or an empty list, tuple, set or dictionary."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return abs(value) <= LARGEST_SMALL_NUMBER
    if isinstance(value, (str, bytes)):
        return len(value) <= 1
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0
    return False


def is_specific(pair):
    """Does it say anything that a training row and an MBPP problem have this test case in common?

    Not when every value in it is small, as in f(2) == 1 or f('') == 0: functions that have nothing to do
    with each other share such cases by chance. Measured on the 10,001 candidates of the strict recipe
    (2026-12-06): 233 share two or more cases with one MBPP problem when every case counts, and 52 when the
    small cases are left out.
    """
    arguments, expected = pair
    try:
        call = ast.parse(f"f({arguments})", mode="eval").body   # the arguments again, as syntax
        values = [ast.literal_eval(argument) for argument in call.args]
        values += [ast.literal_eval(keyword.value) for keyword in call.keywords]
        values.append(ast.literal_eval(expected))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return True   # a value that is not written out (a call, a variable): specific enough
    return not all(is_small_value(value) for value in values)


def index_test_pairs(reference):
    """A dictionary from each specific (arguments, expected value) pair to the MBPP problems whose tests
    contain it. A pair made only of small values is left out (see is_specific)."""
    index = {}
    for problem in reference:
        for test in problem["tests"]:
            for pair in test_pairs(test):
                if is_specific(pair):
                    index.setdefault(pair, set()).add(problem["label"])
    return index


def most_shared_tests(tests, pair_index):
    """The MBPP problem that shares the most test pairs with a row's tests: (label, number of shared pairs).
    Only specific pairs are in the index, so a case like f(2) == 1 is never counted."""
    row_pairs = {pair for test in tests for pair in test_pairs(test)}
    shared = Counter(label for pair in row_pairs for label in pair_index.get(pair, ()))
    if not shared:
        return "", 0
    return max(sorted(shared.items()), key=lambda item: item[1])   # sorted first, so that ties break the same way


WORD = re.compile(r"[a-z0-9]+")
STOP_WORDS = {"a", "an", "the", "of", "to", "in", "on", "for", "from", "by", "with", "and", "or", "is", "are", "be",
              "it", "its", "that", "this", "which", "as", "at", "if", "not", "write", "function", "python",
              "program", "given", "find", "check", "whether", "return", "returns", "your", "task", "should"}


def content_words(text):
    """The set of a text's words, in lower case, without the words that say nothing about the task."""
    return {word for word in WORD.findall(text.lower()) if word not in STOP_WORDS}


def short_text(problem, tested_name):
    """A short version of a training problem: its first paragraph (the statement, before any samples), plus the
    words of the function's name. MBPP problems are one sentence long. A whole OpenCodeInstruct problem, with
    its samples and constraints, would contain the words of far too many of them."""
    first_paragraph = problem.strip().split("\n\n", 1)[0]
    return first_paragraph + " " + tested_name.replace("_", " ")


def closest_mbpp_text(row_words, reference_words):
    """The MBPP sentence closest to a row: (label, similarity, number of words in that sentence).

    The similarity is the share of the MBPP sentence's words that the row's short text also has. Between two
    sentences with the same similarity, the one with more words wins: matching five words says more than two.
    """
    best_label, best_similarity, best_words = "", 0.0, 0
    for label, words in reference_words:
        similarity = len(words & row_words) / len(words) if words else 0.0
        if similarity > 0 and (similarity, len(words)) > (best_similarity, best_words):
            best_label, best_similarity, best_words = label, similarity, len(words)
    return best_label, best_similarity, best_words


def mark_near_duplicates(examples, reference):
    """Compare every example with every MBPP problem and give the ones that resemble one a `drop_reason`."""
    pair_index = index_test_pairs(reference)
    reference_words = [(problem["label"], content_words(problem["text"])) for problem in reference]
    examples = examples.copy()
    comparisons = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # ast.parse warns about odd escape sequences in tests
        for example in examples.to_dict("records"):
            tests_label, n_shared = most_shared_tests(example["tests"], pair_index)
            row_words = content_words(short_text(example["problem"], example["tested_name"]))
            text_label, similarity, n_words = closest_mbpp_text(row_words, reference_words)
            if n_shared >= MIN_SHARED_TESTS:
                reason = f"MBPP: shares {n_shared} test cases with {tests_label}"
            elif MIN_TEXT_SIMILARITY is not None and similarity >= MIN_TEXT_SIMILARITY:
                reason = f"MBPP: text similarity {similarity:.2f} with {text_label}"
            else:
                reason = ""
            comparisons.append({"mbpp_shared_tests": n_shared, "mbpp_shared_with": tests_label,
                                "mbpp_text_similarity": similarity, "mbpp_closest_text": text_label,
                                "mbpp_text_words": n_words, "mbpp_reason": reason})
    for column in comparisons[0]:
        examples[column] = [comparison[column] for comparison in comparisons]
    not_dropped_yet = examples["drop_reason"] == ""
    examples.loc[not_dropped_yet, "drop_reason"] = examples.loc[not_dropped_yet, "mbpp_reason"]
    return examples


def write_closest_pairs(examples, reference, path, n_pairs=50):
    """For a reader, not for training: training rows next to the MBPP problem that they resemble.

    Part 1 lists every row that shares enough test cases with one MBPP problem to be dropped. Read it to judge
    whether MIN_SHARED_TESTS and LARGEST_SMALL_NUMBER remove the right rows. Part 2 lists the pairs with the
    highest text similarity. Read it to decide where MIN_TEXT_SIMILARITY should sit. The file quotes MBPP, so
    it goes to the cache folder, which git ignores, and never next to the training files."""
    mbpp_text = {problem["label"]: problem["text"] for problem in reference}
    sharing_tests = examples[examples["mbpp_shared_tests"] >= MIN_SHARED_TESTS]
    closest = examples.sort_values(["mbpp_text_similarity", "mbpp_text_words"], ascending=False, kind="stable")
    closest = closest.head(n_pairs)
    with open(path, "w", encoding="utf-8") as file:
        file.write("FOR REVIEW ONLY. This file quotes MBPP problems. Never use it as training data.\n\n")
        file.write(f"PART 1. The {len(sharing_tests)} rows that share {MIN_SHARED_TESTS} or more test cases "
                   f"with one MBPP problem\n\n")
        for example in sharing_tests.to_dict("records"):
            file.write(f"shares {example['mbpp_shared_tests']} test cases   training row {example['id']}\n")
            file.write(f"   row:  {short_text(example['problem'], example['tested_name'])}\n")
            file.write(f"   MBPP: {example['mbpp_shared_with']}: {mbpp_text.get(example['mbpp_shared_with'], '')}\n\n")
        file.write(f"PART 2. The {len(closest)} pairs with the highest text similarity\n\n")
        for example in closest.to_dict("records"):
            file.write(f"similarity {example['mbpp_text_similarity']:.2f}   training row {example['id']}\n")
            file.write(f"   row:  {short_text(example['problem'], example['tested_name'])}\n")
            file.write(f"   MBPP: {example['mbpp_closest_text']}: {mbpp_text.get(example['mbpp_closest_text'], '')}\n\n")


# ====================================================================================================
# PART F. Write: the .jsonl files and the manifest
# ====================================================================================================

def write_jsonl(examples, path, with_tests=False):
    """One JSON object per line. `messages` is what a training script reads (the Tinker cookbook reads the same
    layout); the other fields describe the row. The lines are in a fixed random order, by a hash of the id.
    with_tests=True adds the row's unit tests, so that answers to held-out problems can be run against them."""
    order = pd.Series(stable_fractions(examples["id"], "order"), index=examples.index).sort_values(kind="stable")
    with open(path, "w", encoding="utf-8") as file:
        for example in examples.loc[order.index].to_dict("records"):
            line = {
                "id": example["id"],
                "source": DATASET_NAME,
                "messages": example["messages"],
                "n_tokens": int(example["n_tokens"]),
                "n_answer_tokens": int(example["n_answer_tokens"]),
                "domain": example["domain"],
                "generation_algorithm": example["generation_algorithm"],
                "tested_name": example["tested_name"],
                "length_group": example["length_group"],
                "prompt_variant": example["prompt_variant"],
            }
            if with_tests:
                line["tests"] = example["tests"]
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


def describe_examples(examples):
    """The counts that the report needs about one written file."""
    tokens = int(examples["n_tokens"].sum())
    return {**describe_mix(examples),
            "length_group": count_values(examples["length_group"]),
            "prompt_variant": count_values(examples["prompt_variant"]),
            "tokens": tokens,
            "answer_tokens": int(examples["n_answer_tokens"].sum()),
            "median_tokens_per_example": int(examples["n_tokens"].median()),
            "longest_example_in_tokens": int(examples["n_tokens"].max()),
            "estimated_dollars_for_one_pass": round(tokens * TRAIN_PRICE_PER_MILLION_TOKENS / 1_000_000, 2)}


def describe_dropped(examples):
    """What Parts D and E removed from the candidates: counts by kind, and the list of MBPP removals."""
    dropped = examples[examples["drop_reason"] != ""]
    kinds = dropped["drop_reason"].map(lambda reason: "resembles an MBPP problem" if reason.startswith("MBPP") else reason)
    mbpp_rows = dropped[dropped["drop_reason"].str.startswith("MBPP")]
    return {"candidates_examined": len(examples),
            "dropped": count_values(kinds),
            "dropped_as_mbpp_near_duplicates": [{"id": row["id"], "reason": row["drop_reason"]}
                                                for row in mbpp_rows.to_dict("records")]}


def settings_for_manifest():
    return {"SEED": SEED, "BASE_MODEL": BASE_MODEL, "RENDERER_NAME": RENDERER_NAME,
            "MIN_JUDGE_REQUIREMENT": MIN_JUDGE_REQUIREMENT, "MIN_JUDGE_LOGIC": MIN_JUDGE_LOGIC,
            "MIN_JUDGE_EDGE": MIN_JUDGE_EDGE, "MAX_CODE_LINES": MAX_CODE_LINES,
            "MAX_PROBLEM_CHARS": MAX_PROBLEM_CHARS, "MAX_ROWS_PER_NAME": MAX_ROWS_PER_NAME,
            "HELD_OUT_SHARE": HELD_OUT_SHARE, "MOST_LINES_SHORT": MOST_LINES_SHORT,
            "MOST_LINES_MEDIUM": MOST_LINES_MEDIUM, "SUBSET_SIZES": list(SUBSET_SIZES),
            "HELD_OUT_SIZE": HELD_OUT_SIZE, "SPARE_CANDIDATES": SPARE_CANDIDATES,
            "SHARE_WITH_TESTS": SHARE_WITH_TESTS, "TESTS_SHOWN": TESTS_SHOWN, "TESTS_SENTENCE": TESTS_SENTENCE,
            "MAX_TOKENS": MAX_TOKENS, "MBPP_DATASET": MBPP_DATASET, "MIN_SHARED_TESTS": MIN_SHARED_TESTS,
            "LARGEST_SMALL_NUMBER": LARGEST_SMALL_NUMBER, "MIN_TEXT_SIMILARITY": MIN_TEXT_SIMILARITY,
            "TRAIN_PRICE_PER_MILLION_TOKENS": TRAIN_PRICE_PER_MILLION_TOKENS}


def print_steps(title, steps):
    print(f"\n{title}")
    for name, rows_left in steps:
        print(f"   {name:<58} {rows_left:>10,}")


def print_mix(title, mix):
    shares = [f"{name} {100 * count / max(mix['rows'], 1):.1f}%"
              for kind in ("generation_algorithm", "domain") for name, count in mix[kind].items()]
    print(f"   {title:<24} {mix['rows']:>9,} rows: " + ", ".join(shares))


def read_arguments():
    parser = argparse.ArgumentParser(description="Prepare training files from nvidia/OpenCodeInstruct.")
    parser.add_argument("data_dir", help="the folder that holds train-*.parquet")
    parser.add_argument("--recipe", choices=list(RECIPES), default="strict", help="which rows to choose")
    parser.add_argument("--draw", type=int, default=1,
                        help="which random sample of the recipe's pool to write: 2, 3, ... are other samples, for repeat runs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--count-only", action="store_true", help="print the counts of Parts A to C and stop")
    parser.add_argument("--files", type=int, default=None,
                        help="read only the first N files: a quick check, to use with --count-only")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="processes for the scan")
    parser.add_argument("--rescan", action="store_true", help="scan again even if a saved table exists")
    args = parser.parse_args()
    if args.draw < 1:
        parser.error("--draw must be 1 or more")
    return args


def main():
    args = read_arguments()
    recipe, strict = RECIPES[args.recipe], RECIPES["strict"]
    # The name of the folder that the files go to: "strict" for the standard sample, "strict_draw2" for draw 2.
    sample_name = args.recipe if args.draw == 1 else f"{args.recipe}_draw{args.draw}"
    cache_dir = make_cache_folder(args.output_dir)
    # A quick check on a few files writes to its own folder, so that it cannot overwrite the real files.
    output_dir = args.output_dir / f"first_{args.files}_files" if args.files else args.output_dir

    # Part A
    table = build_table(args.data_dir, cache_dir, args.files, args.workers, args.rescan)

    # Part B. The held-out file is always drawn from the strict pool, whatever the recipe.
    pool, steps, mix = choose_pool(table, recipe)
    strict_pool = pool if recipe is strict else choose_pool(table, strict)[0]
    print_steps(f"Recipe '{args.recipe}': {recipe.description}", steps)
    print_mix("mix before the cap:", mix["before_the_cap"])
    print_mix("mix after the cap:", mix["after_the_cap"])

    # Part C. Held-out names leave every training pool, and so does any row with a held-out problem's text.
    held_out_names = find_held_out_names(table)
    held_out_pool = strict_pool[strict_pool["tested_name"].isin(held_out_names)]
    in_training = ~pool["tested_name"].isin(held_out_names) & ~pool["problem_key"].isin(held_out_pool["problem_key"])
    train_pool = pool[in_training]
    held_out_counts = {"function_names_in_the_table": len(held_out_names),
                       "function_names_in_the_strict_pool": int(held_out_pool["tested_name"].nunique()),
                       "rows_in_the_strict_pool": len(held_out_pool),
                       "rows_taken_out_of_this_recipes_pool": len(pool) - len(train_pool)}
    print(f"\nHeld out: {len(held_out_names):,} of the table's function names. In the strict pool they have "
          f"{len(held_out_pool):,} rows under {held_out_counts['function_names_in_the_strict_pool']:,} names.")
    print(f"Training pool: {len(train_pool):,} rows")
    print(f"   by length group: {count_values(length_group(train_pool['code_lines']))}")
    if args.count_only:
        return

    # The held-out file is always draw 1 of the strict pool: one file for every recipe and every draw.
    train_candidates = pick_candidates(train_pool, recipe, max(SUBSET_SIZES), args.draw)
    held_out_candidates = pick_candidates(held_out_pool, strict, HELD_OUT_SIZE)

    # Part D
    print(f"\nBuilding {len(train_candidates) + len(held_out_candidates):,} candidate examples (draw {args.draw}) ...")
    counter = TokenCounter()
    train_examples = build_examples(fetch_texts(train_candidates, args.data_dir), counter)
    held_out_examples = build_examples(fetch_texts(held_out_candidates, args.data_dir), counter)

    # Part E
    print("Comparing them with MBPP ...")
    reference = load_mbpp_reference()
    train_examples = mark_near_duplicates(train_examples, reference)
    held_out_examples = mark_near_duplicates(held_out_examples, reference)
    review_path = cache_dir / f"mbpp_closest_pairs_{sample_name}.txt"
    write_closest_pairs(train_examples, reference, review_path)
    print(f"   rows next to the MBPP problem they resemble, for you to read: {review_path}")

    # Part F
    recipe_dir = output_dir / sample_name
    recipe_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for size in SUBSET_SIZES:
        chosen = take_planned_rows(train_examples, size, recipe)
        write_jsonl(chosen, recipe_dir / f"train_{size}.jsonl")
        files[f"train_{size}.jsonl"] = describe_examples(chosen)
    held_out = take_planned_rows(held_out_examples, HELD_OUT_SIZE, strict)
    write_jsonl(held_out, output_dir / f"held_out_{HELD_OUT_SIZE}.jsonl", with_tests=True)
    files[f"../held_out_{HELD_OUT_SIZE}.jsonl"] = describe_examples(held_out)

    manifest = {
        "written_on": str(date.today()),
        "script": "data_preparation/prepare_opencodeinstruct.py",
        "dataset": DATASET_NAME,
        "split": "train",
        "files_scanned": int(table["file"].nunique()),
        "rows_scanned": len(table),
        "recipe": {"name": args.recipe, **asdict(recipe)},
        "draw": args.draw,
        "settings": settings_for_manifest(),
        "steps": [{"step": name, "rows_left": rows_left} for name, rows_left in steps],
        "mix": mix,
        "held_out": held_out_counts,
        "training_pool_rows": len(train_pool),
        "training_candidates": describe_dropped(train_examples),
        "held_out_candidates": describe_dropped(held_out_examples),
        "mbpp_reference_problems": len(reference),
        "files": files,
    }
    with open(recipe_dir / "manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    print(f"\nWritten to {recipe_dir}:")
    for name, summary in files.items():
        print(f"   {name:<24} {summary['rows']:>6,} examples, {summary['tokens']:>10,} tokens, "
              f"about ${summary['estimated_dollars_for_one_pass']:.2f} for one pass")
    print("   manifest.json")


if __name__ == "__main__":
    main()

"""
Merge the team's three training sets into one file for a single SFT run.

TENTATIVE: a proposal for the team to discuss, not a decision. The shares, the sizes and the run are open.

The three parts, one per task of the project:

    code          this repository's OpenCodeInstruct file, data/opencodeinstruct/strict/train_8000.jsonl
    math          openai/gsm8k, configuration "main", split "train", converted with Eva's function (below)
    instruction   Monet's processed rows of allenai/tulu-3-sft-mixture, given with --instruction_file

Written to data/merged_sft/ (or --output_dir):

    train_mix.jsonl       one example per line, {"part", "id", "messages"}, the parts shuffled together
    held_out_mix.jsonl    a few examples of every part that are not in train_mix.jsonl, for the held-out loss
    manifest.json         every count behind the two files

How it works, in five steps:
    1. Read     the rows of every part; a row must be one user message and one assistant message
    2. Screen   drop a row that contains the text of an IFEval, MATH-500 or MBPP problem
    3. Split    set a few rows of every part aside as held out
    4. Mix      drop repeated prompts, take the asked number of rows of every part, shuffle all together
    5. Write    the two .jsonl files and the manifest

Usage, from the repository root with the virtual environment active:
    python merged_sft_proposal/merge_sft_data.py --instruction_file path/to/the_instruction_file.jsonl
    python merged_sft_proposal/merge_sft_data.py --instruction_file FILE --n_math 2000
    python merged_sft_proposal/merge_sft_data.py --parts code math         # without the instruction part

    # then: what a run on the mix would cost (this sends nothing to Tinker and spends nothing)
    python -m evaluation.train_and_publish --train_file data/merged_sft/train_mix.jsonl \
        --eval_file data/merged_sft/held_out_mix.jsonl --eval_limit 300 \
        --batch_size 32 --lr 2.4e-4 --lr_schedule linear --dry_run

The first run downloads one file of GSM8K (its training split, 2.3 MB) and, unless they are cached already,
the three benchmarks. Nothing here needs a Tinker key, and nothing here spends Tinker credits.

Course rules that this script is built around (PROJECT.md):
    1. Train only on a dataset's training split. Of GSM8K, only the file of the training split is downloaded.
    2. Never use an IFEval, MATH-500 or MBPP example in training. Step 2 reads the benchmarks only to REMOVE
       rows, and it prints counts only. It finds copies. A reworded problem passes it, so every part still
       has to arrive checked by whoever prepared it.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-09. The GSM8K conversion is Eva's,
copied from her branch of the team repository.
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------

SEED = 575                         # every random choice is a hash of this seed, a label and a row's id
PARTS = ("code", "math", "instruction")
HELD_OUT_PER_PART = 100            # examples of every part that are set aside for the held-out loss

GSM8K_DATASET = "openai/gsm8k"
GSM8K_TRAIN_FILE = "main/train-00000-of-00001.parquet"    # configuration "main", split "train"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"   # the dataset's version on 2026-12-09
GSM8K_TRAIN_ROWS = 7473            # the size of the training split; any other number stops the script

# The project's benchmarks: (dataset, configuration, the column with a problem's text). Every split of each
# is read, which is the widest reading of "an IFEval, MATH-500 or MBPP example".
BENCHMARKS = (
    ("google/IFEval", None, "prompt"),
    ("HuggingFaceH4/MATH-500", None, "problem"),
    ("google-research-datasets/mbpp", "sanitized", "prompt"),
    ("google-research-datasets/mbpp", "full", "text"),
)

REPOSITORY = Path(__file__).resolve().parent.parent
DEFAULT_CODE_FILE = REPOSITORY / "data" / "opencodeinstruct" / "strict" / "train_8000.jsonl"
DEFAULT_CODE_HELD_OUT_FILE = REPOSITORY / "data" / "opencodeinstruct" / "held_out_500.jsonl"
DEFAULT_OUTPUT_DIR = REPOSITORY / "data" / "merged_sft"


# ---------------------------------------------------------------------------------------------------------
# Step 1. Read
# ---------------------------------------------------------------------------------------------------------

def read_jsonl(path):
    """The JSON objects of a .jsonl file, one per line. Empty lines are skipped."""
    records = []
    with open(path, encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, line {line_number}: not valid JSON ({error.msg})") from None
    return records


def check_messages(messages, where):
    """Stop unless the messages are one user message followed by one assistant message, both with text.
    All three parts were prepared in this layout."""
    try:
        roles = [message["role"] for message in messages]
        texts = [message["content"] for message in messages]
    except (TypeError, KeyError):
        raise ValueError(f"{where}: every message needs a role and a content") from None
    if roles != ["user", "assistant"]:
        raise ValueError(f"{where}: expected one user message and one assistant message, found {roles}")
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError(f"{where}: a message has no text")


def to_rows(part, records, source):
    """The records of one part in the layout of the mix: {"part", "id", "messages"}, and nothing else.
    A record without an id gets its place in the source as id. Stops at a record whose messages are not as
    expected, and at an id that comes twice."""
    rows, ids = [], set()
    for position, record in enumerate(records):
        where = f"{source}, record {position + 1}"
        if not isinstance(record, dict):
            raise ValueError(f"{where}: not a JSON object")
        check_messages(record.get("messages"), where)
        row_id = str(record["id"]) if record.get("id") is not None else f"{part}-{position}"
        if row_id in ids:
            raise ValueError(f"{where}: the id {row_id!r} comes twice")
        ids.add(row_id)
        messages = [{"role": message["role"], "content": message["content"]} for message in record["messages"]]
        rows.append({"part": part, "id": row_id, "messages": messages})
    return rows


def gsm8k_to_messages(example):
    """One GSM8K example as a user message and an assistant message.

    This is Eva's conversion (to_convo_gsm8k in evaluation/train_and_publish.py on her branch of the team
    repository), unchanged. GSM8K writes its calculations with notes in double angle brackets and ends an
    answer with "#### 72". The notes are removed, and the end becomes a last line "ANSWER: 72", which is
    the line that the project's math scorer reads.
    """
    work, final = example["answer"].split("####")
    work = re.sub(r"<<.*?>>", "", work).strip()
    return [{"role": "user", "content": example["question"]},
            {"role": "assistant", "content": f"{work}\nANSWER: {final.strip()}"}]


def load_gsm8k_train():
    """The training split of GSM8K, as records with an id and messages.

    Only the file of the training split is downloaded, at a fixed version of the dataset, so a row of the
    test split cannot get into the mix.
    """
    import pandas as pd                           # imported here so that the unit tests need neither
    from huggingface_hub import hf_hub_download   # the libraries nor a download

    path = hf_hub_download(repo_id=GSM8K_DATASET, repo_type="dataset", filename=GSM8K_TRAIN_FILE,
                           revision=GSM8K_REVISION)
    examples = pd.read_parquet(path).to_dict("records")
    if len(examples) != GSM8K_TRAIN_ROWS:
        sys.exit(f"GSM8K's training split has {GSM8K_TRAIN_ROWS} rows, but this file has {len(examples)}.")
    return [{"id": f"gsm8k-train-{position}", "messages": gsm8k_to_messages(example)}
            for position, example in enumerate(examples)]


# ---------------------------------------------------------------------------------------------------------
# Step 2. Screen against the benchmarks
# ---------------------------------------------------------------------------------------------------------

def normalize(text):
    """A text in lower case, with every run of white space as one space. A copy then still matches when its
    capitals or its line breaks differ."""
    return " ".join(text.lower().split())


def load_benchmark_texts():
    """The text of every problem of the three benchmarks, normalized. Used only to remove rows: nothing of
    it is printed, and nothing of it is written to a file."""
    from datasets import load_dataset   # imported here for the same reason as in load_gsm8k_train

    texts = set()
    for name, configuration, column in BENCHMARKS:
        for split in load_dataset(name, configuration).values():
            texts.update(normalize(text) for text in split[column])
    texts.discard("")                   # an empty text would be found in every row
    return texts


def contains_benchmark_text(row, benchmark_texts):
    """True if the row's prompt or its answer contains the text of a benchmark problem."""
    row_text = normalize(row["messages"][0]["content"] + "\n" + row["messages"][1]["content"])
    return any(text in row_text for text in benchmark_texts)


# ---------------------------------------------------------------------------------------------------------
# Steps 3 and 4. Split and mix
# ---------------------------------------------------------------------------------------------------------

def stable_number(label, row):
    """A number computed from the seed, a label and the row's part and id. It is the same on every run and
    on every machine. The label names the decision, so that the order of one decision says nothing about
    the order of another."""
    digest = hashlib.sha256(f"{SEED}|{label}|{row['part']}|{row['id']}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def in_fixed_order(rows, label):
    """The rows in a random order that never changes: sorted by their stable numbers. The order depends
    only on the seed, the label and the ids, not on the order in which the rows came in."""
    return sorted(rows, key=lambda row: (stable_number(label, row), row["part"], row["id"]))


def drop_seen_prompts(rows, seen):
    """Keep a row only if its prompt is new: not in `seen`, and not the prompt of an earlier row. The prompts
    of the rows that are kept are added to `seen`. Returns the rows that are kept."""
    kept = []
    for row in rows:
        prompt = normalize(row["messages"][0]["content"])
        if prompt not in seen:
            seen.add(prompt)
            kept.append(row)
    return kept


def take(rows, n, part):
    """The first n rows, or all of them when n is None. Stops when the part has fewer than n."""
    if n is None:
        return rows
    if n > len(rows):
        raise ValueError(f"--n_{part} {n}: the {part} part has only {len(rows)} rows to train on")
    return rows[:n]


def build_mix(parts, given_held_out, n_wanted, n_held_out, benchmark_texts):
    """Steps 2 to 4 for rows that are already read.

    parts            {part: its rows}, for the parts that go into the mix
    given_held_out   {part: rows that are held out already}; a part without them gives up n_held_out of its own
    n_wanted         {part: the number of rows to train on}; a part that is not named gives all it has
    n_held_out       held-out rows per part
    benchmark_texts  the normalized problem texts of the benchmarks

    Returns the rows to train on, the held-out rows, and the counts of every part.
    """
    counts, held_out, candidates = {}, {}, {}

    for part in PARTS:
        if part not in parts:
            continue
        clean = [row for row in parts[part] if not contains_benchmark_text(row, benchmark_texts)]
        counts[part] = {"rows_read": len(parts[part]), "dropped_benchmark_text": len(parts[part]) - len(clean)}
        ordered = in_fixed_order(clean, "split")
        if part in given_held_out:
            # these rows were held out when the part was made, so the part keeps all of its own rows
            held_out[part], candidates[part] = given_held_out[part][:n_held_out], ordered
            counts[part]["held_out_rows_come_from"] = "a file of their own"
        else:
            held_out[part], candidates[part] = ordered[:n_held_out], ordered[n_held_out:]
            counts[part]["held_out_rows_come_from"] = "the rows read"

    # A prompt may come once. The held-out rows go first, so that a training row with the prompt of a
    # held-out row is the one that goes.
    seen = set()
    for part in held_out:
        held_out[part] = drop_seen_prompts(held_out[part], seen)
        counts[part]["rows_held_out"] = len(held_out[part])

    train = []
    for part in candidates:
        new = drop_seen_prompts(candidates[part], seen)
        chosen = take(new, n_wanted.get(part), part)
        counts[part]["dropped_repeated_prompt"] = len(candidates[part]) - len(new)
        counts[part]["rows_available"] = len(new)
        counts[part]["rows_in_train_mix"] = len(chosen)
        train.extend(chosen)

    all_held_out = [row for part in held_out for row in held_out[part]]
    return in_fixed_order(train, "mix"), in_fixed_order(all_held_out, "held-out mix"), counts


# ---------------------------------------------------------------------------------------------------------
# Step 5. Write
# ---------------------------------------------------------------------------------------------------------

def write_jsonl(rows, path):
    """One JSON object per line. A training script reads the list under "messages"."""
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_of(path):
    """A file's SHA-256. The training script notes the first 16 characters of it in the record of a run."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def print_counts(counts):
    """The counts of every part as a small table. The manifest has the same numbers under longer names."""
    columns = [("rows_read", "read"), ("dropped_benchmark_text", "benchmark text"), ("rows_held_out", "held out"),
               ("dropped_repeated_prompt", "repeated prompt"), ("rows_available", "available"),
               ("rows_in_train_mix", "in train_mix")]
    print(f"\n{'part':<12}" + "".join(f"{header:>17}" for key, header in columns))
    for part, numbers in counts.items():
        print(f"{part:<12}" + "".join(f"{numbers[key]:>17,}" for key, header in columns))


# ---------------------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------------------

def read_arguments():
    parser = argparse.ArgumentParser(description="Merge the code, math and instruction sets into one training file")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS),
                        help="The parts that go into the mix (default: all three)")
    parser.add_argument("--code_file", default=str(DEFAULT_CODE_FILE), help="The code part: a .jsonl file")
    parser.add_argument("--code_held_out_file", default=str(DEFAULT_CODE_HELD_OUT_FILE),
                        help="Held-out code examples: the file that prepare_opencodeinstruct.py set aside")
    parser.add_argument("--instruction_file", default=None,
                        help="The instruction part: a .jsonl file with a list of messages in every line")
    for part in PARTS:
        parser.add_argument(f"--n_{part}", type=int, default=None,
                            help=f"Rows of the {part} part to train on (default: all it has)")
    parser.add_argument("--held_out_per_part", type=int, default=HELD_OUT_PER_PART,
                        help=f"Rows of every part to set aside (default {HELD_OUT_PER_PART})")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR), help="Where the files are written")
    args = parser.parse_args()

    if "instruction" in args.parts and args.instruction_file is None:
        parser.error("the instruction part needs --instruction_file. "
                     "To build the mix without it: --parts code math")
    asked = [getattr(args, f"n_{part}") for part in PARTS]
    if args.held_out_per_part < 0 or any(n is not None and n < 1 for n in asked):
        parser.error("--held_out_per_part must be 0 or more, and --n_code, --n_math, --n_instruction 1 or more")
    return args


def main():
    args = read_arguments()

    # Step 1. Read
    parts, given_held_out, sources = {}, {}, {}
    if "code" in args.parts:
        parts["code"] = to_rows("code", read_jsonl(args.code_file), args.code_file)
        given_held_out["code"] = to_rows("code", read_jsonl(args.code_held_out_file), args.code_held_out_file)
        sources["code"] = {"file": args.code_file, "sha256": sha256_of(args.code_file),
                           "held_out_file": args.code_held_out_file,
                           "held_out_sha256": sha256_of(args.code_held_out_file)}
    if "math" in args.parts:
        print(f"Loading the training split of {GSM8K_DATASET}...")
        parts["math"] = to_rows("math", load_gsm8k_train(), GSM8K_DATASET)
        sources["math"] = {"dataset": GSM8K_DATASET, "file": GSM8K_TRAIN_FILE, "revision": GSM8K_REVISION,
                           "split": "train"}
    if "instruction" in args.parts:
        parts["instruction"] = to_rows("instruction", read_jsonl(args.instruction_file), args.instruction_file)
        sources["instruction"] = {"file": args.instruction_file, "sha256": sha256_of(args.instruction_file)}

    # Steps 2 to 4. Screen, split, mix
    print("Loading the benchmarks, to remove rows that contain one of their problems...")
    benchmark_texts = load_benchmark_texts()
    n_wanted = {part: getattr(args, f"n_{part}") for part in PARTS if getattr(args, f"n_{part}") is not None}
    try:
        train, held_out, counts = build_mix(parts, given_held_out, n_wanted, args.held_out_per_part, benchmark_texts)
    except ValueError as error:
        sys.exit(str(error))
    print_counts(counts)

    # Step 5. Write
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in (("train_mix.jsonl", train), ("held_out_mix.jsonl", held_out)):
        write_jsonl(rows, output_dir / name)
        files[name] = {"rows": len(rows), "sha256": sha256_of(output_dir / name)}
    manifest = {
        "written_on": date.today().isoformat(),
        "script": "merged_sft_proposal/merge_sft_data.py",
        "status": "tentative: a proposal for the team, not a decision",
        "seed": SEED,
        "parts": {part: {**sources[part], **counts[part]} for part in counts},
        "benchmark_screen": {"benchmarks": [f"{name} ({configuration or 'default'}), column {column}"
                                            for name, configuration, column in BENCHMARKS],
                             "problem_texts_compared": len(benchmark_texts)},
        "files": files,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print(f"\nWrote {len(train):,} examples to {output_dir / 'train_mix.jsonl'}")
    print(f"Wrote {len(held_out):,} held-out examples to {output_dir / 'held_out_mix.jsonl'}")
    print(f"Wrote the counts to {output_dir / 'manifest.json'}")
    if set(args.parts) != set(PARTS):
        print(f"\nNOTE: this mix has only the parts {', '.join(counts)}. It is not the mix of all three.")


if __name__ == "__main__":
    main()

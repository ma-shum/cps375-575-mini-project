#!/usr/bin/env python3
"""Create decontaminated train/validation splits of Tulu 3 SFT.

This script *requires* the exact MBPP and MATH-500 evaluation files used by
your course.  It filters the original Tulu mixture against those files, rather
than trusting a decontaminated third-party copy with a potentially different
benchmark revision.

Example
-------
python prepare_tulu_decontaminated.py \
  --mbpp-eval evaluation/data/mbpp.jsonl \
  --math500-eval evaluation/data/math500.jsonl \
  --output-dir data/tulu_clean \
  --seed 375

The outputs are JSONL files compatible with chat SFT pipelines:
  train.jsonl, validation.jsonl, excluded_overlap.jsonl, summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def normalise(text: str) -> str:
    """Normalise text only for matching; preserve originals in written data."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"[a-z0-9_]+", text))


def ngrams(text: str, n: int) -> set[str]:
    tokens = normalise(text).split()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def read_records(path: Path) -> Iterable[dict[str, Any]]:
    """Read either JSONL, a JSON list, or a JSON object containing records."""
    with path.open(encoding="utf-8") as handle:
        first = handle.read(1)
        handle.seek(0)
        if first == "[":
            data = json.load(handle)
            if not isinstance(data, list):
                raise ValueError(f"{path} is not a JSON list")
            yield from data
        else:
            # JSONL records nearly always occupy one line; detecting this from
            # the first line avoids reading a multi-gigabyte local Tulu export.
            first_line = handle.readline()
            try:
                first_record = json.loads(first_line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Expected JSONL or a JSON list in {path}") from error
            next_line = next((line for line in handle if line.strip()), None)
            if next_line is not None:
                yield first_record
                try:
                    yield json.loads(next_line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on {path}:2") from error
                for line_number, line in enumerate(handle, 3):
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"Invalid JSON on {path}:{line_number}") from error
                return
            for key in ("data", "records", "examples"):
                if isinstance(first_record.get(key), list):
                    yield from first_record[key]
                    return
            yield first_record


def benchmark_prompt(record: dict[str, Any]) -> str:
    """Extract known prompt fields from common MBPP/MATH-500 exports."""
    for key in ("problem", "prompt", "text", "question", "input"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(f"Cannot find a prompt field in benchmark record: {record.keys()}")


def user_text(example: dict[str, Any]) -> str:
    messages = example.get("messages")
    if not isinstance(messages, list):
        return ""
    turns = [
        turn.get("content", "")
        for turn in messages
        if isinstance(turn, dict)
        and turn.get("role") in {"user", "system"}
        and isinstance(turn.get("content"), str)
    ]
    return "\n".join(turns)


def stable_bucket(example_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{example_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10_000


def source_iterator(local_tulu: Path | None) -> Iterable[dict[str, Any]]:
    if local_tulu:
        yield from read_records(local_tulu)
        return
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit("Install datasets first: pip install datasets") from error
    # Streaming avoids holding the 939k-row source dataset in memory.
    yield from load_dataset(
        "allenai/tulu-3-sft-mixture", split="train", streaming=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mbpp-eval", type=Path, required=True)
    parser.add_argument("--math500-eval", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tulu-jsonl", type=Path,
                        help="Optional local Tulu JSONL; otherwise stream from Hugging Face.")
    parser.add_argument("--train-fraction", type=float, default=0.90)
    parser.add_argument("--ngram-size", type=int, default=13)
    parser.add_argument("--seed", type=int, default=375)
    parser.add_argument("--max-examples", type=int,
                        help="Optional deterministic cap after filtering; useful for pilot runs.")
    args = parser.parse_args()

    if not 0 < args.train_fraction < 1:
        parser.error("--train-fraction must be between 0 and 1")
    if args.ngram_size < 2:
        parser.error("--ngram-size must be at least 2")
    for path in (args.mbpp_eval, args.math500_eval):
        if not path.is_file():
            parser.error(f"Evaluation file does not exist: {path}")

    benchmark_texts: list[tuple[str, str]] = []
    for benchmark_name, path in (("mbpp", args.mbpp_eval), ("math500", args.math500_eval)):
        for index, record in enumerate(read_records(path)):
            benchmark_texts.append((f"{benchmark_name}:{index}", benchmark_prompt(record)))

    exact_benchmarks = {normalise(text) for _, text in benchmark_texts}
    benchmark_ngrams: set[str] = set()
    for _, text in benchmark_texts:
        benchmark_ngrams.update(ngrams(text, args.ngram_size))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": args.output_dir / "train.jsonl",
        "validation": args.output_dir / "validation.jsonl",
        "excluded": args.output_dir / "excluded_overlap.jsonl",
    }
    counters: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    seen_prompts: set[str] = set()
    kept = 0
    train_cutoff = round(args.train_fraction * 10_000)

    with (paths["train"].open("w", encoding="utf-8") as train_file,
          paths["validation"].open("w", encoding="utf-8") as validation_file,
          paths["excluded"].open("w", encoding="utf-8") as excluded_file):
        for row_number, example in enumerate(source_iterator(args.tulu_jsonl)):
            counters["input_examples"] += 1
            prompt = user_text(example)
            prompt_normalised = normalise(prompt)
            example_id = str(example.get("id", f"row-{row_number}"))
            source = str(example.get("source", "unknown"))

            if not prompt_normalised:
                counters["excluded_malformed"] += 1
                continue
            if prompt_normalised in seen_prompts:
                counters["excluded_duplicate_prompt"] += 1
                continue
            seen_prompts.add(prompt_normalised)

            matched = (
                prompt_normalised in exact_benchmarks
                or bool(ngrams(prompt, args.ngram_size) & benchmark_ngrams)
            )
            if matched:
                counters["excluded_benchmark_overlap"] += 1
                excluded_file.write(json.dumps({
                    "id": example_id,
                    "source": source,
                    "reason": "exact_or_13gram_benchmark_prompt_overlap",
                }) + "\n")
                continue

            if args.max_examples is not None and kept >= args.max_examples:
                break
            record = {
                "id": example_id,
                "source": source,
                "task": "instruction",
                "messages": example["messages"],
            }
            destination = "train" if stable_bucket(example_id, args.seed) < train_cutoff else "validation"
            (train_file if destination == "train" else validation_file).write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            counters[f"{destination}_examples"] += 1
            source_counts[source] += 1
            kept += 1

    summary = {
        "source_dataset": "allenai/tulu-3-sft-mixture",
        "benchmark_files": {"mbpp": str(args.mbpp_eval), "math500": str(args.math500_eval)},
        "method": {
            "exact_normalised_prompt_match": True,
            "ngram_size": args.ngram_size,
            "ngram_rule": "remove any example with one or more matching benchmark prompt n-grams",
            "duplicate_rule": "retain first normalised user/system prompt only",
            "split": "SHA-256 hash of seed and example ID",
            "seed": args.seed,
            "train_fraction": args.train_fraction,
        },
        "counts": dict(counters),
        "kept_by_source": dict(sorted(source_counts.items())),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

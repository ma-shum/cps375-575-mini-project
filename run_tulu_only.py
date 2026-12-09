#!/usr/bin/env python3
"""Prepare and evaluate a Tulu-only supervised fine-tuning run.

In the course environment, install its requirements and datasets==4.8.5.
Run this from the directory containing evaluation/. Use the same renderer,
rank, batch size, and learning rate as the team's code-only experiment.

python run_tulu_only.py prepare-general --renderer role_colon
python run_tulu_only.py train --directory data/tulu_general --rank RANK --batch-size BATCH --learning-rate LR
python run_tulu_only.py evaluate --directory data/tulu_general

The original Persona IF experiment is also available:
python run_tulu_only.py prepare --renderer role_colon
python run_tulu_only.py train --rank RANK --batch-size BATCH --learning-rate LR
python run_tulu_only.py evaluate

The prepare command writes team-format JSONL, split IDs, exclusion counts and
file hashes. It uses the public benchmark releases only as exclusion lists.
Optional --ifeval-file, --math500-file and --mbpp-file arguments accept course
JSONL exports for the 541, 500 and 257 evaluation prompts, respectively.
All public MBPP splits are also loaded as exclusion references.
The train command is optional if the team uses its existing trainer directly
on train.jsonl. For such runs use evaluate --checkpoint tinker://... .
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

MODEL = "Qwen/Qwen3.5-9B-Base"
SOURCE = "allenai/tulu-3-sft-personas-instruction-following"
MIXTURE = "allenai/tulu-3-sft-mixture"
# Train, validation, internal test. All rows come from the mixture's train split.
GENERAL_QUOTAS = {
    "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980": (3600, 450, 450),
    "ai2-adapt-dev/no_robots_converted": (2800, 350, 350),
    "ai2-adapt-dev/flan_v2_converted": (1600, 200, 200),
}
SPLIT_NAMES = ("train", "validation", "test")
MBPP = "google-research-datasets/mbpp"
BENCHMARKS = {
    "ifeval": ("google/IFEval", None, "train", 541),
    "math500": ("HuggingFaceH4/MATH-500", None, "test", 500),
    "mbpp": (MBPP, "sanitized", "test", 257),
}
# The course scores sanitized/test but excludes MBPP examples from training.
OTHER_MBPP_SPLITS = {
    "full": {"train": 374, "validation": 90, "test": 500, "prompt": 10},
    "sanitized": {"train": 120, "validation": 43, "prompt": 7},
}
FENCE = re.compile(r"^\s*(?:`{3,}|~{3,})", re.MULTILINE)
ASKS_FOR_CODE = re.compile(
    r"\b(?:code snippets?|source code|sample code|pseudocode|code blocks?|"
    r"(?:write|implement|generate|provide|include|show)\b[^.\n]{0,80}"
    r"\b(?:function|script|code|program|implementation))\b", re.I)
TECH_TASK = re.compile(
    r"\b(?:write|implement|debug|refactor|compile|execute)\b[^.\n]{0,70}\b"
    r"(?:python|javascript|typescript|sql|program|algorithm|function|code)\b|"
    r"\b(?:solve|simplify|evaluate|calculate|factorize|integrate|differentiate)\b"
    r"[^.\n]{0,70}(?:\d\s*[-+*/=^]|\bequation\b|\bpolynomial\b|\bintegral\b|\bderivative\b)|"
    r"\\(?:boxed|frac|sqrt)\b|\bdef\s+\w+\s*\(",
    re.I)


def words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


class BenchmarkIndex:
    """Match full short prompts and contiguous 13-word spans in either turn."""

    def __init__(self):
        self.spans = defaultdict(dict)
        self.prompt_grams = defaultdict(list)
        self.prompt_sizes = {}

    def add(self, tokens, name, is_prompt=False):
        size = min(13, len(tokens))
        if size == 0:
            raise ValueError(f"Empty benchmark record in {name}")
        for i in range(len(tokens) - size + 1):
            self.spans[size].setdefault(tuple(tokens[i:i + size]), name)
        if is_prompt and len(tokens) >= 6:
            grams = set(zip(tokens, tokens[1:], tokens[2:]))
            self.prompt_sizes[name] = len(grams)
            for gram in grams:
                self.prompt_grams[gram].append(name)

    def match(self, text):
        tokens = words(text)
        for size, index in self.spans.items():
            for i in range(len(tokens) - size + 1):
                hit = index.get(tuple(tokens[i:i + size]))
                if hit:
                    return hit
        # Containment catches light edits and prompts embedded in longer text.
        if self.prompt_sizes:
            grams = set(zip(tokens, tokens[1:], tokens[2:]))
            hits = Counter(name for gram in grams for name in self.prompt_grams.get(gram, ()))
            for name, shared in hits.items():
                if shared >= 4 and shared >= 0.75 * self.prompt_sizes[name]:
                    return name
        return None


def at_revision(repo, config, split, revision=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    sha = revision or HfApi().dataset_info(repo).sha
    ds = load_dataset(repo, config, split=split, revision=sha)
    return ds, {"dataset": repo, "revision": sha, "config": config, "split": split}


def references(args, near_matches=False):
    index = BenchmarkIndex()
    provenance = {}
    datasets = dict(BENCHMARKS)
    for config, splits in OTHER_MBPP_SPLITS.items():
        for split, count in splits.items():
            datasets[f"mbpp_{config}_{split}"] = (MBPP, config, split, count)
    if args.mbpp_file:
        # A local course export can use different wording from the official file.
        datasets["mbpp_sanitized_test"] = BENCHMARKS["mbpp"]
    revisions = {}
    for name, (repo, config, split, count) in datasets.items():
        path = getattr(args, name + "_file", None)
        if path:
            rows = list(jsonl(path))
            provenance[name] = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        else:
            rows, provenance[name] = at_revision(repo, config, split, revisions.get(repo))
            revisions[repo] = provenance[name]["revision"]
        if len(rows) != count:
            raise ValueError(f"{name}: expected {count} reference items, got {len(rows)}")
        for i, row in enumerate(rows):
            ref = f"{name}:{i}"
            prompt = next((row[k] for k in ("problem", "prompt", "text", "question", "input")
                           if isinstance(row.get(k), str) and row[k].strip()), "")
            index.add(words(prompt), ref, is_prompt=near_matches)
            # Longer reference solutions are additional exclusion signals.
            # A bare numeric answer or a short Python idiom is uninformative.
            for key in ("solution", "code"):
                tokens = words(row.get(key) or "")
                if len(tokens) >= 13:
                    index.add(tokens, ref)
        provenance[name]["items"] = len(rows)
    return index, provenance


def collect(rows, index, token_length, seed, cap):
    counts = Counter()
    splits = {"train": [], "validation": [], "test": []}
    seen = set()
    exclusions = []
    for row in rows:
        counts["input"] += 1
        messages = row["messages"]
        if (len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]
                or any(not isinstance(m.get("content"), str) or not m["content"].strip()
                       for m in messages)):
            counts["invalid_pair"] += 1
            continue
        prompt, answer = (m["content"] for m in messages)
        key = digest(" ".join(words(prompt)))
        hit = index.match(prompt) or index.match(answer)
        if hit:
            counts["reference_overlap"] += 1
            exclusions.append({"id": row["id"], "reference": hit})
            continue
        if FENCE.search(answer) and not ASKS_FOR_CODE.search(prompt):
            counts["unrequested_fence_heuristic"] += 1
            continue
        length = token_length(messages)
        if length > 1024:
            counts["over_1024"] += 1
            continue
        if key in seen:
            counts["duplicate_prompt"] += 1
            continue
        seen.add(key)
        bucket = int(digest(f"{seed}:split:{key}")[:16], 16) % 10
        split = "train" if bucket < 8 else ("validation" if bucket == 8 else "test")
        splits[split].append((digest(f"{seed}:order:{key}"), row["id"], length,
                              {"messages": [{"role": m["role"], "content": m["content"]}
                                            for m in messages]}))
    for entries in splits.values():
        entries.sort(key=lambda x: x[0])
    if len(splits["train"]) < cap:
        raise ValueError(f"Only {len(splits['train'])} eligible training rows for target {cap}")
    counts["eligible_train_beyond_cap"] = len(splits["train"]) - cap
    splits["train"] = splits["train"][:cap]
    return splits, counts, exclusions


def prepare(args):
    from transformers import AutoTokenizer
    from tinker_cookbook.renderers import get_renderer
    if args.directory.exists():
        raise SystemExit(f"Choose a new output directory. {args.directory} already exists.")
    if args.examples < 1:
        raise SystemExit("--examples must be positive")
    index, refs = references(args)
    rows, source = at_revision(SOURCE, None, "train")
    renderer = get_renderer(args.renderer, AutoTokenizer.from_pretrained(MODEL))
    def token_length(messages):
        model_input, _ = renderer.build_supervised_example(messages)
        return model_input.length
    splits, counts, exclusions = collect(rows, index, token_length, args.seed, args.examples)
    args.directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.directory.parent) as tmp:
        out = Path(tmp) / "complete"
        out.mkdir()
        details = {}
        with (out / "split_ids.jsonl").open("w", encoding="utf-8") as ids:
            for name, entries in splits.items():
                path = out / f"{name}.jsonl"
                with path.open("w", encoding="utf-8") as data:
                    for _, row_id, length, record in entries:
                        data.write(json.dumps(record, ensure_ascii=False) + "\n")
                        ids.write(json.dumps({"id": row_id, "split": name, "tokens": length}) + "\n")
                details[name] = {"examples": len(entries), "rendered_tokens": sum(x[2] for x in entries),
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with (out / "excluded_overlap.jsonl").open("w", encoding="utf-8") as log:
            for entry in exclusions:
                log.write(json.dumps(entry) + "\n")
        summary = {"source": source, "references": refs, "renderer": args.renderer, "model": MODEL,
                   "seed": args.seed, "max_rendered_tokens": 1024, "counts": dict(counts),
                   "splits": details, "scope": "Lexical overlap filter. Paraphrases may remain."}
        dump(out / "summary.json", summary)
        out.rename(args.directory)
    print(json.dumps(details, indent=2))


def general_rows():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    revision = HfApi().dataset_info(MIXTURE).sha
    rows = load_dataset(MIXTURE, "default", split="train", revision=revision,
                        streaming=True, columns=["id", "source", "messages"],
                        filters=[("source", "in", list(GENERAL_QUOTAS))])
    return rows, {"dataset": MIXTURE, "revision": revision, "config": "default", "split": "train"}


def general_splits(rows, index, token_length, seed, quotas=GENERAL_QUOTAS):
    """Rank all in-scope rows before sampling, since mixture rows occur in source blocks."""
    pools = {source: [] for source in quotas}
    counts = {source: Counter() for source in quotas}
    exclusions = []
    for row in rows:
        source = row["source"]
        if source not in pools:
            continue
        count = counts[source]
        count["input"] += 1
        pair = row["messages"]
        if (not isinstance(pair, list) or len(pair) != 2
                or [m.get("role") for m in pair] != ["user", "assistant"]
                or any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in pair)):
            count["invalid_pair"] += 1
            continue
        prompt, answer = (m["content"] for m in pair)
        normalized = " ".join(words(prompt))
        if not normalized or FENCE.search(answer) or ASKS_FOR_CODE.search(prompt) or TECH_TASK.search(prompt):
            count["topic_or_format_filter"] += 1
            continue
        key = digest(normalized)
        order = digest(f"{seed}:{key}:{row['id']}")
        pools[source].append((order, str(row["id"]), key, prompt, answer))

    selected = {split: [] for split in SPLIT_NAMES}
    seen_prompts, seen_ids = set(), set()
    for source, pool in pools.items():
        pool.sort()
        count = counts[source]
        total = sum(quotas[source])
        accepted = []
        for _, row_id, key, prompt, answer in pool:
            if len(accepted) == total:
                break
            count["screened_from_ranked_pool"] += 1
            if key in seen_prompts or row_id in seen_ids:
                count["duplicate"] += 1
                continue
            hit = index.match(prompt) or index.match(answer)
            if hit:
                exclusions.append({"source": source, "id": row_id, "overlap_with": hit})
                count["overlap"] += 1
                continue
            messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
            length = token_length(messages)
            if length > 1024:
                count["over_1024"] += 1
                continue
            seen_prompts.add(key)
            seen_ids.add(row_id)
            accepted.append((digest(f"{seed}:split:{key}"), row_id, source, length, messages))
        if len(accepted) != total:
            raise ValueError(f"{source} yielded {len(accepted)} rows for a quota of {total}. Counts: {count}")
        accepted.sort()
        offset = 0
        for split, needed in zip(SPLIT_NAMES, quotas[source]):
            selected[split].extend(accepted[offset:offset + needed])
            offset += needed

    for entries in selected.values():
        entries.sort(key=lambda e: digest(f"{seed}:shuffle:{e[1]}"))
    return selected, counts, exclusions


def verify_general(path, index, quotas):
    """Re-read the three written JSONLs and independently check split membership and leakage."""
    seen = set()
    audit = {}
    for split_no, split in enumerate(SPLIT_NAMES):
        rows = list(jsonl(path / f"{split}.jsonl"))
        ids = [e for e in jsonl(path / "split_ids.jsonl") if e["split"] == split]
        expected = {s: q[split_no] for s, q in quotas.items()}
        if len(rows) != len(ids) or dict(Counter(e["source"] for e in ids)) != expected:
            raise ValueError(f"Source quota or manifest mismatch in {split}")
        for row, entry in zip(rows, ids):
            messages = row["messages"]
            if [m["role"] for m in messages] != ["user", "assistant"]:
                raise ValueError(f"Invalid messages in {split}")
            key = digest(" ".join(words(messages[0]["content"])))
            if key != entry["prompt_hash"] or key in seen or not 0 < entry["tokens"] <= 1024:
                raise ValueError(f"Invalid length, duplicate, or mismatched manifest in {split}")
            if any(index.match(m["content"]) for m in messages):
                raise ValueError(f"Benchmark overlap found when verifying {split}")
            seen.add(key)
        audit[split] = {"examples": len(rows), "by_source": expected, "detected_benchmark_matches": 0,
                        "rendered_tokens": sum(e["tokens"] for e in ids),
                        "sha256": hashlib.sha256((path / f"{split}.jsonl").read_bytes()).hexdigest()}
    return audit


def prepare_general(args):
    from transformers import AutoTokenizer
    from tinker_cookbook.renderers import get_renderer
    if args.directory.exists():
        raise SystemExit(f"Choose a new output directory. {args.directory} already exists.")
    index, refs = references(args, near_matches=True)
    rows, provenance = general_rows()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    renderer = get_renderer(args.renderer, tokenizer)
    def token_length(messages):
        model_input, _ = renderer.build_supervised_example(messages)
        return model_input.length
    chosen, counts, exclusions = general_splits(rows, index, token_length, args.seed)
    args.directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.directory.parent) as tmp:
        out = Path(tmp) / "complete"
        out.mkdir()
        with (out / "split_ids.jsonl").open("w", encoding="utf-8") as ids:
            for split, entries in chosen.items():
                with (out / f"{split}.jsonl").open("w", encoding="utf-8") as target:
                    for _, row_id, source, length, messages in entries:
                        target.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                        prompt_hash = digest(" ".join(words(messages[0]["content"])))
                        ids.write(json.dumps({"id": row_id, "prompt_hash": prompt_hash, "source": source,
                                              "split": split, "tokens": length}) + "\n")
        with (out / "excluded_overlap.jsonl").open("w", encoding="utf-8") as log:
            for exclusion in exclusions:
                log.write(json.dumps(exclusion) + "\n")
        details = verify_general(out, index, GENERAL_QUOTAS)
        info = {"source": provenance, "references": refs, "model": MODEL, "renderer": args.renderer,
                "seed": args.seed, "max_rendered_tokens": 1024, "counts_by_source": counts,
                "splits": details, "index_rule": "13 normalized words, whole shorter references, "
                "or at least four shared unique word trigrams covering at least 75% of a benchmark "
                "prompt's trigrams. Both chat turns are screened. This is a lexical test."}
        dump(out / "summary.json", info)
        out.rename(args.directory)
    print(json.dumps(details, indent=2))


def train(args):
    import tinker
    from tinker_cookbook.renderers import get_renderer, TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("Configure TINKER_API_KEY in the training environment.")
    if args.rank <= 0 or args.batch_size <= 0 or not (math.isfinite(args.learning_rate) and args.learning_rate > 0):
        raise SystemExit("Rank, batch size and learning rate must be positive.")
    directory = args.directory
    manifest = json.loads((directory / "summary.json").read_text())
    config = manifest["splits"]["train"]
    path = directory / "train.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError("Training file differs from its preprocessing manifest.")
    receipt = directory / "tulu_checkpoint.json"
    if receipt.exists():
        raise SystemExit(f"Training receipt already exists at {receipt}. Use evaluate to score it.")
    rows = list(jsonl(path))
    random.Random(manifest["seed"]).shuffle(rows)
    job = tinker.ServiceClient().create_lora_training_client(base_model=MODEL, rank=args.rank)
    client = job if hasattr(job, "forward_backward") else job.result()
    renderer = get_renderer(manifest["renderer"], client.get_tokenizer())
    adam = tinker.AdamParams(learning_rate=args.learning_rate)
    for start in range(0, len(rows), args.batch_size):
        batch = [conversation_to_datum(row["messages"], renderer, max_length=1024,
                                       train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
                 for row in rows[start:start + args.batch_size]]
        client.forward_backward(batch, "cross_entropy").result()
        client.optim_step(adam).result()
        print(f"{start + len(batch)}/{len(rows)} examples", flush=True)
    name = "tulu-general-epoch1" if manifest["source"]["dataset"] == MIXTURE else "tulu-if-epoch1"
    saved = client.save_weights_for_sampler(name).result()
    dump(receipt, {"path": saved.path, "model": MODEL, "examples": len(rows), "epochs": 1,
                   "rank": args.rank, "batch_size": args.batch_size, "lr": args.learning_rate,
                   "renderer": manifest["renderer"], "train_sha256": config["sha256"]})
    print(saved.path)


def evaluate(args):
    checkpoint = args.checkpoint or json.loads(
        (args.directory / "tulu_checkpoint.json").read_text())["path"]
    if not checkpoint.startswith("tinker://") or "/sampler_weights/" not in checkpoint:
        raise SystemExit("Supply the Tulu sampler checkpoint.")
    output = args.directory / "tulu_results.json"
    if output.exists():
        raise SystemExit(f"Evaluation output already exists at {output}")
    args.directory.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "evaluation.eval_all", "--checkpoint_path", checkpoint,
                    "--base_model", MODEL, "--temperature", "0.0", "--top_p", "1.0",
                    "--output_path", str(output)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="action", required=True)
    for name, func in (("prepare", prepare), ("prepare-general", prepare_general),
                       ("train", train), ("evaluate", evaluate)):
        sub = subs.add_parser(name)
        sub.add_argument("--directory", type=Path, default=Path(
            "data/tulu_general" if name == "prepare-general" else "data/tulu_if_only"))
        sub.set_defaults(func=func)
        if name in ("prepare", "prepare-general"):
            sub.add_argument("--seed", type=int, default=375)
            if name == "prepare":
                sub.add_argument("--examples", type=int, default=8000)
            sub.add_argument("--renderer", default="role_colon", help="Use the code-only run's renderer.")
            for bench in BENCHMARKS:
                sub.add_argument(f"--{bench}-file", type=Path, help="Course reference JSONL override.")
        if name == "train":
            sub.add_argument("--rank", type=int, required=True)
            sub.add_argument("--batch-size", type=int, required=True)
            sub.add_argument("--learning-rate", type=float, required=True)
        if name == "evaluate":
            sub.add_argument("--checkpoint", help="Optional path from a team-trained Tulu run.")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

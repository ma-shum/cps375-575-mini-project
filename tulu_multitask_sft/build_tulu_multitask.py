#!/usr/bin/env python3
"""Tulu-only SFT: 16k train, 2k validation, 2k test; no benchmark training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
import tempfile

# Bundled, unchanged previous script: same benchmark checks and general filters.
import run_tulu_only as old

QUOTAS = {"general_if": 3600, "general_no_robots": 2800, "general_flan": 1600,
          "math": 8000, "code": 4000}  # total rows BEFORE the 80/10/10 split
GENERAL = dict(zip(old.GENERAL_QUOTAS, ("general_if", "general_no_robots", "general_flan")))
MATH_METHODS = re.compile(r"\b(?:induction|contradiction|casework|cases|invariant|modular|congruence|"
                          r"inequality|combinatorics|bijection|recurrence|substitution|factorization|"
                          r"quadratic|polynomial|discriminant|probability|geometry|trigonometric)\b", re.I)
CODE_METHODS = re.compile(r"\b(?:dynamic programming|memoization|backtracking|binary search|"
                          r"breadth.first|depth.first|dijkstra|topological|union.find|heap|"
                          r"two.pointer|sliding.window|divide.and.conquer|time complexity|space complexity)\b", re.I)


def bucket(source):
    if source in GENERAL:
        return GENERAL[source]
    s = source.lower()
    # Match Tulu's internal source labels, not arbitrary math/code repositories.
    if "personahub" in s and any(k in s for k in ("math", "algebra", "gsm")):
        return "math"
    if "personahub" in s and ("code" in s or "python" in s):
        return "code"
    if "codealpaca" in s or "code_alpaca" in s:
        return "code"
    if s.startswith("allenai/tulu-3-"):
        if any(k in s for k in ("personas-math", "personas-algebra")):
            return "math"
        if "personas-code" in s:
            return "code"
    # Numina TIR/tool conversations and other sources are deliberately excluded.
    return None


def boxed_values(text):
    result = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        start, depth, i = m.end(), 1, m.end()
        while i < len(text) and depth:
            if text[i] == "{": depth += 1
            elif text[i] == "}": depth -= 1
            i += 1
        if depth == 0:
            result.append((text[start:i-1].strip(), i))
    return result


def clean_math(prompt, answer):
    """Convert an explicit existing final answer; never infer a new solution."""
    if old.FENCE.search(answer) or "<tool" in answer or "<think>" in answer:
        return None
    answer = re.sub(r"<<[^<>\n]*>>", "", answer).strip()
    match = re.search(r"(?:^|\n)(?:ANSWER:|####)\s*([^\n]+)\s*$", answer)
    if match:
        final = match.group(1).strip()
        body = answer[:match.start()].rstrip()
    else:
        match = re.search(r"(?:Final Answer:\s*)?The final answer is\s+(.+?)\.\s*I hope it is correct\.?\s*$", answer, re.S)
        if match:
            final = match.group(1).strip()
            body = answer[:match.start()].rstrip()
        else:
            boxes = boxed_values(answer)
            if not boxes or len(answer[boxes[-1][1]:].strip(" .\n$\\]")) > 30:
                return None
            final = boxes[-1][0]
            body = answer  # Retain the worked solution, including its final box.
    boxes = boxed_values(final)
    if boxes and re.fullmatch(r"\$?\\boxed\{.*\}\$?", final, re.S):
        final = boxes[-1][0]
    final = final.strip().strip("$").strip()
    if not body or not final or "\n" in final or len(final) > 400 or "```" in final:
        return None
    # Avoid creating a direct conflict with an original answer-only/format request.
    if re.search(r"(?:only|just)\s+(?:the\s+)?(?:answer|number)|\\boxed|JSON|code block", prompt, re.I):
        return None
    prompt += "\n\nShow your solution. End with a final line of the form ANSWER: <final answer>, with nothing after it."
    return prompt, body + "\n\nANSWER: " + final


def clean_pair(row, category):
    pair = row.get("messages")
    if not isinstance(pair, list) or len(pair) != 2 or [m.get("role") for m in pair] != ["user", "assistant"]:
        return None
    if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in pair):
        return None
    prompt, answer = [m["content"].strip() for m in pair]
    if category.startswith("general"):
        if old.FENCE.search(answer) or old.ASKS_FOR_CODE.search(prompt) or old.TECH_TASK.search(prompt):
            return None
    elif category == "math":
        return clean_math(prompt, answer)
    elif not (old.ASKS_FOR_CODE.search(prompt) or old.TECH_TASK.search(prompt)):
        return None
    return prompt, answer


def harder(category, prompt, answer):
    # Require a method cue AND a substantive solution. Length alone is insufficient.
    pattern = MATH_METHODS if category == "math" else CODE_METHODS
    return category in ("math", "code") and len(old.words(answer)) >= 120 and bool(pattern.search(prompt + "\n" + answer))


def select(rows, index, token_length, seed, pool_factor=6, max_tokens=4096, quotas=None):
    quotas = quotas or QUOTAS
    pools, counts, observed = defaultdict(list), Counter(), Counter()
    # Bounded hash-ranked pools avoid source-order bias and multi-GB RAM usage.
    for position, row in enumerate(rows):
        source = row.get("source", "")
        observed[source] += 1
        category = bucket(source)
        if category not in quotas:
            continue
        pair = clean_pair(row, category)
        if pair is None:
            counts[category + ":pair_or_format"] += 1
            continue
        prompt, answer = pair
        hard = harder(category, prompt, answer)
        key = old.digest(" ".join(old.words(row["messages"][0]["content"])))
        rank = int(old.digest(f"{seed}:{key}:{row['id']}"), 16)
        item = {"id": str(row["id"]), "source": source, "category": category, "hard_proxy": hard,
                "key": key, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}
        heap = pools[(category, hard)]
        entry = (-rank, position, item)
        limit = quotas[category] * pool_factor
        if len(heap) < limit:
            heapq.heappush(heap, entry)
        elif entry[0] > heap[0][0]:
            heapq.heapreplace(heap, entry)
    selected, excluded = {}, []
    seen_prompt, seen_ids, seen_answer = set(), set(), set()
    # Long near-duplicate prompts are discarded before assigning any split.
    inverted, prompt_grams = defaultdict(set), []
    for category, target in quotas.items():
        categories = [(True, target // 2), (False, target - target // 2)] if category in ("math", "code") else [(False, target)]
        chosen = []
        for hard, needed in categories:
            accepted = []
            for _, _, item in sorted(pools[(category, hard)], key=lambda e: (-e[0], e[1])):
                if len(accepted) == needed:
                    break
                prompt, answer = (m["content"] for m in item["messages"])
                answer_key = old.digest(" ".join(old.words(answer))) if len(old.words(answer)) >= 40 else None
                if item["key"] in seen_prompt or item["id"] in seen_ids or (answer_key and answer_key in seen_answer):
                    counts[category + ":duplicate"] += 1
                    continue
                tokens = old.words(prompt)
                grams = set(zip(tokens, tokens[1:], tokens[2:])) if len(tokens) >= 30 else set()
                candidates = Counter(j for g in grams for j in inverted.get(g, ()))
                if any(n / len(grams | prompt_grams[j]) >= 0.85 for j, n in candidates.items()):
                    counts[category + ":near_duplicate"] += 1
                    continue
                hit = index.match(prompt) or index.match(answer)
                if hit:
                    excluded.append({"id": item["id"], "source": item["source"], "reference": hit})
                    counts[category + ":overlap"] += 1
                    continue
                length = token_length(item["messages"])
                cap = min(1024, max_tokens) if category.startswith("general") else max_tokens
                if not 0 < length <= cap:
                    counts[category + ":over_length"] += 1
                    continue
                seen_prompt.add(item["key"]); seen_ids.add(item["id"])
                if answer_key: seen_answer.add(answer_key)
                j = len(prompt_grams); prompt_grams.append(grams)
                for g in grams: inverted[g].add(j)
                accepted.append({**item, "tokens": length})
            if len(accepted) != needed:
                raise ValueError(f"Insufficient {category}, hard_proxy={hard}: {len(accepted)}/{needed}. "
                                 f"Increase --pool-factor or review filters. Counts={dict(counts)}; observed sources={dict(observed)}")
            # Exact 80/10/10 within each source/hardness stratum, no repeated rows.
            accepted.sort(key=lambda e: old.digest(f"{seed}:split:{e['key']}"))
            n = len(accepted)
            for i, item in enumerate(accepted):
                item["split"] = "train" if i < n*8//10 else "validation" if i < n*9//10 else "test"
            chosen.extend(accepted)
        selected[category] = chosen
    return selected, counts, observed, excluded


def prepare(a):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    from tinker_cookbook.renderers import get_renderer
    if a.directory.exists():
        raise ValueError("Choose a new output directory")
    index, refs = old.references(a, near_matches=True)
    revision = a.revision or HfApi().dataset_info(old.MIXTURE).sha
    tokenizer_revision = HfApi().model_info(old.MODEL).sha
    tokenizer = AutoTokenizer.from_pretrained(old.MODEL, revision=tokenizer_revision)
    renderer = get_renderer(a.renderer, tokenizer)
    rows = load_dataset(old.MIXTURE, "default", split="train", revision=revision, streaming=True)
    def length(messages):
        return renderer.build_supervised_example(messages)[0].length
    selected, counts, sources, excluded = select(rows, index, length, a.seed, a.pool_factor, a.max_tokens)
    a.directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.directory.parent) as tmp:
        out = Path(tmp) / "complete"; out.mkdir()
        records = [item for values in selected.values() for item in values]
        summary = {}
        with (out / "split_ids.jsonl").open("w") as ids:
            for split in old.SPLIT_NAMES:
                values = sorted((r for r in records if r["split"] == split), key=lambda r: old.digest(f"{a.seed}:order:{r['id']}"))
                path = out / f"{split}.jsonl"
                with path.open("w") as stream:
                    for r in values:
                        if any(index.match(m["content"]) for m in r["messages"]):
                            raise ValueError("Final overlap verification failed")
                        stream.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
                        ids.write(json.dumps({k: v for k, v in r.items() if k != "messages"}) + "\n")
                summary[split] = {"examples": len(values), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "categories": dict(Counter(r["category"] for r in values)),
                                  "sources": dict(Counter(r["source"] for r in values)),
                                  "hard_proxy": dict(Counter(r["category"] for r in values if r["hard_proxy"])),
                                  "rendered_tokens": sum(r["tokens"] for r in values)}
        if [summary[s]["examples"] for s in old.SPLIT_NAMES] != [16000, 2000, 2000]:
            raise ValueError("Split size verification failed")
        old.dump(out / "excluded_overlap.json", excluded)
        old.dump(out / "summary.json", {"dataset": old.MIXTURE, "revision": revision, "source_split": "train",
            "model": old.MODEL, "renderer": a.renderer, "tokenizer_revision": tokenizer_revision,
            "seed": a.seed, "pool_factor": a.pool_factor, "max_length": a.max_tokens,
            "general_max_length": min(1024, a.max_tokens), "splits": summary,
            "benchmark_references": refs, "rejections": dict(counts), "observed_sources": dict(sources),
            "screening": "13-word overlap plus benchmark trigram containment; both turns. Not proof of semantic decontamination.",
            "difficulty": "50% of math/code selected for method keywords plus >=120 response words; heuristic, not verified difficulty."})
        out.rename(a.directory)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("data/tulu_multitask_16k"))
    p.add_argument("--seed", type=int, default=575)
    p.add_argument("--renderer", default="role_colon")
    p.add_argument("--revision", help="Pin a Tulu commit; otherwise resolve and record current SHA")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--pool-factor", type=int, default=6)
    for name in ("ifeval", "math500", "mbpp"):
        p.add_argument(f"--{name}-file", type=Path)
    a = p.parse_args()
    if a.max_tokens < 1024 or a.pool_factor < 1:
        p.error("max-tokens must be >=1024 and pool-factor positive")
    prepare(a)


if __name__ == "__main__":
    main()

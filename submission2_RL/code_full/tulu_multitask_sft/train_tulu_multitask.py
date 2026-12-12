#!/usr/bin/env python3
"""SFT-only trainer; imports only train.jsonl and never truncates examples."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import run_tulu_only as old


def resolve(x):
    return x.result() if hasattr(x, "result") else x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("data/tulu_multitask_16k"))
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--load-state", help="Optional trainable SFT checkpoint; omit to start from Qwen base")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--publish", action="store_true")
    a = p.parse_args()
    if min(a.rank, a.batch_size, a.epochs) < 1 or not math.isfinite(a.learning_rate) or a.learning_rate <= 0:
        p.error("Rank, batch, epochs and learning rate must be positive")
    from transformers import AutoTokenizer
    from tinker_cookbook.renderers import get_renderer, TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum
    info = json.loads((a.directory / "summary.json").read_text())
    path = a.directory / "train.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["splits"]["train"]["sha256"]:
        raise ValueError("Training file hash differs from its preprocessing manifest")
    rows = list(old.jsonl(path))
    tokenizer = AutoTokenizer.from_pretrained(info["model"], revision=info["tokenizer_revision"])
    renderer = get_renderer(info["renderer"], tokenizer)
    lengths = [renderer.build_supervised_example(row["messages"])[0].length for row in rows]
    if len(rows) != info["splits"]["train"]["examples"] or any(n > info["max_length"] for n in lengths):
        raise ValueError("Example count or rendered length differs from manifest; refusing truncation")
    print(json.dumps({"examples": len(rows), "tokens_per_epoch": sum(lengths), "max_length": info["max_length"],
                      "max_observed": max(lengths), "epochs": a.epochs, "batch_size": a.batch_size}))
    if a.dry_run:
        return
    import tinker
    if not os.environ.get("TINKER_API_KEY"):
        p.error("Set TINKER_API_KEY in the terminal")
    receipt = a.directory / "sft_checkpoint.json"
    if receipt.exists():
        p.error("sft_checkpoint.json already exists; use a separate data directory for a new run")
    client = tinker.ServiceClient()
    tc = resolve(client.create_training_client_from_state(a.load_state)) if a.load_state else resolve(
        client.create_lora_training_client(base_model=info["model"], rank=a.rank))
    adam = tinker.AdamParams(learning_rate=a.learning_rate)
    started = time.time()
    record = {"model": info["model"], "renderer": info["renderer"], "from": a.load_state or info["model"],
              "rank_requested": a.rank, "batch_size": a.batch_size, "learning_rate": a.learning_rate,
              "epochs": a.epochs, "max_length": info["max_length"], "train_sha256": info["splits"]["train"]["sha256"],
              "examples_per_epoch": len(rows), "rendered_tokens_per_epoch": sum(lengths), "checkpoints": []}
    for epoch in range(a.epochs):
        shuffled = list(rows); random.Random(info["seed"] + epoch).shuffle(shuffled)
        for start in range(0, len(shuffled), a.batch_size):
            batch = [conversation_to_datum(row["messages"], renderer, max_length=info["max_length"],
                         train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
                     for row in shuffled[start:start+a.batch_size]]
            tc.forward_backward(batch, "cross_entropy").result()
            tc.optim_step(adam).result()
            print(f"epoch {epoch+1}: {min(start+a.batch_size,len(rows))}/{len(rows)}", flush=True)
        name = f"tulu-multitask-16k-epoch{epoch+1}"
        # Explicit None: retained weights, including a state usable for subsequent RL.
        state = tc.save_state(name=name, ttl_seconds=None).result().path
        sampler = tc.save_weights_for_sampler(name=name, ttl_seconds=None).result().path
        record["checkpoints"].append({"epoch": epoch+1, "state_path": state, "path": sampler, "published": False})
        record["minutes"] = (time.time() - started) / 60
        old.dump(receipt, record)
        if a.publish:
            tinker.RestClient().publish_checkpoint_from_tinker_path(sampler).result()
            record["checkpoints"][-1]["published"] = True
            old.dump(receipt, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

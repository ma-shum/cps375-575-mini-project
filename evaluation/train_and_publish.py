"""
Train a model (minimal SFT), save checkpoint, and publish it.

This is the course's starter script, adapted to train on files. The starter was a toy example: a few steps
on the eight conversations below. Its Tinker calls, its loss and its publishing step are kept. Added:

  - training and held-out examples are read from JSONL files (one JSON object per line, with "messages")
  - an example longer than --max_length tokens is left out, never cut short
  - the number of steps follows from the examples, the batch size and the epochs; every epoch is shuffled
  - a step is sent before the result of the step before it is read, so that no time is lost between steps
  - the loss on held-out examples, before and after training
  - an optional learning-rate schedule, and an optional expiry for the checkpoints of test runs
  - --dry_run shows what a run would train on and what it would cost, and sends nothing to Tinker
  - every run writes its settings, token counts and losses to evaluation/training_runs/
  - the training state is saved next to the weights for sampling, so that a later training stage (such as
    RL) can continue from this run; --no_save_state leaves it out

Without --train_file the script trains on the toy conversations, as the starter did.

AI use: the additions were written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-06, and the
saving of the training state on 2026-12-09.

Usage (from the repository root, with the virtual environment active):
    # What a run would train on and cost. Sends nothing to Tinker and spends nothing.
    python -m evaluation.train_and_publish --train_file data/opencodeinstruct/strict/train_200.jsonl --dry_run

    # A test run: a held-out loss, a checkpoint that expires after 7 days, nothing published
    python -m evaluation.train_and_publish --train_file data/opencodeinstruct/strict/train_200.jsonl \
        --eval_file data/opencodeinstruct/held_out_500.jsonl --ttl_days 7 --no_publish

    # The starter's toy example
    python -m evaluation.train_and_publish --no_publish
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import tinker
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "Qwen/Qwen3.5-9B-Base"  # the only model allowed for the graded submission

# Dollars per million tokens, for training and for the forward-only passes of a training client.
# From the "Models & Pricing" page of Tinker's documentation, read on 2026-12-06. Only the estimate uses it.
PRICE_PER_MILLION_TOKENS = 1.463

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_LOG_DIR = os.path.join(EVAL_DIR, "training_runs")

# The starter's toy data: used when no --train_file is given
DEMO_CONVERSATIONS = [
    [
        {"role": "user", "content": "What is 15 + 27?"},
        {"role": "assistant", "content": "15 + 27 = 42"},
    ],
    [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
    ],
    [
        {"role": "user", "content": "Write a Python function that returns the sum of two numbers."},
        {"role": "assistant", "content": "def add(a, b):\n    return a + b"},
    ],
    [
        {"role": "user", "content": "What is 8 * 7?"},
        {"role": "assistant", "content": "8 * 7 = 56"},
    ],
    [
        {"role": "user", "content": "Translate 'hello' to Spanish."},
        {"role": "assistant", "content": "Hola"},
    ],
    [
        {"role": "user", "content": "What is the square root of 144?"},
        {"role": "assistant", "content": "The square root of 144 is 12."},
    ],
    [
        {"role": "user", "content": "Write a Python function to check if a number is even."},
        {"role": "assistant", "content": "def is_even(n):\n    return n % 2 == 0"},
    ],
    [
        {"role": "user", "content": "List the first 5 prime numbers."},
        {"role": "assistant", "content": "The first 5 prime numbers are: 2, 3, 5, 7, 11."},
    ],
]


# ---------------------------------------------------------------------------------------------------------
# Reading the data
# ---------------------------------------------------------------------------------------------------------

def read_conversations(path, limit=None):
    """The conversations of a JSONL file: one JSON object per line, with a list of messages under "messages".
    With a limit, only the first `limit` conversations are read."""
    conversations = []
    with open(path, encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, start=1):
            if limit is not None and len(conversations) >= limit:
                break
            if not line.strip():
                continue
            messages = json.loads(line).get("messages")
            if not messages or messages[-1].get("role") != "assistant":
                raise ValueError(f"{path}, line {line_number}: no messages that end with an assistant message")
            conversations.append(messages)
    return conversations


def file_fingerprint(path):
    """The first 16 characters of a file's SHA-256, so that the log of a run says exactly which data it used."""
    if path is None:
        return None
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()[:16]


def prepare_examples(conversations, renderer, max_length):
    """Turn conversations into the examples that Tinker trains on.

    A conversation longer than max_length tokens is left out and counted. It is never cut short: the cookbook's
    helper would cut it from the end, and the end of a conversation is the end of the answer.

    Returns the examples, the number of tokens of each, and the number of conversations left out.
    """
    examples, token_counts, n_too_long = [], [], 0
    for conversation in conversations:
        datum = conversation_to_datum(
            conversation, renderer, max_length=None, train_on_what=renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )
        n_tokens = datum.model_input.length + 1  # an example's input is the conversation without its last token
        if n_tokens > max_length:
            n_too_long += 1
            continue
        examples.append(datum)
        token_counts.append(n_tokens)
    return examples, token_counts, n_too_long


def default_checkpoint_name(train_file):
    """A checkpoint name made from the training file's folder and name, in letters, digits and hyphens:
    data/opencodeinstruct/strict/train_200.jsonl gives strict-train-200."""
    if train_file is None:
        return "demo"
    path = os.path.abspath(train_file)
    folder = os.path.basename(os.path.dirname(path))
    name = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^A-Za-z0-9]+", "-", f"{folder}-{name}").strip("-")


# ---------------------------------------------------------------------------------------------------------
# The plan of a run: which examples train at which step, and at which learning rate
# ---------------------------------------------------------------------------------------------------------

def training_batches(n_examples, batch_size, num_steps, seed):
    """For each training step in turn, the positions of the examples to train on.

    An epoch goes once through all the examples, batch_size at a time; its last batch may be smaller. Every
    epoch has its own order, which depends only on the seed and on the number of the epoch.
    """
    step, epoch = 0, 0
    while step < num_steps and n_examples > 0:
        order = list(range(n_examples))
        random.Random(f"{seed}, epoch {epoch}").shuffle(order)
        for start in range(0, n_examples, batch_size):
            if step == num_steps:
                return
            yield order[start:start + batch_size]
            step += 1
        epoch += 1


def learning_rate_at(step, num_steps, base_lr, schedule):
    """The learning rate of one step. "constant": always base_lr. "linear": base_lr at the first step, then
    falling in a straight line that would reach zero after the last step."""
    if schedule == "linear":
        return base_lr * (1 - step / num_steps)
    return base_lr


def evaluation_steps(num_steps, eval_every):
    """When the held-out loss is measured, as numbers of finished steps: before the first step, after the last
    one, and with eval_every above 0 also after every eval_every steps."""
    steps = {0, num_steps}
    if eval_every > 0:
        steps.update(range(0, num_steps, eval_every))
    return sorted(steps)


# ---------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------

def mean_loss(result, examples):
    """The mean loss of some examples, from the log-probabilities that Tinker returns (the starter's formula).
    The weights of one example add up to 1, so this is the loss per answer token, averaged over the examples."""
    logprobs = np.concatenate([o["logprobs"].tolist() for o in result.loss_fn_outputs])
    weights = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in examples])
    return float(-np.dot(logprobs, weights) / max(weights.sum(), 1))


def send_step(tc, batch, learning_rate):
    """Send one training step to Tinker without waiting for it. The forward-backward pass and the optimizer
    step are sent together, as in the starter, so that Tinker runs both in the same cycle of its workers."""
    adam_params = types.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    fwd_bwd_future = tc.forward_backward(batch, loss_fn="cross_entropy")
    optim_future = tc.optim_step(adam_params)
    return fwd_bwd_future, optim_future


def read_steps(sent_steps, training_losses, num_steps, start_time, keep=0):
    """Wait for the steps that were sent, oldest first, and note the training loss of each. The newest `keep`
    of them are left for later."""
    while len(sent_steps) > keep:
        batch, (fwd_bwd_future, optim_future) = sent_steps.pop(0)
        fwd_bwd_result = fwd_bwd_future.result()
        optim_future.result()
        training_losses.append(mean_loss(fwd_bwd_result, batch))
        seconds_per_step = (time.time() - start_time) / len(training_losses)
        print(f"  Step {len(training_losses)}/{num_steps} | Loss: {training_losses[-1]:.4f} "
              f"| {seconds_per_step:.1f} s per step")


def measure_held_out_loss(tc, eval_data, step, held_out_losses):
    """Note the mean loss on the held-out examples after `step` steps. It is a forward pass only, so nothing
    is learned from these examples; Tinker bills it like training."""
    result = tc.forward(eval_data, loss_fn="cross_entropy").result()
    held_out_losses.append({"step": step, "loss": mean_loss(result, eval_data)})
    print(f"  Held-out loss after {step} steps: {held_out_losses[-1]['loss']:.4f}")


def train(tc, train_data, eval_data, num_steps, batch_size, lr, lr_schedule, seed, eval_every):
    """The training loop. Returns the training loss of every step, and the held-out losses as a list of
    {"step": number of finished steps, "loss": the loss}.

    A step is sent to Tinker before the result of the step before it is read. Tinker runs the requests of one
    training client in the order in which they were sent, so the losses are the same as without this, and no
    cycle of Tinker's workers passes unused while the script waits ("Clock Cycles & Pipelining" in Tinker's
    documentation).
    """
    training_losses, held_out_losses = [], []
    eval_points = evaluation_steps(num_steps, eval_every) if eval_data else []
    start_time = time.time()
    sent_steps = []  # the steps that were sent and whose results are not read yet: (batch, futures)

    for step, positions in enumerate(training_batches(len(train_data), batch_size, num_steps, seed)):
        if step in eval_points:
            read_steps(sent_steps, training_losses, num_steps, start_time)  # first finish the steps so far
            measure_held_out_loss(tc, eval_data, step, held_out_losses)
        batch = [train_data[i] for i in positions]
        learning_rate = learning_rate_at(step, num_steps, lr, lr_schedule)
        sent_steps.append((batch, send_step(tc, batch, learning_rate)))
        read_steps(sent_steps, training_losses, num_steps, start_time, keep=1)  # now read the step before

    read_steps(sent_steps, training_losses, num_steps, start_time)
    if eval_data:
        measure_held_out_loss(tc, eval_data, num_steps, held_out_losses)
    return training_losses, held_out_losses


def save_checkpoints(tc, name, ttl_seconds, with_state):
    """Save what was trained, under one name. Returns two paths.

    The first path is that of the weights for sampling: what the evaluation loads and what gets published.
    The second is that of the training state: what a later training stage continues from, with
    tinker.ServiceClient().create_training_client_from_state(path). Tinker's documentation shows continuing
    from a training state only. It is None with with_state=False, and when saving the state fails: by then
    the run is paid for, so its weights and its record are kept and the failure is printed.
    """
    checkpoint_path = tc.save_weights_for_sampler(name=name, ttl_seconds=ttl_seconds).result().path
    state_path = None
    if with_state:
        try:
            state_path = tc.save_state(name=name, ttl_seconds=ttl_seconds).result().path
        except Exception as error:
            print(f"  The training state could not be saved: {error}")
    return checkpoint_path, state_path


# ---------------------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------------------

def read_arguments():
    parser = argparse.ArgumentParser(description="Train, save, and publish a checkpoint")
    parser.add_argument("--train_file", type=str, default=None,
                        help="JSONL file of training examples (default: the toy conversations in this script)")
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N examples of --train_file")
    parser.add_argument("--eval_file", type=str, default=None,
                        help="JSONL file of held-out examples; their loss is measured before and after training")
    parser.add_argument("--eval_limit", type=int, default=100,
                        help="Use only the first N examples of --eval_file (default 100)")
    parser.add_argument("--eval_every", type=int, default=0,
                        help="Also measure the held-out loss after every N steps (default 0: only before and after)")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="Leave out examples longer than this many tokens (default 1024)")
    parser.add_argument("--epochs", type=int, default=1, help="Times to go through the training examples")
    parser.add_argument("--num_steps", type=int, default=None,
                        help="Number of training steps (default: all steps of --epochs; 10 for the toy data)")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--lr_schedule", choices=["constant", "linear"], default="constant",
                        help="constant (default, as in the starter), or linear: falling to zero over the run")
    parser.add_argument("--rank", type=int, default=32, help="LoRA rank")
    parser.add_argument("--seed", type=int, default=575, help="Seed of the shuffle of each epoch")
    parser.add_argument("--checkpoint_name", type=str, default=None,
                        help="Checkpoint name (default: made from the training file's name; 'demo' for the toy data)")
    parser.add_argument("--ttl_days", type=float, default=None,
                        help="Let the checkpoint expire after this many days, for test runs "
                             "(default: it never expires, which the final checkpoint needs)")
    parser.add_argument("--no_publish", action="store_true", help="Skip publishing")
    parser.add_argument("--no_save_state", action="store_true",
                        help="Skip saving the training state, which a later training stage (RL) continues from")
    parser.add_argument("--dry_run", action="store_true",
                        help="Prepare the data, print the plan and its estimated cost, and stop before Tinker")
    args = parser.parse_args()

    if min(args.batch_size, args.epochs, args.max_length) < 1 or (args.num_steps is not None and args.num_steps < 1):
        parser.error("--batch_size, --epochs, --max_length and --num_steps must be 1 or more")
    if args.ttl_days is not None and not 1 / 24 <= args.ttl_days <= 3650:
        parser.error("--ttl_days must be between 1 hour (0.042) and 10 years (3650)")
    if args.checkpoint_name is None:
        args.checkpoint_name = default_checkpoint_name(args.train_file)
    return args


def main():
    args = read_arguments()

    # Setup
    print(f"Model: {MODEL}")
    tokenizer = get_tokenizer(MODEL)
    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"Renderer: {renderer_name}")

    # Prepare training data
    print("Preparing training data...")
    if args.train_file is None:
        conversations = DEMO_CONVERSATIONS
        print("  No --train_file: using the toy conversations")
    else:
        conversations = read_conversations(args.train_file, args.limit)
    train_data, train_tokens, n_too_long = prepare_examples(conversations, renderer, args.max_length)
    print(f"  {len(train_data)} training examples prepared")
    if n_too_long:
        print(f"  {n_too_long} left out: longer than {args.max_length} tokens")
    if not train_data:
        sys.exit("No training example is left.")

    # Prepare held-out data
    eval_data, eval_tokens = [], []
    if args.eval_file is not None:
        eval_conversations = read_conversations(args.eval_file, args.eval_limit)
        training_texts = {json.dumps(conversation, sort_keys=True) for conversation in conversations}
        n_shared = sum(json.dumps(conversation, sort_keys=True) in training_texts
                       for conversation in eval_conversations)
        if n_shared:
            sys.exit(f"{n_shared} held-out examples are also training examples: {args.eval_file} is not held out.")
        eval_data, eval_tokens, n_eval_too_long = prepare_examples(eval_conversations, renderer, args.max_length)
        print(f"  {len(eval_data)} held-out examples prepared ({n_eval_too_long} left out as too long)")

    # Plan the run
    steps_per_epoch = math.ceil(len(train_data) / args.batch_size)
    if args.num_steps is not None:
        num_steps = args.num_steps
    elif args.train_file is None:
        num_steps = 10  # the starter's number of steps for the toy data
    else:
        num_steps = steps_per_epoch * args.epochs
    tokens_to_train = sum(
        train_tokens[i]
        for positions in training_batches(len(train_data), args.batch_size, num_steps, args.seed)
        for i in positions
    )
    n_evaluations = len(evaluation_steps(num_steps, args.eval_every)) if eval_data else 0
    tokens_to_evaluate = n_evaluations * sum(eval_tokens)
    estimated_cost = (tokens_to_train + tokens_to_evaluate) * PRICE_PER_MILLION_TOKENS / 1e6

    print("\nPlan")
    print(f"  Steps: {num_steps} ({num_steps / steps_per_epoch:.2f} epochs of {steps_per_epoch} steps, "
          f"batch_size={args.batch_size})")
    print(f"  Learning rate: {args.lr} ({args.lr_schedule}) | LoRA rank: {args.rank} | seed: {args.seed}")
    print(f"  Tokens to train on: {tokens_to_train:,}")
    if eval_data:
        print(f"  Held-out loss: {n_evaluations} times on {len(eval_data)} examples, {tokens_to_evaluate:,} tokens")
    print(f"  Estimated cost: ${estimated_cost:.2f} (at ${PRICE_PER_MILLION_TOKENS} per million tokens)")
    expiry = "never expires" if args.ttl_days is None else f"expires after {args.ttl_days:g} days"
    print(f"  Checkpoint: '{args.checkpoint_name}', {expiry}, {'not published' if args.no_publish else 'published'}, "
          f"{'no training state' if args.no_save_state else 'with its training state'}")
    if args.dry_run:
        print("\nDry run: nothing was sent to Tinker.")
        return

    # Create training client
    print(f"\nCreating LoRA training client (rank={args.rank})...")
    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(base_model=MODEL, rank=args.rank).result()
    print("  Training client ready")

    # Train
    print(f"\nTraining for {num_steps} steps (batch_size={args.batch_size}, lr={args.lr})...")
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    start_time = time.time()
    training_losses, held_out_losses = train(
        tc, train_data, eval_data, num_steps, args.batch_size, args.lr, args.lr_schedule, args.seed, args.eval_every
    )
    minutes = (time.time() - start_time) / 60

    # Save checkpoint
    print(f"\nSaving checkpoint '{args.checkpoint_name}'...")
    ttl_seconds = None if args.ttl_days is None else int(args.ttl_days * 24 * 3600)
    checkpoint_path, state_path = save_checkpoints(tc, args.checkpoint_name, ttl_seconds, not args.no_save_state)
    print(f"  Checkpoint saved: {checkpoint_path}")
    if state_path:
        print(f"  Training state saved: {state_path}")

    # Publish
    if not args.no_publish:
        print("\nPublishing checkpoint...")
        rest_client = tinker.RestClient()
        rest_client.publish_checkpoint_from_tinker_path(checkpoint_path).result()
        print("  Published successfully!")
    else:
        print("\nSkipping publish (--no_publish).")

    # Save checkpoint info
    info = {
        "checkpoint_path": checkpoint_path,
        "training_state_path": state_path,
        "base_model": MODEL,
        "renderer_name": renderer_name,
        "training": {
            "num_steps": num_steps,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "lora_rank": args.rank,
            "lr_schedule": args.lr_schedule,
            "epochs": round(num_steps / steps_per_epoch, 4),
            "max_length": args.max_length,
            "seed": args.seed,
        },
        "published": not args.no_publish,
        "checkpoint_name": args.checkpoint_name,
        "expires_after_days": args.ttl_days,
        "data": {
            "train_file": args.train_file,
            "train_file_sha256": file_fingerprint(args.train_file),
            "limit": args.limit,
            "examples": len(train_data),
            "left_out_too_long": n_too_long,
            "eval_file": args.eval_file,
            "eval_file_sha256": file_fingerprint(args.eval_file),
            "eval_examples": len(eval_data),
        },
        "tokens": {"trained_on": tokens_to_train, "held_out_passes": tokens_to_evaluate},
        "estimated_cost_dollars": round(estimated_cost, 2),
        "started": started,
        "minutes": round(minutes, 1),
        "held_out_losses": held_out_losses,
    }
    info_path = os.path.join(EVAL_DIR, "checkpoint_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"\nCheckpoint info saved to {info_path}")

    # Keep a log of every run: the same information, with the training loss of every step
    os.makedirs(RUN_LOG_DIR, exist_ok=True)
    log_path = os.path.join(RUN_LOG_DIR, f"{args.checkpoint_name}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(log_path, "w") as f:
        json.dump({**info, "training_losses": training_losses}, f, indent=2)
    print(f"Run log saved to {log_path}")

    print(f"\nNext: evaluate your checkpoint with")
    print(f"  python -m evaluation.eval_all --checkpoint_path \"{checkpoint_path}\" --base_model {MODEL}")
    if state_path:
        print("To train further from this run, load its training state:")
        print(f"  tinker.ServiceClient().create_training_client_from_state(\"{state_path}\")")


if __name__ == "__main__":
    main()

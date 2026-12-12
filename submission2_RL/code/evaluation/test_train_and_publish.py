"""
Unit tests for train_and_publish.py: small made-up inputs with known answers.

Run from the repository root with the virtual environment active:
    python evaluation/test_train_and_publish.py

The tests need no data, no download and no Tinker key: Tinker is replaced by a stand-in that notes the
requests it gets and the order in which their results are read. Not covered: prepare_examples, which needs
the model's tokenizer (the script's --dry_run runs it on a real file), and the step that publishes a
checkpoint, which needs Tinker.

AI use: written by Claude (Claude Code, model claude-fable-5-2) on 2026-12-06; the test of save_checkpoints
on 2026-12-09.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation import train_and_publish as tp


# ---------------------------------------------------------------------------------------------------------
# Stand-ins for Tinker
# ---------------------------------------------------------------------------------------------------------

class Numbers:
    """Stands in for Tinker's tensor type, which only has to give back its numbers."""

    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return self.values


class Example:
    """Stands in for a training example with two answer tokens. Its weights add up to 1."""

    def __init__(self, name, weights=(0.5, 0.5)):
        self.name = name
        self.loss_fn_inputs = {"weights": Numbers(weights)}


class Result:
    """Stands in for what Tinker returns for a pass: the log-probability of every answer token."""

    def __init__(self, examples, logprob):
        self.loss_fn_outputs = [{"logprobs": Numbers([logprob] * len(example.loss_fn_inputs["weights"].tolist()))}
                                for example in examples]


class Future:
    """A request that was sent. Reading its result is noted in the client's list of events."""

    def __init__(self, client, label, value=None):
        self.client, self.label, self.value = client, label, value

    def result(self):
        self.client.events.append(("read", self.label))
        return self.value


class Saved:
    """Stands in for what Tinker returns when something is saved: its path."""

    def __init__(self, path):
        self.path = path


class StandInClient:
    """Stands in for Tinker's training client. It notes every request, in the order sent.
    The loss it reports is 1.0 for the first training step, 1.1 for the second, and so on; 2.0 on held-out data."""

    def __init__(self):
        self.events = []          # ("send", "forward_backward 0"), ("read", "forward_backward 0"), ...
        self.batches = []         # the names of the examples of every training step
        self.learning_rates = []  # the learning rate of every optimizer step
        self.state_fails = False  # True: saving the training state raises an error

    def save_weights_for_sampler(self, name, ttl_seconds=None):
        self.events.append(("send", f"save sampler weights '{name}', ttl {ttl_seconds}"))
        return Future(self, "sampler weights", Saved(f"tinker://made-up-run/sampler_weights/{name}"))

    def save_state(self, name, ttl_seconds=None):
        self.events.append(("send", f"save state '{name}', ttl {ttl_seconds}"))
        if self.state_fails:
            raise RuntimeError("a made-up failure")
        return Future(self, "state", Saved(f"tinker://made-up-run/weights/{name}"))

    def forward_backward(self, batch, loss_fn):
        label = f"forward_backward {len(self.batches)}"
        self.events.append(("send", label))
        self.batches.append([example.name for example in batch])
        return Future(self, label, Result(batch, logprob=-1.0 - 0.1 * (len(self.batches) - 1)))

    def optim_step(self, adam_params):
        label = f"optim_step {len(self.learning_rates)}"
        self.events.append(("send", label))
        self.learning_rates.append(adam_params.learning_rate)
        return Future(self, label)

    def forward(self, data, loss_fn):
        label = f"forward after {len(self.learning_rates)} steps"
        self.events.append(("send", label))
        return Future(self, label, Result(data, logprob=-2.0))


def close(a, b):
    return abs(a - b) < 1e-9


# ---------------------------------------------------------------------------------------------------------
# Reading the data
# ---------------------------------------------------------------------------------------------------------

def test_read_conversations():
    def line(*roles):
        return json.dumps({"id": "x", "messages": [{"role": role, "content": role + " text"} for role in roles]})

    path = Path(__file__).parent / "_test_conversations.jsonl"
    try:
        path.write_text("\n".join([line("user", "assistant"), "", line("system", "user", "assistant"),
                                   line("user", "assistant")]) + "\n", encoding="utf-8")
        conversations = tp.read_conversations(path)
        assert len(conversations) == 3                                     # the empty line is skipped
        assert conversations[0] == [{"role": "user", "content": "user text"},
                                    {"role": "assistant", "content": "assistant text"}]
        assert [len(conversation) for conversation in conversations] == [2, 3, 2]
        assert tp.read_conversations(path, limit=2) == conversations[:2]   # the first two only
        fingerprint = tp.file_fingerprint(path)
        assert len(fingerprint) == 16 and fingerprint == tp.file_fingerprint(path)
        assert tp.file_fingerprint(None) is None

        for bad_line in [line("user"), json.dumps({"id": "x"}), json.dumps({"messages": []})]:
            path.write_text(line("user", "assistant") + "\n" + bad_line + "\n", encoding="utf-8")
            try:
                tp.read_conversations(path)
                raise AssertionError("a line without an answer was accepted")
            except ValueError as error:
                assert "line 2" in str(error)
    finally:
        path.unlink(missing_ok=True)


def test_default_checkpoint_name():
    assert tp.default_checkpoint_name("data/opencodeinstruct/strict/train_200.jsonl") == "strict-train-200"
    assert tp.default_checkpoint_name("data/opencodeinstruct/strict_draw2/train_2000.jsonl") == "strict-draw2-train-2000"
    assert tp.default_checkpoint_name("my data/mixed.v2.jsonl") == "my-data-mixed-v2"
    assert tp.default_checkpoint_name(None) == "demo"


# ---------------------------------------------------------------------------------------------------------
# The plan of a run
# ---------------------------------------------------------------------------------------------------------

def test_training_batches_cover_every_example_once_per_epoch():
    batches = list(tp.training_batches(n_examples=10, batch_size=4, num_steps=6, seed=1))
    assert [len(batch) for batch in batches] == [4, 4, 2, 4, 4, 2]          # two epochs of three steps
    first_epoch = batches[0] + batches[1] + batches[2]
    second_epoch = batches[3] + batches[4] + batches[5]
    assert sorted(first_epoch) == sorted(second_epoch) == list(range(10))  # every example once per epoch
    assert first_epoch != second_epoch                                     # in a new order
    assert first_epoch != list(range(10))                                  # and not in the order of the file


def test_training_batches_depend_only_on_the_seed():
    batches = list(tp.training_batches(n_examples=10, batch_size=4, num_steps=6, seed=1))
    assert batches == list(tp.training_batches(n_examples=10, batch_size=4, num_steps=6, seed=1))
    assert batches != list(tp.training_batches(n_examples=10, batch_size=4, num_steps=6, seed=2))
    assert list(tp.training_batches(n_examples=10, batch_size=4, num_steps=2, seed=1)) == batches[:2]  # a shorter run
    assert list(tp.training_batches(n_examples=10, batch_size=100, num_steps=2, seed=1))[0] == batches[0] + batches[1] + batches[2]
    assert list(tp.training_batches(n_examples=0, batch_size=4, num_steps=6, seed=1)) == []            # and it ends


def test_learning_rate_at():
    assert [tp.learning_rate_at(step, 10, 2e-4, "constant") for step in (0, 5, 9)] == [2e-4, 2e-4, 2e-4]
    assert close(tp.learning_rate_at(0, 10, 2e-4, "linear"), 2e-4)   # starts at the given rate
    assert close(tp.learning_rate_at(5, 10, 2e-4, "linear"), 1e-4)   # half of it halfway
    assert close(tp.learning_rate_at(9, 10, 2e-4, "linear"), 2e-5)   # and the last step is still above zero


def test_evaluation_steps():
    assert tp.evaluation_steps(num_steps=100, eval_every=0) == [0, 100]             # before and after
    assert tp.evaluation_steps(num_steps=100, eval_every=50) == [0, 50, 100]
    assert tp.evaluation_steps(num_steps=100, eval_every=30) == [0, 30, 60, 90, 100]
    assert tp.evaluation_steps(num_steps=10, eval_every=100) == [0, 10]


# ---------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------

def test_mean_loss():
    examples = [Example("a", weights=(0.5, 0.5)), Example("b", weights=(0.25, 0.75))]
    result = Result(examples, logprob=0.0)
    result.loss_fn_outputs = [{"logprobs": Numbers([-1.0, -3.0])}, {"logprobs": Numbers([-4.0, -2.0])}]
    # example a: 0.5 * 1 + 0.5 * 3 = 2.0; example b: 0.25 * 4 + 0.75 * 2 = 2.5; their average is 2.25
    assert close(tp.mean_loss(result, examples), 2.25)


def test_train_sends_each_step_before_reading_the_step_before():
    client = StandInClient()
    examples = [Example(name) for name in "abcdef"]
    training_losses, held_out_losses = tp.train(client, examples, [], num_steps=3, batch_size=2, lr=3e-4,
                                                lr_schedule="linear", seed=1, eval_every=0)
    events = client.events
    for step in (1, 2):
        assert events.index(("send", f"forward_backward {step}")) < events.index(("read", f"forward_backward {step - 1}"))
    for step in (0, 1, 2):
        # the optimizer step goes out right after its forward-backward pass, before anything is read
        assert events.index(("send", f"optim_step {step}")) == events.index(("send", f"forward_backward {step}")) + 1
        assert ("read", f"forward_backward {step}") in events and ("read", f"optim_step {step}") in events
    assert len(events) == 12                                                # 6 requests, each sent and read once
    assert sorted(sum(client.batches, [])) == list("abcdef")                # every example trained once
    assert all(close(a, b) for a, b in zip(training_losses, [1.0, 1.1, 1.2]))   # in the order of the steps
    assert all(close(a, b) for a, b in zip(client.learning_rates, [3e-4, 2e-4, 1e-4]))
    assert held_out_losses == []                                            # no held-out data, no forward pass


def test_train_measures_the_held_out_loss_between_steps():
    client = StandInClient()
    examples = [Example(name) for name in "abcdefgh"]
    held_out = [Example("x"), Example("y")]
    training_losses, held_out_losses = tp.train(client, examples, held_out, num_steps=4, batch_size=2, lr=1e-4,
                                                lr_schedule="constant", seed=1, eval_every=2)
    assert [entry["step"] for entry in held_out_losses] == [0, 2, 4]
    assert all(close(entry["loss"], 2.0) for entry in held_out_losses)
    assert len(training_losses) == 4 and client.learning_rates == [1e-4] * 4
    sent = [label for kind, label in client.events if kind == "send"]
    assert sent == ["forward after 0 steps",
                    "forward_backward 0", "optim_step 0", "forward_backward 1", "optim_step 1",
                    "forward after 2 steps",
                    "forward_backward 2", "optim_step 2", "forward_backward 3", "optim_step 3",
                    "forward after 4 steps"]
    # the steps before a measurement are read before it is sent, so the printed lines come in order
    events = client.events
    assert events.index(("read", "optim_step 1")) < events.index(("send", "forward after 2 steps"))
    assert events.index(("read", "optim_step 3")) < events.index(("send", "forward after 4 steps"))


def test_save_checkpoints():
    sampler_path, state_path = "tinker://made-up-run/sampler_weights/mix", "tinker://made-up-run/weights/mix"

    # both are saved, under the same name and with the same expiry
    client = StandInClient()
    assert tp.save_checkpoints(client, "mix", ttl_seconds=3600, with_state=True) == (sampler_path, state_path)
    sent = [label for kind, label in client.events if kind == "send"]
    assert sent == ["save sampler weights 'mix', ttl 3600", "save state 'mix', ttl 3600"]

    # without the state, Tinker is not asked for it
    client = StandInClient()
    assert tp.save_checkpoints(client, "mix", ttl_seconds=None, with_state=False) == (sampler_path, None)
    assert [label for kind, label in client.events if kind == "send"] == ["save sampler weights 'mix', ttl None"]

    # a state that cannot be saved does not cost the run its weights, and the failure is printed
    client = StandInClient()
    client.state_fails = True
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        assert tp.save_checkpoints(client, "mix", ttl_seconds=None, with_state=True) == (sampler_path, None)
    assert "could not be saved: a made-up failure" in printed.getvalue()


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for name, test in tests:
        test()
        print(f"passed  {name}")
    print(f"All {len(tests)} tests passed.")

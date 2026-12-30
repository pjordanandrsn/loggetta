"""The whole path without a card: ``loggetta train`` on a user's file, to an adapter that reloads and changes the model.

A tiny random Qwen3-MoE and a made-up 12 GB card: the plan is the card's, the run is on the CPU. It covers what a unit test of
one part cannot: the command, the plan, the loader, the loop, the saved files and the reload, in one process each way."""
import functools
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora")
pytest.importorskip("bitsandbytes")

from test_execution import hw  # noqa: E402

ROWS = [{"instruction": "name a color", "output": "red green blue"}, {"instruction": "count", "output": "one two three four"},
        {"instruction": "name a color", "output": "blue"}, {"instruction": "count", "output": "two one"}]


def tiny(tmp_path, experts=4, layers=2):
    """``tmp_path`` with a random Qwen3-MoE and its tokenizer in ``base`` and a user's rows beside it."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM

    words = "<eos> <unk> name a color count red green blue one two three four ### Instruction Response : .".split()
    torch.manual_seed(7)
    Qwen3MoeForCausalLM(Qwen3MoeConfig(
        hidden_size=64, intermediate_size=128, moe_intermediate_size=128, num_experts=experts, num_experts_per_tok=2,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=32,
        max_position_embeddings=256, decoder_sparse_step=1)).save_pretrained(tmp_path / "base")
    raw = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", unk_token="<unk>",
                            pad_token="<eos>").save_pretrained(tmp_path / "base")
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS * 8))
    return tmp_path


@pytest.fixture
def base(tmp_path):
    return tiny(tmp_path)


@pytest.mark.parametrize("experts,loop", [("device", "stock"), ("host", "stock"), ("host", "layer-major")])
def test_command_to_saved_and_reloaded_adapter(base, monkeypatch, capsys, experts, loop):
    from loggetta import cli, hardware, load_adapter
    from loggetta.backends import experts4bit, experts4bit_train

    why = loop == "layer-major" and experts4bit.layer_major_refusal(SimpleNamespace(architecture="Qwen3MoeForCausalLM"))
    if why:
        pytest.skip(why)

    monkeypatch.setattr(hardware, "probe", lambda **kw: hw())                 # execute() asks which card is here
    monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
    (base / "card.json").write_text(json.dumps(hw().to_dict(), default=str))
    rc = cli.main(["train", str(base / "base"), "--dataset", str(base / "rows.jsonl"), "--hardware", str(base / "card.json"),
                   "--seq", "32", "--micro-batch", "2", "--grad-accum", "2", "--steps", "3", "--learning-rate", "0.01",
                   "--experts", experts, "--loop", loop, "--fix", "expert_kernel=reference", "--fix", "pin=false",
                   "--out", str(base / "runs"), "--adapter-out", str(base / "adapter")])
    said = capsys.readouterr()
    assert rc == 0, said.out[-3000:] + said.err[-3000:]
    receipt = json.loads(next((base / "runs").glob("*.json")).read_text())
    assert receipt["status"] == "OK" and receipt["setup"]["expert_residency"] == experts
    assert receipt["workload"]["loop"] == loop.replace("-", "_") and receipt["workload"]["micro_batch"] == 2
    done = receipt["correctness"]
    assert done["all_finite"] and done["adapters_moved"] and done["frozen_expert_bytes_unchanged"]
    assert len(done["losses"]) == 3 and receipt["measured"]["device_peak_bytes"] is None
    assert "red green blue" not in json.dumps(receipt)                       # the user's rows stay out of the record

    ids = torch.tensor([[2, 3, 4, 0]])
    with torch.no_grad():
        first, second = (load_adapter(str(base / "adapter"), device="cpu") for _ in range(2))
        tuned = first(ids).logits
        assert torch.equal(second(ids).logits, tuned)
        for name, p in first.named_parameters():
            if "lora_B" in name:
                p.zero_()
        assert not torch.equal(first(ids).logits, tuned)                     # the adapter is what changed the model


@pytest.mark.parametrize("keep_at, planned_ran_out", [(0, True), (float("inf"), False)], ids=["the-planned-way", "a-faster-one"])
def test_a_long_run_measures_itself_and_survives_running_out_of_memory(base, monkeypatch, capsys, keep_at, planned_ran_out):
    """The command with the experts in host memory: measured on its own updates, and one that fails half done is done again."""
    from transformers.models.qwen3_moe import modeling_qwen3_moe as q

    from loggetta import cli, hardware, pace as pace_of_run
    from loggetta.backends import experts4bit_train

    monkeypatch.setattr(pace_of_run, "KEEP_AT", keep_at)                       # whether the trial of the next way counts as faster: not this machine's clock
    real, state = q.Qwen3MoeAttention.forward, {"calls": 0, "failed": 0}
    update = experts4bit_train.train_update

    def train_update(model, rows, micro_batch, *a, **k):
        state["calls"] = 0 if rows[0] == 4 * 60 else None                    # update 61, whatever way it runs in
        return update(model, rows, micro_batch, *a, **k)

    def forward(self, *a, **k):
        if state["calls"] is not None and not state["failed"]:
            state["calls"] += 1
            if state["calls"] == 2:
                state["failed"] = 1
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 MiB.")
        return real(self, *a, **k)

    monkeypatch.setattr(q.Qwen3MoeAttention, "forward", forward)
    monkeypatch.setattr(experts4bit_train, "train_update", train_update)
    monkeypatch.setattr(hardware, "probe", lambda **kw: hw())
    monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
    (base / "card.json").write_text(json.dumps(hw().to_dict(), default=str))
    (base / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS * 220))
    rc = cli.main(["train", str(base / "base"), "--dataset", str(base / "rows.jsonl"), "--hardware", str(base / "card.json"), "--seq", "32",
                   "--rows-per-update", "4", "--experts", "host", "--fix", "expert_kernel=reference", "--fix", "pin=false",
                   "--hours", "0.0001", "--out", str(base / "runs"), "--adapter-out", str(base / "adapter")])
    said = capsys.readouterr()
    assert rc == 0, said.out[-3000:] + said.err[-3000:]
    receipt = json.loads(next((base / "runs").glob("*.json")).read_text())
    pace, steps = receipt["pace"], receipt["workload"]["steps"]
    assert receipt["status"] == "OK" and steps >= 100 and len(receipt["correctness"]["losses"]) == steps
    assert pace["out_of_memory"] == {"probe": 0, "trial": 0, "training": 1, "any": True} and state["failed"]
    assert pace["ways"][-1]["from_update"] == 61 and pace["ways"][-1]["to_update"] == steps
    first, second = pace["forecasts"]
    assert first["after_update"] < 12 and second["after_update"] == 64 and pace["actual_seconds"] > second["elapsed_seconds"]
    assert "CUDA out of memory. Tried to allocate 1 MiB." in pace["errors"][0]["error"]
    # The planned way failed part-way: the peak it reached is nothing to learn from, for the budget or for the next plan. Where the run had changed to
    # a faster way before, and that one failed, the record holds the planned way's own peak, and it stands.
    assert pace["chosen_way_held"] == (not planned_ran_out)
    assert receipt.get("licensed_for") == (["context", "host_growth", "baseline"] if planned_ran_out else None)
    for text in ("New forecast: ", "Forecast: ", "more than the 0.0001 h you gave", "Out of memory in update 61", "ran out: 1 in training, 0 while"):
        assert text in said.out


def test_a_dataset_is_the_only_setting_needed(base, monkeypatch, capsys):
    """No row length, update, steps or rate given: the data settles them, every row trains once, and the plan says why."""
    from loggetta import cli, hardware
    from loggetta.backends import experts4bit_train

    monkeypatch.setattr(hardware, "probe", lambda **kw: hw())
    monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
    (base / "card.json").write_text(json.dumps(hw().to_dict(), default=str))
    long = {"instruction": "count", "output": "one two three four " * 30}                # near the model's 256 tokens
    (base / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [long] * 33 + ROWS))
    machine = ["--hardware", str(base / "card.json"), "--fix", "expert_kernel=reference", "--fix", "pin=false"]
    command = [str(base / "base"), "--dataset", str(base / "rows.jsonl"), *machine]
    assert cli.main(["plan", *command, "--out", str(base / "plan.json")]) == 0
    plan = json.loads((base / "plan.json").read_text())
    w = plan["workload"]
    assert (w["seq_len"], w["grad_accum"] * w["micro_batch"], w["epochs"], w["steps"]) == (256, 32, 1.0, 2)
    assert 32 < w["rows"] < 64 and w["data"]["shuffle"]                                  # the second update is smaller
    assert plan["reasons"][0].startswith("recipe, from the data alone: rows of 256 tokens")
    assert capsys.readouterr().out.startswith("WARNING   Too few updates: this run makes 2 optimizer update(s)")
    assert cli.main(["train", *command, "--out", str(base / "runs"), "--adapter-out", str(base / "adapter")]) == 0
    receipt = json.loads(next((base / "runs").glob("*.json")).read_text())
    assert receipt["status"] == "OK" and len(receipt["correctness"]["losses"]) == 2
    assert receipt["data"]["blocks"] == w["rows"] and receipt["data"]["passes"] == 1
    assert receipt["data"]["examples_used"] == 37                                        # every example, once

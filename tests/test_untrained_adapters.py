"""A run whose adapters do not all train stops after its first update and names them, instead of ending with OK."""
import functools
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora")
pytest.importorskip("bitsandbytes")

from test_attention_4bit import grouped_on_cpu  # noqa: E402, F401
from test_execution import hw  # noqa: E402
from test_training_cpu import tiny  # noqa: E402

from loggetta import cli, hardware, schedule  # noqa: E402
from loggetta.backends import experts4bit_train  # noqa: E402

STILL = "trained adapters are still all zero"


@pytest.fixture
def train(tmp_path, monkeypatch, capsys):
    base = tiny(tmp_path, layers=4)
    monkeypatch.setattr(hardware, "probe", lambda **kw: hw())
    monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
    (base / "card.json").write_text(json.dumps(hw().to_dict(), default=str))

    def command(*options, kernel="reference"):
        """``(exit code, what was said, the adapter's tensors or None, the receipt or None)``."""
        from safetensors.torch import load_file

        rc = cli.main(["train", str(base / "base"), "--dataset", str(base / "rows.jsonl"), "--hardware", str(base / "card.json"), "--seq", "32",
                       "--rows-per-update", "4", "--steps", "3", "--learning-rate", "0.01", "--fix", f"expert_kernel={kernel}", "--fix", "pin=false",
                       "--out", str(base / "runs"), "--adapter-out", str(base / "adapter"), *options])
        saved, receipts = base / "adapter" / "adapter.safetensors", list((base / "runs").glob("*.json"))
        return (rc, "".join(capsys.readouterr()), load_file(str(saved)) if saved.exists() else None,
                json.loads(receipts[0].read_text()) if rc == 0 else None)

    return command


@pytest.fixture
def no_gradient(monkeypatch):
    """The first layer's attention adapters get no gradient. ``skip`` updates have nothing to train before that."""
    real, seen = experts4bit_train.train_update, {"skip": 0}

    def patched(model, *a, **k):
        if seen["skip"]:
            seen["skip"] -= 1
            return None
        loss = real(model, *a, **k)
        for name, p in model.named_parameters():
            if "layers.0.self_attn" in name and p.requires_grad:
                p.grad = None
        return loss

    monkeypatch.setattr(experts4bit_train, "train_update", patched)
    return seen


def untouched(tensors) -> list:
    return [n for n, t in tensors.items() if "lora_B" in n and not t.any()]


@pytest.mark.parametrize("keep", [1, 2])
def test_kept_layers_train_their_attention_or_the_run_stops(train, grouped_on_cpu, monkeypatch, keep):  # noqa: F811
    """experts4bit-qlora 0.49.0 to 0.60.0 gave the attention adapters of kept layers no gradient, and the run said OK."""
    from experts4bit_qlora.engines import moe_keep

    monkeypatch.setattr(moe_keep, "_experts_offloaded", lambda layer: False)        # it keeps layers on a card only, and here is none
    monkeypatch.setitem(moe_keep.MOE_KEEP_STATS, "layers", 0)
    rc, said, tensors, _ = train("--experts", "device", "--fix", f"keep_moe_layers={keep}", kernel="grouped_nf4")
    assert moe_keep.MOE_KEEP_STATS["layers"] == keep, said[-2000:]                  # else nothing was tested
    if rc == 0:
        assert not untouched(tensors)
    else:
        assert f"after update 1, {4 * keep} of 24 {STILL}: model.layers.{4 - keep}.self_attn" in said and tensors is None


def test_the_run_stops_and_says_which_and_what_to_do(train, no_gradient):
    rc, said, tensors, _ = train()
    assert rc == 1 and tensors is None
    assert f"after update 1, 4 of 24 {STILL}" in said and "model.layers.0.self_attn.q_proj" in said and "leave out any --fix" in said


def test_a_warm_up_from_zero_is_not_a_fault(train, monkeypatch):
    monkeypatch.setattr(schedule, "learning_rates", lambda w: [0.0, 0.01, 0.01])
    rc, said, tensors, receipt = train()
    assert rc == 0, said[-2000:]
    assert receipt["measured"]["lr_first"] == 0 and not untouched(tensors)


def test_after_a_warm_up_from_zero_the_next_update_is_looked_at(train, no_gradient, monkeypatch):
    monkeypatch.setattr(schedule, "learning_rates", lambda w: [0.0, 0.01, 0.01])
    rc, said, _, _ = train()
    assert rc == 1 and f"after update 2, 4 of 24 {STILL}" in said


def test_an_update_without_a_trained_token_does_not_count(train, no_gradient):
    no_gradient["skip"] = 1
    rc, said, _, _ = train()
    assert rc == 1 and f"after update 2, 4 of 24 {STILL}" in said


@pytest.mark.parametrize("without,left", [("train_attention", "mlp"), ("train_experts", "self_attn")])
def test_a_model_with_one_kind_of_adapter_only(train, without, left):
    rc, said, tensors, _ = train("--fix", f"{without}=false")
    assert rc == 0, said[-2000:]
    assert tensors and all(left in n for n in tensors) and not untouched(tensors)

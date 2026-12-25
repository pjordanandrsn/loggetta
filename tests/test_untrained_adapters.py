"""A run whose adapters do not all train stops after the first update that could train them and names them, instead of ending with OK."""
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
def experts():
    return 4


@pytest.fixture
def train(tmp_path, experts, monkeypatch, capsys):
    base = tiny(tmp_path, experts=experts, layers=4)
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
    """The first layer's attention adapters get no gradient, or only the ``dead`` ones. ``skip`` updates have nothing to train before."""
    real, seen = experts4bit_train.train_update, {"skip": 0, "where": "layers.0.self_attn", "dead": ("self_attn",)}

    def patched(model, *a, **k):
        if seen["skip"]:
            seen["skip"] -= 1
            return None
        loss = real(model, *a, **k)
        for name, p in model.named_parameters():
            if seen["where"] in name and p.requires_grad and set(seen["dead"]) & set(name.split(".")):
                p.grad = None
        return loss

    monkeypatch.setattr(experts4bit_train, "train_update", patched)
    return seen


@pytest.fixture
def exact(monkeypatch):
    """Query and key gradients that are zero but for rounding (1e-8 beside 1e-1) are made zero, as an exact kernel would give them."""
    real, cleared = experts4bit_train.train_update, []

    def patched(model, *a, **k):
        loss = real(model, *a, **k)
        noise = [p for n, p in model.named_parameters() if ("q_proj" in n or "k_proj" in n) and p.grad is not None and "lora_B" in n
                 and p.grad.abs().max() < 1e-6]
        for p in noise:
            p.grad = torch.zeros_like(p.grad)
        cleared.append(len(noise))
        return loss

    monkeypatch.setattr(experts4bit_train, "train_update", patched)
    return cleared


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


ONE_TOKEN = [{"text": word} for word in ("red", "green", "blue", "count")] * 16                 # with <eos>: 4 full rows of 32, one update
LONGER = [{"text": "name a color : red green blue"}] * 32
ISOLATED = ("--packing", "isolated", "--no-shuffle-data", "--steps", "2")


def write(folder, rows):
    (folder / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_an_update_of_one_token_texts_is_not_a_fault(train, tmp_path, exact):
    """Each prediction sees one token of its own example, so there is nothing to attend to and query and key get no gradient."""
    write(tmp_path, ONE_TOKEN + LONGER)
    rc, said, tensors, _ = train(*ISOLATED)
    assert rc == 0, said[-2000:]
    assert exact == [8, 0] and not untouched(tensors)


def test_a_run_of_one_token_texts_only_goes_on(train, tmp_path, exact):
    write(tmp_path, ONE_TOKEN * 2)
    rc, said, tensors, _ = train(*ISOLATED)
    assert rc == 0, said[-2000:]
    assert exact == [8, 8] and len(untouched(tensors)) == 8


def test_only_query_and_key_wait(train, tmp_path, no_gradient):
    """The other adapters learn from one token too, so a dead one stops the run at once, also if no longer text ever comes."""
    write(tmp_path, ONE_TOKEN * 2)
    rc, said, tensors, _ = train(*ISOLATED)
    assert rc == 1 and tensors is None and f"after update 1, 2 of 24 {STILL}: model.layers.0.self_attn.v_proj" in said
    assert "q_proj" not in said and "k_proj" not in said


@pytest.mark.parametrize("dead", [("q_proj",), ("k_proj",)])
def test_a_dead_query_or_key_stops_the_run_at_the_first_longer_text(train, tmp_path, no_gradient, dead):
    no_gradient["dead"] = dead
    write(tmp_path, ONE_TOKEN + LONGER)
    rc, said, tensors, _ = train(*ISOLATED)
    assert rc == 1 and tensors is None and f"after update 2, 1 of 24 {STILL}: model.layers.0.self_attn.{dead[0]}" in said


def test_without_attention_adapters_nothing_waits(train, tmp_path, no_gradient):
    no_gradient.update(dead=("experts",), where="layers.0.mlp")
    write(tmp_path, ONE_TOKEN * 2)
    rc, said, _, _ = train(*ISOLATED, "--fix", "train_attention=false")
    assert rc == 1 and f"after update 1, 2 of 8 {STILL}: model.layers.0.mlp" in said


@pytest.mark.parametrize("ids,mask,positions,teaches", [
    ([5, 6], None, None, False),                                                   # a row of two tokens
    ([5, 6, 7], None, None, True),
    ([5, 5, 7], None, None, False),                                                # two equal tokens share out nothing
    ([5, 6, 6, 7], [0, 0, 0, 1], None, False),                                     # it could teach them; the check waits all the same
    ([5, 6, 7, 8], [0, 1, 0, 0], None, False),                                     # only the second token trains
    ([5, 6, 7, 8], [0, 0, 1, 0], None, True),
    ([5, 1, 6, 1], [0, 1, 0, 1], [0, 1, 0, 1], False),                             # two examples of two tokens
    ([5, 6, 7, 1], [0, 1, 1, 0], [0, 1, 2, 0], True),
])
def test_what_an_update_can_teach(ids, mask, positions, teaches):
    import numpy as np

    rows = [None if a is None else np.array([[1] * len(ids), a, [1] * len(ids)]) for a in (ids, mask, positions)]
    assert experts4bit_train.trains_query_and_key(range(1, 2), *rows) is teaches


@pytest.mark.parametrize("without,left", [("train_attention", "mlp"), ("train_experts", "self_attn")])
def test_a_model_with_one_kind_of_adapter_only(train, without, left):
    rc, said, tensors, _ = train("--fix", f"{without}=false")
    assert rc == 0, said[-2000:]
    assert tensors and all(left in n for n in tensors) and not untouched(tensors)


@pytest.mark.parametrize("experts", [128])
def test_experts_that_no_token_reaches_do_not_stop_a_run(train, experts):
    """A layer's experts share one tensor each for A and B, so what is asked is whether the layer trained at all."""
    rc, said, tensors, receipt = train("--rows-per-update", "1")
    assert rc == 0, said[-2000:]
    ups = [t for n, t in tensors.items() if "lora_B" in n and "self_attn" not in n]
    never = [sum(not one.any() for one in t) for t in ups]
    assert len(ups) == 8 and all(len(t) == experts for t in ups)
    assert min(never) > experts // 4 and max(never) < experts

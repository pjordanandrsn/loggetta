"""Frozen attention in 4 bits, chosen by the plan: the command trains with it, saves, goes on after an interruption, and the adapter works
in every way that Loggetta offers.

It is what the plan falls back to on a card too small for bf16 attention, so no option asks for it here. experts4bit-qlora 0.57.0 to 0.60.0
stopped this path at the load of a Qwen3-MoE model; it needs the grouped kernel's own set-up, so a run with the reference kernel does not see it.
The CPU has no grouped kernel: the experts' forward is the reference one, and everything around it is what a card gets."""
import functools
import json
import sys
import types
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora")
pytest.importorskip("bitsandbytes")

from test_execution import hw  # noqa: E402
from test_training_cpu import tiny  # noqa: E402

from loggetta.hardware import Fact  # noqa: E402


@pytest.fixture
def grouped_on_cpu(monkeypatch):
    from experts4bit_qlora.engines import fast

    kernels = types.ModuleType("nf4_qlora")
    kernels.fused_grouped_lora = lambda *a, **k: pytest.fail("the CPU has no grouped kernel")
    monkeypatch.setitem(sys.modules, "nf4_qlora", kernels)
    monkeypatch.setattr(fast, "fused_experts_train_forward", lambda module, *a: module._e4b_train_ref(*a))


def test_a_small_card_gets_4bit_attention_and_the_run_works(tmp_path, grouped_on_cpu, monkeypatch, capsys):
    from loggetta import cli, hardware, load_adapter, runstate, saving
    from loggetta.backends import experts4bit_train

    base = tiny(tmp_path, experts=16, layers=6)                               # priced like a large model: least with the grouped kernel

    def card(free):
        m = hw()
        m = replace(m, gpus=(replace(m.gpus[0], memory_free=Fact(free, "reported")),))
        (base / "card.json").write_text(json.dumps(m.to_dict(), default=str))
        monkeypatch.setattr(hardware, "probe", lambda **kw: m)
        return ["--hardware", str(base / "card.json")]

    command = [str(base / "base"), "--dataset", str(base / "rows.jsonl"), "--seq", "32", "--rows-per-update", "4", "--steps", "2",
               "--learning-rate", "0.01", "--fix", "pin=false"]
    monkeypatch.setattr(saving, "SHARE", 0)                                   # a save after every update, however short they are
    assert cli.main(["plan", *command, *card(1 << 20), "--out", str(base / "none.json")]) != 0
    none = json.loads((base / "none.json").read_text())
    needs = min(c["device_bytes"] + c["bounds"]["device_headroom_bytes"] for c in none["alternatives"] if not c["setup"]["attn_4bit"])
    monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
    capsys.readouterr()
    rc = cli.main(["train", *command, *card(needs - 1), "--out", str(base / "runs"), "--adapter-out", str(base / "adapter")])
    said = capsys.readouterr()
    if rc and "attention projections are quantized differently" in said.out + said.err:
        pytest.skip("the installed experts4bit-qlora cannot load Qwen3-MoE with attention in 4 bits; 0.61.0 can")
    assert rc == 0, said.out[-3000:] + said.err[-3000:]
    receipt = json.loads(next((base / "runs").glob("*.json")).read_text())
    assert receipt["status"] == "OK" and len(receipt["correctness"]["losses"]) == 2 and receipt["correctness"]["adapters_moved"]
    assert receipt["setup"]["attn_4bit"] and receipt["setup"]["expert_kernel"] == "grouped_nf4"
    assert receipt["engaged"]["attn_4bit_projections"] == 24 and receipt["engaged"]["train_fused_qkv"] == 6       # the set-up a card gets
    loss = receipt["engaged"]["chunked_lm_loss"]                              # a card of 12 GB: every loss in chunks, however small
    assert receipt["workload"]["loss_in_chunks"] and loss["branch"] == "chunked" and loss["gate_bytes"] is None

    ids = torch.tensor([[2, 3, 4, 0]])
    with torch.no_grad():
        first, second = (load_adapter(str(base / "adapter"), device="cpu") for _ in range(2))
        tuned = first(ids).logits
        assert torch.equal(second(ids).logits, tuned)
        assert first.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=3, do_sample=False, pad_token_id=0).shape == (1, 7)
        for name, p in first.named_parameters():
            if "lora_B" in name:
                p.zero_()
        assert not torch.equal(first(ids).logits, tuned)
    capsys.readouterr()
    assert cli.main(["inspect", "--adapter", str(base / "adapter")]) == 0

    real, updates = experts4bit_train.train_update, []

    def dies_in_the_second_update(*a, **k):
        if updates:
            raise KeyboardInterrupt
        updates.append(1)
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(experts4bit_train, "train_update", dies_in_the_second_update)
        m.setattr(runstate.shutil, "rmtree", lambda *a, **k: None)
        with pytest.raises(KeyboardInterrupt):
            cli.main(["train", *command, "--hardware", str(base / "card.json"), "--out", str(base / "cut"), "--save-minutes", "0.0000001"])
    run = next(x for x in (base / "cut").iterdir() if x.is_dir())
    assert cli.main(["train", "--resume", str(run)]) == 0
    assert (run / "adapter" / "adapter.safetensors").read_bytes() == (base / "adapter" / "adapter.safetensors").read_bytes()

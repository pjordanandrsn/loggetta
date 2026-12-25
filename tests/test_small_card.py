"""A card of up to 16 GB: every loss is taken in chunks and at least 1.5 GiB stays free above PyTorch's own peak.

One 12 GB card ran out of memory on an update whose parts were just too short for experts4bit-qlora's own rule, with 1.3 GiB held in blocks that
nothing fitted into. A setting of the user's wins over both."""
import os
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora.recipe")

from test_attention_4bit import grouped_on_cpu  # noqa: E402,F401
from test_choose import one_price_each, pick, qwen  # noqa: E402
from test_training_cpu import tiny  # noqa: E402

from loggetta import Constraints, Workload  # noqa: E402
from loggetta.backends import experts4bit  # noqa: E402
from loggetta.execution import check_estimate_env  # noqa: E402
from loggetta.plan import ExecutionPlan, GiB  # noqa: E402

SWITCH = "E4B_CHUNKED_LM_LOSS"


@pytest.fixture(scope="module")
def topo():
    return qwen()


@pytest.fixture(autouse=True)
def nothing_set(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)


def reserve(c) -> int:
    return sum(ln.bytes for ln in c.lines if ln.name.startswith("allocator reserve"))


def test_every_loss_is_taken_in_chunks_up_to_16_gb(topo):
    small, large = pick(topo, 16, 64, row=512), pick(topo, 24, 64, row=512)
    assert small.workload.loss_in_chunks and "every loss in chunks" in small.render() and "every loss is taken in chunks" in small.brief()
    assert ExecutionPlan.from_dict(small.to_dict()).to_json() == small.to_json()
    assert small.provenance["estimate_env"][SWITCH]["auto_gate_bytes"] is None
    assert large.workload.loss_in_chunks is None and "chunks" not in large.brief() and "loss_in_chunks" not in large.to_dict()["workload"]
    assert large.provenance["estimate_env"][SWITCH]["auto_gate_bytes"]


def test_it_is_priced_as_it_is_run(topo):
    """One row of 1,024 tokens: too small for experts4bit-qlora's own rule, so whole without this one."""
    setup = pick(topo, 16, 64, row=512).selected.setup
    held = {w: sum(ln[2] for ln in experts4bit.estimate(topo, {**setup, "expert_kernel": "grouped_nf4"}, Workload(seq_len=1024, loss_in_chunks=w),
                                                        12 * GiB)[0] if ln[1] == "device") for w in (None, True)}
    assert held[True] < held[None]
    assert SWITCH not in os.environ


@pytest.mark.parametrize("value", ["auto", "0", "1", "256"])
def test_a_setting_of_the_users_wins_and_is_said(topo, monkeypatch, value):
    monkeypatch.setenv(SWITCH, value)
    p = pick(topo, 12, 64, row=512)
    assert p.workload.loss_in_chunks is None and f"{SWITCH} is set, and your setting is kept" in p.brief()
    assert os.environ[SWITCH] == value


def test_a_setting_that_came_after_the_plan_wins_with_a_warning(topo, monkeypatch):
    p, said = pick(topo, 12, 64, row=512), []
    assert check_estimate_env(p, experts4bit, log=said.append)["differs"] == [] and not said
    monkeypatch.setenv(SWITCH, "auto")
    assert check_estimate_env(p, experts4bit, log=said.append)["differs"] == [SWITCH] and "WARNING" in said[0]


def test_the_switch_is_put_back_when_the_load_fails(monkeypatch):
    for before in (None, ""):
        if before is not None:
            monkeypatch.setenv(SWITCH, before)
        with pytest.raises(OSError), experts4bit.loss_rule(Workload(loss_in_chunks=True)):
            assert os.environ[SWITCH] == "1"
            raise OSError("no such model")
        assert os.environ.get(SWITCH) == before


def test_1_5_gib_stay_free_above_pytorchs_peak(topo, monkeypatch):
    """Also where a receipt of this card and model says that PyTorch kept almost nothing back. The user's own figure wins."""
    monkeypatch.setattr(experts4bit, "estimate", one_price_each())
    p = pick(topo, 12, 64)
    seen = {"run_id": "r1", "status": "OK", "model": p.model, "setup": p.selected.setup, "hardware": p.hardware, "workload": p.to_dict()["workload"],
            "backend": p.selected.backend, "measured": {"device_peak_bytes": 8 * GiB, "device_reserved_peak_bytes": int(8.1 * GiB)}}
    free = lambda q: reserve(q.selected) + q.budget["headroom"]  # noqa: E731
    q = pick(topo, 12, 64, observations=[seen])
    assert q.selected.setup == p.selected.setup and reserve(q.selected) < GiB // 4 and free(q) == 3 * GiB // 2 < free(p)
    asked = pick(topo, 12, 64, observations=[seen], constraints=Constraints(headroom=GiB // 2))
    assert asked.budget["headroom"] == GiB // 2
    for card in (8, 10, 16):
        c = pick(topo, card, 64, row=512)
        assert free(c) >= 3 * GiB // 2 and c.selected.device_bytes + c.budget["headroom"] <= c.budget["device"]


def test_parts_of_uneven_length_are_all_taken_in_chunks(topo, tmp_path, grouped_on_cpu, monkeypatch):  # noqa: F811
    """The update that ran out: four parts of 3 rows, 535, 587, 664 and 671 tokens long. The gate is at the same length as with the real vocabulary."""
    from experts4bit_qlora.engines import chunked_lm_loss as C
    from experts4bit_qlora.engines.layer_major import layer_major_step
    from experts4bit_qlora.recipe import QLoRASetup, prepare_qlora_training

    base = tiny(tmp_path) / "base"
    monkeypatch.setattr(C, "AUTO_MIN_LOGITS_BYTES", C.AUTO_MIN_LOGITS_BYTES * 32 // 151936)
    planned = pick(topo, 12, 64).workload

    def taken(workload) -> tuple:
        with experts4bit.loss_rule(workload):
            model = prepare_qlora_training(str(base), QLoRASetup(expert_kernel="grouped_nf4", expert_residency="host", pin=False), device="cpu").model
        before = dict(C.CHUNKED_LM_LOSS_STATS)
        parts = [torch.randint(0, 32, (3, n)) for n in (535, 587, 664, 671)]
        losses = layer_major_step(model.train(), [{"input_ids": x, "labels": x} for x in parts], [0.25] * 4)
        return [C.CHUNKED_LM_LOSS_STATS[k] - before[k] for k in ("chunked_calls", "small_calls", "stock_calls")], [float(x) for x in losses]

    (whole, _), (chunked, _) = taken(replace(planned, loss_in_chunks=None)), taken(planned)
    assert whole[0] and whole[1], "experts4bit-qlora's own rule leaves the two shorter ones whole"
    assert chunked[0] and chunked[1:] == [0, 0]

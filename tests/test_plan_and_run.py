"""What the plan prices is what the run does: the same updates, the same losses in chunks, the same copies in the optimizer's step."""
import copy
import functools
import inspect
import math
from dataclasses import replace

import numpy as np
import pytest

from loggetta import Constraints
from loggetta.backends import experts4bit
from loggetta.hardware import Fact
from loggetta.plan import GiB, Workload
from loggetta.planner import plan

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
recipe = pytest.importorskip("experts4bit_qlora.recipe")
from loggetta.backends import experts4bit_train as train  # noqa: E402
from loggetta.model import describe_model  # noqa: E402
from test_choose import machine, pick, qwen  # noqa: E402

if "card_bytes" not in inspect.signature(recipe.estimate_qlora_footprint).parameters:
    pytest.skip("this experts4bit-qlora cannot price an update layer by layer", allow_module_level=True)
from experts4bit_qlora.engines import chunked_lm_loss  # noqa: E402

SETUP = recipe.QLoRASetup(expert_residency="host", expert_kernel="grouped_nf4").to_dict()


@pytest.fixture(scope="module")
def topo():
    return qwen()


@pytest.fixture(scope="module")
def model():
    """Small, and wide enough for whole 4-bit blocks: the plan prices this very model."""
    torch.manual_seed(5)
    return tr.Qwen3MoeForCausalLM(tr.Qwen3MoeConfig(
        hidden_size=64, intermediate_size=64, moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=64, max_position_embeddings=64)).train()


def described(model):
    config = copy.deepcopy(model.config)
    config.architectures = [type(model).__name__]
    return describe_model(config)


def device(lines) -> int:
    return sum(b for _, where, b, *_ in lines if where == "device")


# ---- which losses are taken in chunks -----------------------------------------------------------------------------------------
@pytest.fixture
def asked(monkeypatch):
    """Every question to experts4bit-qlora's rule: the tokens of an update's parts, and the card in whole GiB. A part keeps its loss whole below
    64 tokens, an update below 160 of them, on a card of 12 GiB."""
    rule, seen = chunked_lm_loss.auto_chunks_update, []

    def listen(tokens, vocab, card, gate):
        seen.append((tuple(tokens), math.ceil(card / GiB), rule(tokens, vocab, card, gate)))
        return seen[-1][-1]
    monkeypatch.setattr(chunked_lm_loss, "auto_chunks_update", listen)
    monkeypatch.setattr(chunked_lm_loss, "AUTO_MIN_LOGITS_BYTES", 64 * 64 * 4)
    monkeypatch.setattr(chunked_lm_loss, "UPDATE_LOGITS_CARD_SHARE", 12 * GiB // (160 * 64 * 4))
    monkeypatch.setattr(chunked_lm_loss, "_card_bytes", lambda device: int(11.76 * GiB))
    return seen


def run_all(model, w):
    """The run's own loop over ``w``'s updates; the tokens that each backward held, with the model as experts4bit-qlora prepares it."""
    m, held = copy.deepcopy(model), []
    assert chunked_lm_loss.enable_chunked_lm_loss(m, min_logits_bytes=chunked_lm_loss.AUTO_MIN_LOGITS_BYTES) == 1
    blocks = np.random.default_rng(0).integers(1, 60, (w.total_rows, w.seq_len))
    m.register_forward_pre_hook(lambda _m, args, kw: held.append(kw["labels"].numel()) if kw.get("labels") is not None else None, with_kwargs=True)
    for step in range(w.steps):
        assert train.train_update(m, w.update_rows(step), w.micro_batch, blocks, device="cpu", loop=w.loop) is not None
    return held


#: name: the workload, and what the rule says of each kind of update
RUNS = {"the last update is small enough to stay whole": (Workload(seq_len=32, micro_batch=1, grad_accum=8, steps=2, rows=12, loop="layer_major"), {True, False}),
        "its last part is shorter": (Workload(seq_len=32, micro_batch=2, grad_accum=4, steps=2, rows=13, loop="layer_major"), {False}),
        "every update is full": (Workload(seq_len=32, micro_batch=1, grad_accum=8, steps=2, loop="layer_major"), {True}),
        "one row is left": (Workload(seq_len=32, micro_batch=1, grad_accum=8, steps=2, rows=9, loop="layer_major"), {True})}


@pytest.mark.parametrize("name", RUNS)
def test_the_plan_and_the_run_take_the_same_losses_in_chunks(model, asked, name):
    w, says = RUNS[name]
    _, _, refused = experts4bit.estimate(described(model), SETUP, w, 12 * GiB)
    planned = list(asked)
    asked.clear()
    run_all(model, w)
    assert not refused and set(planned) == set(asked) and {over for *_, over in planned} == says, (planned, asked)


def test_a_plan_that_forgets_the_last_update_or_the_card_is_found_out(model, asked, monkeypatch):
    """The same comparison with a plan that prices full updates alone, and with one that is given what is free on the card and not its size."""
    w, _ = RUNS["the last update is small enough to stay whole"]
    run_all(model, w)
    done, small = set(asked), described(model)
    for forget in ("the last update", "the card"):
        asked.clear()
        with monkeypatch.context() as m:
            if forget == "the last update":
                m.setattr(experts4bit, "held_at_once", lambda w: [(w.tokens_per_microbatch,) * w.grad_accum])
            experts4bit.estimate(small, SETUP, w, 12 * GiB if forget == "the last update" else 9 * GiB)
        assert asked and set(asked) != done, forget


@pytest.mark.parametrize("w", [Workload(seq_len=32, micro_batch=4, grad_accum=2, steps=2, rows=13), Workload(seq_len=32, micro_batch=2, grad_accum=4, steps=2),
                               Workload(seq_len=32, micro_batch=8, grad_accum=1, steps=3, rows=17), RUNS["one row is left"][0]])
def test_every_backward_of_a_run_is_one_that_the_plan_priced(model, w):
    held, kinds = run_all(model, w), experts4bit.held_at_once(w)
    assert set(held) == {t for k in kinds for t in k} and kinds[0] == (w.tokens_per_microbatch,) * (w.grad_accum if w.loop == "layer_major" else 1)


def test_a_last_update_of_one_part_takes_the_ordinary_loop_and_its_price(model, topo, monkeypatch):
    """Layer by layer, eight parts and then one: the step that stages a layer for all parts runs for the eight alone."""
    from experts4bit_qlora.engines import layer_major
    real, steps = layer_major.layer_major_step, []
    monkeypatch.setattr(layer_major, "layer_major_step", lambda m, batches, *a, **k: steps.append(len(batches)) or real(m, batches, *a, **k))
    w, _ = RUNS["one row is left"]
    assert len(run_all(model, w)) >= 9 and steps == [8] and experts4bit.held_at_once(w) == [(32,) * 8, (32,)]
    monkeypatch.setattr(recipe, "estimate_qlora_footprint", functools.wraps(recipe.estimate_qlora_footprint)(
        lambda *a, _real=recipe.estimate_qlora_footprint, **k: steps.append(k.get("layer_major_microbatches")) or _real(*a, **k)))
    experts4bit.estimate(topo, SETUP, w, 12 * GiB)
    assert steps == [8, [32] * 8, None]


# ---- a smaller last update can need more ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("w", [
    Workload(seq_len=1024, micro_batch=2, grad_accum=4, steps=2, rows=9), Workload(seq_len=512, micro_batch=16, grad_accum=1, steps=2, rows=19),
    Workload(seq_len=2048, micro_batch=4, grad_accum=1, steps=2, rows=5), Workload(seq_len=512, micro_batch=1, grad_accum=16, steps=2, rows=25),
    Workload(seq_len=1024, micro_batch=1, grad_accum=8, steps=2, rows=12, loop="layer_major"),
    Workload(seq_len=1024, micro_batch=2, grad_accum=4, steps=2, rows=13, loop="layer_major"),
    Workload(seq_len=1024, micro_batch=2, grad_accum=4, steps=2, rows=9, loop="layer_major")])
def test_a_run_is_priced_as_the_most_that_any_of_its_updates_needs(topo, w):
    """Each kind of update alone, as a run of nothing else, beside the run that holds both."""
    alone, rest = [], w.rows - (w.steps - 1) * w.rows_per_update
    parts = [min(w.micro_batch, rest - i) for i in range(0, rest, w.micro_batch)]
    if w.loop == "layer_major" and len(parts) > 1:
        kinds = [tuple(p * w.seq_len for p in parts)]
    else:
        kinds = [(p * w.seq_len,) for p in set(parts)]
    for k in kinds:
        alone.append(device(experts4bit._training_price(topo, SETUP, w.optimizer, k, 12 * GiB)[0]))
    full = device(experts4bit.estimate(topo, SETUP, Workload(**{**w.__dict__, "rows": None}), 12 * GiB)[0])
    lines, _, refused = experts4bit.estimate(topo, SETUP, w, 12 * GiB)
    assert not refused and device(lines) == max(full, *alone), (device(lines), full, alone)
    said = [ln for ln in lines if ln[0].startswith("the smaller last update")]
    assert len(said) == (max(alone) > full) and all(ln[2] > 0 and f"{rest} of {w.rows_per_update} rows" in ln[4] for ln in said), said


def test_a_short_part_whose_loss_stays_whole_is_what_a_plan_would_miss(topo):
    """2,048 tokens at a time take their loss in chunks; the 1,024 that are left over do not, and need more."""
    w = Workload(seq_len=1024, micro_batch=2, grad_accum=4, steps=2, rows=9)
    lines, _, _ = experts4bit.estimate(topo, SETUP, w, 12 * GiB)
    assert dict((ln[0], ln[2]) for ln in lines)["the smaller last update, above a full one"] > 0.25 * GiB


# ---- the optimizer's copy -------------------------------------------------------------------------------------------------------
def adapters(topology, setup) -> list:
    """The adapters that experts4bit-qlora makes for this setup, layer by layer in the model's order, as shapes alone."""
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[setup.adapter_dtype]
    out, sides = [], ((2048, 4096), (2048, 512), (2048, 512), (4096, 2048))                   # q, k, v and o of the 30B model
    assert topology.attention.in_plus_out == topology.n_layers * sum(a + b for a, b in sides)
    with torch.device("meta"):
        for st in topology.expert_stacks:
            if setup.train_attention:
                out += [torch.empty(shape, dtype=dtype) for a, b in sides for shape in ((setup.r, a), (b, setup.r))]
            if setup.train_experts:
                out += [p for n, p in recipe._stack_modules(st, setup)[1].named_parameters() if "lora" in n]
    return out


@pytest.mark.parametrize("limit", (None, 1 << 20, 1 << 40))
@pytest.mark.parametrize("change", ({}, {"adapter_dtype": "fp32"}, {"r": 64, "adapter_dtype": "fp32"}, {"r": 1}, {"train_attention": False}, {"train_experts": False}))
def test_the_plan_knows_the_largest_group_of_the_runs_optimizer(topo, monkeypatch, change, limit):
    if limit:
        monkeypatch.setattr(train, "UPDATE_BYTES", limit)
    setup = recipe.QLoRASetup(**{**SETUP, **change})
    params = adapters(topo, setup)
    real = max(sum(p.nbytes for p in g["params"]) for g in train.in_groups(params))
    said, largest = experts4bit.optimizer_copy_bytes(topo, setup), max(p.nbytes for p in params)
    assert real <= said < real + largest, (real, said)                                         # a group ends before the tensor that would pass the limit
    if largest >= train.UPDATE_BYTES or limit == 1 << 40:
        assert said == real


def test_a_run_that_groups_its_optimizer_otherwise_is_found_out(topo):
    """The same comparison with a run that copies all adapters at once, and with one that copies a quarter of what the plan says."""
    setup = recipe.QLoRASetup(**SETUP)
    params, said = adapters(topo, setup), experts4bit.optimizer_copy_bytes(topo, setup)
    largest = max(p.nbytes for p in params)
    for most in (1 << 40, train.UPDATE_BYTES // 4):
        real = max(sum(p.nbytes for p in g["params"]) for g in train.in_groups(params, most))
        assert not real <= said < real + largest, most


def test_the_estimate_is_given_the_copy_of_the_optimizer_that_runs(topo, monkeypatch):
    """torch's AdamW copies its largest group, bitsandbytes' nothing; in one group it would be all adapters, which the price shows."""
    real, given = recipe.estimate_qlora_footprint, []
    monkeypatch.setattr(recipe, "estimate_qlora_footprint", functools.wraps(real)(lambda *a, **k: given.append(k) or real(*a, **k)))
    price = {}
    for name in ("adamw", "adamw_8bit"):
        price[name] = device(experts4bit.estimate(topo, SETUP, Workload(seq_len=128, optimizer=name), 12 * GiB)[0])
    assert [k.get("optimizer_copy_bytes") for k in given] == [experts4bit.optimizer_copy_bytes(topo, recipe.QLoRASetup(**SETUP)), None]
    monkeypatch.setattr(train, "UPDATE_BYTES", 1 << 40)
    assert device(experts4bit.estimate(topo, SETUP, Workload(seq_len=128), 12 * GiB)[0]) > price["adamw"]


# ---- the card's size, and a step that the estimate refuses ------------------------------------------------------------------------
@pytest.mark.parametrize("card,host", ((24, 64), (6, 16)))
def test_the_estimate_is_told_the_cards_size_and_not_what_is_free(topo, monkeypatch, card, host):
    """24 GB with 10 free, and a refusal, whose suggestions are priced too."""
    real, told = experts4bit.estimate, set()

    def estimate(topology, setup, w, card_bytes=None):
        told.add(card_bytes)
        return real(topology, setup, w, card_bytes)
    monkeypatch.setattr(experts4bit, "estimate", estimate)
    m = machine(card, host)
    m = replace(m, gpus=(replace(m.gpus[0], memory_free=Fact(int(card * 0.42) * GiB, "reported")),))
    p = plan(topo, m, Workload(seq_len=2048, micro_batch=1, grad_accum=4, loop="layer_major"), Constraints())
    assert told == {card * GiB} and p.status == ("refused" if card == 6 else p.status)


def test_a_step_that_the_estimate_refuses_is_a_way_that_cannot_run(topo, monkeypatch):
    """The usual loop is taken, and the refused way stands in the list with the reason; asked for by name, the reason is the answer."""
    real, why = recipe.estimate_qlora_footprint, "the layer-major step does not run this model's experts"

    @functools.wraps(real)
    def refuse(*a, layer_major_microbatches=None, **k):
        return recipe.Footprint(items=(), refusals=(why,)) if layer_major_microbatches else real(*a, **k)
    monkeypatch.setattr(recipe, "estimate_qlora_footprint", refuse)
    p = pick(topo, 24, 64)
    tried = p.provenance["choice"]["tried"]
    assert p.status == "feasible" and p.workload.loop == "stock"
    assert {t["loop"]: (t["fits"], t.get("why", "").endswith(why)) for t in tried if t["parts"] == 4} == {"stock": (True, False), "layer_major": (False, True)}, tried
    p = pick(topo, 24, 64, loop="layer_major")
    assert p.status == "refused" and why in " ".join(p.refusal["reasons"]) and not any("more device memory" in s for s in p.refusal["suggestions"]), p.refusal

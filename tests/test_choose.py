"""How a settled recipe is run on a machine: the table of made-up machines on file (docs/CHOICES.md), and what must hold on any."""
import inspect
import json
import os
import pathlib
import re
from dataclasses import replace

import pytest

from loggetta import Constraints
from loggetta.backends import experts4bit
from loggetta.choose import choose
from loggetta.data import TrainingData
from loggetta.hardware import Fact
from loggetta.pace import Way
from loggetta.plan import GiB, ExecutionPlan, Workload
from loggetta.planner import _observed, plan
from loggetta.recipe import freeze_recipe

tr = pytest.importorskip("transformers")
pytest.importorskip("experts4bit_qlora.recipe")
from loggetta.model import describe_model  # noqa: E402
from test_planner import hw  # noqa: E402

TABLE = pathlib.Path(__file__).parent.parent / "docs" / "CHOICES.md"
OPTIONS = TrainingData("rows.jsonl", format="chat", shuffle=True).to_dict()
CARDS, HOSTS, ROWS = (8, 10, 12, 16, 24, 32, 48, 80), (16, 32, 64, 128), (512, 2048, 8192)


REAL_ESTIMATE = experts4bit.estimate


def machine(card, host, link=(4, 16), used=0.04):
    """A made-up machine with ``used`` of the card and 15% of the host memory already taken."""
    m = hw(card * (1 - used), host * 0.85)
    gen, width = (Fact(v, "reported") for v in link)
    return replace(m, gpus=(replace(m.gpus[0], memory_total=Fact(card * GiB, "reported"), pcie_gen_max=gen, pcie_gen_current=gen, pcie_width_max=width, pcie_width_current=width),))


def data(longest=2000, n=4000):
    """The profile of a chat dataset: three examples of the longest length, the others short."""
    return {"rows": n, "tokens": n * 300, "loss_tokens": n * 150, "packing_mode": "isolated", "options": OPTIONS, "loss_mode": "assistant",
            "loss": "assistant turns", "source": {"kind": "local"}, "format": "chat", "split": "train",
            "lengths": {"p50": 300, "p90": 300, "p99": 300, "max": longest}, "longest": [[7, longest], [8, longest], [9, longest]],
            "cuts": [{"seq_len": k, "examples": 3, "tokens": 3 * (longest - k), "loss_tokens": 3 * (longest - k)}
                     for k in (512, 1024, 2048, 4096) if k < longest]}


def packed(profile, seq_len):
    return {**profile, "packed": {"seq_len": seq_len, "rows": 9000, "efficiency": 0.9, "truncated_examples": 0}}


def qwen(**other):
    """Qwen3-30B-A3B's published shape; no weights."""
    return describe_model(tr.Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"], hidden_size=2048, intermediate_size=6144, moe_intermediate_size=768, num_experts=128,
        num_experts_per_tok=8, num_hidden_layers=48, num_attention_heads=32, num_key_value_heads=4, head_dim=128, vocab_size=151936,
        max_position_embeddings=40960, decoder_sparse_step=1, **other))


@pytest.fixture(scope="module")
def topo():
    return qwen()


def one_price_each():
    """An estimate that takes each price once: it depends on the setup and the work, its loss in chunks or not, and layer by layer on the
    card's size in GiB."""
    real, seen = experts4bit.estimate, {}

    def estimate(topology, setup, w, card_bytes=None):
        key = (id(topology), json.dumps(setup, sort_keys=True), w.optimizer, w.loop, w.loss_in_chunks, *experts4bit.held_at_once(w),
               -(-card_bytes // 2**30) if w.loop == "layer_major" else 0)
        return seen[key] if key in seen else seen.setdefault(key, real(topology, setup, w, card_bytes))

    return estimate


@pytest.fixture(scope="module", autouse=True)
def remembered():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(experts4bit, "estimate", one_price_each())
        yield


@pytest.fixture
def layer_major(topo):
    why = experts4bit.layer_major_refusal(topo)
    if why:
        pytest.skip(why)


def pick(topo, card, host, row=2048, link=(4, 16), constraints=Constraints(), recipe=None, used=0.04, **k):
    profile = data(row)
    recipe = recipe or freeze_recipe(profile, context=40960)
    return choose(topo, machine(card, host, link, used), recipe, constraints, data_profile=packed(profile, recipe.seq_len), **k)


ON_FILE = {}


def filed(topo, card, host, row):
    """The choice in one cell of the table, made once for all the tests that read it: a card in a server without a screen."""
    key = card, host, row
    return ON_FILE[key] if key in ON_FILE else ON_FILE.setdefault(key, pick(topo, card, host, row, used=0.02))


def cell(p) -> str:
    if p.status == "refused":
        fits = next((s.split()[1] for s in p.refusal["suggestions"] if s.startswith("--seq")), None)
        return f"refused; {int(fits):,} tokens fit" if fits else "refused"
    w, s = p.workload, p.selected.setup
    return ", ".join(["in one go" if w.grad_accum == 1 else f"{w.grad_accum} parts" + (", layer by layer" if w.loop == "layer_major" else ""),
                      "experts on the card" if s["expert_residency"] == "device" else "experts in host memory",
                      *(["4-bit attention"] if s["attn_4bit"] else [])])


def table(topo) -> list:
    out = []
    for card in CARDS:
        same = {}
        for host in HOSTS:
            same.setdefault(tuple(cell(filed(topo, card, host, row)) for row in ROWS), []).append(str(host))
        out += [f"| {card} | {', '.join(hosts)} | " + " | ".join(cells) + " |" for cells, hosts in same.items()]
    return out


def test_the_table_on_file_is_what_is_chosen(topo, layer_major):
    """A change here is a change of what users get: read it, then run this file to write the new rows."""
    on_file = [x for x in TABLE.read_text().splitlines() if x.startswith("| ") and x[2].isdigit()]
    assert table(topo) == on_file


@pytest.mark.parametrize("card,host", [(8, 32), (12, 32), (12, 64), (24, 64), (48, 128)])
def test_the_link_changes_the_time_and_not_the_choice(topo, card, host):
    slow, fast = (pick(topo, card, host, link=k) for k in ((3, 4), (5, 16)))
    assert (slow.workload, slow.selected and slow.selected.setup) == (fast.workload, fast.selected and fast.selected.setup)


@pytest.mark.parametrize("row", ROWS)
def test_a_choice_keeps_every_margin_and_the_recipe(topo, row):
    """In every cell of the table: inside both budgets, the same rows in the same updates, and the same recipe digest. Attention in
    4 bits, the one exception, has a digest of its own."""
    digests, steps, cells = {}, set(), 0
    for card in CARDS:
        for host in HOSTS:
            p = filed(topo, card, host, row)
            if p.status == "refused":
                continue
            s, b, w = p.selected, p.budget, p.workload
            assert s.device_bytes + b["headroom"] <= b["device"] and s.host_bytes + b["host_headroom"] <= b["host"]
            assert b["host_headroom"] >= GiB
            assert (w.rows_per_update, w.seq_len) == (8192 // row, row)
            steps.add((w.steps, w.total_rows, w.seed, w.learning_rate))
            digests.setdefault(s.setup["attn_4bit"], set()).add(p.provenance["recipe_sha256"])
            cells += not s.setup["attn_4bit"]
    assert len(steps) == 1 and len(digests[False]) == 1 and cells >= 16
    assert digests.get(True, set()).isdisjoint(digests[False]) and len(digests.get(True, "1")) == 1


def order(p):
    return (*experts4bit.learned_rank(p.selected.setup), *experts4bit.update_rank(p.selected.setup, p.workload))


def test_more_memory_is_never_a_worse_way(topo):
    for host in HOSTS:
        for row in ROWS:
            ranks = [order(p) for p in (filed(topo, c, host, row) for c in CARDS) if p.selected]
            assert ranks == sorted(ranks, reverse=True) and ranks


def test_4_bit_attention_only_when_nothing_else_fits(topo):
    """Wherever it is chosen, no other way fits; wherever it would only be faster, one line says how to ask for it."""
    plain, hinted = Constraints(fixed={"attn_4bit": False}), 0
    for card in CARDS:
        for row in ROWS:
            p = filed(topo, card, 32, row)
            if p.status == "refused":
                continue
            line = [r for r in p.reasons if "--fix attn_4bit=true" in r]
            if p.selected.setup["attn_4bit"]:
                assert pick(topo, card, 32, row, constraints=plain).status == "refused" and not line
                continue
            asked = pick(topo, card, 32, row, constraints=Constraints(fixed={"attn_4bit": True}))
            quicker = experts4bit.update_rank(asked.selected.setup, asked.workload)[:3] < order(p)[1:4]
            assert bool(line) == quicker and len(line) <= 1
            hinted += quicker
            if line:
                assert "slightly different weights" in line[0]
    assert hinted


def test_given_settings_are_kept(topo, layer_major):
    assert pick(topo, 48, 128, micro_batch=1).workload.grad_accum == 4
    p = pick(topo, 48, 128, loop="layer_major")
    assert p.workload.loop == "layer_major" and p.selected.setup["expert_residency"] == "host"
    p = pick(topo, 48, 128, constraints=Constraints(expert_residency=("host",), fixed={"r": 16}))
    assert p.selected.setup["r"] == 16 and p.selected.setup["expert_residency"] == "host"
    with pytest.raises(ValueError, match="at least two parts"):
        pick(topo, 48, 128, micro_batch=4, loop="layer_major")


def test_the_choice_says_what_it_picked_and_why(topo, layer_major):
    p = pick(topo, 12, 32)
    said = "\n".join(p.reasons)
    assert "an update's 4 row(s): 1 row(s) at a time, 4 parts, layer by layer" in said and "next in line: " in said
    needs = re.search(r"experts on the card would save the copies, but the smallest such way needs ([\d.]+) GiB", said)
    assert float(needs[1]) > 16                                             # the experts alone are 15 GiB
    choice = p.provenance["choice"]
    assert any(t["fits"] for t in choice["tried"]) and choice["next"]["fits"]
    first, *others = Way.from_plan(p)                                       # what a run may change to with this model loaded
    assert (first.micro_batch, first.grad_accum, first.loop, first.device_bytes) == (1, 4, "layer_major", p.selected.device_bytes)
    assert any(x.device_bytes < first.device_bytes and x.loop == "stock" for x in others) and len({first, *others}) == len(others) + 1
    assert ExecutionPlan.from_dict(json.loads(p.to_json())).to_json() == p.to_json()


def test_a_row_that_does_not_fit_is_refused_with_lengths_that_do(topo):
    """Never a silent cut: the rows that cause it come first, and the length offered really fits."""
    p = pick(topo, 8, 32, row=8192)
    assert p.status == "refused"
    first, second = p.refusal["reasons"][:2]
    assert first.startswith("3 of 4,000 examples are longer than ") and "row 7 (8,192 tokens)" in first and "this machine holds rows of" in first and "and no longer usual length" in first
    assert "no way to run an update of 1 row(s) of 8,192 tokens fits" in second
    every = [pick(topo, 80, 128, row=8192, micro_batch=1, constraints=Constraints(fixed={"expert_residency": r, "attn_4bit": True}))
             for r in ("host", "device")]
    least = min(c.device_bytes for q in every for c in (q.selected, *q.alternatives) if c.device_bytes > GiB)
    assert f"device {least / GiB:.2f} + headroom" in second                  # the closest way is the one that needs least
    offered = int(p.refusal["suggestions"][0].split()[1])
    assert "cuts 3 example(s) and leaves out" in p.refusal["suggestions"][0]
    shorter = freeze_recipe(data(8192), context=40960, seq_len=offered)
    assert pick(topo, 8, 32, row=8192, recipe=shorter).status == "feasible"


@pytest.mark.parametrize("card,own", [(8, dict(micro_batch=4)), (8, dict(micro_batch=2)), (8, {}), (6, dict(micro_batch=1))])
def test_every_row_length_offered_fits_with_the_settings_given(topo, card, own):
    """The same command with nothing changed but ``--seq``: the user's split is kept, so it may hold less than a free choice."""
    p = pick(topo, card, 64, row=2048, **own)
    assert p.status == "refused"
    offered = [int(s.split()[1]) for s in p.refusal["suggestions"] if s.startswith("--seq ")]
    for n in (512, 1024):
        recipe = freeze_recipe(data(2048), context=40960, seq_len=n)
        fits = recipe.rows_per_update % own.get("micro_batch", 1) == 0 and pick(topo, card, 64, row=2048, recipe=recipe, **own).status == "feasible"
        assert fits == (n in offered), n


@pytest.mark.parametrize("card,own,typed,room", [(8, dict(micro_batch=4), "--micro-batch 4", 512), (8, dict(micro_batch=1), None, None),
                                                (9, dict(micro_batch=4, loop="stock"), "--micro-batch 4 and --loop stock", 2048), (9, dict(loop="layer_major"), "--loop layer-major", 2048), (4, dict(micro_batch=4), None, None)])
def test_a_setting_that_stands_in_the_way_is_named(topo, layer_major, card, own, typed, room):
    """Rows that fit once the user's split is left out are not called rows that do not fit; and a setting that changes nothing is not blamed."""
    p = pick(topo, card, 64, row=2048, **own)
    free = pick(topo, card, 64, row=2048)
    said = " ".join([*(p.refusal or {}).get("reasons", ()), *(p.refusal or {}).get("suggestions", ())])
    assert p.status == "refused" and ((f"with {typed}" in said and f"leave out {typed}: then rows of {room:,} tokens fit" in said)
                                      if typed else "leave out" not in said)
    assert (free.status == "feasible") == (room == 2048)


def test_a_refusal_that_is_not_about_memory_says_what_it_is_about(topo, layer_major):
    p = pick(topo, 48, 128, loop="layer_major", constraints=Constraints(expert_residency=("device",)))
    assert p.refusal["reasons"] == ["layer by layer refuses experts on the card: there are no copies to save"] and not p.refusal["suggestions"]
    p = pick(topo, 12, 64, constraints=Constraints(target_s_per_step=0.01))
    first, offer = p.refusal["reasons"][0], p.refusal["suggestions"][0]
    assert first.startswith("no way that fits reaches 0.01 s a step: host-to-device traffic alone needs") and "row length" not in p.render()
    seconds = float(offer.split()[1])
    assert pick(topo, 12, 64, constraints=Constraints(target_s_per_step=seconds)).status == "feasible"
    assert pick(topo, 12, 64, constraints=Constraints(target_s_per_step=seconds - 0.02)).status == "refused"


def test_memory_that_cannot_be_read_is_called_that(topo):
    m, unknown = machine(12, 64), Fact(None, "unknown", "the driver gave no answer")
    no_card, no_host = replace(m, gpus=(replace(m.gpus[0], memory_free=unknown),)), replace(m, host=replace(m.host, memory_available=unknown))
    for hardware, what, option, budget in ((no_card, "the free memory of Test GPU", "--vram", "vram_budget"),
                                           (no_host, "this machine's free memory", "--ram", "ram_budget")):
        recipe = freeze_recipe(data(512), context=40960)
        known = dict(data_profile=packed(data(512), recipe.seq_len))
        p = choose(topo, hardware, recipe, **known)
        assert p.refusal["reasons"] == [f"{what} could not be read, so no plan can be checked against it"]
        assert p.refusal["suggestions"] == [f"{option} N: the GiB this run may use"] and " 0.00 GiB" not in p.render()
        assert choose(topo, hardware, recipe, Constraints(**{budget: 40 * GiB}), **known).status == "feasible"


@pytest.mark.parametrize("setting", ["attention_dropout", "router_jitter_noise"])
def test_a_model_that_draws_random_numbers_is_not_run_layer_by_layer(layer_major, setting):
    """The layer-major step refuses it at the first update: the plan must not send the run there."""
    noisy = qwen(**{setting: 0.1})
    assert f"{setting} 0.1" in experts4bit.layer_major_refusal(noisy)
    p = pick(noisy, 12, 64)
    assert p.status == "feasible" and {t["loop"] for t in p.provenance["choice"]["tried"]} == {"stock"}


def test_layer_by_layer_without_a_dataset_is_held_to_the_same_rules(topo, layer_major):
    dense = describe_model(tr.Qwen3Config(architectures=["Qwen3ForCausalLM"], num_hidden_layers=2))
    w = Workload(seq_len=512, micro_batch=1, grad_accum=4, loop="layer_major")
    assert "only a mixture-of-experts model takes it" in plan(dense, machine(24, 64), w).refusal["reasons"][0]
    assert "at least two parts" in plan(topo, machine(24, 64), replace(w, grad_accum=1)).refusal["reasons"][0]
    assert plan(topo, machine(24, 64), w).status == "feasible"


def test_a_receipt_of_one_loop_or_loss_does_not_speak_for_the_other(topo, layer_major):
    p = pick(topo, 12, 64)
    assert p.workload.loop == "layer_major"
    seen = {"run_id": "r1", "status": "OK", "model": p.model, "setup": p.selected.setup, "hardware": p.hardware,
            "measured": {"device_peak_bytes": GiB}, "workload": {"loop": "layer_major", "grad_accum": p.workload.grad_accum, "loss_in_chunks": True,
                                                                "tokens_per_microbatch": p.workload.tokens_per_microbatch}}
    at = [topo.model, p.selected.setup]
    gpu = machine(12, 64).gpus[0]
    assert _observed([seen], *at, p.workload, gpu) is seen
    assert _observed([seen], *at, replace(p.workload, loop="stock"), gpu) is None
    assert _observed([seen], *at, replace(p.workload, grad_accum=2), gpu) is None
    assert p.workload.loss_in_chunks and _observed([seen], *at, replace(p.workload, loss_in_chunks=None), gpu) is None
    stock = {**seen, "workload": {k: v for k, v in seen["workload"].items() if k not in ("loop", "loss_in_chunks")}}      # from before either was recorded
    assert _observed([stock], *at, p.workload, gpu) is None
    assert _observed([stock], *at, replace(p.workload, loop="stock", loss_in_chunks=None), gpu) is stock


def test_a_dense_model_gets_the_split_that_fits_and_a_refused_one_its_reason():
    dense = describe_model(tr.Qwen3Config(
        architectures=["Qwen3ForCausalLM"], hidden_size=5120, intermediate_size=17408, num_hidden_layers=40, num_attention_heads=40,
        num_key_value_heads=8, head_dim=128, vocab_size=151936, max_position_embeddings=40960))
    big, small = pick(dense, 80, 128), pick(dense, 16, 64)
    assert {t["loop"] for t in big.provenance["choice"]["tried"]} == {"stock"} and len(big.provenance["choice"]["tried"]) == 3
    assert big.workload.grad_accum == 1 and big.selected.backend == "dense" and small.workload.rows_per_update == 4
    with pytest.raises(ValueError, match="--loop layer-major cannot run here: only .* mixture-of-experts"):
        pick(dense, 80, 128, loop="layer_major")
    p = pick(describe_model(tr.GPT2Config(architectures=["GPT2LMHeadModel"])), 80, 128)
    assert p.status == "refused" and "choice" not in p.provenance


def test_a_plan_says_nothing_of_lengths_that_it_priced(topo):
    """A shorter part can need more: experts4bit-qlora adds that to its price, or warns where it is told that all have one length. Loggetta
    prices each length that the run will have, by itself, so its plan does neither."""
    from experts4bit_qlora.recipe import QLoRASetup, estimate_qlora_footprint

    recipe, said = freeze_recipe(data(1000), context=40960), set()
    alone = {"fixed_length": True} if "fixed_length" in inspect.signature(estimate_qlora_footprint).parameters else {}
    for m in (1, 2, 4, 8):
        w = recipe.workload(m)
        w = replace(w, steps=100, rows=99 * w.rows_per_update + 5)                      # the last update holds 5 rows
        p = plan(topo, machine(48, 64), w, Constraints(expert_residency=("host",)))
        assert p.status == "feasible" and not [u for u in p.selected.unmodelled if "shorter" in u], m
        assert "a shorter micro-batch" not in p.to_json(), m
        fp = estimate_qlora_footprint(topo, QLoRASetup(**p.selected.setup), tokens_per_microbatch=w.tokens_per_microbatch, **alone)
        said |= {m for u in fp.unmodelled if "micro-batches shorter than" in u}
    if experts4bit.layer_major_refusal(topo) is None:                                   # releases that have the warning
        assert said >= {2, 4, 8}, "the package words its warning in another way: change what experts4bit.py looks for"


def test_too_little_host_memory_is_refused(topo):
    """The experts alone are 15 GiB: a 16 GB host cannot keep them, whatever the card or the row length."""
    for card in (8, 12, 24):
        for row in ROWS:
            p = filed(topo, card, 16, row)
            assert p.status == "refused" and "GiB > budget 13.60 GiB" in " ".join(p.refusal["reasons"])
            assert not any(s.startswith("--seq") for s in p.refusal["suggestions"])
            more = float(next(s for s in p.refusal["suggestions"] if "more host memory" in s).split()[0])
            for extra, enough in ((more + 0.01, True), (more - 0.02, False)):       # that much, margin included, and no less
                q = pick(topo, card, (13.6 + extra) / 0.85, row)
                held = [c for c in (q.selected, *q.alternatives) if c and c.setup["expert_residency"] == "host"
                        and not any(r.startswith("host ") for r in c.rejected)]
                assert bool(held) == enough


def test_choosing_leaves_no_trace(topo, monkeypatch):
    """A pure function: the same answer twice, and neither the environment nor torch's random state moves."""
    import torch

    monkeypatch.setattr(experts4bit, "estimate", REAL_ESTIMATE)              # the prices for real, not remembered
    env, rng = dict(os.environ), torch.get_rng_state()
    assert pick(topo, 12, 32).to_json() == pick(topo, 12, 32).to_json()
    assert dict(os.environ) == env and torch.equal(torch.get_rng_state(), rng)


def test_layer_by_layer_is_offered_only_where_it_can_be_priced_and_run(topo, monkeypatch):
    from experts4bit_qlora import recipe

    real = recipe.estimate_qlora_footprint
    monkeypatch.setattr(recipe, "estimate_qlora_footprint", lambda topology, setup, *, tokens_per_microbatch, optimizer="adamw": real(
        topology, setup, tokens_per_microbatch=tokens_per_microbatch, optimizer=optimizer))
    assert "layer_major_microbatches" not in inspect.signature(recipe.estimate_qlora_footprint).parameters
    p = pick(topo, 24, 64)
    assert p.status == "feasible" and {t["loop"] for t in p.provenance["choice"]["tried"]} == {"stock"}
    with pytest.raises(ValueError, match="--loop layer-major cannot run here: this experts4bit-qlora"):
        pick(topo, 24, 64, loop="layer_major")


if __name__ == "__main__":                       # writes the rows of docs/CHOICES.md
    experts4bit.estimate = one_price_each()
    lines = [x for x in TABLE.read_text().splitlines() if not (x.startswith("| ") and x[2].isdigit())]
    at = next(i for i, x in enumerate(lines) if x.startswith("|---")) + 1
    TABLE.write_text("\n".join(lines[:at] + table(qwen()) + lines[at:]) + "\n")


def test_train_says_what_it_picked_in_a_few_lines(topo, layer_major):
    p = filed(topo, 12, 64, 2048)
    text = p.brief()
    lines = text.splitlines()
    assert len(lines) <= 20 and "recipe, from the data alone" not in text
    for said in p.reasons[:p.provenance["choice"]["reasons"]]:                   # every reason for the recipe and the choice, in its words
        assert any(line.endswith(said.removeprefix("recipe, from the data alone: ")) for line in lines), said
    assert "an estimate, not a guarantee" in text
    assert not any(r in text for r in p.reasons[p.provenance["choice"]["reasons"]:])       # the rest is in the whole plan
    assert "12 GB: experts on host" in text
    refused = replace(filed(topo, 8, 64, 8192), data_profile=None)
    assert refused.status == "refused" and refused.brief() == refused.render()             # a refusal is said in full

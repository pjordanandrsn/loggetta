"""A run measures on its own updates, forecasts its end, and steps down when memory runs out, without losing or repeating an update."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from loggetta import Workload
from loggetta.pace import KEEP_AT, PROBE_SHARE, TRIAL_FROM, OutOfMemory, Rows, Runner, Way, clock_text, out_of_memory

A, B, C = Way(2, 2, "layer_major", 10_000), Way(4, 1, "stock", 14_000), Way(1, 4, "stock", 8_000)
FULL = "CUDA out of memory. Tried to allocate 20.00 MiB."
SAID = f"RuntimeError: {FULL}"


def rows_of(steps=120, seq=8, per_update=4, last=None, trained=None, several=()):
    """Rows for ``steps`` updates; ``trained`` = {row: its trained tokens} where not all, ``several`` = rows with more than one example."""
    n = (steps - 1) * per_update + (last or per_update)
    w = Workload(seq_len=seq, micro_batch=2, grad_accum=per_update // 2, steps=steps, rows=n)
    masks = np.ones((n, seq), dtype=np.uint8)
    for r, k in (trained or {}).items():
        masks[r] = 0
        masks[r, 1:1 + k] = 1
    positions = np.tile(np.arange(seq), (n, 1))
    for r in several:
        positions[r, 4:] = np.arange(seq - 4)
    return Rows(w, masks, positions, block=7)


class Machine:
    """Runs updates on paper: seconds per token for each way, and the calls that run out of memory."""

    def __init__(self, rows, ways, pace, fails=lambda call, step, way: False, error=RuntimeError(FULL), wasted=0.0, **k):
        self.rows, self.pace, self.fails, self.now, self.error, self.wasted, self.lost = rows, pace, fails, 1000.0, error, wasted, 0.0
        self.drawn, self.began = 0, []                         # the random numbers drawn so far, and as each call found them
        self.ran, self.said, self.told, self.cleared, self.done = [], [], [], [], []
        self.runner = Runner(ways, rows, self._run, clear=self.cleared.append, random=self._random, changed=lambda way, why: self.told.append((len(self.ran), way, why)),
                             started=900.0, clock=lambda: self.now, log=lambda s, flush: self.said.append(s), **k)

    def _random(self):
        drawn = self.drawn
        return lambda: setattr(self, "drawn", drawn)

    def _run(self, step, way):
        self.ran.append((step, way))
        self.began.append(self.drawn)
        self.drawn += 1
        if self.fails(len(self.ran), step, way):
            self.lost += self.wasted
            raise self.error
        return 1.0

    def train(self, start=0):
        for step in range(start, self.rows.workload.steps):
            assert self.runner.update(step) == 1.0
            way = self.ran[-1][1]
            seconds, self.lost = self.pace[way] * self.rows.tokens(step) + self.lost, 0.0
            self.now += seconds
            self.done.append((step, way))
            self.runner.finished(step, seconds)
        return self.runner.record()


def test_the_kinds_the_first_update_did_not_hold():
    """One example or several, more trained tokens, and the smaller last update; each once, where there is most of it."""
    alike = rows_of()
    assert alike.kinds(2, 0) == []
    # update 2 and 5 hold rows with several examples, 5 in both its parts; the last update has one row, a part of another size
    assert rows_of(several=(8, 20, 23), last=1).kinds(2, 0) == [5, 119]
    assert rows_of(several=(8, 20, 23), last=1).kinds(4, 0) == [2, 119]
    few = rows_of(trained={r: 2 for r in range(480) if r != 40})
    assert few.kinds(1, 0) == [10]                                           # more trained tokens in one part than update 1 had
    nothing = rows_of(trained={r: 0 for r in range(476, 480)}, several=(478,))
    assert nothing.kinds(2, 0) == [] and nothing.tokens(119) == 0 and nothing.tokens(3) == 32


def test_a_short_run_only_trains():
    m = Machine(rows_of(steps=TRIAL_FROM - 1), [A, B, C], {A: 0.1})
    r = m.train()
    assert m.ran == [(s, A) for s in range(TRIAL_FROM - 1)] == m.done and len(r["ways"]) == 1
    assert [f["after_update"] for f in r["forecasts"]] == [4]
    m = Machine(rows_of(steps=PROBE_SHARE - 1, several=(9,)), [A], {A: 0.1})  # one probe would be more than its share
    assert m.train()["probed_updates"] == 0 and len(m.ran) == PROBE_SHARE - 1
    assert Machine(rows_of(steps=3), [A], {A: 0.1}).train()["forecasts"] == []


def test_the_first_updates_measure_and_the_faster_way_is_kept():
    """Update 1, the other kinds, updates 2 to 5, then 6 to 9 in the next way in line. Every update trains once, in order."""
    m = Machine(rows_of(several=(9, 11, 400)), [A, B, C], {A: 0.1, B: 0.08}, hours=0.01)
    r = m.train()
    assert [s for s, _ in m.done] == list(range(120))
    assert m.ran[:3] == [(0, A), (2, A), (1, A)] and [w for _, w in m.done[:9]] == [A] * 5 + [B] * 4
    assert m.ran[10] == (100, B)                                             # the way that is kept tries the kinds still to come
    assert {w for _, w in m.done[9:]} == {B} and [w for _, w, _ in m.told] == [A, B]
    assert [(u["from_update"], u["to_update"], u["why"]) for u in r["ways"]] == [(1, 5, "chosen"), (6, 120, "trial")]
    assert "1.25 times as fast" in r["ways"][1]["kept"] and r["chosen_way_held"]
    f, = r["forecasts"]
    assert f["after_update"] == 9 and f["seconds_per_token"] == pytest.approx(0.08)
    assert f["total_seconds"] == pytest.approx(m.now - 900.0)                # a steady machine: the forecast is what it took
    assert any("to the last update" in s for s in m.said) and f["saves_seconds"] is None and any("more than the 0.01 h you gave" in s and "goes on" in s for s in m.said)


def test_saves_are_part_of_the_forecast_when_their_time_is_known():
    m = Machine(rows_of(steps=60), [A], {A: 0.1}, later=lambda seconds: seconds / 10)
    f, = m.train()["forecasts"]
    assert f["saves_seconds"] == pytest.approx(f["updates_seconds"] / 10) and any("to saved adapter" in s for s in m.said)
    assert f["total_seconds"] == pytest.approx(f["elapsed_seconds"] + 1.1 * f["updates_seconds"])


def test_a_trial_that_is_not_clearly_faster_changes_nothing():
    for pace in (0.1 * (KEEP_AT + 0.01), 0.3):
        m = Machine(rows_of(), [A, B, C], {A: 0.1, B: pace})
        r = m.train()
        assert [w for _, w in m.done] == [A] * 4 + [B] * 4 + [A] * 112 and m.told == [(0, A, "chosen")]
        assert r["forecasts"][0]["way"]["loop"] == "layer_major" and [u["from_update"] for u in r["ways"]] == [1, 5, 9]


def test_five_percent_is_the_line():
    """As the page says; not by the constant's name, so that a changed constant shows."""
    for pace, kept in ((0.097, False), (0.094, True)):
        m = Machine(rows_of(), [A, B], {A: 0.1, B: pace})
        m.train()
        assert (m.done[-1][1] == B) == kept


class Drift(RuntimeError):
    """Stands in for the layer-by-layer step's own errors."""


OWN = (NotImplementedError, Drift)


@pytest.mark.parametrize("error", [Drift("layer 3 differs"), NotImplementedError("dropout is on")])
@pytest.mark.parametrize("at", [4, 6, 100])
def test_a_trial_whose_step_refuses_goes_back_too(error, at):
    """In its first update, in a later one, or on another kind of row at its end: the run is the one it was without it."""
    m = Machine(rows_of(several=() if at < 100 else (400,)), [B, A, C], {B: 0.1, A: 0.05}, fails=lambda n, s, w: w == A and s == at, error=error, refusals=OWN)
    r = m.train()
    assert [s for s, _ in m.done] == list(range(120)) and m.done[-1][1] == B and m.told == [(0, B, "chosen")]
    assert not r["out_of_memory"]["any"] and r["chosen_way_held"] and len(r["forecasts"]) == 1
    note, = r["errors"]
    assert (note["update"], note["while"], note["memory"]) == (at + 1, "trial", False) and str(error) in note["error"]
    assert any(note["error"] in s and "fail" in s for s in m.said)


@pytest.mark.parametrize("error", [TypeError("a bug"), ValueError("non-finite loss"), RuntimeError("CUDA error: uncorrectable ECC error encountered"),
                                   RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite"), OSError("checksum differs")])
@pytest.mark.parametrize("ways,at", [((A, B, C), 0), ((A, B, C), 50), ((B, A, C), 4), ((A, B, C), 4), ((A, B, C), 100)])
def test_a_fault_of_the_card_the_data_or_the_code_stops_the_run(error, ways, at):
    """In the chosen way, in a trial of either loop, or on a row tried ahead of its turn: no other way is tried on top of it."""
    m = Machine(rows_of(several=() if at < 100 else (400,)), list(ways), {A: 0.1, B: 0.2, C: 0.3}, fails=lambda n, s, w: s == at, error=error, refusals=OWN)
    with pytest.raises(type(error)) as stopped:
        m.train()
    assert stopped.value is error and not m.runner.errors and [s for s, _ in m.ran].count(at) == 1


def test_the_layer_by_layer_step_that_refuses_an_update_hands_it_to_the_stock_loop():
    """Its checks come before any weight changes, and the stock loop needs none of them. A way the user typed is not replaced."""
    refuse = dict(fails=lambda n, s, w: w == A and s == 0, error=NotImplementedError("dropout is on"), refusals=OWN)
    m = Machine(rows_of(), [A, B, C], {A: 0.1, B: 0.2, C: 0.3}, **refuse)
    r = m.train()
    assert [s for s, _ in m.done] == list(range(120)) and A not in {w for _, w in m.done} and m.done[0][1] == B
    assert not r["out_of_memory"]["any"] and not r["chosen_way_held"] and r["errors"][0]["error"] == "NotImplementedError: dropout is on"
    assert any("in update 1, before that update changed any weight. The run goes on with all rows at once" in s and "dropout is on" in s
               for s in m.said) and len(m.told) == 2
    with pytest.raises(NotImplementedError):
        Machine(rows_of(), [A], {A: 0.1}, **refuse).train()
    for ways in ([B, A], [A, B, C]):                                         # the stock loop's error is no refusal, in a trial of it neither
        with pytest.raises(NotImplementedError):
            Machine(rows_of(), ways, {A: 0.1}, **{**refuse, "fails": lambda n, s, w: w == B}).train()


def test_out_of_memory_after_a_refusal_names_both():
    def run(step, way):
        raise Drift("layer 3 differs") if way == A else RuntimeError(FULL)

    m = Machine(rows_of(), [A, C], {}, refusals=OWN)
    m.runner._run = run
    with pytest.raises(OutOfMemory) as stopped:
        m.runner.update(0)
    said = str(stopped.value)
    assert "Tried: 1 row(s) at a time, 4 parts. Before that, 2 row(s) at a time, 2 parts, layer by layer stopped in update 1" in said
    assert "Drift: layer 3 differs" in said and said.endswith(SAID)


def test_a_trial_that_runs_out_of_memory_goes_back():
    """Not a step down: the same update is done again in the way that held."""
    m = Machine(rows_of(), [A, B, C], {A: 0.1, B: 0.05}, fails=lambda n, s, w: w == B and s == 6)
    r = m.train()
    assert [w for _, w in m.done] == [A] * 4 + [B] * 2 + [A] * 114 and m.ran[6:8] == [(6, B), (6, A)]
    assert r["out_of_memory"] == {"probe": 0, "trial": 1, "training": 0, "any": True} and r["chosen_way_held"] and m.told == [(0, A, "chosen")]
    assert r["forecasts"][0]["after_update"] == 6 and any("back to 2 row(s) at a time" in s for s in m.said)


def test_a_faster_way_must_hold_the_other_kinds_of_rows_too():
    m = Machine(rows_of(several=(400,)), [A, B, C], {A: 0.1, B: 0.05}, fails=lambda n, s, w: w == B and s == 100)
    r = m.train()
    assert [w for _, w in m.done] == [A] * 5 + [B] * 4 + [A] * 111 and m.told == [(0, A, "chosen")] and r["out_of_memory"]["trial"] == 1


def test_an_update_that_runs_out_of_memory_is_done_again_whole():
    """In the fastest way that is priced lower; the record is told before its first use; it holds for the rest of the run."""
    m = Machine(rows_of(), [A, B, C], {A: 0.1, B: 0.2, C: 0.3}, fails=lambda n, s, w: s == 50 and w == A)
    r = m.train()
    assert [s for s, _ in m.done] == list(range(120)) and [w for _, w in m.done[50:]] == [C] * 70
    assert (50, A) in m.ran and m.ran.count((50, C)) == 1 and m.told[1:] == [(m.ran.index((50, C)), C, SAID)] and True in m.cleared
    assert r["out_of_memory"]["training"] == 1 and not r["chosen_way_held"]
    assert (r["ways"][-1]["from_update"], r["ways"][-2]["to_update"]) == (51, 50)
    assert any("out of memory in update 51" in s.lower() and "done again, whole" in s and FULL in s for s in m.said)
    assert r["errors"] == [{"update": 51, "while": "training", **A.to_dict(), "memory": True, "error": SAID}]


def test_the_update_that_is_done_again_finds_the_random_state_it_had():
    """After a failure in training, in a trial, and while trying rows: whatever was drawn before it is drawn again."""
    for fails, several in ((lambda n, s, w: s == 50 and w == A, ()), (lambda n, s, w: s == 6 and w == B, ()), (lambda n, s, w: s == 100 and w == A, (400,))):
        m = Machine(rows_of(several=several), [A, B, C], {A: 0.1, B: 0.2, C: 0.3}, fails=fails)
        m.train()
        assert m.drawn == 120                                                # one draw an update, as if nothing had failed
        first = {}
        for (step, _), began in zip(m.ran, m.began):
            if step != 100 or not several:
                assert first.setdefault(step, began) == began == step


def test_a_later_step_down_is_timed_and_forecast_again():
    """The old forecast was for the way that no longer runs. The new one holds, and the warning about --hours is given anew."""
    m = Machine(rows_of(), [A, C], {A: 0.1, C: 0.7}, fails=lambda n, s, w: s == 50 and w == A, wasted=40.0, hours=0.25)
    r = m.train()
    old, new = r["forecasts"]
    assert old["way"] == A.to_dict() and new["way"] == C.to_dict() and (old["after_update"], new["after_update"]) == (8, 54)
    assert old["total_seconds"] < 900 < 0.9 * (m.now - 900) and new["seconds_per_token"] == pytest.approx(0.7)
    assert new["total_seconds"] == pytest.approx(m.now - 900.0)
    assert sum("no longer holds" in s for s in m.said) == sum("New forecast" in s for s in m.said) == sum("more than the 0.25 h" in s for s in m.said) == 1
    late = Machine(rows_of(), [A, C], {A: 0.1, C: 0.7}, fails=lambda n, s, w: s == 117 and w == A)
    assert len(late.train()["forecasts"]) == 1 and any("Too few updates are left" in s for s in late.said)


def test_the_update_that_was_done_again_is_not_timed():
    """It holds the failed attempt too: here in the first updates, which the forecast is made from."""
    m = Machine(rows_of(steps=60), [A, C], {A: 0.1, C: 0.3}, fails=lambda n, s, w: s == 2 and w == A, wasted=500.0)
    f, = m.train()["forecasts"]
    assert f["seconds_per_token"] == pytest.approx(0.3) and f["after_update"] == 6


def test_a_kind_that_does_not_fit_shows_before_its_turn():
    m = Machine(rows_of(several=(400,)), [A, B, C], {A: 0.1, B: 0.2, C: 0.3}, fails=lambda n, s, w: s == 100 and w == A)
    r = m.train()
    assert m.ran[:3] == [(0, A), (100, A), (100, C)] and [w for _, w in m.done] == [A] + [C] * 119
    assert r["out_of_memory"]["probe"] == 1 and r["probed_updates"] == 2 and m.told[1:] == [(2, C, SAID)]
    m = Machine(rows_of(several=(400,)), [A, C], {A: 0.1}, fails=lambda n, s, w: s == 100)
    with pytest.raises(OutOfMemory, match="on a kind of row that comes later.*Tried: 2 row.*; 1 row"):
        m.train()
    assert [s for s, _ in m.done] == [0]                                     # refused after one update, not after a hundred


def test_with_no_way_left_the_run_stops_and_says_what_was_tried():
    m = Machine(rows_of(), [A], {A: 0.1}, fails=lambda n, s, w: s == 50)
    with pytest.raises(OutOfMemory, match="in update 51.*only way allowed.*without --micro-batch and --loop.*Tried to allocate"):
        m.train()
    m = Machine(rows_of(), [A], {A: 0.1})
    m.runner._run = lambda step, way: (_ for _ in ()).throw(RuntimeError("shapes do not match"))
    with pytest.raises(RuntimeError, match="shapes do not match"):
        m.runner.update(0)


def test_what_counts_as_the_card_out_of_memory():
    for text in (FULL, "CUDA error: out of memory", "CUDA driver error: out of memory", "Triton Error [CUDA]: out of memory",
                 "cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED", "CUDA_ERROR_OUT_OF_MEMORY: out of memory"):
        assert out_of_memory(RuntimeError(text)), text
    for error in (ValueError(FULL), RuntimeError("shapes do not match"), RuntimeError("the loader's worker ran out of memory"),
                  RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 8 bytes"), MemoryError("out of memory")):
        assert not out_of_memory(error), error
    torch = pytest.importorskip("torch")
    assert out_of_memory(torch.cuda.OutOfMemoryError("Allocation on device"))        # by its type, whatever it says


def test_a_continued_run_measures_nothing_again():
    m = Machine(rows_of(several=(9,)), [C, A, B], {C: 0.1}, measured=True)
    r = m.train(start=60)
    assert m.ran == [(s, C) for s in range(60, 120)] and r["ways"][0]["why"] == "continued" and r["forecasts"] == []


def test_a_failed_optimizer_step_goes_back_to_the_save():
    """Its caller restores what stood after update 40; the updates since then run again in a way that needs less."""
    m = Machine(rows_of(steps=60), [A, C], {A: 0.1, C: 0.3})
    m.train()
    m.runner.step_failed(59, RuntimeError(FULL), back_to=40)
    assert m.runner.way == C and m.told[-1][1] == C and "in the optimizer step of update 60, back to update 40" in m.told[-1][2]
    r = m.train(start=40)
    assert [(u["from_update"], u["to_update"]) for u in r["ways"]] == [(1, 59), (41, 60)] and r["out_of_memory"]["training"] == 1
    m = Machine(rows_of(), [A, C], {A: 0.1, C: 0.3})                         # in the very first update: it is measured again
    m.runner.update(0)
    m.runner.step_failed(0, RuntimeError(FULL), back_to=0)
    assert m.train()["forecasts"][0]["way"] == C.to_dict()


def test_time_in_words():
    assert [clock_text(s) for s in (5, 600, 3600, 33_900)] == ["5 s", "10 min", "1 h 00 min", "9 h 25 min"]


def test_a_way_that_ran_out_of_memory_teaches_the_planner_no_peak():
    from loggetta.planner import _observed

    w = Workload(seq_len=8, micro_batch=2, grad_accum=2, steps=3)
    seen = {"model": {"model": "org/m"}, "setup": {"r": 8}, "workload": {"tokens_per_microbatch": 16, "loop": "stock"}, "status": "OK",
            "hardware": {"gpu": {"name": None}}, "measured": {"device_peak_bytes": 1}}
    for held in (True, False):
        found = _observed([{**seen, "pace": {"chosen_way_held": held}}], "org/m", {"r": 8}, w, None)
        assert (found is not None) == held
    assert _observed([seen], "org/m", {"r": 8}, w, None) is seen


# ---- the real loop --------------------------------------------------------------------------------------------------------

def trained(model, rows, ways, monkeypatch, fail_at=None, steps=2, seed=0):
    """The weights after ``steps`` updates of the real loop; the attention call number ``fail_at`` runs out of memory."""
    torch = pytest.importorskip("torch")
    from transformers.models.qwen3_moe import modeling_qwen3_moe as q

    from loggetta.backends.experts4bit_train import train_loop

    real, calls = q.Qwen3MoeAttention.forward, []

    def forward(self, *a, **k):
        calls.append(1)
        if len(calls) == fail_at:
            raise torch.cuda.OutOfMemoryError(FULL)
        return real(self, *a, **k)

    blocks, masks, positions = rows
    m = copy.deepcopy(model)
    w = Workload(seq_len=blocks.shape[1], micro_batch=ways[0].micro_batch, grad_accum=ways[0].grad_accum, steps=steps, learning_rate=0.01)
    data = SimpleNamespace(blocks=blocks, mask=masks, positions=positions, info={})
    smi = SimpleNamespace(peak=0, samples=0, interval=0, anon_peak=0, shmem_peak=0, file_peak=0, required_peak=0)
    with monkeypatch.context() as patch:
        patch.setattr(q.Qwen3MoeAttention, "forward", forward)
        out = train_loop(m, list(m.parameters()), "tiny", w, smi, {}, prepared_data=data, device="cpu", log=lambda *a, **k: None,
                         frozen_digest=lambda model: {"none": 0}, pace={"ways": ways}, seed=seed)
    return out, [p.detach().clone() for p in m.parameters()]


@pytest.fixture(scope="module")
def tiny():
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    torch.manual_seed(5)
    model = transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
        hidden_size=32, intermediate_size=64, moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64, max_position_embeddings=64)).train()
    rng = np.random.default_rng(3)
    masks = (rng.random((16, 16)) < 0.6).astype(np.uint8)
    positions = np.tile(np.arange(16), (16, 1))
    positions[3, 9:] = np.arange(7)
    return model, (rng.integers(1, 64, (16, 16)), masks, positions)


@pytest.mark.parametrize("loop", ["stock", "layer_major"])
def test_a_failure_in_the_third_of_four_parts_leaves_nothing_behind(tiny, monkeypatch, loop):
    """The update that failed is dropped whole: afterwards the weights are, byte for byte, those of a run that never failed."""
    import torch

    if loop == "layer_major":
        layer_major = pytest.importorskip("experts4bit_qlora.engines.layer_major")
        if "position_ids" not in getattr(layer_major, "BATCH_KEYS", ()):
            pytest.skip("this experts4bit-qlora's layer-major step takes no positions")
    model, rows = tiny
    four, eight = Way(2, 4, loop, 100), Way(1, 8, "stock", 90)
    _, clean = trained(model, rows, [eight], monkeypatch)
    # stock: two layers a part, so the fifth call is the third part's; layer by layer: after the guard's five forwards, its third
    out, after = trained(model, rows, [four, eight], monkeypatch, fail_at=5 if loop == "stock" else 13)
    assert out["pace"]["out_of_memory"]["training"] == 1 and len(out["correctness"]["losses"]) == 2
    assert all(torch.equal(a, b) for a, b in zip(after, clean))
    assert not all(torch.equal(a, b) for a, b in zip(after, model.parameters()))
    _, never = trained(model, rows, [four, eight], monkeypatch)
    assert max(float((a - b).norm() / b.norm()) for a, b in zip(after, never)) < 1e-3


def test_trying_the_other_kinds_of_rows_leaves_no_trace(tiny, monkeypatch):
    """With dropout, so that a random number drawn by the check would show: the same weights, byte for byte, as without it."""
    import torch

    from loggetta import pace

    model, (blocks, masks, positions) = tiny
    model = copy.deepcopy(model)
    for layer in model.model.layers:
        layer.self_attn.attention_dropout = 0.3
    rows = [np.concatenate([x] * 3)[:40] for x in (blocks, masks, np.tile(np.arange(16), (16, 1)))]
    rows[1][:2], rows[2][30, 9:] = 1, np.arange(7)                            # one other kind: a row with two examples, in update 16
    way, after = [Way(1, 2, "stock", 100)], {}
    for share in (20, 1000):
        monkeypatch.setattr(pace, "PROBE_SHARE", share)
        torch.manual_seed(1)
        out, weights = trained(model, rows, way, monkeypatch, steps=20)
        after[out["pace"]["probed_updates"]] = weights, torch.get_rng_state()
    assert set(after) == {1, 0}
    assert all(torch.equal(a, b) for a, b in zip(after[1][0], after[0][0])) and torch.equal(after[1][1], after[0][1])


def long_rows(tiny, n=400):
    blocks, _, positions = tiny[1]
    again = [np.concatenate([x] * (n // 16)) for x in (blocks, positions)]
    again[1][:] = np.arange(16)
    return again[0], None, again[1]


def with_dropout(model, p=0.3):
    model = copy.deepcopy(model)
    for layer in model.model.layers:
        layer.self_attn.attention_dropout = p
    return model


@pytest.mark.parametrize("fail_at", [None, 27])
def test_a_trial_that_fails_leaves_the_weights_of_a_run_without_one(tiny, monkeypatch, fail_at):
    """With dropout, so that a random number drawn by the failed trial would show. Layer by layer refuses such a model by an error of
    its own (``None``); the stock loop's next way runs out of memory in its second update."""
    import torch

    if fail_at is None:
        layer_major = pytest.importorskip("experts4bit_qlora.engines.layer_major")
        if "position_ids" not in getattr(layer_major, "BATCH_KEYS", ()):
            pytest.skip("this experts4bit-qlora's layer-major step takes no positions")
    model = with_dropout(tiny[0])
    model.config.attention_dropout = 0.3                                     # where the layer-major step looks for it
    base, rows = Way(2, 2, "stock", 200), long_rows(tiny)
    _, alone = trained(model, rows, [base], monkeypatch, steps=100)
    # two layers a part: update 1 and the three timed ones are 16 calls, the trial's first update in four parts 8 more
    out, after = trained(model, rows, [base, Way(2, 2, "layer_major", 100) if fail_at is None else Way(1, 4, "stock", 100)], monkeypatch,
                         fail_at=fail_at, steps=100)
    note, = out["pace"]["errors"]
    assert note["while"] == "trial" and note["memory"] == (fail_at is not None)
    if fail_at is None:
        assert "dropout is on" in note["error"] and all(torch.equal(a, b) for a, b in zip(after, alone))
    else:                                                                    # its first update did train, in other parts: close, not equal
        assert out["pace"]["ways"][1]["from_update"] == 5 and out["pace"]["ways"][2]["from_update"] == 6


@pytest.mark.parametrize("name,refused", [("LayerMajorDriftError", True), ("LayerMajorNotReproducibleError", True), (None, False)])
def test_the_loop_knows_the_errors_of_the_layer_by_layer_step(tiny, monkeypatch, name, refused):
    """Its two own errors hand the update to the stock loop; a plain RuntimeError from the same place stops the run."""
    layer_major = pytest.importorskip("experts4bit_qlora.engines.layer_major")

    def stopped(*a, **k):
        raise (getattr(layer_major, name) if name else RuntimeError)("the losses differ")

    monkeypatch.setattr(layer_major, "layer_major_step", stopped)
    ways = [Way(2, 4, "layer_major", 200), Way(2, 4, "stock", 100)]
    if not refused:
        with pytest.raises(RuntimeError, match="the losses differ"):
            trained(*tiny, ways, monkeypatch)
        return
    out, _ = trained(*tiny, ways, monkeypatch)
    assert out["pace"]["errors"][0]["error"] == f"{name}: the losses differ" and out["pace"]["ways"][-1]["loop"] == "stock"


def test_an_update_that_is_done_again_draws_the_same_random_numbers(tiny, monkeypatch):
    """The failure comes after some were drawn. Done again in the way a run without failure takes: the same weights, byte for byte."""
    import torch

    model, rows = with_dropout(tiny[0]), tiny[1]
    other = Way(1, 8, "stock", 90)
    _, clean = trained(model, rows, [other], monkeypatch)
    out, after = trained(model, rows, [Way(2, 4, "stock", 100), other], monkeypatch, fail_at=5)
    assert out["pace"]["out_of_memory"]["training"] == 1 and all(torch.equal(a, b) for a, b in zip(after, clean))


def test_memory_that_runs_out_while_clipping_is_a_failed_update_and_no_more(tiny, monkeypatch):
    import torch

    real, calls = torch.nn.utils.clip_grad_norm_, []

    def clip(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError(FULL)
        return real(*a, **k)

    other = Way(1, 8, "stock", 90)
    _, clean = trained(*tiny, [other], monkeypatch)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    out, after = trained(*tiny, [Way(2, 4, "stock", 100), other], monkeypatch)
    assert out["pace"]["out_of_memory"]["training"] == 1 and all(torch.equal(a, b) for a, b in zip(after, clean))


def test_a_loss_that_is_not_finite_names_the_rows_it_came_from(tiny, monkeypatch):
    import torch

    from loggetta.backends import experts4bit_train as loop

    real = loop.train_update
    for bad, said in ((2, "non-finite loss at step 3; training stopped before an optimizer update"),
                      (15, "non-finite loss on the rows of step 16, tried ahead of their turn; training stopped after step 1")):
        blocks, _, positions = long_rows(tiny, 80)
        positions[62, 9:] = np.arange(7)                                     # one other kind of row, in update 16 of 20

        def update(model, rows, *a, **k):
            if rows[0] == 4 * bad:
                raise loop.NonFiniteLoss
            return real(model, rows, *a, **k)

        with monkeypatch.context() as patch:
            patch.setattr(loop, "train_update", update)
            with pytest.raises(ValueError) as stopped:
                trained(tiny[0], (blocks, None, positions), [Way(2, 2, "stock", 100), Way(1, 4, "stock", 90)], monkeypatch, steps=20)
        assert str(stopped.value) == said
    assert torch.is_grad_enabled()


def test_memory_that_runs_out_inside_the_optimizer_step_stops_the_run(tiny, monkeypatch):
    import torch

    def step(self, closure=None):
        raise torch.cuda.OutOfMemoryError(FULL)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    with pytest.raises(OutOfMemory, match="inside the optimizer step of update 1: some weights have changed"):
        trained(*tiny, [Way(2, 4, "stock", 100), Way(1, 8, "stock", 90)], monkeypatch)


def test_the_summary_says_when_a_way_finished_no_update():
    """It read "updates 17 to 16" for a way that ran out of memory in the first update it was given."""
    from loggetta.execution import summarize

    way = {"grad_accum": 2, "parts": 2, "loop": "stock"}
    ways = [{**way, "micro_batch": 4, "from_update": 1, "to_update": 16, "why": "chosen"},
            {**way, "micro_batch": 2, "from_update": 17, "to_update": 16, "why": "out of memory in update 17"},
            {**way, "micro_batch": 1, "from_update": 17, "to_update": 20, "why": "out of memory in update 17"}]
    text = summarize({"run_id": "r", "status": "OK", "comparison": {},
                      "measured": {"s_per_step_median": 1.0, "timed_steps": 1, "tokens_per_s": 1.0},
                      "pace": {"ways": ways, "actual_seconds": 60.0, "forecasts": [], "out_of_memory": {"any": True, "training": 2, "probe": 0, "trial": 0}},
                      "correctness": {"losses": [1.0, 0.5], "loss_first_third_mean": 1.0, "loss_last_third_mean": 0.5, "all_finite": True,
                                      "frozen_expert_bytes_unchanged": True, "adapters_moved": True}})
    said = [line.split(":")[0].split(None, 1)[1] for line in text.splitlines() if line.startswith("  updates ")]
    assert said == ["1 to 16", "17, not finished", "17 to 20"]

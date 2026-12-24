"""One optimizer update: the same rows and the same gradient, however its rows are split into micro-batches."""
import copy
import json

import pytest

from loggetta import Workload
from loggetta.data import TrainingData, encode_dataset, pack_rows, prepare_data
from test_training_data import chat, fast_tokenizer

torch = pytest.importorskip("torch")


def test_a_last_update_may_be_smaller_and_no_other():
    w = Workload(seq_len=8, micro_batch=2, grad_accum=2, steps=3, rows=10)
    assert [list(w.update_rows(i)) for i in range(3)] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]] and w.total_rows == 10
    for rows in (8, 13, 0):
        with pytest.raises(ValueError, match="updates of 4 rows"):
            Workload(seq_len=8, micro_batch=2, grad_accum=2, steps=3, rows=rows)


@pytest.fixture(scope="module")
def model():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(5)
    return transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
        hidden_size=32, intermediate_size=64, moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64, max_position_embeddings=64)).train()


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    """Rows holding one example first and several later, of unequal trained tokens, and one row with none."""
    folder = tmp_path_factory.mktemp("rows")
    said = ["ok " * 24, "hi there " * 11, *["ok", "hi", "thanks", "fine thanks"] * 3]
    (folder / "rows.jsonl").write_text("".join(json.dumps(chat(("user", "hello"), ("assistant", s.strip()))) + "\n" for s in said))
    spec = TrainingData(str(folder / "rows.jsonl"), format="chat")
    with encode_dataset(fast_tokenizer(), spec, seq_len=32) as enc:
        n = enc.profile["packed"]["rows"]
        packed = [len(r) for r in pack_rows([int(x) for x in enc.lengths], 32)]
    with prepare_data(fast_tokenizer(), n, 32, spec) as d:
        blocks, masks, positions = (x.copy() for x in (d.blocks, d.mask, d.positions))
    masks[1] = 0
    assert max(packed) > 1 and n >= 4 and len({int(m[1:].sum()) for m in masks}) > 2
    return blocks[:4], masks[:4], positions[:4]


def gradient(model, rows, which, micro_batch, masked=True, loop="stock"):
    from loggetta.backends.experts4bit_train import train_update

    m = copy.deepcopy(model)
    blocks, masks, positions = rows
    loss = train_update(m, which, micro_batch, blocks, masks if masked else None, positions, "cpu", loop)
    return loss, [None if p.grad is None else p.grad.clone() for p in m.parameters()]


def far(a, b) -> float:
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("masked", [True, False])
def test_every_split_has_the_gradient_of_the_whole_update(model, rows, masked):
    whole, want = gradient(model, rows, range(4), 4, masked)
    for split in (3, 2, 1):                                                  # 3: groups of three rows and one
        loss, got = gradient(model, rows, range(4), split, masked)
        assert loss == pytest.approx(whole, rel=1e-6)
        for a, b in zip(got, want):
            assert (a is None) == (b is None) and (a is None or far(a, b) < 1e-5)


def test_layer_by_layer_has_the_gradient_of_the_whole_update(model, rows):
    """Unequal trained tokens, a row that trains nothing, rows of several examples; a last update in one part takes the stock loop."""
    layer_major = pytest.importorskip("experts4bit_qlora.engines.layer_major")
    if "position_ids" not in getattr(layer_major, "BATCH_KEYS", ()):
        pytest.skip("this experts4bit-qlora's layer-major step ignores where packed examples begin")
    seen, step = [], layer_major.layer_major_step
    with pytest.MonkeyPatch.context() as m:
        m.setattr(layer_major, "layer_major_step", lambda model, batches, weights, **k: seen.append(len(batches)) or step(model, batches, weights, **k))
        for masked in (True, False):
            whole, want = gradient(model, rows, range(4), 4, masked)
            for split in (3, 2, 1, 4):
                loss, got = gradient(model, rows, range(4), split, masked, "layer_major")
                assert loss == pytest.approx(whole, rel=1e-6)
                for a, b in zip(got, want):
                    assert (a is None) == (b is None) and (a is None or far(a, b) < 1e-5)
    assert seen == [2, 2, 3, 2, 2, 4]                                        # the row that trains nothing is left out; one part never


def test_an_unweighted_mean_would_be_another_gradient(model, rows):
    """The test above can fail: the plain mean of the parts' gradients is not the update's."""
    _, want = gradient(model, rows, range(4), 4)
    parts = [gradient(model, rows, range(i, i + 1), 1)[1] for i in (0, 2, 3)]
    name = next(i for i, g in enumerate(want) if g is not None)
    assert far(sum(p[name] for p in parts) / 3, want[name]) > 0.01


def test_an_update_without_a_trained_token_does_nothing(model, rows):
    loss, grads = gradient(model, rows, range(1, 2), 1)
    assert loss is None and all(g is None for g in grads)

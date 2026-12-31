"""The recipe is settled by the data, before any hardware: which rows, which rows form an update, at which rates. The machine
decides only how an update's rows are run, and no split of them changes the gradient."""
import inspect
import json

import pytest

from loggetta.data import TrainingData, encode_dataset, prepare_data
from loggetta.planner import resolve_data
from loggetta.recipe import FEW_UPDATES, FEW_UPDATES_TEXT, UPDATE_TOKENS, RecipeRefused, few_updates, freeze_recipe, splits, too_long
from test_training_data import chat, fast_tokenizer


def profile(most=900, tokens=100_000, **more):
    return {"rows": 200, "tokens": tokens, "loss_tokens": 40_000, "packing_mode": "isolated", "options": {"source": "x"},
            "lengths": {"max": most}, "encoded_sha256": "aa", **more}


def test_a_recipe_cannot_see_the_machine():
    named = set(inspect.signature(freeze_recipe).parameters)
    assert not named & {"hardware", "gpu", "vram", "ram", "budget", "topology", "constraints", "micro_batch"}


@pytest.mark.parametrize("longest,row,rows", [
    (3, 512, 16), (512, 512, 16), (513, 1024, 8), (1025, 2048, 4), (2049, 4096, 2), (4097, 8192, 1), (8193, 9216, 1), (20_000, 20_480, 1)])
def test_rows_are_the_shortest_length_that_cuts_nothing(longest, row, rows):
    r = freeze_recipe(profile(longest), context=40_960)
    assert (r.seq_len, r.rows_per_update) == (row, rows) and r.epochs == 1.0 and r.steps is None
    assert f"the longest example has {longest:,}, so none is cut" in r.reasons[0]


def test_a_row_is_never_longer_than_the_model_takes():
    assert freeze_recipe(profile(600), context=700).seq_len == 700
    assert freeze_recipe(profile(packing_mode="concat"), context=1024).seq_len == 1024
    assert freeze_recipe(profile(packing_mode="concat", tokens=300)).seq_len == 300            # less text than one row


def test_given_settings_win_and_are_named():
    r = freeze_recipe(profile(), seq_len=256, rows_per_update=6, steps=7, learning_rate=1e-3, given=("--seq 256", "--steps 7"))
    assert (r.seq_len, r.rows_per_update, r.steps, r.epochs, r.learning_rate) == (256, 6, 7, None, 1e-3)
    assert r.reasons == ("given by you, not chosen: --seq 256, --steps 7",)


def test_a_split_changes_neither_the_rows_nor_the_updates():
    r = freeze_recipe(profile(), context=4096)
    assert splits(r.rows_per_update) == [8, 4, 2, 1] and splits(6) == [6, 3, 2, 1] and UPDATE_TOKENS == 8 * r.seq_len
    a, b = r.workload(1), r.workload(4)
    assert [list(a.update_rows(i)) for i in range(3)] == [list(b.update_rows(i)) for i in range(3)]
    with pytest.raises(ValueError, match="3 rows at a time do not divide an update of 8 rows; these do: 1, 2, 4, 8"):
        r.workload(3)


def test_the_digest_holds_what_is_learned_and_not_who_chose_it():
    base = freeze_recipe(profile())
    assert base.digest() == freeze_recipe(profile(), seq_len=1024, given=("--seq 1024",)).digest()
    changed = [freeze_recipe(profile(), **k) for k in (dict(seq_len=512), dict(rows_per_update=4), dict(epochs=2.0), dict(steps=9),
                                                       dict(learning_rate=1e-4), dict(warmup_steps=3), dict(optimizer="adamw_8bit"),
                                                       dict(seed=1))]
    changed.append(freeze_recipe(profile(encoded_sha256="bb")))
    assert len({base.digest(), *(r.digest() for r in changed)}) == 1 + len(changed)


def test_every_setup_field_either_is_in_the_digest_or_only_computes():
    """A new field of the runtime's setup must be placed by hand; until then the digest counts it."""
    from loggetta.backends import dense, experts4bit
    recipe = pytest.importorskip("experts4bit_qlora.recipe")

    learned = {"quant_type", "blocksize", "r", "alpha", "adapter_dtype", "attention_adapter_dtype", "train_experts", "train_attention",
               "attn_4bit"}
    assert set(recipe.QLoRASetup.__dataclass_fields__) - set(experts4bit.COMPUTED) == learned       # an older backend lacks the newest of COMPUTED
    assert set(dense.COMPUTED) == {"placement", "attn_impl", "loss_chunk"}


def test_a_short_run_says_so_and_names_the_epochs_that_do():
    """50 updates or an honest warning: the offered number of passes is the smallest that is enough."""
    def run(rows, **k):
        r = freeze_recipe(profile(), rows_per_update=4, **k)
        packed = {"seq_len": r.seq_len, "rows": rows, "efficiency": 1.0, "truncated_examples": 0}
        w = resolve_data(r.workload(), {**profile(), "packed": packed})[0]
        return w.steps, few_updates(w, rows, 1)

    steps, text = run(15)
    assert steps == 4 and text.startswith(FEW_UPDATES_TEXT + ": this run makes 4 optimizer update(s)")
    assert "--epochs 14 makes it 53" in text and "read 14 times" in text
    assert run(15, epochs=14) == (53, None) and run(15, epochs=13)[0] == 49 and run(15, epochs=13)[1]
    assert run(197) == (FEW_UPDATES, None) and run(196)[0] == 49 and run(196)[1]
    assert run(15, steps=3)[1] is None                                       # typed steps are the user's


def test_another_seed_is_another_recipe_and_another_split_is_not(tmp_path):
    """The rows an update learns from, in order: moved by the seed, never by the machine's split."""
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(chat(("user", "hello " * (i % 5 + 1)), ("assistant", "ok " * (i % 7 + 1)))) + "\n" for i in range(40)))
    spec = TrainingData(str(data), format="chat", shuffle=True)
    with encode_dataset(fast_tokenizer(), spec, seq_len=32) as enc:
        found = enc.profile

    def updates(seed, split):
        r = freeze_recipe(found, seq_len=32, rows_per_update=4, seed=seed)
        w = resolve_data(r.workload(split), found)[0]
        with prepare_data(fast_tokenizer(), w.total_rows, 32, spec, seed=w.seed) as d:
            streams = tuple(d.info[k] for k in ("token_stream_sha256", "loss_mask_sha256", "position_sha256"))
            return r.digest(), streams, [d.blocks[list(w.update_rows(i))].tolist() for i in range(w.steps)]

    one = updates(0, 1)
    assert len(one[2]) > 2 and one == updates(0, 4) == updates(0, 2)
    other = updates(1, 1)
    assert other[0] != one[0] and other[1] != one[1] and other[2][0] != one[2][0]


def test_an_example_past_the_model_is_refused_with_the_rows_that_cause_it(tmp_path):
    rows = [chat(("user", "hello"), ("assistant", "ok " * n)) for n in (3, 40, 5, 90, 4)]
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with encode_dataset(fast_tokenizer(), TrainingData(str(data), format="chat"), context=64) as enc:
        lens = [int(n) for n in enc.lengths]
        assert enc.profile["longest"][0] == [3, max(lens)]
        cut = next(c for c in enc.profile["cuts"] if c["seq_len"] == 64)
        assert cut == {"seq_len": 64, "examples": 1, "tokens": max(lens) - 64, "loss_tokens": int(enc.mask(3)[64:].sum())}
        with pytest.raises(RecipeRefused) as e:
            freeze_recipe(enc.profile, context=64)
        first, choice, last = str(e.value).splitlines()
        assert first.startswith(f"1 of 5 examples are longer than 64 tokens: row 3 ({max(lens)} tokens); this model takes 64")
        assert choice.startswith("--seq 64 cuts 1 example(s) and leaves out ") and "take those rows out" in last
        assert freeze_recipe(enc.profile, context=64, seq_len=64).seq_len == 64            # typed: the user's decision


def test_a_refusal_names_a_few_rows_and_counts_the_others():
    p = profile(5000, longest=[[7, 5000], [2, 4999]], cuts=[{"seq_len": 2048, "examples": 12, "tokens": 9, "loss_tokens": 400}])
    text = too_long(p, 2048, "this card holds rows of 2,048 at most", [2048])
    assert text.splitlines()[0] == ("12 of 200 examples are longer than 2,048 tokens: row 7 (5,000 tokens), row 2 (4,999 tokens) and 10 "
                                    "more; this card holds rows of 2,048 at most")
    assert "--seq 2048 cuts 12 example(s) and leaves out 400 of 40,000 trained tokens (1.0%)" in text

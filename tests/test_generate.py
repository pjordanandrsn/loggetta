"""An adapter loaded with ``load_adapter`` writes, token by token, what it says in one pass over the whole text.

Generating hands the earlier tokens' keys and values from step to step. An attention that does not take them over raises nothing: every
step then sees one token only, and the text is wrong. So this looks at what was handed on, not only at the text, which can agree by chance."""
import functools
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora")
pytest.importorskip("bitsandbytes")

from test_attention_4bit import grouped_on_cpu  # noqa: E402, F401
from test_execution import hw  # noqa: E402
from test_training_cpu import tiny  # noqa: E402

#: Of the largest logit. In bf16 one pass and single steps differ by about 0.002 of it; with nothing handed on, by about 1.
CLOSE = 0.02


def writes_what_it_says(model, ids, first):
    with torch.no_grad():
        whole = model(ids, use_cache=False).logits
        far = CLOSE * float(whole.abs().max())
        out = model(ids[:, :first], use_cache=True)
        name = "cache" if getattr(out, "cache", None) is not None else "past_key_values"       # newer transformers renamed it
        steps = [out.logits]
        for i in range(first, ids.shape[1]):
            assert getattr(out, name).get_seq_length() == i, "the earlier tokens were not handed on"
            out = model(ids[:, i:i + 1], use_cache=True, **{name: getattr(out, name)})
            steps.append(out.logits)
        assert float((torch.cat(steps, 1) - whole).abs().max()) < far

        text = model.generate(input_ids=ids[:, :first], attention_mask=torch.ones_like(ids[:, :first]), max_new_tokens=8, do_sample=False,
                              pad_token_id=0)
        said = model(text, use_cache=False).logits[0, first - 1:-1]
        assert len(said) and (said.max(-1).values - said.gather(-1, text[0, first:, None])[:, 0]).max() < far


@pytest.mark.parametrize("fix", [("attn_4bit=true",), ("attn_4bit=false",), ("attn_4bit=true", "train_experts=false"),
                                 ("attn_4bit=true", "train_attention=false")], ids=" ".join)
def test_a_mixture_of_experts(tmp_path, grouped_on_cpu, monkeypatch, capsys, fix):  # noqa: F811
    from loggetta import cli, hardware, load_adapter
    from loggetta.backends import experts4bit_train

    base = tiny(tmp_path, experts=4, layers=2)
    monkeypatch.setattr(hardware, "probe", lambda **kw: hw())
    monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
    (base / "card.json").write_text(json.dumps(hw().to_dict(), default=str))
    rc = cli.main(["train", str(base / "base"), "--dataset", str(base / "rows.jsonl"), "--hardware", str(base / "card.json"), "--seq", "32",
                   "--rows-per-update", "4", "--steps", "2", "--learning-rate", "0.01", "--fix", "expert_kernel=grouped_nf4",
                   *(x for f in fix for x in ("--fix", f)), "--out", str(base / "runs"), "--adapter-out", str(base / "adapter")])
    said = capsys.readouterr()
    if rc and "attention projections are quantized differently" in said.out + said.err:
        pytest.skip("the installed experts4bit-qlora cannot load Qwen3-MoE with attention in 4 bits; 0.61.0 can")
    if rc and "train_experts=false" in fix and "there is nothing for it to train through" in said.out + said.err:
        pytest.skip("the installed experts4bit-qlora refuses the fused kernel for experts that are not trained; 0.61.0 runs it")
    assert rc == 0, said.out[-3000:] + said.err[-3000:]
    writes_what_it_says(load_adapter(str(base / "adapter"), device="cpu"), torch.tensor([[2, 3, 4, 5, 9, 10, 7, 11, 12]]), 6)


@pytest.mark.parametrize("placement", ["device", "stream"])
@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_a_dense_model(tmp_path, monkeypatch, family, placement):
    pytest.importorskip("peft")
    from test_dense_adapter_roundtrip import _trained_artifact

    from loggetta import load_adapter

    _, adapter = _trained_artifact(tmp_path, monkeypatch, family, placement, "fp32")
    writes_what_it_says(load_adapter(adapter, device="cpu"), torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 2]]), 6)

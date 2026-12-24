"""The dense backend describes decoder-only models from config and a meta-device tree: LoRA targets by structural role,
not by a per-family list of names. Tiny configs of seven families, nothing downloaded, no weights read."""
from pathlib import Path

import pytest

tr = pytest.importorskip("transformers")

from loggetta.backends import dense  # noqa: E402
from loggetta.backends.dense import DenseTopology, classify  # noqa: E402

SMALL = dict(hidden_size=64, intermediate_size=160, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
             vocab_size=128, max_position_embeddings=256)


def roles(t):
    return {r: names for r, names in t.targets.items() if names}


@pytest.mark.parametrize("make,expect", [
    (lambda: tr.Qwen3Config(**SMALL, head_dim=16),
     {"attn_in": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "attn_out": ["self_attn.o_proj"],
      "mlp_in": ["mlp.gate_proj", "mlp.up_proj"], "mlp_out": ["mlp.down_proj"]}),
    (lambda: tr.LlamaConfig(**SMALL),
     {"attn_in": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "attn_out": ["self_attn.o_proj"],
      "mlp_in": ["mlp.gate_proj", "mlp.up_proj"], "mlp_out": ["mlp.down_proj"]}),
    (lambda: tr.MistralConfig(**SMALL),
     {"attn_in": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "attn_out": ["self_attn.o_proj"],
      "mlp_in": ["mlp.gate_proj", "mlp.up_proj"], "mlp_out": ["mlp.down_proj"]}),
    (lambda: tr.Phi3Config(**SMALL, pad_token_id=0),         # fused projections: shapes still classify them
     {"attn_in": ["self_attn.qkv_proj"], "attn_out": ["self_attn.o_proj"], "mlp_in": ["mlp.gate_up_proj"],
      "mlp_out": ["mlp.down_proj"]}),
])
def test_every_projection_classifies_by_shape(make, expect):
    t = dense.describe(make())
    assert t.refusal is None and dense.refusal(t) is None
    assert roles(t) == expect and t.unclassified == () and t.uniform and t.n_layers == 2


def test_parameter_accounting_is_exact_on_llama():
    t = dense.describe(tr.LlamaConfig(**SMALL))                   # head_dim 16, kv width 32
    per_layer = 64 * 64 + 2 * 64 * 32 + 64 * 64 + 3 * 64 * 160
    assert t.linear_params == 2 * per_layer
    assert t.embedding_params == 128 * 64 and t.head_params == 128 * 64 and not t.tied_embeddings
    assert t.other_params == 2 * 2 * 64 + 64                      # two norms per layer + the final norm


def test_qwen2_bias_and_tied_head_are_described():
    t = dense.describe(tr.Qwen2Config(**SMALL, tie_word_embeddings=True))
    q = next(lin for lin in t.layer_linears if lin.name == "self_attn.q_proj")
    assert q.bias and q.role == "attn_in" and t.tied_embeddings and t.head_params == 0


@pytest.mark.parametrize("declared", [True, False])
def test_gemma2_softcapping_rules_out_sdpa(monkeypatch, declared):
    """Whether transformers declares sdpa for Gemma-2 (some releases do; 5.27.1 does not), it is never a valid choice."""
    from transformers.models.gemma2.modeling_gemma2 import Gemma2PreTrainedModel

    monkeypatch.setattr(Gemma2PreTrainedModel, "_supports_sdpa", declared)
    t = dense.describe(tr.Gemma2Config(**SMALL, head_dim=16))
    assert ("sdpa" in t.attention_impls) is declared
    assert "sdpa" not in t.attention_valid_impls and "eager" in t.attention_valid_impls
    assert any("softcapping" in n and "SDPA" in n for n in t.attention_notes)
    assert t.unclassified == ()


def test_gemma3_multimodal_checkpoint_is_described_by_its_text_tower():
    cfg = tr.Gemma3Config(text_config=dict(**SMALL, head_dim=16),
                          vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                             num_attention_heads=2, image_size=28, patch_size=14))
    t = dense.describe(cfg)
    assert t.refusal is None and t.text_tower_of == "gemma3" and t.model_type == "gemma3_text"
    assert roles(t)["attn_out"] == ["self_attn.o_proj"] and t.unclassified == ()


def test_square_projections_are_told_apart_by_name_and_unknown_ones_stay_unclassified():
    widths = dict(hidden=64, inter=160, q_width=64, kv_width=32)
    assert classify("self_attn.q_proj", 64, 64, **widths) == "attn_in"     # 64 -> 64: also attn_out by shape
    assert classify("self_attn.o_proj", 64, 64, **widths) == "attn_out"
    assert classify("mixer.mystery", 64, 64, **widths) is None             # a tie no name settles
    assert classify("mlp.down_proj", 160, 64, **widths) == "mlp_out"       # shape alone decides


@pytest.mark.parametrize("make,match", [
    (lambda: tr.Qwen3MoeConfig(**SMALL, num_experts=4, moe_intermediate_size=32), "routed experts"),
    (lambda: tr.LlamaConfig(**SMALL, quantization_config={"quant_method": "gptq", "bits": 4}), "pre-quantized"),
    (lambda: tr.BertConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                           vocab_size=128, is_decoder=True), "no decoder layers"),
])
def test_what_the_dense_backend_will_not_describe_is_refused_in_words(make, match):
    t = dense.describe(make())
    assert isinstance(t, DenseTopology) and match in t.refusal and match in dense.refusal(t)


def test_a_dense_model_reaches_the_planner_through_the_dense_backend():
    pytest.importorskip("experts4bit_qlora.recipe")
    from loggetta import Workload, describe_model, plan
    from test_execution import hw

    t = describe_model(tr.LlamaConfig(**SMALL))
    assert isinstance(t, DenseTopology)
    p = plan(t, hw(), Workload(seq_len=64))
    assert p.status == "feasible" and p.model["model_type"] == "llama" and p.selected.backend == "dense"
    moe = describe_model(tr.Qwen3MoeConfig(**SMALL, num_experts=4, moe_intermediate_size=32, head_dim=16))
    assert not isinstance(moe, DenseTopology)                              # a MoE model stays experts4bit's


def test_a_model_with_no_moe_layers_is_not_admitted_by_the_moe_backend():
    from types import SimpleNamespace

    from loggetta.backends import experts4bit

    t = SimpleNamespace(expert_stacks=(), n_layers=35, loader_refusal=None)
    assert experts4bit.refusal(t) == "no MoE layers (0/35): not a Mixture-of-Experts model"


def test_a_dense_model_both_backends_refuse_shows_both_reasons_not_a_moe_pricing_refusal():
    # gemma4: experts4bit-qlora describes the family (0 MoE layers), and the dense backend cannot describe it yet. The
    # plan must be refused at admission with each backend's own reason, never priced as a MoE plan without experts.
    pytest.importorskip("experts4bit_qlora.recipe")
    from loggetta import Workload, describe_model, plan
    from loggetta.model import Refused
    from test_execution import hw

    t = describe_model(default_config_or_skip("gemma4_text"))
    if isinstance(t, DenseTopology):
        pytest.skip("the dense backend describes gemma4 now: nothing left to refuse")
    assert isinstance(t, Refused) and t.reasons["experts4bit"].startswith("no MoE layers (0/")
    p = plan(t, hw(), Workload(seq_len=64))
    assert p.status == "refused"
    reasons = p.refusal["reasons"]
    assert any(r.startswith("experts4bit: no MoE layers") for r in reasons)
    assert any(r.startswith("dense: ") for r in reasons)
    assert not any("expert stack" in r for r in reasons)
GEMMA4_E2B = Path(__file__).parent / "fixtures" / "gemma4" / "gemma-4-E2B-it-3e22461f"   # the real config, pinned


def test_gemma4_per_layer_head_dim_is_read_per_layer_and_the_differences_are_named():
    # google/gemma-4-E2B-it's own config.json (revision 3e22461f): head_dim is per layer, so the global attribute raises
    # in transformers; it is read layer by layer, and what pricing cannot represent is refused by name, not guessed
    if "gemma4" not in tr.CONFIG_MAPPING:
        pytest.skip(f"transformers {tr.__version__} does not include gemma4")
    t = dense.describe(tr.AutoConfig.from_pretrained(GEMMA4_E2B))
    assert isinstance(t, DenseTopology) and t.text_tower_of == "gemma4" and t.model_type == "gemma4_text"
    assert t.n_layers == 35 and t.head_dim == 256 and t.heads == 8 and t.kv_heads == 1 and not t.uniform
    assert t.refusal == (
        "decoder layers differ, and pricing assumes identical layers: "
        "per-layer head_dim (256 in 28 layers; 512 in layers 4, 9, 14, 19, 24, 29, 34); "
        "layers 15-34 have no self_attn.k_proj, self_attn.v_proj (cross-layer KV reuse: refused rather than guessed); "
        "linear shapes differ between layers 0-14 and 15-34 (mlp.gate_proj 1536->6144 / 1536->12288, "
        "mlp.up_proj 1536->6144 / 1536->12288, mlp.down_proj 6144->1536 / 12288->1536)")
    full = {lin.name: (lin.in_features, lin.out_features, lin.role) for lin in t.layer_linears}
    assert full["self_attn.q_proj"] == (1536, 2048, "attn_in")        # layer 0 classified at its own head_dim
    assert full["self_attn.k_proj"] == (1536, 256, "attn_in")
    # layer 4 is 512 wide (q_proj 1536->4096): classified at its own head_dim, so no attention linear is left unclassified
    assert not [u for u in t.unclassified if "self_attn" in u], t.unclassified


def test_layer_spans_are_compact():
    from loggetta.backends.dense import _spans

    assert _spans([4, 0, 1, 2, 3, 9, 7, 8]) == "0-4, 7-9"
    assert _spans([5]) == "5" and _spans([]) == ""


def _config_build_errors():
    """What a default config can raise while transformers builds it: its own validators (huggingface_hub's strict dataclasses
    raise ``StrictDataclassError``, which is not a ``ValueError``), and plain argument errors."""
    errors = [ValueError, TypeError]
    try:
        from huggingface_hub.errors import StrictDataclassError
    except ImportError:
        pass
    else:
        errors.append(StrictDataclassError)
    return tuple(errors)


def default_config_or_skip(model_type, auto_config=None):
    """transformers' default config for ``model_type``, or a skip that names why there is none to test: the type is not in
    this transformers, or this transformers' default config fails its own validation (transformers 5.20.1's default
    ``gemma4_assistant`` does). Only building the config is guarded; what loggetta then does with it is the test's to assert."""
    auto_config = auto_config or tr.AutoConfig
    if model_type not in tr.CONFIG_MAPPING:
        pytest.skip(f"transformers {tr.__version__} does not include {model_type}")
    try:
        return auto_config.for_model(model_type)
    except _config_build_errors() as e:
        pytest.skip(f"transformers {tr.__version__}'s default {model_type} config fails its own validation: "
                    f"{type(e).__name__}: {e}")


@pytest.mark.parametrize("model_type", [
    "gemma4_unified", "gemma4_unified_text", "gemma4_assistant", "gemma4_unified_assistant", "dbrx", "reformer",
])
def test_unsupported_default_configs_refuse_without_raising(model_type):
    from loggetta.model import Refused, describe_model

    config = default_config_or_skip(model_type)
    topology = describe_model(config)
    if isinstance(topology, Refused):
        assert topology.reasons["dense"], model_type
    else:
        assert topology.refusal, model_type


@pytest.mark.parametrize("error", _config_build_errors())
def test_a_default_config_that_fails_to_build_is_skipped_with_its_reason(error):
    class Stub:
        @staticmethod
        def for_model(model_type):
            raise error(f"{model_type}: hidden_size_per_layer_input must be 0, got 256")

    with pytest.raises(pytest.skip.Exception) as skipped:
        default_config_or_skip("llama", auto_config=Stub)
    reason = str(skipped.value)
    assert f"default llama config fails its own validation: {error.__name__}" in reason
    assert "hidden_size_per_layer_input must be 0, got 256" in reason


def test_only_building_the_config_is_guarded_not_what_loggetta_does_with_it():
    from loggetta.model import describe_model

    config = default_config_or_skip("llama")                           # builds: no skip
    assert isinstance(config, tr.LlamaConfig)

    class Broken:
        @staticmethod
        def for_model(model_type):
            raise RuntimeError("not a config-validation error")

    with pytest.raises(RuntimeError):                                  # anything else still fails the test
        default_config_or_skip("llama", auto_config=Broken)
    assert describe_model(config) is not None


@pytest.mark.parametrize("stage", ["config", "build", "chunked_loss"])
@pytest.mark.parametrize("error", [AssertionError, ValueError, ImportError])
def test_external_description_errors_become_named_refusals(monkeypatch, stage, error):
    def fail(*args, **kwargs):
        raise error("description regression")

    model = tr.LlamaConfig(**SMALL)
    if stage == "config":
        monkeypatch.setattr(tr.AutoConfig, "from_pretrained", fail)
        model = "unknown/model"
    elif stage == "build":
        monkeypatch.setattr(tr.AutoModelForCausalLM, "from_config", fail)
    else:
        loss = pytest.importorskip("experts4bit_qlora.engines.chunked_lm_loss")
        monkeypatch.setattr(loss, "chunked_lm_loss_refusal", fail)
    topology = dense.describe(model)
    assert error.__name__ in topology.refusal
    assert "description regression" in topology.refusal

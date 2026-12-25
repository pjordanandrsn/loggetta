"""AdamW updates the adapters in groups: the same bits as all at once, and a copy no larger than one group."""
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_leaves  # noqa: E402

from loggetta.backends import experts4bit_train as train  # noqa: E402
from loggetta.plan import Workload  # noqa: E402
from loggetta.recipe import WEIGHT_DECAY  # noqa: E402
from loggetta.schedule import learning_rates  # noqa: E402

LAYER = [(4, 8, 32), (4, 16, 8), (4, 8, 32), (4, 16, 8), (8, 64), (64, 8)]              # one MoE layer's stacked adapters, attention
LAYOUTS = {"by layer": LAYER * 6,
           "one kind after the other": sorted(LAYER * 6),
           "one tensor an expert": [(8, 32), (16, 8)] * 48,
           "some outside any layer": [(512, 8), *LAYER * 4, (8, 512), (3,)],
           "one tensor above the limit": [*LAYER, (64, 256), *LAYER],
           "one tensor": [(64, 256)]}
MOST = 24_000                                                                           # bytes: a few tensors


class Copies(TorchDispatchMode):
    """The most bytes of new tensors that were alive at once, and the largest number of tensors in one call."""

    def __init__(self, known):
        super().__init__()
        self.known, self.now, self.peak = {id(t) for t in known}, 0, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and id(t) not in self.known and t.dim():
                self.known.add(id(t))
                self.now += t.nbytes
                weakref.finalize(t, self._gone, id(t), t.nbytes)
        self.peak = max(self.peak, self.now)
        return out

    def _gone(self, key, size):
        self.known.discard(key)
        self.now -= size


def adapters(shapes, dtype, device="cpu"):
    g = torch.Generator().manual_seed(0)
    return [torch.nn.Parameter((torch.randn(s, generator=g) * 0.01).to(device, dtype)) for s in shapes]


def trained(params, groups, steps=20):
    """``steps`` updates as the loop does them, in the form that a card uses; the last one is watched."""
    g = torch.Generator().manual_seed(1)
    rates = learning_rates(Workload(seq_len=8, steps=steps, learning_rate=1e-2, lr_schedule="cosine"))
    opt = torch.optim.AdamW(groups, lr=rates[0], weight_decay=WEIGHT_DECAY, foreach=True)
    for rate in rates:
        for p in params:
            p.grad = (torch.randn(p.shape, generator=g) * 10 ** float(torch.rand(1, generator=g) * 4 - 5)).to(p)
        for group in opt.param_groups:
            group["lr"] = rate
        with Copies([*params, *(p.grad for p in params), *tree_leaves([opt.state[p] for p in params])]) as seen:
            opt.step()
    return opt, seen.peak


def alike(a, opt_a, b, opt_b):
    for p, q in zip(a, b, strict=True):
        assert torch.equal(p, q)
        for k in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(opt_a.state[p][k], opt_b.state[q][k]), k


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_same_bits_and_a_copy_of_one_group(layout, dtype):
    whole, parts = (adapters(LAYOUTS[layout], dtype) for _ in range(2))
    groups = train.in_groups(parts, MOST)
    assert [id(p) for g in groups for p in g["params"]] == [id(p) for p in parts]        # each once, in order
    sizes = [sum(p.nbytes for p in g["params"]) for g in groups]
    assert all(n <= MOST or len(g["params"]) == 1 for n, g in zip(sizes, groups))
    assert all(n + g["params"][0].nbytes > MOST for n, g in zip(sizes, groups[1:]))      # and no more groups than needed
    opt, all_at_once = trained(whole, whole)
    opt_parts, copied = trained(parts, groups)
    alike(whole, opt, parts, opt_parts)
    assert all_at_once == sum(p.nbytes for p in whole)                                   # what a card does with one group
    assert copied == max(sizes) <= max(MOST, max(p.nbytes for p in parts))


def test_small_adapters_stay_in_one_group():
    params = adapters(LAYOUTS["by layer"], torch.float32)
    assert len(train.in_groups(params)) == 1 and train.in_groups([]) == []


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_30b_model_is_updated_in_many_groups_of_64_mib_at_most(dtype):
    """Shapes only: 48 layers of 128 experts at rank 16, as the backend stacks them. In fp32 all of them are 2.5 GB."""
    layer = [(128, 16, 2048), (128, 1536, 16), (128, 16, 768), (128, 2048, 16)]
    params = [torch.empty(s, dtype=dtype, device="meta", requires_grad=True) for s in layer * 48]
    sizes = [sum(p.nbytes for p in g["params"]) for g in train.in_groups(params)]
    assert sum(sizes) == sum(p.nbytes for p in params) > 1.2e9 and len(sizes) > 16 and max(sizes) <= 64 * 2**20


def loop(monkeypatch, optimizer, most):
    """The measured loop on a tiny model, its trained tensors, and what it asked of the optimizer and of clipping."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(3)
    model = Qwen3ForCausalLM(Qwen3Config(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
                                         num_key_value_heads=2, head_dim=16, vocab_size=40, max_position_embeddings=64))
    params = [p.requires_grad_("proj" in n) for n, p in model.named_parameters()]
    params = [p for p in params if p.requires_grad]
    seen = {"rates": [], "groups": set(), "clipped": [], "norms": []}
    cls = torch.optim.AdamW if optimizer == "adamw" else pytest.importorskip("bitsandbytes").optim.AdamW8bit
    step, clip = cls.step, torch.nn.utils.clip_grad_norm_

    def stepped(self, *a, **k):
        seen["rates"].append([g["lr"] for g in self.param_groups])
        seen["groups"].add(len(self.param_groups))
        return step(self, *a, **k)

    def clipped(tensors, *a, **k):
        tensors = list(tensors)
        seen["clipped"].append([id(t) for t in tensors] == [id(p) for p in params])
        seen["norms"].append(float(clip(tensors, *a, **k)))
        return seen["norms"][-1]

    w = Workload(seq_len=16, steps=6, micro_batch=2, grad_accum=2, optimizer=optimizer, learning_rate=0.01,
                 lr_schedule="cosine")
    data = SimpleNamespace(blocks=torch.randint(0, 40, (24, 16), generator=torch.Generator().manual_seed(4)).numpy(), info={})
    smi = SimpleNamespace(peak=0, interval=0, samples=0, anon_peak=0, shmem_peak=0, file_peak=0, required_peak=0)
    with monkeypatch.context() as patch:
        patch.setattr(train, "UPDATE_BYTES", most)
        patch.setattr(cls, "step", stepped)
        patch.setattr(torch.nn.utils, "clip_grad_norm_", clipped)
        out = train.train_loop(model, params, "tiny", w, smi, {}, prepared_data=data, device="cpu", log=lambda *a, **k: None,
                               frozen_digest=lambda m: {"tiny": "0"})
    assert seen["rates"] == [[r] * n for n in seen["groups"] for r in learning_rates(w)]  # every group, at every step
    assert len(set(learning_rates(w))) > 3 and seen["clipped"] == [True] * 6 and max(seen["norms"]) > 1
    return params, out["correctness"]["losses"], seen["groups"]


def test_the_loop_gives_every_group_its_rate_and_clips_them_as_one(monkeypatch):
    whole, losses, one = loop(monkeypatch, "adamw", 1 << 40)
    parts, again, many = loop(monkeypatch, "adamw", 1)                                   # a group for each tensor
    assert one == {1} and many == {len(parts)} and len(parts) > 6
    assert losses == again and all(torch.equal(p, q) for p, q in zip(whole, parts, strict=True))


def test_the_8_bit_optimizer_is_left_alone(monkeypatch):
    assert loop(monkeypatch, "adamw_8bit", 1)[2] == {1}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_on_a_card(dtype):
    """The default form there: the same bits, and the allocator's peak falls from all adapters to one group."""
    shapes, peaks, kept = [(16, 16, 512)] * 32, [], []
    for most in (1 << 40, 1 << 20):
        params = adapters(shapes, dtype, "cuda")
        opt = torch.optim.AdamW(train.in_groups(params, most), lr=1e-2, weight_decay=WEIGHT_DECAY)
        for n in range(3):
            for i, p in enumerate(params):
                p.grad = torch.full_like(p, 1e-3 * (1 + i + n)) * p.detach()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            opt.step()
        peaks.append(torch.cuda.max_memory_allocated() - before)
        kept.append((params, opt))
    (a, opt_a), (b, opt_b) = kept
    alike(a, opt_a, b, opt_b)
    size = sum(p.nbytes for p in a)
    assert peaks[0] >= size and peaks[1] <= 2 << 20

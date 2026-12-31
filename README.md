<div align="center">

# Loggetta

### Large models. Smaller machines.

**Fine-tune a Mixture-of-Experts model on your own rows, on one NVIDIA card, with one command.**

[![PyPI](https://img.shields.io/pypi/v/loggetta)](https://pypi.org/project/loggetta/)
[![CI](https://github.com/pjordanandrsn/loggetta/actions/workflows/ci.yml/badge.svg)](https://github.com/pjordanandrsn/loggetta/actions/workflows/ci.yml)

[Install](#install) · [Your data](#your-data) · [Settings](#settings) · [Limits](#limits) · [Docs](#documentation) · [Research](https://cerinamroth.com/ml/)

</div>

```bash
pip install loggetta
loggetta train Qwen/Qwen3-30B-A3B --dataset rows.jsonl
```

1. **Your data sets the recipe.** Rows long enough that no example is cut, one pass over all of them, the same on every machine.
2. **Your machine sets how it runs.** Loggetta tries every way it knows on paper, takes the fastest that should fit, and says why.
3. **The first updates measure.** You see how long the rest will take. If memory runs out, that update is done again in a smaller way.
4. **You keep** an adapter you can load, the plan, and a report of what really happened.

**Qwen3-30B-A3B, 30 billion parameters, nothing set by hand:**

| Your card | What it picks | 1,750 short examples, start to saved adapter |
| :--- | :--- | ---: |
| 12 GB | 2 parts, layer by layer, experts in host memory | 45 and 51 min |
| 16 GB | in one go, experts in host memory | 34 and 44 min |
| 24 GB | 2 parts, experts on the card | 10 and 17 min |
| 32 GB | in one go, experts on the card | 8 min |

Two times are two machines with the same card; the 32 GB card was timed on one. The rows had 1,024 tokens. Longer rows were not timed ([the test](https://github.com/pjordanandrsn/loggetta/blob/main/docs/TIMES.md)).
What it picks comes from estimates ([more machines](https://github.com/pjordanandrsn/loggetta/blob/main/docs/CHOICES.md)).

## Install

You need Linux, an NVIDIA card, a C compiler, and for this model about 25 GiB of free host memory when the card has 24 GB or less.

`pip install loggetta` brings the runtime and the GPU kernels. If your NVIDIA driver is older than 580, install a matching PyTorch first,
in a fresh environment:

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126    # RTX 50 series: cu129
pip install loggetta
loggetta inspect    # shows your machine, and whether torch can use the card
```

`loggetta inspect --torch-index` names the build for your driver. [`scripts/first_run.sh`](scripts/first_run.sh) does a whole first run
by itself and ends trained, or with the reason it could not.

## Your data

| Rows look like | What trains |
| :--- | :--- |
| `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` | the assistant's turns |
| `{"instruction": "...", "input": "...", "output": "..."}` | the output |
| `{"text": "..."}` | every token |

JSONL, JSON, CSV, Parquet and TXT files, or a dataset on the Hugging Face Hub. Rows are checked before the model loads. An example
longer than the model can take stops the command and is named.

```python
from loggetta import load_adapter

model = load_adapter("receipts/RUN_ID/adapter", device="cuda")
```

Adapters are saved in the runtime's own format, not PEFT's. [Training and reload guide](https://github.com/pjordanandrsn/loggetta/blob/main/docs/TRAINING.md)

## Settings

None is needed. One you give always wins.

| To | Use |
| :--- | :--- |
| See the plan without training | `loggetta plan MODEL --dataset rows.jsonl` |
| Save a plan and run it later | `loggetta plan MODEL --dataset rows.jsonl --out plan.json`, then `loggetta execute plan.json` |
| Hear when it will take longer than you have | `--hours 8` |
| Go on after an interruption | `loggetta train --resume receipts/RUN_ID` |
| Not save on the way (it does every 30 minutes) | `--save-minutes 0` |
| Change the recipe | `--epochs`, `--seq`, `--rows-per-update`, `--learning-rate` |
| Choose how it runs yourself | `--micro-batch`, `--loop`, `--experts device` or `host` |
| Leave memory for other programs | `--vram 10 --ram 24` (GiB) |
| Learn from earlier runs | `--observations receipts/` |
| Plan or measure serving | `loggetta plan MODEL --workload serve` |

## How well the memory estimate holds

| Qwen3-30B-A3B on an RTX 5090, everything on the card | Process peak |
| :--- | ---: |
| Planned, after calibration from earlier runs | **24.54 GiB** |
| Measured | **24.34 GiB** |

One case the estimate had learned from, not a guarantee. [Plan against run](https://github.com/pjordanandrsn/loggetta/blob/main/docs/RESULTS.md) ·
[more models and cards](https://github.com/pjordanandrsn/loggetta/blob/main/evidence/2026-10-09-moe-plan-vs-driver-no-borrow/README.md)

## Limits

- A plan is an estimate. Memory can still run out. On the 24 GB cards 0.8 to 1 GiB was free at the peak. If another program takes that, the run
  starts over by itself with the experts in host memory.
- A lower loss does not mean better answers: score the adapter on your own task. The 100 tool calls in [our timing test](https://github.com/pjordanandrsn/loggetta/blob/main/docs/TIMES.md)
  are a check, not a score.
- One card, MoE models, Linux with NVIDIA CUDA. No multi-GPU, no server. AMD cards are recognized and refused.
- Dense models can be planned. Training them needs `--allow-development-executor`: their estimate missed a held-out check, and a new reading
  is still open ([dense models](https://github.com/pjordanandrsn/loggetta/blob/main/docs/DENSE.md)).
- Models whose layers differ from each other, such as gemma-4-E2B, are refused by name.
- Experts are all on the card or all in host memory. A 16 GB card does not use its free room for a part of them.
- Two runs of one command can settle on different ways when two are equally fast, and then differ by rounding.
  `--micro-batch` and `--loop` together prevent it.

## Three projects, one install

| Project | Job |
| :--- | :--- |
| **Loggetta** | Choose, run and report |
| [experts4bit-qlora](https://github.com/pjordanandrsn/experts4bit-qlora) | Load, fine-tune, serve and offload the weights |
| [grouped-nf4-gemm](https://github.com/pjordanandrsn/grouped-nf4-gemm) | Compute on 4-bit weights on the GPU |

Speed is measured in the runtime and the kernels: [current results](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/docs/STATUS.md).

## Documentation

- [Training and adapter reload](https://github.com/pjordanandrsn/loggetta/blob/main/docs/TRAINING.md)
- [What is chosen on which machine](https://github.com/pjordanandrsn/loggetta/blob/main/docs/CHOICES.md)
- [Results and memory checks](https://github.com/pjordanandrsn/loggetta/blob/main/docs/RESULTS.md)
- [Serving placement tests](https://github.com/pjordanandrsn/loggetta/blob/main/docs/SERVING-PRESSURE-TEST.md)
- [Architecture and ownership](https://github.com/pjordanandrsn/loggetta/blob/main/docs/ARCHITECTURE.md)
- [What changed](CHANGELOG.md)

<details>
<summary><strong>Development checks</strong></summary>

```bash
pip install -e ".[test]"
pytest tests/
```

CPU tests cover planning and the whole training path with a tiny model. GPU benchmarks are separate.

</details>

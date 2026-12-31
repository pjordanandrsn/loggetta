# Loggetta

**Fine-tune a Mixture-of-Experts model on your own rows, on one NVIDIA card, with one command.**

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

Two times are two machines with the same card; the 32 GB card was timed on one. The rows had 1,024 tokens. Longer rows were not timed. The test: <https://github.com/pjordanandrsn/loggetta/blob/main/docs/TIMES.md>

What it picks comes from estimates. More machines: <https://github.com/pjordanandrsn/loggetta/blob/main/docs/CHOICES.md>

## You need

- Linux, an NVIDIA card, a C compiler, and for this model about 25 GiB of free host memory when the card has 24 GB or less.
- A PyTorch that fits your driver. Older than 580: install one first, in a fresh environment. `loggetta inspect --torch-index` names it.
- Rows as chat `messages`, as `instruction` / `input` / `output`, or as `text`, in JSONL, JSON, CSV, Parquet or TXT, or on the Hub.

`loggetta plan MODEL --dataset rows.jsonl` shows the plan without training. A run saves every 30 minutes;
`loggetta train --resume receipts/RUN_ID` goes on after an interruption, and `--save-minutes 0` switches the saves off.
The adapter is in `receipts/RUN_ID/adapter`: load it with `loggetta.load_adapter(...)`.
Guide: <https://github.com/pjordanandrsn/loggetta/blob/main/docs/TRAINING.md>

## Models

| Model | Tested in Loggetta |
| :--- | :--- |
| OLMoE-1B-7B-0924, Granite-3.1-3B-A800M | training and serving run |
| Granite-4.0-H-tiny | training run; serving refused (Mamba state) |
| Qwen3-30B-A3B, Qwen3.6-35B-A3B, ERNIE-4.5-21B-A3B | planned; serving validated |
| LFM2-8B-A1B | planned; serving refused (conv state) |
| Mixtral-8x7B-Instruct | planned |
| Gemma-4-26B-A4B-it, Nemotron-3.5-Lightning-30B-A3B | supported by the runtime; not yet in Loggetta's sweep |

Every row is supported by the included runtime's QLoRA path. Hybrid models (Qwen3.6, Granite-4.0-H, LFM2, Nemotron-H)
need `--packing concat` with chat or Alpaca data. The runtime's capability register is the authority:
<https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/docs/capabilities.json>

## Limits

- A plan is an estimate. Memory can still run out. On the 24 GB cards 0.8 to 1 GiB was free at the peak. If another program takes that, the
  run starts over by itself with the experts in host memory.
- A lower loss does not mean better answers: score the adapter on your own task. The 100 tool calls in our timing test are a check, not a
  score.
- One card, MoE models, Linux with NVIDIA CUDA. No multi-GPU, no server.
- Dense models can be planned. Training them needs `--allow-development-executor`: their estimate missed a held-out check, and a new
  reading is still open.
- Adapters are saved in the runtime's own format, not PEFT's.

The runtime (experts4bit-qlora: <https://pypi.org/project/experts4bit-qlora/>) and the GPU kernels
(grouped-nf4-gemm: <https://pypi.org/project/grouped-nf4-gemm/>) are installed with it.

GitHub: <https://github.com/pjordanandrsn/loggetta> ·
Results: <https://github.com/pjordanandrsn/loggetta/blob/main/docs/RESULTS.md> ·
What changed: <https://github.com/pjordanandrsn/loggetta/blob/main/CHANGELOG.md> ·
Research: <https://cerinamroth.com/ml/>

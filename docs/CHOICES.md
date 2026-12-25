# What is chosen on which machine

The recipe comes from your data and is the same on every machine: which rows form an update, in which order, at which rates
([TRAINING.md](TRAINING.md)). The machine decides only how an update is run. This table shows that choice for Qwen3-30B-A3B with nothing set by
hand: updates of 8,192 tokens, in rows of the length your longest example needs.

| card, GB | host, GB | rows of 512 tokens | rows of 2,048 tokens | rows of 8,192 tokens |
|---|---|---|---|---|
| 8 | 16 | refused | refused | refused |
| 8 | 32, 64, 128 | 16 parts, experts in host memory, 4-bit attention | refused; 512 tokens fit | refused; 512 tokens fit |
| 10 | 16 | refused | refused | refused |
| 10 | 32, 64, 128 | 4 parts, experts in host memory | 4 parts, experts in host memory | refused; 4,096 tokens fit |
| 12 | 16 | refused | refused | refused |
| 12 | 32, 64, 128 | 4 parts, layer by layer, experts in host memory | 4 parts, layer by layer, experts in host memory | in one go, experts in host memory, 4-bit attention |
| 16 | 16 | refused | refused | refused |
| 16 | 32, 64, 128 | in one go, experts in host memory | in one go, experts in host memory | in one go, experts in host memory |
| 24 | 16 | refused | refused | refused |
| 24 | 32, 64, 128 | in one go, experts in host memory | in one go, experts in host memory | in one go, experts in host memory |
| 32 | 16, 32, 64, 128 | in one go, experts on the card | in one go, experts on the card | in one go, experts on the card |
| 48 | 16, 32, 64, 128 | in one go, experts on the card | in one go, experts on the card | in one go, experts on the card |
| 80 | 16, 32, 64, 128 | in one go, experts on the card | in one go, experts on the card | in one go, experts on the card |

- **In one go**: all rows of an update in one forward and backward. **Parts**: a few rows at a time, with the same gradient up to rounding.
- **Layer by layer**: all parts pass one layer before the next, so experts kept in host memory are copied to the card once an update and
  not once a part.
- **4-bit attention**: the frozen attention weights take less memory, and the adapters learn on slightly different weights. This is the only
  choice that touches what is learned, so it is taken only when nothing else fits. Where it would only be faster, the plan says how to ask
  for it.
- On cards of up to 16 GB every loss is taken in chunks, and at least 1.5 GiB stays free above PyTorch's own peak.

**What this rests on.** Layer by layer needs experts4bit-qlora 0.61.0 or later; with an older one it is not offered, and the 12 GB rows differ.
These are made-up machines with 4% of the card and 15% of the host memory already in use. None of them has run these
choices: they come from estimated memory and from which ways were measured faster than others. One step of that order is an assumption, not a
measurement: all rows in one go before four parts layer by layer, which decides 16 and 24 GB.

**Host memory.** With the experts in host memory this model needs about 25 GiB of it free, so 32 GB is enough only if little else runs. An
earlier experts4bit-qlora release [loaded it and trained four steps](https://github.com/pjordanandrsn/experts4bit-qlora/blob/main/bench/host-ram-ceiling/RESULTS-scaling.md)
with the process held to 24 GiB, and was killed at 23 GiB. That test has not been repeated with the current release. While loading, a process
can show far more than this, because the checkpoint is mapped from disk; the system takes those pages back when it needs them. A choice
leaves at least 1 GiB of host memory free (5% if that is more), because the estimate was too low there in 3 of 21 held-out checks, by up to
808 MiB: a margin that rests on three misses. With the experts on the card the host needs far less, so a 16 GB host is allowed there; that is
an estimate too, and no such machine has run it.

A slow or a fast link between host and card changes the time and not the choice. Experts are either all on the card or all in host memory: a
16 or 24 GB card does not use its free room for a part of them.

`tests/test_choose.py` keeps the table true: a change that moves a choice changes this file.

# One command on four kinds of card

`loggetta train Qwen/Qwen3-30B-A3B --dataset rows.jsonl`, with nothing else set, on 1,750 tool-calling conversations: 844 rows of 1,024 tokens,
106 updates, one pass. Read on 30 and 31 December 2026. What counts as passed was written down before each run
([plan 3](https://github.com/pjordanandrsn/experts4bit-qlora/blob/registration/lgc3/bench/lgc/LGC-PREREG.md), [plan 4](https://github.com/pjordanandrsn/experts4bit-qlora/blob/registration/lgc4/bench/lgc/LGC-PREREG.md)).

On every machine the automatic run stands beside the best way of a screen on that same machine, also run in full. It passes when it takes at
most 1.10 times as long. The forecast is the first one printed, and passes within 20%.

| Folder | Card | Automatic run | Best way of the screen | Ratio | Forecast off by | Card memory, peak | Host memory that cannot be dropped, peak | Held-out loss, without and with |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `12gb-1` | RTX 3060, 12 GB | 3,052 s | 2,917 s | 1.046 passed | -0.5% | 9.1 GiB | 23.4 GiB | 0.200, 0.055 |
| `12gb-2` | RTX 3060, 12 GB | 2,711 s | 2,745 s | 0.988 passed | -1.1% | 9.1 GiB | 23.1 GiB | 0.200, 0.056 |
| `16gb-1` | RTX A4000, 16 GB | 2,655 s | 2,649 s | 1.002 passed | -1.5% | 9.7 GiB | 23.2 GiB | 0.199, 0.055 |
| `16gb-2` | RTX A4000, 16 GB | 2,039 s | 2,022 s | 1.009 passed | -0.7% | 9.7 GiB | 23.3 GiB | 0.199, 0.055 |
| `24gb-1` | RTX 4090, 24 GB | 1,034 s | 1,017 s | 1.017 passed | -2.6% | 23.0 GiB | 3.3 GiB | 0.196, 0.055 |
| `24gb-2` | RTX 4090, 24 GB | 628 s | 626 s | 1.003 passed | +0.3% | 23.2 GiB | 3.3 GiB | 0.196, 0.054 |
| `32gb-1` | RTX 5090, 32 GB | 506 s | 495 s | 1.022 passed | -1.2% | 24.5 GiB | 2.9 GiB | 0.200, 0.055 |
| `24gb-before-1` | RTX 4090, 24 GB | 803 s | 658 s | 1.221 **missed** | -1.1% | 9.7 GiB | 23.4 GiB | 0.200, 0.056 |
| `24gb-before-2` | RTX 4090, 24 GB | 785 s | 623 s | 1.259 **missed** | -2.0% | 9.7 GiB | 23.3 GiB | 0.200, 0.054 |

- **`24gb-before-*` is a miss, and the reason for a change.** Loggetta then kept the experts in host memory on this card, though they fit on it. Now
  they go on a card of more than 16 GB when 1.25 GiB is left above the estimate. `24gb-1` and `24gb-2` are two other machines with that change. It was
  made after the miss was seen, and it picks the way that had been the best one there.
- **Which Loggetta ran.** `24gb-1` and `24gb-2`: the wheel with sha256 `fcf2dd15573c7e3c12066869dc179a8e257f0f3c6af0af85496cfed41b2f0d01`. The others: an
  earlier one, `3625f9ff62984199230adbc9275171eb83be5624822c2dc4e02edf75a1cb7695`. Given the hardware, rows and free memory that the five other
  machines had recorded, the later wheel makes the same plan as the earlier one did.
- **The two times of one card are not an average or a range.** Machine and order of the runs changed together.

## What held the machines back

| Folder | Card in the automatic run | Card in the best way's run | Link to the card | Host memory |
| :--- | :--- | :--- | ---: | ---: |
| `12gb-1` | 76 °C, 1,875 MHz, 141 W | 75 °C, 1,875 MHz, 136 W | 23.7 GB/s | 121 GiB |
| `12gb-2` | 76 °C, 1,875 MHz, 152 W | 75 °C, 1,890 MHz, 138 W | 12.4 GB/s | 121 GiB |
| `16gb-1` | 96 °C, 1,005 MHz, 114 W | 96 °C, 990 MHz, 114 W | 11.9 GB/s | 85 GiB |
| `16gb-2` | 85 °C, 1,590 MHz, 134 W | 85 °C, 1,545 MHz, 138 W | 13.0 GB/s | 85 GiB |
| `24gb-1` | 73 °C, 2,655 MHz, 353 W | 73 °C, 2,655 MHz, 358 W | 20.3 GB/s | 342 GiB |
| `24gb-2` | 62 °C, 2,775 MHz, 353 W | 61 °C, 2,775 MHz, 352 W | 25.5 GB/s | 45 GiB |
| `32gb-1` | 69 °C, 2,310 MHz, 400 W | 69 °C, 2,325 MHz, 400 W | 55.9 GB/s | 58 GiB |
| `24gb-before-1` | 72 °C, 2,700 MHz, 334 W | 73 °C, 2,700 MHz, 354 W | 23.9 GB/s | 85 GiB |
| `24gb-before-2` | 67 °C, 2,715 MHz, 333 W | 69 °C, 2,715 MHz, 363 W | 24.8 GB/s | 60 GiB |

- `16gb-1` ran at 96 °C and two thirds of the other card's clock, in both runs.
- `24gb-1` spent 355 s writing its saves and the adapter, `24gb-2` 21 s. That is most of the difference between them. The likely cause: before a
  save every tensor is searched for broken values, with one thread per processor in sight. There that was 240, in a container that may use 29. A
  container on another machine showed the same slowdown. This version still has it.

## When memory runs out, or the run is interrupted

| Record | What was done to the run | What it did |
| :--- | :--- | :--- |
| `24gb-1/crowded.json`, `24gb-2/crowded.json` | another program held 8 GiB of the card before the load | ran out while loading, started over with the experts in host memory, finished |
| `24gb-1/squeezed.json`, `24gb-2/squeezed.json` | its memory was cut to 80% after update 8 | tried 4, 2 and 1 rows at a time, started over with the experts in host memory, finished |
| `12gb-interrupted/cut.json` | after update 8 it got no more than its tensors had needed so far | ran out three times, went on each time in a smaller way, finished |
| `12gb-interrupted/killed.json` | killed after update 5 | went on from its save after update 1, finished |
| `12gb-interrupted/tight.json` | 26 GiB of host memory free | finished; it held 23.2 GiB |

These are runs of 20 updates, and every shortage was made on purpose. In the seven full runs memory never ran out. The losses of `killed` differ
from those of `tight` by at most 0.008, those of `cut` by at most 0.011. `12gb-interrupted` ran with a wheel from before both of the above.

## Tool calls right, without and with the adapter

| Folder | Questions | Without | With |
| :--- | ---: | ---: | ---: |
| `12gb-1` | 75 | 39 | 51 |
| `12gb-2` | 25 | 14 | 17 |
| `16gb-1` | 100 | 53 | 65 |
| `16gb-2` | 100 | 53 | 65 |
| `32gb-1` | 100 | 52 | 67 |
| `24gb-before-1` | 100 | 50 | 62 |
| `24gb-before-2` | 100 | 50 | 64 |

No bar reads them. The test asks 25 questions at once. On the 12 GB machines a later batch no longer fit, and on `24gb-1` and `24gb-2` none did
beside the experts, so there is no count for them.

## Open

- **One host only for the 32 GB card.** Four others were given back before anything was measured: the model came too slowly.
  Three machines for the 24 GB card never started.
- **The loss without the adapter is 0.196 on `24gb-1` and `24gb-2`** and 0.199 to 0.200 everywhere else. Rows, settings and
  every package that computes are the same. The cause is not known. With the adapter all nine are alike.
- One model, one seed, rows of 1,024 tokens, servers without a screen.

## The records

`verdict.json` is the reading of one machine; the other files are Loggetta's own reports. They hold the values as written, with a local path by its
name only. `STORE-ONLY.sha256` lists the originals. The first two plans, with what went wrong under them:
[plan 1](https://github.com/pjordanandrsn/experts4bit-qlora/blob/registration/lgc/bench/lgc/LGC-PREREG.md), [plan 2](https://github.com/pjordanandrsn/experts4bit-qlora/blob/registration/lgc2/bench/lgc/LGC-PREREG.md), both told in plan 3.

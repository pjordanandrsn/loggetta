# How long one command takes

**The question.** `loggetta train Qwen/Qwen3-30B-A3B --dataset rows.jsonl`, with nothing else set: how long is it from the start of the
command to the saved adapter?

**The answer.** Between 8 and 51 minutes, depending on the card. On all seven machines its own choice took at most 1.05 times as long as the best way
found by trying them on that machine, and the first forecast it printed was within 3%.

| Card | Host memory | What it picked | Start to saved adapter | Card memory, peak | Host memory that cannot be dropped, peak |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 12 GB | 121 GiB on both | 2 parts, layer by layer, experts in host memory | 45 and 51 min | 9.1 GiB | 23.4 GiB |
| 16 GB | 85 GiB on both | in one go, experts in host memory | 34 and 44 min | 9.7 GiB | 23.3 GiB |
| 24 GB | 45 and 342 GiB | 2 parts, experts on the card | 10 and 17 min | 23.2 GiB | 3.3 GiB |
| 32 GB | 58 GiB | in one go, experts on the card | 8 min | 24.5 GiB | 2.9 GiB |

The cards: RTX 3060, RTX A4000, RTX 4090 and RTX 5090. The peaks are the higher of the two machines.

**Why two machines with one card differ.** One A4000 ran at 96 °C and two thirds of the other's clock: 44 minutes in place of 34. On one 4090 writing
the saves and the adapter took 6 of the 17 minutes, on the other 21 seconds. That can happen on a rented server with many processors of which the
run may use only a few, and this version does not avoid it.

**A first version missed on the 24 GB card.** It kept the experts in host memory and took 1.22 and 1.26 times as long as the best way. The rule for
cards of more than 16 GB was changed, and two other 4090 were timed with it.

Tool calls right out of 100 unseen ones, without and with the adapter: 53 and 65 on both A4000, 52 and 67 on the 5090. The 3060 got through 75 and
25 of the questions: 39 and 51 right on one, 14 and 17 on the other. The two 4090 have no count: the test asks 25 questions at once, and they did
not fit beside the experts.

## What runs

- 1,750 tool-calling conversations from [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE). The tool packs them into rows of
  1,024 tokens and reads each once.
- The model's files are on the disk before the clock starts.
- The records of each run, with heat, clock and power: [evidence/2026-12-30-one-command](https://github.com/pjordanandrsn/loggetta/blob/main/evidence/2026-12-30-one-command/README.md)
- Loggetta as it was tested on the 4090: the wheel with sha256 `fcf2dd15573c7e3c12066869dc179a8e257f0f3c6af0af85496cfed41b2f0d01`. The published wheel
  differs from it in the text of its page alone. The other cards ran the one before, `3625f9ff62984199230adbc9275171eb83be5624822c2dc4e02edf75a1cb7695`.
  For the hardware, rows and free memory they recorded, both make the same plan.

## What it does not show

- **Longer rows.** None above 1,024 tokens is timed.
- **Quality.** 100 calls are a check, not a score, and a lower loss is not better tool calls.
- **New data.** These conversations were used in earlier tests of ours, and the rule for larger cards was changed after a run on them.
- **Your machine.** One model and one seed, on at most two servers a card, without a screen. The processor and the link to the card change the time.

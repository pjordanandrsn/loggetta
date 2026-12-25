# How long one command takes

**The question.** `loggetta train Qwen/Qwen3-30B-A3B --dataset rows.jsonl`, with nothing else set: how long is it from the start of the
command to the saved adapter?

**The answer.** TO MEASURE

| Card | Host memory | What it picked | Start to saved adapter | Card memory, peak | Host memory that cannot be dropped, peak |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 12 GB | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE |
| 16 GB | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE |
| 24 GB | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE |
| 32 GB | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE | TO MEASURE |

Tool calls right out of 100 unseen ones, without and with the adapter: TO MEASURE

## What runs

- 1,750 tool-calling conversations from [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE). The tool packs them into rows of
  1,024 tokens and reads each once.
- The model's files are on the disk before the clock starts.
- The records of each run: TO MEASURE
- Loggetta as it was tested: the wheel with sha256 TO MEASURE. The published wheel differs from it in the text of its page alone.

## What it does not show

- **Longer rows.** None above 1,024 tokens is timed.
- **Quality.** 100 calls are a check, not a score, and a lower loss is not better tool calls.
- **New data.** These conversations were used in earlier tests of ours. Nothing was chosen on them for this one.
- **Your machine.** One model and one seed, on servers without a screen. The processor and the link to the card change the time.

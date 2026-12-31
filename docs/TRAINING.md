# Train on your data and keep the adapter

Since 0.3.0, Loggetta accepts your dataset, includes it in a saved training plan, and exports a reusable
adapter plus the tokenizer and a measured run report. The installation still includes the runtime and kernels:

```bash
python -m pip install --upgrade loggetta
```

This is single-GPU MoE QLoRA through the included experts4bit-qlora runtime. A compatible CUDA device and driver
are required for execution. Planning does not load model weights. Successful planning is an estimate, not a
guarantee that execution cannot run out of memory.

## One command

```bash
loggetta train Qwen/Qwen3-30B-A3B --dataset ./data/train.jsonl
```

That trains once on every row. What is learned is settled by your data, before the hardware is looked at:

| setting | if you give nothing | to choose it |
|---|---|---|
| tokens in a row | the shortest of 512, 1,024, 2,048, 4,096, 8,192 that cuts no example, then steps of 1,024; 2,048 for running text | `--seq` |
| rows in one optimizer update | 8,192 tokens' worth, at least one row | `--rows-per-update` |
| passes over the data | one, each row in an order drawn with `--seed`; the last update may be smaller | `--epochs` or `--steps`, `--no-shuffle-data` |
| learning rate | 0.0002, 3% warmup, cosine decay | `--learning-rate`, `--lr-schedule`, `--warmup-steps` |

A setting you give always wins, and the plan lists it. The machine decides only how an update is run: how many rows at a time
(`--micro-batch`), part by part or layer by layer (`--loop`), and where the experts live (`--experts`). The plan names what it took, why, and
the next in line; [CHOICES.md](CHOICES.md) shows the choice for machines from 8 to 80 GB. However it is run, the update is still the mean over all its trained tokens, so the gradient is the same up to rounding. That
keeps the recipe the same on every machine, not the final weights bit for bit. `--micro-batch` must divide the update; to change the
update itself, use `--rows-per-update` or `--grad-accum`.

**One exception.** When nothing else fits, the plan may store frozen weights in 4 bits: the attention layers of a mixture-of-experts
model, or all layers of a dense one. The adapters then learn on slightly different weights. The plan says when it does this, and
`--fix attn_4bit=false` (dense: `--fix base=bf16`) forbids it. Rank, scaling and targets never depend on the machine.

**On a card of up to 16 GB** a mixture-of-experts run takes every loss over 512 tokens at a time, so an update's logits are never whole on
the card, and keeps at least 1.5 GiB free above PyTorch's own peak. The loss is the same up to rounding. `E4B_CHUNKED_LM_LOSS` and
`--headroom` overrule this.

**While it runs.** The first updates are also the measurement, so nothing is computed twice for it except the short check below:

1. Update 1 runs. Then every other kind of row in your data (one example, several, the smaller last update) is tried once without
   changing a weight, so that rows that do not fit show in minutes and not after hours. The check is skipped where it would cost more
   than one update in twenty.
2. The next updates are timed. In a run of 100 updates or more, the next way in line gets four updates too, and is kept only if it is at
   least 5% faster. If it runs out of memory, or refuses the model, the run says so and goes back.
3. The run prints its forecast, from the start of the command to the saved adapter. With `--save-minutes 0` it ends at the last update.
   If you gave `--hours`, it says when the forecast is longer. It does not stop. A run of fewer than four updates gets no forecast and no such warning.

If memory runs out in an update, that update is dropped and done again, whole, in a way that needs less, and the output says so. The run
then times the new way and prints a new forecast. If no such way is left, it stops and names what it tried. Only a plan that put the experts on
the card as [a close fit](CHOICES.md) has one more: the run starts over by itself with the experts in host memory. What was trained until then
stays in its own folder. When memory runs out inside
the optimizer step, some weights may already have changed: the run goes back to its last save and does the updates since then again. With
`--save-minutes 0` it has none, and stops.

The layer-by-layer way checks itself against the usual one before it trains. If that check fails, the run says so and does the same
update in the usual way. It stops instead if you typed `--loop layer-major`, or if no usual way fits. Any other error, such as a loss that
is not a number, stops the run.

A model with dropout of its own draws other random numbers when its updates are split another way. Its rows and updates stay the same, but
its weights can end up clearly different.

Two runs of one command may settle on different ways when two are close, and then differ by rounding. `--micro-batch` and `--loop`
together fix the way: then nothing is tried, and nothing smaller is used when memory runs out. The receipt lists each way with its updates.

A small file gives few updates. Below 50 the plan starts with a warning and the `--epochs` that reaches 50. Fifty is a rule of thumb,
not a measured limit.

If an example is longer than the model takes, nothing is cut on its own. Loggetta stops before loading, names the rows, and says what
each shorter `--seq` would leave out.

No checkpoint weights are published or uploaded. Data stays local except when you explicitly select a Hub dataset
and it is downloaded. Logs and run reports identify the source and token hash; they do not embed your example text.
Treat dataset paths, Hub dataset names, and tokenizer/model identifiers in reports as potentially private metadata
before sharing them.

## If it is interrupted

A training run on the MoE backend saves where it stands, and one that was stopped, killed or cut off goes on from there:

```bash
loggetta train --resume OUT/RUN_ID
```

The run prints that line, with its folder, when it starts. Nothing else is needed: the model, the data and every setting come from the run's folder.
You may start it from anywhere, and the folder may have been moved. The adapter then goes into the moved folder, or to the `--adapter-out`
you gave at the start. If something else is there by then, `--resume` says what and stops; it deletes nothing.

- It saves before the first update, after it, about every 30 minutes, and at the end. `--save-minutes M` changes the spacing. If saves are
  slow it waits longer, so that they take at most about a hundredth of the time. `--save-minutes 0` turns saving off.
- The two newest saves are kept. A new one is complete on disk before an old one goes; a damaged one is left out and the older used.
- The saves are deleted once the final adapter is written and checked. Until then each is an adapter that `load_adapter` opens; its
  manifest says after which update it was taken. Anything else you put into the `saves` folder stays; a file put inside a save goes with it.
  Folders named `update-NNNNNN` in it belong to the run, whoever made them.
- On a disk that refuses to flush a folder the saves are never deleted, and the run and every `--resume` after it warn about that.
- Before the first update the run checks that the disk has room for three saves and the adapter. If one of the first two saves fails, it
  stops at once. If a later one fails, it says so and trains on.
- What was trained after the last save is trained again.

**The same run, or none.** `--resume` compares the model and its files, the rows, the seed, the learning rates and the adapter's settings
with what was saved. If one differs it names it and stops, for most of them before the weights load. Other versions of packages are only
mentioned, not refused. A run that had stepped down to a way that needs less memory goes on in that way. Unless it
was stopped before it had settled on a way, it does not try rows or make a forecast again. `--hours` no longer applies to it.

On a CPU a continued run ends with the same bytes as one that was never stopped, and tests hold it to that. On a card two runs of one
command already differ by rounding. In one test there, on an RTX 3060, a run killed after update 5 of 20 went on from its save, and its losses
stayed within 0.008 of an undisturbed run's ([records](../evidence/2026-12-30-one-command/README.md)). A real power cut and network disks have
not been tried.

The receipt and the adapter's manifest say how often the run was continued and after which updates. Step times then come from several
starts, without the first two updates after each; memory and load time describe the last start only.

The dense backend does not save on the way.

## Inspect, save, execute

```bash
loggetta plan Qwen/Qwen3-30B-A3B \
  --dataset ./data/train.jsonl --format text \
  --seq 512 --micro-batch 1 --steps 20 --seed 42 --out plan.json

loggetta execute plan.json \
  --out runs/my-training --adapter-out adapters/my-adapter
```

Data settings, learning rate and seed are part of the plan, and `execute` refuses another seed: it would train on the rows
in another order. Make a new plan to change any of them.

**Your dataset is read before the plan is made.** Every row is validated and tokenized first, before the model's
config is even fetched. The plan carries the result as a data profile:
- examples and tokens;
- tokens per example (p50/p90/p99/max) and a length histogram;
- the tokenizer's identity;
- a hash of the encoded examples.

The planner uses the profile to:
- refuse a plan that would read past the data without permission, saying how many steps read it once;
- turn `--epochs N` into steps;
- warn about examples longer than `--seq`: concatenated packing splits them across rows, and isolated packing
  truncates them (the plan states the tokens dropped and how many of them trained).

### The held-out band

A training plan prints one more line under its device and host totals: what held-out rows observed for the same model,
card and placement. Held-out rows are training runs that no planner constant was set or tuned on (the frozen split,
`evidence/planner-split/`). For each term the line gives the range of measured / estimate those rows showed:
- the sampled driver peak over the plan's device total;
- the allocated peak over the allocator estimate;
- with the experts on the host, the host peak over the host estimate.

```
  held-out band      observed on 4 held-out rows from 2 machines (seq 1,024 and 2,048; SPLIT-v3.json):
                     measured / estimate device driver 0.732-0.788; allocator 0.858-0.881; host 0.996-1.055
```

It is an observation, not a prediction: it says what those rows showed on the machines they ran on, and a further
machine may fall outside it. Where an estimate ran low on any held-out row, the plan also warns, for example that the
host estimate "ran LOW on 3 of 4 held-out rows" for ERNIE-4.5-21B-A3B with its experts on the host of an RTX A4000.
Keep headroom for it.

- A band needs at least 2 held-out rows from at least 2 boxes on distinct machines. A cohort whose rows come from one
  box prints `held-out rows from one box only: no band`.
- The match is exact: the model's repository id, the card, and where the experts sit. Anything else prints
  `unmeasured family/card: no band`. The id is the Hub's (`baidu/ERNIE-4.5-21B-A3B-PT`), so a model loaded from a
  local directory reads unmeasured even when it holds the same weights.
- The band never changes an estimate, a budget, feasibility or which plan is chosen. The plan file records it under
  `band`, so a saved plan keeps what was printed.
- `loggetta/planner_bands.json` holds each row's bytes, id and sha256; `bench/build_planner_bands.py` rebuilds it from
  the split and the receipts it cites.

`execute` tokenizes the data again and stops before loading any weights if the result differs from the plan's
profile: the file changed, or the tokenizer did. Plans made before 0.3 have no profile; they, and the Alpaca
demonstration, read only the rows the token budget needs, as before.

Without `--adapter-out`, each execution chooses a fresh `OUT/RUN_ID/adapter` directory: `receipts/RUN_ID/adapter` if you give no `--out`. The run report is
`OUT/RUN_ID.json`, preserving the existing report-discovery layout. An existing adapter output path is rejected
before training; it is never overwritten. `execute(plan, out_dir=None)` returns the report to the Python caller
and defaults the adapter directory to `runs/RUN_ID/adapter`.

## Supported data

Local files: JSON arrays, JSONL, CSV, Parquet, or TXT with one text record per line. A local filename is not a Hub
ID. Local files expose a `train` split, and split slices such as `train[:100]` are supported.

Hub datasets:

```bash
loggetta train Qwen/Qwen3-30B-A3B \
  --dataset your-org/your-dataset --dataset-config english --split train \
  --dataset-revision COMMIT_SHA --format text --text-field body \
  --seq 512 --steps 20 --out runs/hub-training
```

`--dataset-config` and `--dataset-revision` are optional Hub-only arguments. Pin a dataset commit and a model
`--revision` for reproducibility. The run report records the requested dataset revision, the dataset fingerprint,
local source-file SHA-256 where applicable, shuffle seed, and the SHA-256 of the exact token stream consumed.
It does not claim an unpinned Hub ID is an immutable revision.

### Text

```json
{"text": "A complete training document or a conversation you have already formatted."}
```

Use `--format text --text-field FIELD` for a differently named column. Text is tokenized without automatically
adding a BOS token; an EOS token separates records.

### Instruction/input/output (Alpaca)

```json
{"instruction": "Summarize the maintenance note.", "input": "Replaced the worn seal and checked for leaks.", "output": "Seal replaced; leak check completed."}
```

Use `--format alpaca`. `input` is optional. Alternative field names are supported through `--instruction-field`,
`--input-field`, and `--output-field`. Formatting uses the explicit `### Instruction`, `### Input`, and
`### Response` template, not an inferred model-specific chat template.

### Text-only chat messages

```json
{"messages": [{"role": "user", "content": "What was repaired?"}, {"role": "assistant", "content": "The worn seal was replaced."}]}
```

Use `--format chat`, optionally `--messages-field FIELD`. The tokenizer must have a chat template, rendered with
`add_generation_prompt=False`. Under `--loss all` the template tokenizes (`apply_chat_template(tokenize=True)`);
otherwise the rendered text is tokenized with character offsets, so that assistant spans can be masked, which needs a
fast tokenizer. There is no fallback that guesses a chat format.

`--format auto` infers a format only when the columns indicate exactly one supported choice. Ambiguity is a
request to choose a format explicitly, not permission to guess.

## Learning rate

`--learning-rate` is the peak, default 2e-4. With `--lr-schedule cosine`, the default for `train` and `plan`:
- the learning rate rises linearly over a warmup (3% of the steps, at least one; `--warmup-steps N` to choose);
- it then decays along a cosine to 10% of the peak at the last step;
- no step trains at zero.

`--lr-schedule constant` keeps the peak throughout, after a warmup only if `--warmup-steps` asks for one.

The plan states the schedule. The run report records the applied first, peak and last learning rates. Plans saved
before the schedule existed, and Python callers that build a `Workload` directly, train at a constant rate as
before.

## Token and loss semantics

`--loss` decides which tokens are training targets:

| `--loss` | chat | alpaca | text |
|---|---|---|---|
| `auto` (default) | assistant turns | the response | every token |
| `assistant` | assistant turns | the response | refused: plain text has no assistant turns |
| `all` | every token | every token | every token |

- **Chat:** each assistant message's text trains, together with the end-of-turn marker the template closes it with
  (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, ...). That marker is read from the template itself by rendering a
  probe conversation, so the model learns where to stop. System and user turns, the template's headers and any block
  the template inserts before a reply (Qwen3's empty `<think>` block) are context only.
- **Alpaca:** the response trains, followed by its EOS. The `### Instruction` / `### Input` / `### Response` prompt is
  context only.
- **How assistant tokens are found:** every message is located, in order, in the conversation the template renders,
  and character offsets map them onto tokens. This needs a fast tokenizer. A template that rewrites message text,
  or that does not close an assistant turn where expected, is refused with "use --loss all"; it is never guessed.
- **Plans made before `--loss` existed** keep full-sequence loss, as does the Alpaca demonstration.
- **Gradient accumulation averages over trained tokens.** Each micro-batch's mean loss is weighted by its share of
  the optimizer step's trained tokens, so one step does not depend on how its rows are split into micro-batches. A
  micro-batch with nothing to train is skipped, and so is a step with nothing to train; the receipt counts such
  steps. Full-sequence loss with concatenated packing keeps the earlier arithmetic exactly. Under isolated packing
  even `--loss all` excludes each example's first token and the row padding, and accumulation is token-weighted.

Not implemented: tool-call and multimodal chat formats, automatic train/evaluation splitting, or a
validation-loss early-stopping policy.

`--packing` decides how examples share a fixed-length row:

| `--packing` | chat, alpaca | text |
|---|---|---|
| `auto` (default) | isolated | concat |
| `isolated` | isolated | isolated |
| `concat` | concat | concat |

**Isolated** packing places whole examples into rows, in data order. Each example goes into the open row it fills
most tightly, with up to 64 rows open; this is deterministic.
- Positions restart at 0 for every example, so transformers masks attention per example: no example sees another.
- An example's first token is never a target.
- The rest of a row is EOS padding, never trained.
- An example longer than `--seq` is truncated. The plan states how many tokens, and how many trained ones, that
  drops.
- The *rows* are shuffled by the plan's `--seed` (`--no-shuffle-data` keeps their order), so the packing is fixed by
  the data and `--seq` alone.
- The plan counts the data in packed rows: `--epochs` and the "reads it once" suggestion are in rows.

Two costs, both stated in the plan:
- **Memory:** transformers builds a `[micro-batch, 1, seq, seq]` mask for packed rows, and SDPA turns it into a bf16
  bias. The plan prices this as micro-batch × seq² × 3 bytes, about 48 MiB per row at 4,096 tokens and growing
  quadratically.
- **Speed:** flash attention cannot take a mask, so attention runs on SDPA's memory-efficient kernel. The speed cost
  is not modelled. Measured on an RTX A2000 (OLMoE-1B-7B, NF4, seq 2048, alternating arms): steps took 1.11x as long
  as concatenated packing, and the allocator peak rose by the boolean mask alone (4 MiB; the plan prices 12 MiB;
  `evidence/2026-10-07-a2000-packing-ab/packing-ab.json`).

transformers derives per-example masks only when no KV cache exists. The training loop therefore passes
`use_cache=False` together with `position_ids` (a test checks the isolation on a tiny model).

A model that mixes tokens through a recurrent state (state-space, convolution or linear-attention layers) cannot be
isolated by positions, and isolated packing is refused for it; use `--packing concat`.

**Concat** packing joins examples with EOS and cuts them into rows, so attention crosses example boundaries within a
row. Plans made before `--packing` existed keep it.

The plan consumes exactly:

```text
steps * gradient_accumulation * micro_batch * sequence_length
```

input tokens, less the rows a smaller last update leaves out. This counts input positions, not the number of shifted loss targets. Under concatenated packing a final
example may be cut at the token budget, and the report records its unused tail. Under isolated packing rows hold whole
examples, so nothing is cut at the budget. User data is read in an order drawn with `--seed`; `--no-shuffle-data` reads it as it is.

`--epochs N` (instead of `--steps`) reads the dataset N times. The plan records the derived steps:

```text
rows = floor(N * dataset_tokens / sequence_length)     # concatenated
rows = floor(N * packed_rows)                          # isolated
steps = ceil(rows / rows_per_update)                   # the last update has the rows left over
```

A dataset too short for the requested steps is refused by the plan, which suggests the steps that read it once.
Pass `--epochs`, or explicitly add `--repeat-data`, to read it more than once. Repetition and passes are recorded,
not disguised as more unique examples. Repeated passes use the same selected order. Omitting `--dataset` preserves the historical Alpaca demonstration, which repeats
as needed and is announced in the log. It reads `tatsu-lab/alpaca` at revision
`dce01c9b08f87459cf36a430d809084718273017` and skips the 28 rows whose `output` is empty (the first is row 284). The
report records how many rows it skipped (`rows_skipped_empty_output`, counted on every pass). Only the demonstration
skips: a dataset you supply with an empty output is refused.

Tokens are prepared in a temporary memory-mapped file, normally beside the adapter output's parent, and cleaned
up afterward. This avoids retaining every training step's tokens as Python objects. Cache space per planned input
token is 8 bytes (full-sequence loss, concatenated), 9 bytes (masked loss, concatenated) or 13 bytes (isolated packing:
ids, mask and positions). With `--dataset`, the whole-dataset encoding (8 bytes per dataset token, plus 1 for a loss
mask) stays open while packing; `plan` writes that encoding to the system temporary directory. Dataset-reader buffers, the largest encoded row, and temporary disk capacity are outside
the training memory estimator; choose an output filesystem with enough space.

## What is saved

```text
adapters/my-adapter/
    adapter.safetensors
    adapter_manifest.json
    tokenizer.json / tokenizer_config.json / other tokenizer files
runs/my-training/
    RUN_ID.json
    RUN_ID/              while it trains: what `--resume` needs
```

The MoE backend's native adapter artifact contains only the trainable LoRA tensors identified by the runtime's own structural
adapter discovery. It does not serialize the full model state, frozen experts, optimizer, scheduler, or RNG state.
The manifest records the base model and resolved revision when available, exact backend setup (including rank,
alpha and adapter precision), dataset record, learning rate, seed, runtime version, tensor shapes/dtypes, and file
checksums. Model checkpoints addressed by local paths must still be available when the adapter is reloaded.

With an experts4bit-qlora that defines it, the MoE manifest is `backend-adapter/2` (experts4bit-qlora's
`docs/ADAPTER_PORTABILITY.md`, section 6). It adds what the base was quantized to: the expert absmax form training
resolved, the attention recipe, the fused q/k/v count, the package versions, the applied LoRA scale and a fingerprint
of the quantized base (experts always; attention when the adapter trains it). The fingerprint is read where training
kept the expert stacks, as the plan recorded them (`expert_residency`). These checks run right after the model is
prepared, before the first training step, so a run that could not record them is refused before it trains. The base
is fingerprinted again at save and compared scope by scope. If `/2` can only fail at save (a base that changed during
training, for one), the adapter is kept as `/1`, the manifest and the receipt name the reason, and the run status is
`SAVED_V1`. `load_adapter` fingerprints the base it rebuilds the same way and refuses a mismatch instead of loading
the adapter onto another base. With an older
experts4bit-qlora the manifest stays `backend-adapter/1`, and no fact is filled in from a default. The dense executor
writes `/1`. `loggetta inspect --adapter DIR` verifies a directory and prints what it records.

For MoE, this is **native experts4bit-qlora adapter data, not a PEFT `save_pretrained` artifact**. A finished adapter cannot be trained
further with `--resume`: the optimizer's state goes with the saves. Save time is reported separately from measured training-step time. A failed export marks the
run `SAVE_FAILED`; failed integrity checks do not produce an adapter presented as a successful result.

The development [dense executor](DENSE.md) exports PEFT linear LoRA adapters instead. `load_adapter` dispatches by
the checksummed manifest's backend and preserves adapter precision. Both formats exclude optimizer state.

## Reload it

```python
import torch
from transformers import AutoTokenizer
from loggetta import load_adapter

adapter = "adapters/my-adapter"
model = load_adapter(adapter, device="cuda")
tokenizer = AutoTokenizer.from_pretrained(adapter)
```

The loader verifies artifact checksums, rebuilds the recorded setup through the runtime, validates every saved
tensor name/shape/dtype before copying any adapters, and returns the model in evaluation mode. Format prompts
consistently with the training data. The loader does not merge adapters into base weights or enable remote code
trust. The saved base revision is used when known; a missing immutable base revision remains a reproducibility
limitation, explicitly recorded in the manifest.

For an already prepared matching runtime model, use
`loggetta.backends.experts4bit_adapters.load_adapter_weights(model, adapter)`. Its trainable adapter layout and
dtypes must match the artifact exactly. This is useful for validating a save/reload round trip without reloading
the frozen model weights.

**Where a mixture-of-experts adapter works.** `load_adapter` and `loggetta inspect --adapter` take every one, also with attention trained in
4 bits. experts4bit-qlora's paged server takes neither an adapter with trained experts, which is what this command makes unless you say
`--fix train_experts=false`, nor one trained on 4-bit attention. Its export to the PEFT layout
(`python -m experts4bit_qlora.adapter_peft ADAPTER_DIR OUT_DIR`) takes both, but does not record that attention was in 4 bits.

## Validation scope

The test suite covers local/Hub loader wiring, format validation, deterministic packing, shortage/repetition,
saved-plan compatibility, output collision protection, failed-save reporting, and an actual CPU LoRA
train/save/reload round trip using runtime LoRA modules. A separate CUDA test builds a tiny local MoE checkpoint
and exercises the complete pipeline when a GPU is available. CPU tests are not a GPU performance result and do
not establish numerical parity for every model family or runtime configuration.

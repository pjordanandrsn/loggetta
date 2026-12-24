### Training needs a model and a dataset, nothing else

`loggetta train MODEL --dataset rows.jsonl` now settles the rest from the data, before it looks at the hardware, and the plan says why:
rows long enough that no example is cut, updates of 8,192 tokens, one pass over every row. A setting you give always wins.

**What changes for a command that left these out, with `--dataset`:**
- the row length was 512, which could cut examples;
- the steps were 20; now it is one full pass;
- the rows were read in file order; now they are shuffled with `--seed` (`--no-shuffle-data` keeps the order);
- an update was one row; now it is 8,192 tokens' worth. `--grad-accum`, alone or with `--micro-batch`, still sets it;
- `--micro-batch` alone used to set the update as well. Now it only splits it, and must divide it.

A run of fewer than 50 updates starts with a warning and the `--epochs` that would reach 50. Without `--dataset`, a `--micro-batch` that
does not divide `--rows-per-update` is refused; it used to be rounded down.

`--epochs` now trains the rows left over at the end, in a smaller last update; they used to be dropped. An example longer than the model
takes stops the command before the load, with the rows that cause it and what each shorter `--seq` would leave out.

The seed is now part of the plan, and `execute` refuses another one, since it would train on the rows in another order. Give `--seed` to
`plan`, not to `execute`.

Saved plans run as they were, and the demonstration without `--dataset` is unchanged.

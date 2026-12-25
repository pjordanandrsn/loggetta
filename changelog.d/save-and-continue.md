### An interrupted training run goes on where it stood

`loggetta train` now saves its state about every 30 minutes. If it is stopped, killed or cut off, `loggetta train --resume OUT/RUN_ID`
goes on from the last save; the run prints that line, with its folder, when it starts.

- On a CPU a continued run ends with the same bytes as one that was never stopped. On a card this has not been measured yet, and a real power
  cut and network disks have not been tried.
- `--resume` refuses to go on when the model, the rows, the seed, the learning rates or the adapter's settings are not those of the run,
  and names what differs. It goes on from any folder, and after the run's folder was moved.
- When memory runs out inside the optimizer step, the run goes back to its last save and goes on in a way that needs less. Before, it
  stopped.
- The disk must have room for three saves beside the adapter; the run checks this before its first update. The saves are deleted when the
  final adapter is written and checked. `--save-minutes M` changes the spacing, and 0 turns saving off.
- An adapter is read back before it gets its name, so a bad one is never left in its place.
- The receipt and the adapter's manifest say how often a run was continued, so that its times are not read as those of one whole run.
- Only the MoE backend saves. In Python, `execute` saves only when `save_minutes` is given.

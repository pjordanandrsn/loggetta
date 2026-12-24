### The machine's own way to run your recipe is chosen for you

With `--dataset`, `plan` and `train` now try every way to run the recipe's updates on your machine and take the one that measurements rank
fastest among those that fit: how many rows at a time, part by part or layer by layer, experts on the card or in host memory. The plan names
the choice, the next in line, and everything it tried. [docs/CHOICES.md](docs/CHOICES.md) shows it for made-up machines from 8 to 80 GB.

- `--micro-batch`, `--loop` and `--experts` still fix a part of it by hand.
- If nothing fits, the refusal names the rows that cause it and the row length that would fit. No row is cut on its own.
- Frozen weights go to 4 bits only when nothing else fits. Where that would be faster, the plan says how to ask for it.
- A plan made this way leaves at least 1 GiB of host memory free.
- Layer by layer needs an experts4bit-qlora that can price it; without one it is not offered.

Also fixed: pricing a setup no longer draws random weights, so a plan is much faster and leaves torch's random state alone; and a refused
plan with a smaller last update no longer ends in an error.

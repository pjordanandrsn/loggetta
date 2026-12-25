### The optimizer step no longer copies all adapters at once

With `adamw`, the default, the optimizer step on a card made a temporary copy as large as all trained adapters: 2.6 GB for a 30B MoE at rank
16. The adapters are now updated in groups, so a copy of at most 64 MiB is left, or of one tensor if that is larger. The memory estimate
counted neither the old copy nor this one.

- The trained weights are the same, bit for bit. This is tested on a CPU; on a card, neither the bits nor the time have been measured.
- `adamw_8bit` never made this copy and is unchanged.

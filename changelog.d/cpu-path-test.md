### The whole training path is tested without a card

A tiny MoE now goes from `loggetta train` on a file of rows, through load, training and save, to a reloaded adapter, on a CPU,
with the experts on the device and on the host. Nothing a user runs changes: no command offers the CPU.

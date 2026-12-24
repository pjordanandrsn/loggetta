### Receipts record the newer backend switches by value

Nine switches added since experts4bit-qlora 0.58.0 can change a run's memory, speed or numbers, so a receipt now records
their values. `E4B_PAGED_PROFILE` is a path and is recorded by name only.

The README and the PyPI page no longer carry the speed comparison against an old Unsloth release: speed is measured in the
runtime and kernels, and those pages say what still holds. CI also runs the tests on both backends' main branches.

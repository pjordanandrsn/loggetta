### A run times itself, says how long it will take, and survives running out of memory

A run planned from `--dataset` measures on its own first updates. It tries each kind of row in your data once, times the way it runs, and
in runs of 100 updates or more also the next way in line, which it keeps if that is at least 5% faster. Then it prints how long the whole
run will take.

- `--hours H` says when that is longer than you wanted. Nothing is stopped.
- When memory runs out in an update, the update is done again, whole, in a way that needs less memory, and a new forecast follows.
- A trial that runs out of memory does not end the run: it goes back to the way it had. If the layer-by-layer way refuses a model by its
  own checks, the usual way takes over, unless you typed `--loop layer-major` or no usual way fits.
- The receipt lists each way used with its updates, every failure in its own words, and each forecast beside the true time.

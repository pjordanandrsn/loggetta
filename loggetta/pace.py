"""Measure a run on its own updates, forecast its end, and step down when memory runs out.

Every way to run an update gives the same gradient up to rounding (:mod:`.choose`), so the first real updates do the
measuring and nothing has to be put back:

1. the first update runs in the chosen way, for real;
2. each kind of row it did not hold gets a forward and a backward without an optimizer step, so that a kind that does not fit
   shows in the first minutes and not after hours;
3. the next updates are timed. In a long run the next way in line then gets as many, and is kept if it is clearly faster;
4. the forecast is made and written down.

When a forward or backward runs out of memory the weights are untouched: its gradients are dropped, the random state goes back,
and the same update is done again, whole, in the next way that is priced lower, which is then timed for a new forecast. Experts
never move and nothing changes its stored form. A way the user typed is the only one there is, and then the run stops.

Nor does the layer-by-layer step's own refusal end a run: its checks come before anything of the update is kept, and the stock
loop runs the same update without them. Every other error stops the run, in a trial too: a fault of the card or of the data is not
a matter of the way.
"""
from __future__ import annotations

import statistics
import sys
import time
from dataclasses import dataclass

from .choose import describe

#: updates timed for each way, after one that is not
TIMED = 3
#: updates a run must have before the next way in line is tried: below that the trial cannot pay for itself
TRIAL_FROM = 100
#: seconds per token, against the chosen way's, at or below which the next in line is kept
KEEP_AT = 0.95
#: kinds of rows are tried ahead of their turn only when that is at most one update in this many
PROBE_SHARE = 20


class OutOfMemory(RuntimeError):
    """The run ran out of memory and no other way is left. The message names what was tried."""


#: how CUDA, its libraries and Triton say that the card has no room, where torch does not raise its own exception for it
NO_ROOM = ("CUDA out of memory", "CUDA error: out of memory", "CUDA driver error: out of memory", "Triton Error [CUDA]: out of memory",
           "CUDA_ERROR_OUT_OF_MEMORY", "CUBLAS_STATUS_ALLOC_FAILED")


def out_of_memory(error) -> bool:
    """Whether ``error`` is the card out of memory: torch's exception, or the driver's own words. Not any text that says so."""
    cuda = sys.modules.get("torch.cuda")                       # not loaded: then nothing of torch's was raised
    return (cuda is not None and isinstance(error, cuda.OutOfMemoryError)) or \
        (isinstance(error, RuntimeError) and any(x in str(error) for x in NO_ROOM))


def text_of(error) -> str:
    """The first line of an error, for the log and the receipt."""
    return f"{type(error).__name__}: {(str(error).strip() or 'no message').splitlines()[0][:300]}"


@dataclass(frozen=True)
class Way:
    """One way to run the recipe's updates with the model that is loaded."""

    micro_batch: int
    grad_accum: int
    loop: str
    device_bytes: int
    fits: bool = True

    @classmethod
    def from_plan(cls, plan) -> list:
        """The ways ``plan`` was chosen from that need its own loaded model, the chosen one first and the rest in order of
        speed; empty for a plan that was not chosen."""
        ways = [cls(**w) for w in ((plan.provenance or {}).get("choice") or {}).get("same_model") or ()]
        w = plan.workload
        mine = [x for x in ways if (x.micro_batch, x.loop) == (w.micro_batch, w.loop)]
        return mine + [x for x in ways if x not in mine]

    def to_dict(self) -> dict:
        return {"micro_batch": self.micro_batch, "parts": self.grad_accum, "loop": self.loop}


class Rows:
    """What memory and time depend on, per row: its trained tokens, and whether it holds several examples."""

    def __init__(self, workload, masks=None, positions=None, block: int = 4096):
        import numpy as np

        n, self.workload = workload.total_rows, workload
        self.trained = np.full(n, workload.seq_len - 1, dtype=np.int64)
        self.several = np.zeros(n, dtype=bool)
        for i in range(0, n, block):                           # the arrays are mapped files: a block at a time
            if masks is not None:                              # labels shift by one: a row's first token is never a target
                self.trained[i:i + block] = np.asarray(masks[i:i + block])[:, 1:].astype(bool).sum(axis=1)
            if positions is not None:
                self.several[i:i + block] = (np.asarray(positions[i:i + block])[:, 1:] == 0).any(axis=1)

    def tokens(self, step: int) -> int:
        """The tokens of the update's rows that train: the same for every way to run it."""
        rows = self.workload.update_rows(step)
        return int((self.trained[rows.start:rows.stop] > 0).sum()) * self.workload.seq_len

    def _parts(self, step: int, micro_batch: int):
        rows = self.workload.update_rows(step)
        for i in range(rows.start, rows.stop, micro_batch):
            at = slice(i, min(i + micro_batch, rows.stop))
            trained = int(self.trained[at].sum())
            if trained:
                yield (at.stop - at.start, bool(self.several[at].any())), trained

    def kinds(self, micro_batch: int, done: int) -> list:
        """The updates that hold a kind of part update ``done`` did not: another number of rows, one example or several, or
        more trained tokens in one part. For each kind, the update with most of it."""
        held = dict.fromkeys(k for k, _ in self._parts(done, micro_batch))
        most = max((t for _, t in self._parts(done, micro_batch)), default=0)
        best, fullest = {}, None
        for step in range(done + 1, self.workload.steps):
            found = {}
            for kind, trained in self._parts(step, micro_batch):
                n, top = found.get(kind, (0, 0))
                found[kind] = (n + 1, max(top, trained))
                if trained > most:
                    most, fullest = trained, step
            for kind, much in found.items():
                if kind not in held and much > best.get(kind, ((0, 0), None))[0]:
                    best[kind] = (much, step)
        return sorted({s for _, s in best.values()} | ({fullest} if fullest is not None else set()))


def clock_text(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


class Runner:
    """Runs updates in the way in use, and changes the way as the module says.

    ``run(step, way)`` does an update's forward and backward and returns its loss, or None when nothing in it trains.
    ``refusals`` are the errors by which the layer-by-layer step says that it cannot run a model or an update.
    ``random()`` notes the random state and returns the call that puts it back.
    ``clear(everything)`` drops the gradients, and with ``everything`` what a failed update left on the card. ``changed(way,
    why)`` is told of each way that is adopted, the first one too, before its next use. Of a trial only when it is kept: a run
    that dies in one goes on in the way it had.
    ``peak()`` returns the card's allocated and reserved peak since the last call, and starts them afresh. ``later(seconds)``
    is what saves and the last adapter add to that many seconds of updates; without it the forecast ends at the last update
    and says so. ``measured=True`` continues a run: the first of ``ways`` is used, and nothing is measured again."""

    def __init__(self, ways, rows: Rows, run, *, clear, changed=lambda way, why: None, random=lambda: lambda: None,
                 peak=lambda: None, later=None, started=None, hours=None, clock=time.time, log=print,
                 measured=False, refusals=(NotImplementedError,)):
        self.ways, self.rows, self.w, self._run, self._refusals = list(ways), rows, rows.workload, run, tuple(refusals)
        self._clear, self._changed, self._random, self._peak = clear, changed, random, peak
        self._later, self._clock, self._hours, self._log = later, clock, hours, log
        self._started = clock() if started is None else started
        self.way = self.ways[0]
        self.failed, self.refused, self.errors, self.pace, self.peaks, self.forecasts, self.probed = [], [], [], {}, {}, [], 0
        self.out = {"probe": 0, "trial": 0, "training": 0}
        self.used = [{"from_update": 1, **self.way.to_dict(), "why": "continued" if measured else "chosen"}]
        self._phase, self._base, self._times = "settled" if measured else "first", None, []
        self._untimed = False
        if not measured:
            changed(self.way, "chosen")

    # ---- one update -----------------------------------------------------------------------------------------------------

    def update(self, step: int):
        """Update ``step``'s forward and backward, whole, in a way that has room for it."""
        put_back = self._random()
        while True:
            loss, why = self._attempt(step)
            if why is None:
                return loss
            put_back()
            self._again(step, why)

    def step_failed(self, step: int, error, back_to: int) -> None:
        """The optimizer step of update ``step`` ran out of memory and the caller brought weights, optimizer and random state back to
        where ``back_to`` updates were done. Those after it run again, in a way that needs less; what was timed of them is dropped."""
        self._note(step, error, "optimizer step")
        self._again(back_to, f"in the optimizer step of update {step + 1}, back to update {back_to}: {text_of(error)}", ended=step)

    def finished(self, step: int, seconds: float) -> None:
        """Update ``step`` is done, optimizer step included, in ``seconds``."""
        if self._phase == "settled":
            return
        if self._phase == "first":
            self._phase = "chosen"
            self._untimed = self._probe(step)                  # after other work the next update is not timed; else it is
            return
        if self._untimed:
            self._untimed = False
            return
        self._times.append(seconds / self.rows.tokens(step))
        if len(self._times) < TIMED:
            return
        self.pace[self.way], self._times = statistics.median(self._times), []
        if self._phase == "again":
            return self._settle(step)
        if self._phase == "chosen":
            following = self._next()
            if following is None:
                return self._settle(step)
            self._phase, self._base, self._untimed = "trial", self.way, True
            return self._use(following, step + 1, "trial")
        ratio = self.pace[self.way] / self.pace[self._base]
        if ratio <= KEEP_AT:
            why = f"measured {1 / ratio:.2f} times as fast as {describe(self._base)}"
            if self._probe(step, trial=True) is not None:
                self._log(f"{describe(self.way)} is kept: {why}", flush=True)
                self._changed(self.way, why)
                self.used[-1]["kept"] = why
                return self._settle(step)
            self._use(self._base, step + 1, "back: the faster way failed on another kind of row")
        else:
            self._use(self._base, step + 1, f"back: the trial took {ratio:.2f} times as long")
        self._settle(step)

    # ---- inside ---------------------------------------------------------------------------------------------------------

    def _again(self, step: int, why: str, ended: int | None = None) -> None:
        """Update ``step`` comes again after a failure, in another way. ``ended`` updates were done when it failed."""
        ended = step if ended is None else ended
        if self._phase == "trial":
            self._log(f"The trial of {describe(self.way)} failed, and the run goes back to {describe(self._base)}. {why}", flush=True)
            self._use(self._base, step, "back: the trial failed", ended)
            self._settle(step - 1)
        else:
            if self.errors[-1]["memory"]:
                self._lower(step, why, "training", ended)
            else:
                self._stock(step, why, f"in update {step + 1}, before that update changed any weight.")
            self._timed_again(step)
        self._untimed, self._times = True, []

    def _timed_again(self, step: int) -> None:
        """After the way was found another one is in use: the forecast was for the old one."""
        if self._phase == "settled":
            self._phase = "again"
            if self.forecasts:
                follows = "A new one follows in a few updates" if self.w.steps - step > TIMED + 1 else "Too few updates are left for a new one"
                self._log(f"The forecast no longer holds. {follows}.", flush=True)

    def _attempt(self, step: int, doing: str | None = None) -> tuple:
        """``(loss, None)``, or ``(None, why)`` after a failure the run can go on from; any other error is raised."""
        doing = "trial" if self._phase == "trial" else doing or "training"
        try:
            return self._run(step, self.way), None
        except Exception as error:
            memory = out_of_memory(error)
            refused = self.way.loop == "layer_major" and isinstance(error, self._refusals)
            if not memory and not (refused and (doing == "trial" or self._without_checks())):
                raise
            why = self._note(step, error, doing, memory)
        self._clear(True)              # outside the handler: the failed frames, and the tensors they held, are gone
        return None, why

    def _note(self, step: int, error, doing: str, memory: bool = True) -> str:
        """Every failure goes on the record in its own words."""
        self.errors.append({"update": step + 1, "while": doing, **self.way.to_dict(), "memory": memory, "error": text_of(error)})
        (self.failed if memory else self.refused).append(self.way)
        if memory:
            self.out["trial" if self._phase == "trial" else "training" if doing == "optimizer step" else doing] += 1
        return text_of(error)

    def _without_checks(self):
        """The stock way to go on in when the layer-by-layer step refuses: the next in line below what has run out of memory."""
        if self.way.loop != "layer_major":
            return None
        return next((x for x in self.ways if x.loop == "stock" and x.fits and x.device_bytes < self._room()), None)

    def _room(self) -> float:
        return min((x.device_bytes for x in self.failed), default=float("inf"))

    def _stock(self, step: int, why: str, at: str) -> None:
        other = self._without_checks()
        self._log(f"The layer-by-layer step stopped {at} The run goes on with {describe(other)}. The error: {why}", flush=True)
        self._changed(other, why)
        self._use(other, step, "the layer-by-layer step refused")

    def _probe(self, done: int, trial: bool = False):
        """A forward and a backward on each kind of row update ``done`` did not hold; the weights stay as they are. Returns
        whether any ran, or None when a trial's way failed on one."""
        todo, ran = self.rows.kinds(self.way.micro_batch, done), False
        if len(todo) * PROBE_SHARE > self.w.steps:
            return False
        self._clear(False)                                     # the finished update's gradients
        while todo:
            put_back = self._random()
            _, why = self._attempt(todo[0], "probe")
            put_back()
            self._clear(False)
            self.probed, ran = self.probed + 1, True
            if why is None:
                todo.pop(0)
            elif trial:
                self._log(f"{describe(self.way)} was faster but failed on another kind of row. {why}", flush=True)
                return None
            else:
                if self.errors[-1]["memory"]:
                    self._lower(done + 1, why, "probe")
                else:
                    self._stock(done + 1, why, "on a kind of row that comes later in the data. Nothing trained so far is lost.")
                todo = self.rows.kinds(self.way.micro_batch, done)
        return ran

    def _next(self):
        """The next way in line, when the run is long enough for a trial; none that is priced at or above one that failed."""
        if self.w.steps < TRIAL_FROM:
            return None
        return next((x for x in self.ways if x.fits and x != self.way and x not in self.refused and x.device_bytes < self._room()), None)

    def _lower(self, step: int, why: str, where: str, ended: int | None = None) -> None:
        lower = next((x for x in self.ways if x.device_bytes < self.way.device_bytes and x not in self.failed + self.refused), None)
        tried = "; ".join(describe(x) for x in dict.fromkeys(self.failed))
        if lower is None:
            only = " It was the only way allowed by the settings given: without --micro-batch and --loop there may be others." \
                if len(self.ways) == 1 else ""
            at = f"in update {step + 1}" if where == "training" else "on a kind of row that comes later in the data"
            before = "".join(f" Before that, {describe(Way(e['micro_batch'], e['parts'], e['loop'], 0))} stopped in update {e['update']} by its "
                             f"own checks: {e['error']}." for e in self.errors if not e["memory"])
            raise OutOfMemory(f"out of memory {at}, and no way with less memory is left. Tried: {tried}.{only}{before} The error: {why}")
        self._log((f"Out of memory in update {step + 1} with {describe(self.way)}. It is done again, whole, with {describe(lower)}."
                   if where == "training" else f"Out of memory with {describe(self.way)} on a kind of row that comes later in the "
                   f"data. Trained so far: nothing is lost. The run goes on with {describe(lower)}.") + f" The error: {why}", flush=True)
        self._changed(lower, why)
        self._use(lower, step, f"out of memory in update {(step if ended is None else ended) + 1}" if where == "training"
                  else "out of memory on another kind of row", ended)

    def _use(self, way: Way, step: int, why: str, ended: int | None = None) -> None:
        """``way`` from update ``step`` on. Every change goes on the record, with the peak of the way before it, which did the
        updates up to ``ended``."""
        self._close(step if ended is None else ended)
        self.way = way
        self.used.append({"from_update": step + 1, **way.to_dict(), "why": why})

    def _close(self, step: int) -> None:
        now = self._peak()
        if now is not None:
            self.peaks[self.way] = tuple(map(max, self.peaks.get(self.way, now), now))
        self.used[-1].update(to_update=step, device_peak_bytes=now and now[0])

    def _settle(self, step: int) -> None:
        """The way is found: say how long the rest takes."""
        self._phase = "settled"
        pace = self.pace.get(self.way)
        if pace is None:
            return
        elapsed = self._clock() - self._started
        updates = pace * sum(self.rows.tokens(s) for s in range(step + 1, self.w.steps))
        later = None if self._later is None else self._later(updates)
        total = elapsed + updates + (later or 0.0)
        new = "New forecast" if self.forecasts else "Forecast"
        self.forecasts.append({"after_update": step + 1, "way": self.way.to_dict(), "seconds_per_token": pace, "elapsed_seconds": elapsed,
                               "updates_seconds": updates, "saves_seconds": later, "total_seconds": total})
        end = "the last update" if later is None else "saved adapter"
        self._log(f"{new}: {clock_text(total)} from start to {end}, {clock_text(total - elapsed)} of it to come "
                  f"({describe(self.way)}).", flush=True)
        if self._hours and total > 3600 * self._hours:
            self._log(f"That is more than the {self._hours:g} h you gave (--hours). The run goes on.", flush=True)

    # ---- the record -----------------------------------------------------------------------------------------------------

    def record(self) -> dict:
        """For the receipt: each way used and for which updates, every failure in its own words, and each forecast as it was made."""
        if "to_update" not in self.used[-1]:
            self._close(self.w.steps)
        return {"ways": self.used, "chosen_way_held": self.ways[0] not in self.failed + self.refused,
                "out_of_memory": {**self.out, "any": sum(self.out.values()) > 0}, "errors": self.errors, "probed_updates": self.probed,
                "seconds_per_token": [{**w.to_dict(), "median": p} for w, p in self.pace.items()], "forecasts": self.forecasts}

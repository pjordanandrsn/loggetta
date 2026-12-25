"""When a training run saves its state, and how an interrupted one goes on.

A run that saves has a folder of its own, ``OUT/RUN_ID``:

- ``plan.json``: the plan, the seed and where the adapter goes. Nothing else is needed to continue;
- ``starts.jsonl``: a line for each start before its first update, and one for each change of the way updates run before it is
  used. A run that stepped down after running out of memory goes on in that way, not in the plan's;
- ``saves/``: the two newest saves (:mod:`.runstate`), each an adapter folder that loads as it is.

A save is written before the first update, after the first one of every start, after the last one, and in between once
:data:`MINUTES` are over, or :data:`SHARE` times what the last save took if that is longer. When one of the first two cannot be
written the run stops: a full disk shows in minutes. Later the run goes on with the save it has.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

from .plan import ExecutionPlan
from .runstate import (ADAPTER, KEEP, OPTIMIZER, Position, StateRefused, check_identity, differences, newest, read, saves,
                       sync, tensors_identity, trained, write, write_text, written)

SCHEMA = "run-folder/1"
PLAN, STARTS, SAVES = "plan.json", "starts.jsonl", "saves"
#: between two saves, unless the user says otherwise
MINUTES = 30.0
#: a save may take at most one part in this many of the time since the last one
SHARE = 100
GB = 1e9


def checked_minutes(value) -> float:
    """The minutes between two saves: a finite number, 0 or more."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"the minutes between two saves are a number that is 0 or more, not {value}")
    return value


def adapter_bytes(params) -> int:
    return sum(p.numel() * p.element_size() for p in params)


def optimizer_bytes(optimizer, params) -> int:
    """The most ``optimizer``'s state takes once every tensor has had an update: two values per weight, of a weight's own
    size, or of one byte in bitsandbytes' 8-bit AdamW, with two tables and two scales for every 256 weights (small tensors keep
    full values there)."""
    if type(optimizer).__name__ != "AdamW8bit":
        return sum(2 * p.numel() * p.element_size() + 8 for p in params)
    return sum(8 * p.numel() if p.numel() < 4096 else 2 * p.numel() + 2048 + 8 * -(-p.numel() // 256) for p in params)


class Saves:
    """The folder of one run, and its saves. ``new`` for a run that starts, ``open`` for one that goes on."""

    def __init__(self, path, meta: dict, minutes: float, log, clock=time.monotonic):
        self.path, self.minutes, self._log, self._clock = Path(path).expanduser().absolute(), checked_minutes(minutes), log, clock
        for name, kind in (("run_id", str), ("seed", int), ("adapter_dir", str)):
            if not isinstance(meta[name], kind):
                raise TypeError(f"{name} is {meta[name]!r}")
        self.plan = ExecutionPlan.from_dict(meta["plan"])
        self.run_id, self.seed, self.adapter_dir = meta["run_id"], meta["seed"], self.path / meta["adapter_dir"]
        self.at, self.state, self.identity, self.recorded = Position(), None, {}, {}
        #: what makes a save an adapter folder: ``adapter_files(path, info, updates=, continued=)``, and its weights' metadata
        self.adapter_files = self.metadata = None
        #: what the final adapter takes beside writing it, for the forecast
        self.final_seconds = 0.0
        self.count, self.seconds, self.bytes = 0, 0.0, 0
        self._last = self._ended = self._other = 0
        self._lock = open(self.path / PLAN, "r+")
        try:
            import fcntl

            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)       # the system lets go of it when the process dies
        except BlockingIOError:
            self.close()
            raise StateRefused(f"another process is running this run: {self.path}") from None
        except (ImportError, OSError) as e:
            log(f"WARNING: {self.path} cannot be locked ({type(e).__name__}): do not continue this run twice at once")
        try:
            self._events = self._read_events()
        except BaseException:
            self.close()
            raise

    @classmethod
    def new(cls, path, plan, *, seed: int, run_id: str, adapter_dir, minutes: float = MINUTES, log=print, **k) -> "Saves":
        path, adapter = Path(path).expanduser().absolute(), Path(adapter_dir).expanduser().absolute()
        checked_minutes(minutes)
        path.mkdir(parents=True, exist_ok=True)
        meta = {"schema": SCHEMA, "run_id": run_id, "seed": seed, "save_minutes": minutes, "plan": plan.to_dict(),
                "adapter_dir": str(adapter.relative_to(path) if adapter.is_relative_to(path) else adapter)}      # it moves with the folder
        write_text(path / f".{PLAN}", json.dumps(meta, indent=1, sort_keys=True, default=str) + "\n")
        os.replace(path / f".{PLAN}", path / PLAN)
        return cls(path, meta, minutes, log, **k)

    @classmethod
    def open(cls, path, *, minutes: float | None = None, log=print, **k) -> "Saves":
        """The folder of a run that was interrupted. :class:`StateRefused` when there is nothing to go on from."""
        path = Path(path).expanduser().absolute()
        try:
            meta = json.loads((path / PLAN).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise StateRefused(f"no run to continue in {path} ({PLAN}: {type(e).__name__}). It is the folder a run names when it "
                               "starts. A run with --save-minutes 0 has none, and neither has one on the dense backend") from None
        if not isinstance(meta, dict) or meta.get("schema") != SCHEMA:
            raise StateRefused(f"{path / PLAN} is not a {SCHEMA}")
        try:
            self = cls(path, meta, meta["save_minutes"] if minutes is None else minutes, log, **k)
        except StateRefused:
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise StateRefused(f"{path / PLAN} was changed, or another version of this program wrote it ({type(e).__name__}: {e})") from None
        try:
            for left in path.glob("training-tokens-*"):                  # a killed process's packed rows
                shutil.rmtree(left, ignore_errors=True)
            if self.adapter_dir.exists():
                self._has_adapter()
            if saves(path / SAVES):
                _, self.state = newest(path / SAVES, lambda *a, **k: None)          # ``begin`` says what was left out
            elif self._events:
                raise StateRefused(f"no save in {path / SAVES}, and the run had trained")
        except BaseException:
            self.close()
            raise
        return self

    def _has_adapter(self) -> None:
        """Refuse, because the adapter's place is taken: by this run's own, whole, or by something that is not for this run to
        delete. A run that died after its adapter was written still had its saves: they go here."""
        from . import read_adapter_manifest

        where = self.adapter_dir
        more = saves(self.path / SAVES) or not self._events
        away = "This run's adapter goes there. " + ("Move it away, and go on again" if more else "The run has no save left to go on from")
        try:
            manifest, _ = read_adapter_manifest(where)
            whose = manifest.get("run_id") or manifest.get("run")
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as e:
            raise StateRefused(f"{where} is not a whole adapter ({e}). {away}") from None
        if whose != self.run_id:
            raise StateRefused(f"{where} holds the adapter of another run ({whose or 'its manifest does not say which'}). {away}")
        says = f"this run has its adapter: {where}. There is nothing left to train"
        folder = self.path / SAVES
        if folder.exists():
            had = written(folder)
            self.finish()
            if had and not written(folder):
                says += ". Its saves were still there and are deleted now"
            if not self.path.with_name(f"{self.run_id}.json").exists():
                says += ". It was stopped before its receipt was written, so it has none"
        raise StateRefused(says)

    def close(self) -> None:
        self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- what the run is ------------------------------------------------------------------------------------------------

    def know(self, **fields) -> None:
        """More of what makes this run the one it is. One that goes on is refused here, by name, when its save differs."""
        self.identity.update(json.loads(json.dumps(fields)))
        if self.state is not None:
            check_identity(self.state, fields)

    def begin(self, model, optimizer, start: Position, steps: int, **fields) -> Position:
        """Where the run stands: ``start``, which is saved, or what its newest save holds, which is brought back."""
        self.model, self.optimizer, self.steps = model, optimizer, steps
        self.know(**fields, **tensors_identity(model, optimizer))
        if self.state is None:
            self.at = start
            self._check_room()
            try:
                self._save()
            except (OSError, ValueError) as e:
                raise OSError(f"the first save could not be written, so the run stops: {e}") from None
            self._log(f"The run saves its state in {self.path}, every {self.minutes:g} minutes (--save-minutes 0 switches this off). "
                      f"If it is interrupted: train --resume {self.path}", flush=True)
        else:
            self.at = read(self.path / SAVES, model, optimizer, self.identity, self._log)
            self.at.starts.append(len(self.at.step_seconds))
            self._other = sum(f["bytes"] for n, f in self.state["files"].items() if n not in (ADAPTER, OPTIMIZER))
            for line in differences(self.state["recorded"], json.loads(json.dumps(self.recorded))):
                self._log(f"Different from the last start, and not a reason to stop: {line}")
            self._log(f"The run goes on after update {self.at.updates} of {steps}.", flush=True)
        self._check_room()
        self._first, self._marks = self.at.updates + 1, len(self.at.starts)
        self._event(event="start", updates=self.at.updates)
        return self.at

    # ---- the way updates run --------------------------------------------------------------------------------------------

    def pace(self, ways: list) -> dict:
        """What :class:`.pace.Runner` is given: the way last written down first and settled, or the plan's to be measured."""
        used = next((e["setup"] for e in reversed(self._events) if e["event"] == "setup"), None)
        known = any(w.to_dict() == used for w in ways)
        if used is not None and not known:
            self._log(f"The way this run last used is not one of its plan's, so it begins as planned and measures again: {used}")
        return {"ways": sorted(ways, key=lambda w: w.to_dict() != used), "measured": known,
                "changed": self.changed, "later": self.later}

    def changed(self, way, why: str) -> None:
        """``way`` is used from the next update on: written down first, so that a run that dies in it comes back to it."""
        self._event(event="setup", updates=self.at.updates, setup=way.to_dict(), why=why)

    # ---- saves ----------------------------------------------------------------------------------------------------------

    def finished(self) -> None:
        """An update is done: save when it is time to."""
        first = self.at.updates == self._first
        if not (first or self.at.updates == self.steps or self._clock() - self._ended >= self._spacing()):
            return
        try:
            self._save()
        except (OSError, ValueError) as e:
            if first:
                raise OSError(f"the save after update {self.at.updates} could not be written, so the run stops: {e}") from None
            self._ended = self._clock()
            self._log(f"WARNING: no save after update {self.at.updates}: {e}. The run goes on, and the save before it is whole.",
                      flush=True)

    def back(self) -> Position:
        """Bring the newest save back into the running model and optimizer, whose last step failed half done."""
        self.at = read(self.path / SAVES, self.model, self.optimizer, self.identity, self._log)
        if len(self.at.starts) < self._marks:                            # saved before this start
            self.at.starts.append(len(self.at.step_seconds))
        return self.at

    def later(self, seconds: float) -> float:
        """What the saves and the final adapter add to ``seconds`` of updates."""
        return (int(seconds // self._spacing()) + 2) * self._last + self.final_seconds

    def _spacing(self) -> float:
        return max(60 * self.minutes, SHARE * self._last)

    def _save(self) -> None:
        began = self._clock()
        note = {"updates": self.at.updates, "continued": self.note()}
        done = write(self.path / SAVES, self.model, self.optimizer, self.at, self.identity, recorded=self.recorded,
                     metadata=self.metadata, adapter_files=self.adapter_files and (
                         lambda path, info: self.adapter_files(path, info, **note)))
        self._ended = self._clock()
        self._last = self._ended - began
        self._other = done["bytes"] - done["files"][ADAPTER]["bytes"] - done["files"][OPTIMIZER]["bytes"]
        self.count, self.seconds, self.bytes = self.count + 1, self.seconds + self._last, self.bytes + done["bytes"]

    def most_bytes(self) -> tuple:
        """``(a whole save, the final adapter)`` at their largest. Beside the tensors a save holds their names and layout, the
        losses and step times, and the tokenizer, which the first save measures."""
        pairs = trained(self.model, self.optimizer)
        params, names = [p for _, p in pairs], sum(4096 + 8 * len(n) for n, _ in pairs)
        adapter = adapter_bytes(params) + self._other + names
        return adapter + optimizer_bytes(self.optimizer, params) + 80 * self.steps, adapter

    def _room_needed(self) -> list:
        """``[(folder, the most bytes that are still to come on its disk)]``: the saves that stay, the one being written, and the
        final adapter, which may go to another disk."""
        full, adapter = self.most_bytes()
        folder = self.path / SAVES
        have = sum(f.stat().st_size for p in written(folder) for f in p.rglob("*") if f.is_file())
        target = next(p for p in self.adapter_dir.parents if p.exists())
        need = {self.path.stat().st_dev: [self.path, (KEEP + 1) * full - have]}
        need.setdefault(target.stat().st_dev, [target, 0])[1] += adapter
        return list(need.values())

    def _check_room(self) -> None:
        for where, most in self._room_needed():
            free = shutil.disk_usage(where).free
            if free < most:
                raise OSError(f"not enough room on the disk of {where} for this run's saves and its adapter: up to {most / GB:.2f} GB "
                              f"more, and {free / GB:.2f} GB are free. Make room, use another --out, or train without saves "
                              "(--save-minutes 0)")

    def finish(self) -> None:
        """The final adapter is written and was read back. Once the disk has its folder's entry too, which a power cut could still
        take, the saves are not needed any more. Only they go: what someone else put beside them stays."""
        saved = self.path / SAVES
        try:
            for folder in {p.parent for p in (self.adapter_dir, *self.adapter_dir.rglob("*"))}:
                sync(folder)
            for own in written(saved):
                shutil.rmtree(own)
            if any(saved.iterdir()):
                self._log(f"{saved} holds something this run did not write. It stays there.", flush=True)
            else:
                saved.rmdir()
        except OSError as e:
            self._log(f"WARNING: the adapter is written, and the saves stay in {saved}: {e}", flush=True)

    # ---- the record -----------------------------------------------------------------------------------------------------

    def note(self) -> dict:
        """How often the run was interrupted, and after which updates it went on."""
        starts = [e["updates"] for e in self._events if e["event"] == "start"]
        out = {"times": max(0, len(starts) - 1), "at_updates": starts[1:], "updates": self.plan.workload.steps}
        return {**out, "covers": "losses and step times: every start; load, memory, link and saves: the last start"} if out["times"] else out

    def record(self) -> dict:
        return {"count": self.count, "seconds": self.seconds, "bytes": self.bytes, "minutes_between": self.minutes}

    def newest_update(self) -> int | None:
        found = saves(self.path / SAVES)
        return found[0][0] if found else None

    def _event(self, **line) -> None:
        line["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(self.path / STARTS, "ab") as f:
            f.write(b"\n" * self._torn + json.dumps(line).encode() + b"\n")
            f.flush()
            os.fsync(f.fileno())
        self._torn = False
        self._events.append(line)

    def _read_events(self) -> list:
        """The lines of ``starts.jsonl``. One that a dying process left half written says nothing that was used; a whole one that
        is not this run's is refused."""
        try:
            data = (self.path / STARTS).read_bytes()
        except FileNotFoundError:
            data = b""
        self._torn, out = bool(data) and not data.endswith(b"\n"), []
        for n, line in enumerate(data.splitlines(), 1):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not (isinstance(e, dict) and isinstance(e.get("updates"), int)
                    and (e.get("event") == "start" or e.get("event") == "setup" and isinstance(e.get("setup"), dict))):
                raise StateRefused(f"line {n} of {self.path / STARTS} is not one that a run writes: {line[:80].decode(errors='replace')}")
            out.append(e)
        return out

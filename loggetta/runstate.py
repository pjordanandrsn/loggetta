"""A training run's state on disk, so that an interrupted run goes on where it stood.

``write`` puts one save into a folder of saves and ``read`` brings the newest whole one back into a model and its optimizer.
A save holds the trained tensors, the optimizer's state, the random states and the :class:`Position`; never the frozen base,
which is loaded again, and never the user's rows, only a digest of them.

- **One tensor at a time, both ways.** The host is the tight side when experts live in its memory, so no copy of the whole
  adapter or of the whole optimizer state is ever made. ``read`` copies into the tensors that are there, which also makes it
  the way back inside a running process after an update that failed half done.
- **Whole or not at all.** A save is written beside the others, flushed to disk and renamed. The one before it is removed
  only then. ``read`` compares every file with its recorded sha256 first and takes the older save when the newest is damaged.
- **Only its own run.** ``identity`` names what must be the same for the bytes to come out the same; a difference is refused
  by its name. How an update is split into micro-batches is not part of it.

On a CPU a continued run gives the same bytes as one that was not interrupted. On a card it is as close as two runs of the
same command are.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA = "run-state/1"
STATE, ADAPTER, OPTIMIZER = "state.json", "adapter.safetensors", "optimizer.safetensors"
#: whole saves that stay
KEEP = 2
_SAVE = re.compile(r"update-(\d{6,})")
_ASIDE = re.compile(r"\.(writing|replaced)-update-\d{6,}")


class StateRefused(ValueError):
    """The saved state is damaged, or belongs to another run."""


@dataclass
class Position:
    """Where a run stands between two updates. ``updates`` counts every finished one, those without a trained token included."""

    updates: int = 0
    skipped: int = 0
    losses: list = field(default_factory=list)
    step_seconds: list = field(default_factory=list)
    #: what the run's integrity checks compare with: taken before the first update, never again
    start: dict = field(default_factory=dict)
    #: how many step times there were when each start of the run began
    starts: list = field(default_factory=lambda: [0])


def step_times(at: Position, warmup: int) -> list:
    """The step times the median is taken from: without the first ``warmup`` after each start."""
    skip = {i for a in at.starts for i in range(a, a + warmup)}
    return [s for i, s in enumerate(at.step_seconds) if i not in skip] or at.step_seconds


# ---- tensors, one at a time --------------------------------------------------------------------------------------------

#: safetensors' names, in the order its own writer sorts them (it puts the last of these first)
_DTYPES = ("BOOL", "U8", "I8", "I16", "F16", "BF16", "I32", "F32", "F64", "I64")


def _dtype_name(t) -> str:
    import torch

    names = {torch.bool: "BOOL", torch.uint8: "U8", torch.int8: "I8", torch.int16: "I16", torch.float16: "F16",
             torch.bfloat16: "BF16", torch.int32: "I32", torch.float32: "F32", torch.float64: "F64", torch.int64: "I64"}
    if t.dtype not in names:
        raise ValueError(f"no safetensors type for {t.dtype}")
    return names[t.dtype]


@contextlib.contextmanager
def one_thread():
    """PyTorch's own work on the host on a single thread, and as many as before afterwards. It starts one for every processor it
    sees, also in a container that may use far fewer: the threads then use up what the container has by waiting for each other,
    and the system stops all of them until its next turn. A look at one small tensor needs no second thread."""
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def save_tensors(path, tensors, metadata=None, *, finite=False) -> dict:
    """Write ``{name: tensor}`` as a safetensors file and return its ``{"sha256", "bytes"}``. The bytes are those of
    safetensors' own writer, which wants every tensor in host memory at once; here one at a time is copied there.
    ``finite=True`` refuses a tensor with a non-finite value."""
    import torch

    order = sorted(tensors, key=lambda n: (-_DTYPES.index(_dtype_name(tensors[n])), n))
    header, at = {}, 0
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in sorted(metadata.items())}
    for name in order:
        t = tensors[name]
        end = at + t.numel() * t.element_size()
        header[name] = {"dtype": _dtype_name(t), "shape": list(t.shape), "data_offsets": [at, end]}
        at = end
    head = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    head += b" " * (-len(head) % 8)
    sha, size = hashlib.sha256(), 0
    with open(path, "wb") as f, one_thread():
        def put(data):
            nonlocal size
            f.write(data)
            sha.update(data)
            size += len(data)

        put(len(head).to_bytes(8, "little"))
        put(head)
        for name in order:
            t = tensors[name].detach().cpu()
            if finite and not torch.isfinite(t).all():
                raise ValueError(f"refusing to save non-finite adapter tensor {name}")
            if t.numel():
                put(memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy()))
        f.flush()
        os.fsync(f.fileno())
    return {"sha256": sha.hexdigest(), "bytes": size}


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _digest(state: dict) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def write_text(path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def sync(path) -> None:
    """Flush a file, or a folder's list of names, to the disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def file_info(path) -> dict:
    """``{"sha256", "bytes"}`` of a file, which is flushed to the disk too."""
    sync(path)
    return {"sha256": _sha256(path), "bytes": os.path.getsize(path)}


# ---- what is saved -----------------------------------------------------------------------------------------------------

def trained(model, optimizer) -> list:
    """``[(name, parameter)]`` in the optimizer's order: PyTorch keys its state by position, so the order is part of it."""
    names = {id(p): n for n, p in model.named_parameters()}
    return [(names[id(p)], p) for g in optimizer.param_groups for p in g["params"]]


def tensors_identity(model, optimizer) -> dict:
    """The part of a run's identity that the built model and optimizer give: each tensor, in order, and the settings it is
    trained with. How tensors of the same settings are grouped changes no bit, so it is not part of it."""
    settings = []
    for g in optimizer.param_groups:
        here = {k: list(v) if isinstance(v, tuple) else v for k, v in g.items() if k not in ("params", "lr", "initial_lr")}
        if settings and settings[-1]["settings"] == here:
            settings[-1]["tensors"] += len(g["params"])
        else:
            settings.append({"settings": here, "tensors": len(g["params"])})
    return {"trained tensors": [[n, list(p.shape), str(p.dtype)] for n, p in trained(model, optimizer)],
            "optimizer": json.loads(json.dumps({"class": type(optimizer).__name__, "trained with": settings}, default=str))}


def differences(saved: dict, now: dict) -> list:
    """Every field that differs, by name, with both values; a long list by its first difference."""
    out = []
    for k in sorted(set(saved) | set(now)):
        a, b = saved.get(k, "absent"), now.get(k, "absent")
        if a == b:
            continue
        if isinstance(a, list) and isinstance(b, list):
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            a, b = (f"{len(x)} entries, number {i} is {x[i] if i < len(x) else 'absent'}" for x in (a, b))
        out.append(f"{k}: saved {a!r}, this run {b!r}")
    return out


def _random_states(params) -> dict:
    """The CPU's random state and that of the card the adapter is on. Not of every card: asking one opens a context there."""
    import torch

    out = {"random/cpu": torch.get_rng_state()}
    if params and params[0].is_cuda:
        out["random/cuda"] = torch.cuda.get_rng_state(params[0].device)
    return out


def write(folder, model, optimizer, position: Position, identity: dict, *, recorded: dict | None = None,
          adapter_files=None, metadata: dict | None = None, keep: int = KEEP) -> dict:
    """One save of ``position`` in ``folder``; returns its ``{"path", "files": {name: {"sha256", "bytes"}}, "bytes"}``. The
    ``keep`` newest saves stay, and any save of a later update goes: the run came back from there and does it again.

    ``adapter_files(path, info)``, when given, adds what makes the save an adapter folder of its own; ``info`` is the
    ``{"sha256", "bytes"}`` of the adapter's weights, whose file carries ``metadata``. ``recorded`` is kept beside
    ``identity`` and never refused."""
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in _own(folder, _ASIDE):                                  # what a killed process left half done
        shutil.rmtree(old)
    name = f"update-{position.updates:06d}"
    aside = folder / f".writing-{name}"
    for p in (folder / name, aside, folder / f".replaced-{name}"):
        if os.path.lexists(p) and (p.is_symlink() or not p.is_dir()):
            raise FileExistsError(f"{p} is in the way of this save and is not one. Move it away")
    aside.mkdir()
    try:
        pairs = trained(model, optimizer)
        files = {ADAPTER: save_tensors(aside / ADAPTER, dict(pairs), metadata, finite=True)}
        if adapter_files is not None:
            adapter_files(aside, files[ADAPTER])
        for f in sorted(aside.rglob("*")):
            if f.is_file() and str(f.relative_to(aside)) not in files:
                files[str(f.relative_to(aside))] = file_info(f)
        tensors, layout = _random_states([p for _, p in pairs]), []
        for pname, p in pairs:
            entry = {"name": pname, "values": {}, "tensors": {}}
            for k, v in optimizer.state.get(p, {}).items():
                if torch.is_tensor(v):
                    tensors[f"{pname}/{k}"] = v
                    entry["tensors"][k] = "with the parameter" if v.device == p.device else "host"
                else:
                    entry["values"][k] = v
            layout.append(entry)
        files[OPTIMIZER] = save_tensors(aside / OPTIMIZER, tensors)
        state = json.loads(json.dumps({
            "schema": SCHEMA, "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "position": asdict(position),
            "identity": identity, "recorded": recorded or {}, "optimizer": layout, "files": files}))
        write_text(aside / STATE, json.dumps({**state, "sha256": _digest(state)}, indent=1) + "\n")
        sync(aside)
        final = folder / name
        if final.exists():
            os.replace(final, folder / f".replaced-{name}")
        os.replace(aside, final)
        sync(folder)
    except BaseException:
        shutil.rmtree(aside, ignore_errors=True)
        raise
    whole = saves(folder)
    below = [p for n, p in whole if n < position.updates]
    for n, p in whole:
        if n > position.updates or p in below[max(0, keep - 1):]:
            shutil.rmtree(p)
    shutil.rmtree(folder / f".replaced-{name}", ignore_errors=True)
    return {"path": str(final), "files": files, "bytes": sum(f["bytes"] for f in files.values()) + (final / STATE).stat().st_size}


def rows_digest(**arrays) -> str:
    """One digest of the arrays a run trains on, whole; None for one it does not have."""
    import numpy as np

    h = hashlib.sha256()
    for name, a in arrays.items():
        h.update(f"{name} {None if a is None else (a.dtype.str, a.shape)};".encode())
        for i in range(0, 0 if a is None else len(a), 1024):           # mapped files: a block at a time
            h.update(np.ascontiguousarray(a[i:i + 1024]))
    return h.hexdigest()


# ---- coming back -------------------------------------------------------------------------------------------------------

def _own(folder, *names) -> list:
    """The folders in ``folder`` with a name of one of these patterns. A file or a link of such a name is not a save: :func:`write`
    makes folders only."""
    folder = Path(folder)
    return [p for p in (folder.iterdir() if folder.is_dir() else ())
            if any(n.fullmatch(p.name) for n in names) and p.is_dir() and not p.is_symlink()]


def saves(folder) -> list:
    """``[(updates, path)]``, the newest first."""
    return sorted(((int(_SAVE.fullmatch(p.name)[1]), p) for p in _own(folder, _SAVE)), reverse=True)


def written(folder) -> list:
    """Everything in a folder of saves that :func:`write` put there: the saves, and what a killed process left half done. What a
    user keeps beside them is not in it."""
    return _own(folder, _SAVE, _ASIDE)


def check_save(path) -> dict:
    """The save's ``state.json`` when every file it names is as it was written; :class:`StateRefused` names what is not."""
    path = Path(path)
    try:
        state = json.loads((path / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StateRefused(f"{path.name}: {STATE} cannot be read ({type(e).__name__})") from None
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise StateRefused(f"{path.name}: not a {SCHEMA} save")
    if state.pop("sha256", None) != _digest(state):
        raise StateRefused(f"{path.name}: {STATE} is not as it was written")
    for name, info in state["files"].items():
        f = path / name
        if not f.is_file() or _sha256(f) != info["sha256"]:
            raise StateRefused(f"{path.name}: {name} is not as it was written")
    return state


def newest(folder, log=print) -> tuple:
    """``(path, state)`` of the newest save that is whole."""
    found = saves(folder)
    if not found:
        raise StateRefused(f"no save in {folder}")
    damaged = []
    for _, path in found:
        try:
            state = check_save(path)
        except StateRefused as e:
            damaged.append(str(e))
            continue
        for why in damaged:
            log(f"WARNING: a save was left out, an older one is used: {why}")
        return path, state
    raise StateRefused("every save is damaged: " + "; ".join(damaged))


def check_identity(state: dict, identity: dict) -> None:
    """Refuse a save that differs from ``identity``, which may be only the part that is known so far."""
    diff = differences({k: v for k, v in state["identity"].items() if k in identity}, json.loads(json.dumps(identity)))
    if diff:
        raise StateRefused("the saved run is a different one:\n  " + "\n  ".join(diff))


def read(folder, model, optimizer, identity: dict, log=print) -> Position:
    """Bring the newest whole save back into ``model`` and ``optimizer``, and return where it stood. ``identity`` holds their
    :func:`tensors_identity` too: names, shapes, types and order.

    Everything is checked before the first tensor changes. A tensor that had no optimizer state then has none again; what is
    already there with the right shape is written over in place, so a return inside a running process needs no more memory
    on the card than the run had."""
    import torch
    from safetensors import safe_open

    path, state = newest(folder, log)
    check_identity(state, identity)
    pairs = trained(model, optimizer)
    with torch.no_grad(), safe_open(str(path / ADAPTER), framework="pt") as weights, \
            safe_open(str(path / OPTIMIZER), framework="pt") as rest:
        for (name, p), entry in zip(pairs, state["optimizer"]):
            p.copy_(weights.get_tensor(name))
            if not entry["values"] and not entry["tensors"]:
                optimizer.state.pop(p, None)
                continue
            mine = optimizer.state[p]
            mine.update(entry["values"])
            for k, where in entry["tensors"].items():
                saved, have = rest.get_tensor(f"{name}/{k}"), mine.get(k)
                device = p.device if where == "with the parameter" else torch.device("cpu")
                if torch.is_tensor(have) and (have.shape, have.dtype, have.device) == (saved.shape, saved.dtype, device):
                    have.copy_(saved)
                else:
                    mine[k] = saved.to(device)
        torch.set_rng_state(rest.get_tensor("random/cpu").clone())
        if "random/cuda" in rest.keys():
            if pairs[0][1].is_cuda:
                torch.cuda.set_rng_state(rest.get_tensor("random/cuda").clone(), pairs[0][1].device)
            else:
                log("WARNING: the card's random state was not restored: this run is not on a card")
    return Position(**state["position"])

"""A run's state on disk: the same bytes back, one tensor at a time, whole or not at all, and only for its own run."""
import copy
import json
import shutil
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from loggetta import runstate, saving  # noqa: E402
from loggetta.runstate import ADAPTER, OPTIMIZER, STATE, Position, StateRefused, read, saves, tensors_identity, write  # noqa: E402

WHO = {"model": "tiny", "seed": 3}
quiet = {"log": lambda *a, **k: None}


class Killed(BaseException):
    """The process is gone: nothing after this runs, no clean-up either."""


def net():
    """Two sizes, since the 8-bit optimizer keeps small tensors in full, and dropout, which draws a random state."""
    torch.manual_seed(1)
    return torch.nn.Sequential(torch.nn.Linear(80, 60), torch.nn.Dropout(0.3), torch.nn.Linear(60, 3, bias=False), torch.nn.Tanh())


def optimizer(model, kind):
    if kind == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=0.01)
    return pytest.importorskip("bitsandbytes").optim.AdamW8bit(model.parameters(), lr=0.01)


def updates(model, opt, at, until, after=lambda at: None):
    x = torch.linspace(-1, 1, 160).reshape(2, 80)
    while at.updates < until:
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g["lr"] = 0.01 / (1 + at.updates)
        loss = (model(x) * (1 + at.updates % 3)).square().sum()
        loss.backward()
        opt.step()
        at.losses.append(float(loss.detach()))
        at.step_seconds.append(0.5)
        at.updates += 1
        after(at)
    return at


@pytest.mark.parametrize("kind", ["adamw", "adamw_8bit"])
def test_what_the_optimizer_will_hold_is_known_before_it_does(kind):
    """For the room on the disk. To the byte, except that torch's step count is four of the eight that are counted."""
    model = net()
    opt = optimizer(model, kind)
    params = list(model.parameters())
    known = saving.optimizer_bytes(opt, params)
    updates(model, opt, runstate.Position(), 1)
    held = sum(v.nbytes for state in opt.state.values() for v in state.values() if torch.is_tensor(v))
    assert known == held + (4 * len(params) if kind == "adamw" else 0)


def everything(model, opt):
    state = [{k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state.get(p, {}).items()} for p in model.parameters()]
    return [p.detach().clone() for p in model.parameters()], state, torch.get_rng_state()


def same(a, b):
    assert all(map(torch.equal, a[0], b[0])) and torch.equal(a[2], b[2])
    for x, y in zip(a[1], b[1]):
        assert x.keys() == y.keys()
        assert all(torch.equal(x[k], y[k]) and x[k].dtype == y[k].dtype if torch.is_tensor(x[k]) else x[k] == y[k] for k in x)


@pytest.fixture(params=["adamw", "adamw_8bit"])
def kind(request):
    return request.param


def begin(folder, kind):
    model = net()
    opt = optimizer(model, kind)
    torch.manual_seed(5)
    who = {**WHO, **tensors_identity(model, opt)}
    return model, opt, who, lambda at: write(folder, model, opt, at, who)


def test_a_continued_run_gives_the_bytes_of_a_whole_one(tmp_path, kind):
    """Also one that saves after every update, against one that never saves."""
    model, opt, _, _ = begin(tmp_path, kind)
    whole = updates(model, opt, Position(), 9)
    want = everything(model, opt)

    model, opt, who, save = begin(tmp_path, kind)
    save(Position())
    updates(model, opt, Position(), 4, save)
    for until in (6, 9):                                                    # two starts, each from a fresh model
        model = net()
        opt = optimizer(model, kind)
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(7)
        at = read(tmp_path, model, opt, who, **quiet)
        assert at.updates == (4 if until == 6 else 6) and not any(p.grad is not None for p in model.parameters())
        at = updates(model, opt, at, until, lambda at: write(tmp_path, model, opt, at, who))
    same(everything(model, opt), want)
    assert (at.losses, at.updates) == (whole.losses, 9)


@pytest.mark.parametrize("done", [0, 3])
def test_a_failed_optimizer_step_is_taken_back_in_the_running_process(tmp_path, kind, done):
    """The first weight has changed and the others not. Also inside the very first step, when there was no optimizer state yet."""
    model, opt, _, _ = begin(tmp_path, kind)
    updates(model, opt, Position(), 6)
    want = everything(model, opt)

    model, opt, who, save = begin(tmp_path, kind)
    at = updates(model, opt, Position(), done)
    save(at)
    places = [p.data_ptr() for p in model.parameters()]
    held = {id(p): {k: v.data_ptr() for k, v in opt.state[p].items() if torch.is_tensor(v)} for p in model.parameters() if p in opt.state}
    updates(model, opt, copy.deepcopy(at), done + 1)                        # what the failed step had already changed
    with torch.no_grad():
        next(model.parameters()).add_(3)
    at = read(tmp_path, model, opt, who, **quiet)
    assert at.updates == done and (done or not opt.state)                   # state the save does not have is gone
    assert [p.data_ptr() for p in model.parameters()] == places             # written over in place: no more memory than before
    for p in model.parameters():
        assert all(opt.state[p][k].data_ptr() == at_ for k, at_ in held.get(id(p), {}).items())
    updates(model, opt, at, 6)
    same(everything(model, opt), want)


def test_the_file_is_safetensors_and_one_tensor_is_held_at_a_time(tmp_path, monkeypatch):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    kinds = [torch.bool, torch.uint8, torch.int8, torch.int16, torch.float16, torch.bfloat16, torch.int32, torch.float32, torch.float64, torch.int64]
    tensors = {f"t{i}": (torch.rand(3, i + 1) * 9).to(k) for i, k in enumerate(kinds)}
    tensors.update(none=torch.zeros(0, 4), one=torch.tensor(2.5), turned=torch.rand(5, 4).T)
    info = runstate.save_tensors(tmp_path / "a", tensors, {"format": "x"})
    save_file({k: v.contiguous() for k, v in tensors.items()}, tmp_path / "b", metadata={"format": "x"})
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    assert info == runstate.file_info(tmp_path / "a")
    back = load_file(tmp_path / "a")
    assert back.keys() == tensors.keys() and all(torch.equal(back[k], v) and back[k].dtype == v.dtype for k, v in tensors.items())
    with safe_open(tmp_path / "a", "pt") as f:
        assert f.metadata() == {"format": "x"}

    held, most, real = [0], [0], torch.Tensor.cpu

    def cpu(self):                                                          # a copy on the host, as from a card, that says when it goes
        out = real(self).clone()
        held[0] += 1
        most[0] = max(most[0], held[0])
        import weakref
        weakref.finalize(out, lambda: held.__setitem__(0, held[0] - 1))
        return out

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    runstate.save_tensors(tmp_path / "c", tensors)
    assert most[0] <= 2 and len(tensors) > 10                               # the one being written, and the name that still held the last
    with pytest.raises(ValueError, match="non-finite adapter tensor bad"):
        runstate.save_tensors(tmp_path / "d", {"bad": torch.tensor([1.0, float("inf")])}, finite=True)


def test_the_look_for_non_finite_values_takes_one_thread(tmp_path, monkeypatch):
    """With a thread for each of 240 processors, in a container that may use 29, every look waited for the system's next turn."""
    seen, real, before = [], torch.isfinite, torch.get_num_threads()
    monkeypatch.setattr(torch, "isfinite", lambda t: seen.append(torch.get_num_threads()) or real(t))
    try:
        torch.set_num_threads(3)
        runstate.save_tensors(tmp_path / "a", {"x": torch.rand(4), "y": torch.rand(4)}, finite=True)
        assert seen == [1, 1] and torch.get_num_threads() == 3
        with pytest.raises(ValueError, match="non-finite"):
            runstate.save_tensors(tmp_path / "b", {"bad": torch.tensor([float("nan")])}, finite=True)
        assert seen == [1, 1, 1] and torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


# ---- whole or not at all -----------------------------------------------------------------------------------------------

def dying(monkeypatch, when):
    """A process that dies in ``when``: what it would clean up stays, and nothing else happens."""
    state = {"dead": False}

    def die():
        state["dead"] = True
        raise Killed

    real = shutil.rmtree
    monkeypatch.setattr(runstate.shutil, "rmtree", lambda *a, **k: None if state["dead"] else real(*a, **k))
    when(die)


def full(path):
    return sorted(p.name for p in path.iterdir()), {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


class Cut:
    """A file that takes ``room`` more bytes and then dies."""

    def __init__(self, f, room, die):
        self.f, self.room, self.die = f, room, die

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.f.close()

    def write(self, data):
        if len(data) > self.room:
            self.f.write(data[:self.room] if isinstance(data, str) else bytes(data)[:self.room])
            self.f.flush()
            self.die()
        self.room -= len(data)
        return self.f.write(data)

    def __getattr__(self, name):
        return getattr(self.f, name)


@pytest.mark.parametrize("name,room", [(ADAPTER, 0), (ADAPTER, 900), (OPTIMIZER, 0), (OPTIMIZER, 30_000), (STATE, 0), (STATE, 400),
                                       ("extra.txt", 0), ("moved", 0), ("before the old one goes", 0), ("while the old one goes", 0)])
def test_a_process_that_dies_while_it_saves(tmp_path, monkeypatch, name, room):
    model, opt, _, _ = begin(tmp_path, "adamw")
    updates(model, opt, Position(), 7)
    want = everything(model, opt)

    model, opt, who, save = begin(tmp_path, "adamw")
    at = updates(model, opt, Position(), 3, save)
    assert [n for n, _ in saves(tmp_path)] == [3, 2]
    updates(model, opt, at, 4)

    def when(die):
        if name == "moved":
            monkeypatch.setattr(runstate.os, "replace", lambda *a: die())
        elif name == "before the old one goes":
            monkeypatch.setattr(runstate, "saves", lambda f: die())
        elif name == "while the old one goes":
            def half(path, **k):
                next(path.glob("adapter*")).unlink()
                die()
            monkeypatch.setattr(runstate.shutil, "rmtree", half)
        else:
            monkeypatch.setattr(runstate, "open", lambda path, *a, **k: Cut(open(path, *a, **k), room, die)
                                if str(path).endswith(name) else open(path, *a, **k), raising=False)

    dying(monkeypatch, when)
    with pytest.raises(Killed):
        write(tmp_path, model, opt, at, who, adapter_files=lambda path, info: runstate.write_text(path / "extra.txt", "words"))
    monkeypatch.undo()
    model = net()
    opt = optimizer(model, "adamw")
    at = read(tmp_path, model, opt, who, **quiet)
    assert at.updates == (4 if "old one" in name else 3)
    updates(model, opt, at, 7, lambda at: write(tmp_path, model, opt, at, who))
    same(everything(model, opt), want)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["update-000006", "update-000007"]       # nothing half done is left


@pytest.mark.parametrize("link", [False, True], ids=["a file", "a link"])
def test_what_is_only_named_like_a_save_is_none_and_stays(tmp_path, link):
    """A file, or a link to a folder, with the name of a save: not counted, not deleted, and in nobody's way but its own save's."""
    model, opt, who, save = begin(tmp_path / "saves", "adamw")
    at = updates(model, opt, Position(), 3, save)
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes").write_text("mine")
    names = ["update-000500", ".writing-update-000501", ".replaced-update-000502"]
    for name in names:
        p = tmp_path / "saves" / name
        p.symlink_to(tmp_path / "mine", target_is_directory=True) if link else p.write_text("mine")
    assert [n for n, _ in saves(tmp_path / "saves")] == [3, 2]
    assert sorted(p.name for p in runstate.written(tmp_path / "saves")) == ["update-000002", "update-000003"]
    at = updates(model, opt, at, 5, save)
    assert [n for n, _ in saves(tmp_path / "saves")] == [5, 4]
    assert read(tmp_path / "saves", model, opt, who, **quiet).updates == 5
    for n in (500, 501, 502):                                                           # the save of that very name says what is in its way
        with pytest.raises(FileExistsError, match="is in the way of this save and is not one"):
            write(tmp_path / "saves", model, opt, replace(at, updates=n), who)
    assert all(p.is_symlink() if link else p.read_text() == "mine" for p in (tmp_path / "saves" / n for n in names))
    assert (tmp_path / "mine" / "notes").read_text() == "mine" and [n for n, _ in saves(tmp_path / "saves")] == [5, 4]


def test_an_error_while_saving_leaves_what_was_there(tmp_path, monkeypatch):
    model, opt, who, save = begin(tmp_path, "adamw")
    at = updates(model, opt, Position(), 3, save)
    before = full(tmp_path)

    def no_room(path, *a, **k):
        if str(path).endswith(OPTIMIZER):
            raise OSError(28, "No space left on device")
        return open(path, *a, **k)

    monkeypatch.setattr(runstate, "open", no_room, raising=False)
    updates(model, opt, at, 4)
    with pytest.raises(OSError, match="No space left"):
        save(at)
    assert full(tmp_path) == before


def test_two_whole_saves_stay_and_a_later_one_goes_when_the_run_went_back(tmp_path):
    model, opt, who, save = begin(tmp_path, "adamw")
    seen = []
    updates(model, opt, Position(), 5, lambda at: (save(at), seen.append([n for n, _ in saves(tmp_path)])))
    assert seen == [[1], [2, 1], [3, 2], [4, 3], [5, 4]]
    at = Position(**json.loads((tmp_path / "update-000004" / STATE).read_text())["position"])
    save(at)                                                                # written again, and 5 was done from another state
    assert [n for n, _ in saves(tmp_path)] == [4]


def test_a_damaged_save_is_left_out_and_two_are_refused(tmp_path):
    model, opt, who, save = begin(tmp_path, "adamw")
    updates(model, opt, Position(), 4, save)
    said = []
    for name in (ADAPTER, OPTIMIZER, STATE):
        folder = tmp_path / "update-000004"
        kept = (folder / name).read_bytes()
        for broken in (kept[:-9], kept[:70] + bytes([kept[70] ^ 1]) + kept[71:]):
            (folder / name).write_bytes(broken)
            m = net()
            assert read(tmp_path, m, optimizer(m, "adamw"), who, log=lambda s, **k: said.append(s)).updates == 3
            assert "update-000004" in said[-1] and "left out" in said[-1]
        (folder / name).unlink()
        m = net()
        assert read(tmp_path, m, optimizer(m, "adamw"), who, **quiet).updates == 3
        (folder / name).write_bytes(kept)
    for n in (3, 4):
        (tmp_path / f"update-{n:06d}" / ADAPTER).write_bytes(b"")
    before = everything(model, opt)
    with pytest.raises(StateRefused, match="every save is damaged: update-000004: adapter.*update-000003: adapter"):
        read(tmp_path, model, opt, who, **quiet)
    same(everything(model, opt), before)                                    # and nothing was changed before it was known
    with pytest.raises(StateRefused, match="no save in"):
        read(tmp_path / "elsewhere", model, opt, who, **quiet)


# ---- only its own run --------------------------------------------------------------------------------------------------

def test_another_run_is_refused_by_the_name_of_what_differs(tmp_path):
    model, opt, who, save = begin(tmp_path, "adamw")
    updates(model, opt, Position(), 2, save)
    before = everything(model, opt)
    for change, says in (({"seed": 4}, "seed: saved 3, this run 4"), ({"model": "other"}, "model: saved 'tiny', this run 'other'"),
                         ({"more": 1}, "more: saved 'absent', this run 1")):
        with pytest.raises(StateRefused, match=says):
            read(tmp_path, model, opt, {**who, **change}, **quiet)
    renamed = torch.nn.Sequential(torch.nn.Identity(), *copy.deepcopy(model))
    with pytest.raises(StateRefused, match=r"trained tensors: saved .3 entries, number 0 is \['0.weight'.*this run .3 entries, number 0 is \['1.weight'"):
        o = optimizer(renamed, "adamw")
        read(tmp_path, renamed, o, {**WHO, **tensors_identity(renamed, o)}, **quiet)
    for other in (torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.5), torch.optim.Adam(model.parameters())):
        with pytest.raises(StateRefused, match="optimizer: saved"):
            read(tmp_path, model, other, {**WHO, **tensors_identity(model, other)}, **quiet)
    runstate.check_identity(json.loads((tmp_path / "update-000002" / STATE).read_text()), {"seed": 3})   # what is known so far
    same(everything(model, opt), before)
    slower = torch.optim.AdamW(model.parameters(), lr=0.5)                  # the learning rate is the schedule's, not the group's
    assert tensors_identity(model, slower) == tensors_identity(model, opt)


def test_the_order_of_two_tensors_of_one_shape_counts(tmp_path):
    a, b = torch.nn.Parameter(torch.ones(4)), torch.nn.Parameter(torch.zeros(4))
    model = torch.nn.ParameterDict({"a": a, "b": b})
    first, turned = torch.optim.AdamW([a, b]), torch.optim.AdamW([b, a])
    write(tmp_path, model, first, Position(), tensors_identity(model, first))
    with pytest.raises(StateRefused, match="trained tensors"):
        read(tmp_path, model, turned, tensors_identity(model, turned), **quiet)


def test_a_digest_of_the_rows_covers_every_array_and_its_shape():
    import numpy as np

    t = np.arange(6000).reshape(3000, 2)
    m = np.ones((3000, 2), dtype=np.uint8)
    base = runstate.rows_digest(tokens=t, mask=m, positions=None)
    last = t.copy()
    last[-1, -1] += 1
    gone = m.copy()
    gone[1500, 0] = 0
    others = [dict(tokens=last, mask=m, positions=None), dict(tokens=t, mask=gone, positions=None), dict(tokens=t, mask=None, positions=None),
              dict(tokens=t, mask=m, positions=t), dict(tokens=t.reshape(6000, 1), mask=m, positions=None), dict(tokens=t.astype("i4"), mask=m, positions=None)]
    assert len({base, *(runstate.rows_digest(**o) for o in others)}) == 7
    assert runstate.rows_digest(tokens=t, mask=m, positions=None) == base


def test_step_times_leave_out_the_first_ones_of_every_start():
    at = Position(step_seconds=[9.0, 9.0, 1.0, 1.0, 9.0, 9.0, 1.0, 9.0], starts=[0, 4, 7])
    assert runstate.step_times(at, 2) == [1.0, 1.0, 1.0]
    assert runstate.step_times(Position(step_seconds=[4.0, 5.0]), 2) == [4.0, 5.0]      # too few: all of them
    assert runstate.step_times(Position(step_seconds=[4.0, 5.0, 6.0]), 2) == [6.0]


def test_weights_that_are_not_finite_are_never_saved(tmp_path):
    model, opt, who, save = begin(tmp_path, "adamw")
    at = updates(model, opt, Position(), 2, save)
    with torch.no_grad():
        model[0].weight[0, 0] = float("nan")
    at.updates = 3
    with pytest.raises(ValueError, match="non-finite"):
        write(tmp_path, model, opt, at, who)
    assert [n for n, _ in saves(tmp_path)] == [2, 1] and len(list(tmp_path.iterdir())) == 2


def test_groups_of_the_same_settings_are_one_and_the_state_moves_between_them(tmp_path):
    """The loop updates in groups by size, a detail that may change; the settings of each tensor may not."""
    def grouped(sizes, decay=(0.01, 0.01, 0.01)):
        model = net()
        ps, groups = list(model.parameters()), []
        for n in sizes:
            groups.append({"params": [ps.pop(0) for _ in range(n)], "weight_decay": decay[len(groups)]})
        return model, torch.optim.AdamW(groups, lr=0.01)

    model, opt = grouped([3])
    torch.manual_seed(5)
    who = {**WHO, **tensors_identity(model, opt)}
    write(tmp_path, model, opt, updates(model, opt, Position(), 3), who)
    updates(model, opt, Position(updates=3), 6)
    other, opt_other = grouped([1, 1, 1])
    assert {**WHO, **tensors_identity(other, opt_other)} == who
    updates(other, opt_other, read(tmp_path, other, opt_other, who, **quiet), 6)
    same(everything(model, opt), everything(other, opt_other))
    one, two = grouped([1, 2], (0.01, 0.0)), grouped([2, 1], (0.01, 0.0))
    assert tensors_identity(*one)["optimizer"] != tensors_identity(*two)["optimizer"]
    with pytest.raises(StateRefused, match="optimizer: saved"):
        read(tmp_path, *one, {**WHO, **tensors_identity(*one)}, **quiet)

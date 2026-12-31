"""An interrupted run goes on: through the command, on a CPU, with a tiny Qwen3-MoE. The bytes are those of a run that was not."""
import functools
import hashlib
import json
import shutil
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora")
pytest.importorskip("bitsandbytes")

from test_execution import a_plan, hw  # noqa: E402
from test_training_cpu import ROWS, base  # noqa: E402, F401

from loggetta import cli, hardware, runstate, saving  # noqa: E402
from loggetta.backends import experts4bit_adapters, experts4bit_train  # noqa: E402

N, FINISH = 6, saving.Saves.finish
MASKED = [{"instruction": "name a color " * 40, "output": "red"}, {"instruction": "count", "output": "one two three four " * 6}]


class Killed(BaseException):
    """The process is gone: what it would still have done does not happen."""


class Command:
    """``train`` in this process, a save after every update, the last ones kept to compare."""

    def __init__(self, folder, monkeypatch, capsys):
        self.base, self.patch, self.capsys = folder, monkeypatch, capsys
        monkeypatch.setattr(hardware, "probe", lambda **kw: hw())
        monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
        monkeypatch.setattr(saving, "SHARE", 0)
        monkeypatch.setattr(saving.Saves, "finish", lambda s: self.keep(s))
        (folder / "card.json").write_text(json.dumps(hw().to_dict(), default=str))
        self.rows(ROWS * 30)

    def keep(self, saves):
        self.saves = saves
        (saves.path / "saves").rename(saves.path / "kept")

    def rows(self, rows):
        (self.base / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def __call__(self, *options, out="runs", minutes="0.0000001", model=None):
        given = {"--seq": "32", "--rows-per-update": "4", "--steps": str(N), "--learning-rate": "0.01", "--experts": "device",
                 **dict(zip(options[::2], options[1::2]))}
        return self.main("train", model or str(self.base / "base"), "--dataset", str(self.base / "rows.jsonl"), "--hardware", str(self.base / "card.json"),
                         *sum(map(list, given.items()), []), "--fix", "expert_kernel=reference", "--fix", "pin=false",
                         "--out", str(self.base / out), "--save-minutes", minutes)

    def main(self, *argv):
        try:
            rc = cli.main(list(argv))
        finally:
            self.said = "".join(self.capsys.readouterr())
        return rc

    def folder(self, out="runs") -> Path:
        return next(p for p in (self.base / out).iterdir() if p.is_dir())

    def go_on(self, *more, out="runs"):
        return self.main("train", "--resume", str(self.folder(out)), *more)

    def result(self, out="runs"):
        """What must be the same: the adapter's file, the optimizer's, the random state in it, and every loss."""
        folder, receipt = self.folder(out), self.receipt(out)
        last = folder / "kept" / f"update-{receipt['workload']['steps']:06d}"
        files = [(folder / "adapter" / "adapter.safetensors").read_bytes(), (last / runstate.OPTIMIZER).read_bytes()]
        assert files[0] == (last / runstate.ADAPTER).read_bytes()
        return files, receipt["correctness"]

    def receipt(self, out="runs"):
        return json.loads(next((self.base / out).glob("*.json")).read_text())

    def dies(self, target, name, call=1, before=lambda *a, **k: None, error=Killed):
        """The ``call``th call of ``target.name`` from now on ends the process, after ``before``. It cleans nothing up."""
        real, state = getattr(target, name), {"calls": 0}

        def patched(*a, **k):
            state["calls"] += 1
            if state["calls"] == call:
                before(*a, **k)
                if error is Killed:
                    self.patch.setattr(runstate.shutil, "rmtree", lambda *a, **k: None)
                raise error if isinstance(error, type) else error
            return real(*a, **k)

        self.patch.setattr(target, name, patched)
        return state

    def killed(self, run, *where, **k):
        rmtree = shutil.rmtree
        target, name = where[:2]
        real = getattr(target, name)
        self.dies(*where, **k)
        with pytest.raises(Killed):
            run()
        self.patch.setattr(target, name, real)
        self.patch.setattr(runstate.shutil, "rmtree", rmtree)


@pytest.fixture
def train(base, monkeypatch, capsys):  # noqa: F811
    return Command(base, monkeypatch, capsys)


_WHOLE = {}


def whole(train, *options, rows=None):
    """The same run without an interruption; done once for each set of options."""
    key = options + (len(rows or ()),)
    if key not in _WHOLE:
        assert train(*options, out="whole") == 0, train.said
        _WHOLE[key] = train.result("whole")
        assert train.receipt("whole")["continued"] == {"times": 0, "at_updates": [], "updates": N}
    return _WHOLE[key]


def spoil_a_weight(opt, *_, **__):
    with torch.no_grad():
        opt.param_groups[0]["params"][0].add_(1)


#: what the process was doing when it died, and after how many updates it goes on
DEATHS = {
    "before the first update": ((experts4bit_train, "train_update", 1), {}, 0),
    "in a forward": ((experts4bit_train, "train_update", 4), {}, 3),
    "in the optimizer step, one weight changed": ((torch.optim.AdamW, "step", 4), {"before": spoil_a_weight}, 3),
    "while it saves": ((runstate, "file_info", 14), {}, None),
    "between a new save and the end of the old one": ((runstate, "saves", 4), {}, 3),
    "after the last update": ((experts4bit_adapters, "save_adapter", 1), {}, N),
    "in the final adapter": ((experts4bit_adapters, "write_text", N + 2), {}, N),
}


@pytest.mark.parametrize("death", DEATHS)
def test_the_same_bytes_wherever_it_was_interrupted(train, death):
    files, correctness = whole(train)
    where, how, at = DEATHS[death]
    train.killed(train, *where, **how)
    assert not list((train.base / "runs").glob("*.json"))
    last = [line for line in train.said.splitlines() if line.startswith("The run ")][-1]
    assert train.go_on() == 0, train.said
    assert train.result() == (files, correctness)
    note = train.receipt()["continued"]
    assert train.receipt()["run_id"] == train.folder().name                          # still the same run
    assert note["times"] == 1 and note["updates"] == N and (at is None or note["at_updates"] == [at])
    assert f"The run goes on after update {note['at_updates'][0]} of {N}." in train.said
    assert last == f"The run is saved up to update {note['at_updates'][0]} of {N} in {train.folder()}. To go on: train --resume {train.folder()}"


def test_the_adapters_are_updated_in_groups_and_the_grouping_may_change(train):
    files, correctness = whole(train)
    train.patch.setattr(experts4bit_train, "UPDATE_BYTES", 1)                          # a group for each tensor
    train.killed(train, experts4bit_train, "train_update", 4)
    train.patch.setattr(experts4bit_train, "UPDATE_BYTES", 20_000)
    assert train.go_on() == 0, train.said
    assert train.result() == (files, correctness)


def test_interrupted_twice_and_once_before_its_first_save(train):
    files, correctness = whole(train)
    train.killed(train, experts4bit_train, "train_update", 3)
    train.killed(train.go_on, experts4bit_train, "train_update", 1)                  # this start trained nothing
    train.killed(train.go_on, experts4bit_train, "train_update", 3)
    assert train.go_on() == 0, train.said
    assert train.result() == (files, correctness)
    receipt, manifest = train.receipt(), json.loads((train.folder() / "adapter" / "adapter_manifest.json").read_text())
    assert receipt["continued"]["at_updates"] == [2, 2, 4] and receipt["continued"]["times"] == 3
    assert manifest["continued"] == receipt["continued"] and "partial" not in manifest
    assert receipt["licensed_for"] == ["context", "host_growth", "baseline"]         # a part of the updates gives no peak to learn from
    assert "continued  3 time(s), after update 2, 2, 4 of 6: step times come from 4 starts" in train.said
    assert receipt["measured"]["timed_steps"] == "6 of 6: without the first 2 after each start"      # 2, 2 and 2: none is left, so all


@pytest.mark.parametrize("options,rows", [
    (("--optimizer", "adamw_8bit"), None),
    (("--optimizer", "adamw_8bit", "--experts", "host"), None),
    (("--experts", "host", "--loop", "layer-major", "--micro-batch", "2"), None),
    (("--packing", "concat", "--rows-per-update", "1", "--warmup-steps", "3"), MASKED * 6),       # updates that train nothing
    (("--packing", "isolated", "--seq", "64", "--lr-schedule", "constant"), None),                 # several examples in a row
], ids=["8 bit", "8 bit, host", "layer-major", "nothing trains", "isolated"])
def test_the_same_bytes_in_every_setting(train, options, rows):
    if "layer-major" in options:
        from loggetta.backends import experts4bit

        why = experts4bit.layer_major_refusal(SimpleNamespace(architecture="Qwen3MoeForCausalLM"))
        if why:
            pytest.skip(why)
    if rows:
        train.rows(rows)
    files, correctness = whole(train, *options, rows=rows)
    assert (correctness["steps_without_trained_tokens"] > 0) == bool(rows)
    train.killed(lambda: train(*options), experts4bit_train, "train_update", 4)
    assert train.go_on() == 0, train.said
    assert train.result() == (files, correctness)


def test_an_update_that_trains_nothing_is_saved_as_well(train):
    """Otherwise the save after a start's first update, or the last one, would be missing when that update is such a one."""
    train.rows(MASKED * 6)
    options, seen, real = ("--packing", "concat", "--rows-per-update", "1"), [], experts4bit_train.train_update
    train.patch.setattr(experts4bit_train, "train_update", lambda *a, **k: (seen.append(real(*a, **k)), seen[-1])[1])
    assert train(*options) == 0, train.said
    nothing = [i + 1 for i, loss in enumerate(seen) if loss is None]
    assert nothing and len(seen) == N
    for update in nothing[:2]:
        train.killed(lambda u=update: train(*options, out=f"after{u}"), experts4bit_train, "train_update", update + 1)
        assert runstate.saves(train.folder(f"after{update}") / "saves")[0][0] == update


def test_what_was_frozen_is_compared_with_the_first_start(train):
    """Not with what this start loaded: a base that came out otherwise the second time is a failed run, not an unchanged one."""
    train.killed(train, experts4bit_train, "train_update", 3)
    train.patch.setattr(experts4bit_train, "_expert_digest", lambda model: {"loaded": "otherwise"})
    assert train.go_on() != 0
    correctness = train.receipt()["correctness"]
    assert correctness["frozen_expert_digest"] == {"loaded": "otherwise"} and not correctness["frozen_expert_bytes_unchanged"]


def test_a_run_that_saves_gives_the_bytes_of_one_that_does_not(train):
    files, correctness = whole(train)
    assert train(out="never", minutes="0") == 0, train.said
    folder, receipt = train.folder("never"), train.receipt("never")
    assert (folder / "adapter" / "adapter.safetensors").read_bytes() == files[0] and receipt["correctness"] == correctness
    assert [p.name for p in folder.iterdir()] == ["adapter"] and not {"saves", "continued"} & receipt.keys()


def test_a_killed_process(train, tmp_path):
    """The real thing: ``kill -9`` in the middle of an update. What it left, its packed rows too, does not stay."""
    files, correctness = whole(train)
    script = tmp_path / "dies.py"
    script.write_text(textwrap.dedent(f"""
        import functools, os, signal, sys
        sys.path[:0] = {[p for p in sys.path if p]!r}
        from loggetta import cli, hardware, saving
        from loggetta.backends import experts4bit_train as t
        from test_execution import hw
        hardware.probe = lambda **kw: hw()
        t.run, real, calls = functools.partial(t.run, device="cpu"), t.train_update, []
        saving.SHARE = 0
        def update(*a, **k):
            calls.append(1)
            if len(calls) == 4:
                os.kill(os.getpid(), signal.SIGKILL)
            return real(*a, **k)
        t.train_update = update
        sys.exit(cli.main(sys.argv[1:]))
    """))
    seen = []
    train.patch.setattr(cli, "main", lambda argv: seen.extend(argv) or 0)
    train()
    train.patch.undo()
    done = subprocess.run([sys.executable, str(script), *seen], capture_output=True, text=True, timeout=600)
    assert done.returncode == -signal.SIGKILL, done.stdout[-2000:] + done.stderr[-2000:]
    again = Command(train.base, train.patch, train.capsys)
    assert list(again.folder().glob("training-tokens-*")) and len(list((again.folder() / "saves").iterdir())) == 2
    assert again.go_on() == 0, again.said
    assert again.result() == (files, correctness) and not list(again.folder().glob("training-tokens-*"))


def test_interrupted_before_the_first_save_it_starts_from_the_beginning(train):
    from experts4bit_qlora import recipe

    files, correctness = whole(train)
    train.killed(train, recipe, "prepare_qlora_training", 1)
    assert not (train.folder() / "saves").exists() and not (train.folder() / "starts.jsonl").exists()
    assert train.go_on() == 0, train.said
    assert train.result() == (files, correctness) and train.receipt()["continued"]["times"] == 0


# ---- out of memory in the optimizer step ----------------------------------------------------------------------------------

HOST = ("--experts", "host")


def full(*_):
    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 MiB.")


@pytest.mark.parametrize("update", [1, 4])
def test_a_step_that_failed_half_done_is_taken_back(train, update):
    """Against a run whose forward failed in the same update: nothing had changed there, and the rest runs in the same lower way."""
    train.dies(experts4bit_train, "train_update", update, error=full())
    assert train(*HOST, out="forward") == 0, train.said
    train.patch.undo()
    train.__init__(train.base, train.patch, train.capsys)
    calls = train.dies(torch.optim.AdamW, "step", update, before=spoil_a_weight, error=full())
    assert train(*HOST) == 0, train.said
    receipt = train.receipt()
    assert calls["calls"] == N + 1 and receipt["continued"]["times"] == 0            # the failed step, and every update once
    assert train.result() == train.result("forward")
    assert receipt["pace"]["out_of_memory"] == {"probe": 0, "trial": 0, "training": 1, "any": True}
    first, second = receipt["pace"]["ways"]
    assert second["from_update"] == update and second["micro_batch"] < first["micro_batch"] and first["to_update"] == update - 1
    assert len(receipt["measured"]["step_seconds"]) == N


def test_a_start_whose_first_step_is_taken_back_still_counts(train):
    """The save that comes back is older than this start. Its first updates are warm-up, and left out of the time an update takes."""
    train.killed(lambda: train(*HOST), experts4bit_train, "train_update", 4)
    train.dies(torch.optim.AdamW, "step", 1, before=spoil_a_weight, error=full())
    assert train.go_on() == 0, train.said
    receipt = train.receipt()
    assert receipt["pace"]["out_of_memory"]["training"] == 1 and receipt["continued"]["at_updates"] == [3]
    assert receipt["measured"]["timed_steps"] == "2 of 6: without the first 2 after each start"


def test_a_run_goes_on_in_the_way_it_had_stepped_down_to(train):
    """Killed right after the change, before anything was saved in it. It is not chosen again, tried or timed."""
    used = []
    real = experts4bit_train.train_update

    def update(model, rows, micro_batch, *a, **k):
        used.append(micro_batch)
        if len(used) == 3:
            raise full()
        if len(used) == 4:
            train.patch.setattr(runstate.shutil, "rmtree", lambda *a, **k: None)
            raise Killed
        return real(model, rows, micro_batch, *a, **k)

    rmtree = shutil.rmtree
    train.patch.setattr(experts4bit_train, "train_update", update)
    with pytest.raises(Killed):
        train(*HOST)
    train.patch.setattr(runstate.shutil, "rmtree", rmtree)
    lines = [json.loads(x) for x in (train.folder() / "starts.jsonl").read_text().splitlines()]
    assert [(x["event"], x["updates"]) for x in lines] == [("start", 0), ("setup", 0), ("setup", 2)]
    assert used[3] < used[0]
    used[:] = [0] * 4
    assert train.go_on() == 0, train.said
    assert used[4:] == [lines[2]["setup"]["micro_batch"]] * (N - 2)                  # each update left, once, in that way
    receipt = train.receipt()
    way = receipt["pace"]["ways"]
    assert len(way) == 1 and (way[0]["from_update"], way[0]["to_update"], way[0]["why"]) == (3, N, "continued")
    assert receipt["pace"]["forecasts"] == [] and receipt["licensed_for"] and "from the last start to saved adapter" in train.said


# ---- only the same run ----------------------------------------------------------------------------------------------------

def test_what_is_not_the_same_run_is_refused_before_the_weights_are_read(train):
    import numpy as np
    from experts4bit_qlora import recipe

    train.killed(train, experts4bit_train, "train_update", 3)
    load = recipe.prepare_qlora_training
    train.patch.setattr(recipe, "prepare_qlora_training", lambda *a, **k: pytest.fail("the base was loaded"))
    plan, rows = train.folder() / "plan.json", train.base / "rows.jsonl"
    was = plan.read_text()

    def refused(says):
        assert train.go_on() in (1, 2) and says in train.said, train.said

    for change, says in ((lambda m: m.update(seed=9), "order of seed 0"),
                         (lambda m: m["plan"]["workload"].update(steps=5), "updates: saved 6, this run 5"),
                         (lambda m: m["plan"]["workload"].update(micro_batch=1, grad_accum=2), "rows in an update: saved 4, this run 2"),
                         (lambda m: m["plan"]["selected"]["setup"].update(alpha=8), "adapter and base settings: saved")):
        meta = json.loads(was)
        change(meta)
        plan.write_text(json.dumps(meta))
        refused(says)
    plan.write_text(was)

    kept = rows.read_text()
    rows.write_text(kept.replace("blue", "red", 1))
    refused("the training data changed since the plan was made")
    rows.write_text(kept)

    know = experts4bit_train._know_before_load
    for part in ("blocks", "mask", "positions"):                                     # the same file, packed in another way
        train.patch.setattr(experts4bit_train, "_know_before_load", lambda saves, plan, prepared, seed, part=part: know(
            saves, plan, SimpleNamespace(**{**{k: getattr(prepared, k, None) for k in ("blocks", "mask", "positions")},
                                            part: np.zeros((3, 3), np.int64)}), seed))
        refused("rows: saved")
    train.patch.setattr(experts4bit_train, "_know_before_load", know)

    train.patch.setattr(recipe, "prepare_qlora_training", load)
    real = experts4bit_adapters.v2_preflight

    def other(*a, **k):
        out = real(*a, **k)
        out["fingerprints"]["experts"] = {**out["fingerprints"]["experts"], "sha256": "0" * 64}
        return out

    train.patch.setattr(experts4bit_adapters, "v2_preflight", other)
    refused("base as quantized: saved")
    train.patch.setattr(experts4bit_adapters, "v2_preflight", real)
    from loggetta import schedule

    rate = schedule.learning_rates
    train.patch.setattr(schedule, "learning_rates", lambda w: [x * 1.5 for x in rate(w)])
    refused("learning rates: saved")
    train.patch.setattr(schedule, "learning_rates", rate)
    assert train.go_on() == 0, train.said                                            # and as it was, it goes on


def fingerprint(folder):
    return hashlib.sha256((Path(folder) / "model.safetensors").read_bytes()).hexdigest()


@pytest.mark.parametrize("before,now", [(True, True), (True, False), (False, True), (False, False)])
def test_another_base_is_refused_whatever_the_backend_can_compare(train, before, now):
    """A release with a fingerprint for the base's files refuses before it loads them, one without by what they were quantized
    to. The backend may change between the starts: the same base goes on either way."""
    from experts4bit_qlora import recipe

    def backend(has):
        train.patch.setitem(sys.modules, "experts4bit_qlora.resume", SimpleNamespace(base_fingerprint=fingerprint) if has else None)

    files, correctness = whole(train)
    backend(before)
    train.killed(train, experts4bit_train, "train_update", 3)
    weights = train.base / "base" / "model.safetensors"
    kept = weights.read_bytes()
    middle = len(kept) // 2
    weights.write_bytes(kept[:middle] + bytes(len(kept) - middle))
    backend(now)
    both, load, loaded = before and now, recipe.prepare_qlora_training, []
    with train.patch.context() as patch:
        patch.setattr(recipe, "prepare_qlora_training", lambda *a, **k: loaded.append(1) or load(*a, **k))
        assert train.go_on() in (1, 2) and ("base files: saved" if both else "base as quantized: saved") in train.said, train.said
    assert bool(loaded) is not both
    weights.write_bytes(kept)
    assert train.go_on() == 0, train.said
    assert train.result() == (files, correctness) and ("base's files are not compared" in train.said) is not both


def test_a_fetched_model_is_found_without_the_files_nobody_fetched(tmp_path, monkeypatch):
    """huggingface_hub 2 refuses a snapshot that lacks any file of the repository it was not told to leave out. No run fetches a
    README, so no base from the Hub was ever compared, and offline its size was unknown."""
    import fnmatch

    import huggingface_hub

    from loggetta.model import checkpoint_size

    listed = ("README.md", "LICENSE", "config.json", "merges.txt", "tokenizer.json", "model.safetensors")
    for name in listed[2:]:
        (tmp_path / name).write_bytes(b"12345678")

    def snapshot(repo_id, *, revision=None, local_files_only=False, allow_patterns=None):
        assert (repo_id, revision, local_files_only) == ("some/model", "abc", True)
        wanted = [n for n in listed if allow_patterns is None or any(fnmatch.fnmatch(n, p) for p in allow_patterns)]
        if missing := [n for n in wanted if not (tmp_path / n).is_file()]:
            raise FileNotFoundError(f"incomplete: {missing}")
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setitem(sys.modules, "experts4bit_qlora.resume", SimpleNamespace(base_fingerprint=fingerprint))
    plan = SimpleNamespace(model={"model": "some/model", "revision": "abc"})
    assert experts4bit_train._base_files(plan) == fingerprint(tmp_path)
    assert checkpoint_size("some/model", revision="abc")["bytes"] == 8
    (tmp_path / "model.safetensors").unlink()
    assert experts4bit_train._base_files(plan) is None and checkpoint_size("some/model", revision="abc")["bytes"] is None


def test_what_is_only_noted_is_said_and_does_not_stop_it(train):
    files, correctness = whole(train)
    train.killed(train, experts4bit_train, "train_update", 3)
    train.patch.setenv("GNF4_NATIVE_CACHE", "/somewhere/else")
    plan = train.folder() / "plan.json"
    meta = json.loads(plan.read_text())
    meta["plan"]["selected"]["setup"]["expert_residency"] = "host"                   # where the frozen experts lie, not what is learned
    plan.write_text(json.dumps(meta))
    assert train.go_on() == 0, train.said
    for line in ("switch GNF4_NATIVE_CACHE: saved 'absent', this run 'set'", "setup expert_residency: saved 'device', this run 'host'"):
        assert f"Different from the last start, and not a reason to stop: {line}" in train.said
    assert train.result() == (files, correctness)


def test_the_command_refuses_what_it_cannot_go_on_with(train, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        cli.main(["train", "--resume", "x", "--seq", "512", "--split", "train", "--out", "runs", "some/model"])
    said = train.capsys.readouterr().err
    assert stop.value.code == 2 and all(x in said for x in ("model", "--seq", "--split", "--out", "start a new run"))
    for argv, says in ((["train"], "required: model"), (["train", "--resume", "x", "--save-minutes", "0"], "keeps saving")):
        with pytest.raises(SystemExit):
            cli.main(argv)
        assert says in train.capsys.readouterr().err
    assert train.main("train", "--resume", str(train.base / "nowhere")) == 2 and "no run to continue" in train.said and "dense" in train.said

    train.killed(train, experts4bit_train, "train_update", 3)
    other = saving.Saves.open(train.folder(), log=lambda *a, **k: None)
    assert train.go_on() == 2 and "another process is running this run" in train.said
    other.close()
    shutil.move(train.folder() / "saves", train.base / "aside")
    assert train.go_on() == 2 and "no save in" in train.said
    shutil.move(train.base / "aside", train.folder() / "saves")
    assert train.go_on() == 0, train.said
    assert train.go_on() == 2 and "There is nothing left to train" in train.said


# ---- the saves -----------------------------------------------------------------------------------------------------------

def test_every_save_is_an_adapter(train):
    from experts4bit_qlora.adapter_dir import verify_adapter_dir

    from loggetta import load_adapter

    train.killed(train, experts4bit_train, "train_update", 4)
    path = train.folder() / "saves" / "update-000003"
    manifest = verify_adapter_dir(path).manifest
    assert manifest["partial"] == {"updates": 3, "of": N} and manifest["continued"]["times"] == 0
    assert manifest["run_id"] == train.folder().name
    model = load_adapter(str(path), device="cpu")
    ids = torch.tensor([[2, 3, 4, 0]])
    with torch.no_grad():
        tuned = model(ids).logits
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.zero_()
        assert not torch.equal(model(ids).logits, tuned)


def test_the_receipt_says_what_the_saves_took_and_they_go_when_the_adapter_is_whole(train):
    train.patch.setattr(saving.Saves, "finish", FINISH)
    train.patch.setattr(saving, "write", counted := Counted(saving.write))
    assert train() == 0, train.said
    done = train.receipt()["saves"]
    assert done["count"] == counted.calls == N + 1 and done["bytes"] == counted.bytes and 0 < done["seconds"] < 60
    assert sorted(p.name for p in train.folder().iterdir()) == ["adapter", "plan.json", "starts.jsonl"]
    assert f"saves      {N + 1}, " in train.said


class Counted:
    def __init__(self, real):
        self.real, self.calls, self.bytes = real, 0, 0

    def __call__(self, *a, **k):
        out = self.real(*a, **k)
        self.calls += 1
        self.bytes += sum(f.stat().st_size for f in Path(out["path"]).rglob("*") if f.is_file())
        return out


def test_the_saves_stay_when_the_final_adapter_cannot_be_written_or_read_back(train):
    real = experts4bit_adapters.check_files
    train.patch.setattr(experts4bit_adapters, "check_files", lambda d: (_ for _ in ()).throw(ValueError("adapter artifact checksum mismatch: x")))
    assert train() == 1 and train.receipt()["status"] == "SAVE_FAILED"
    assert (train.folder() / "saves" / f"update-{N:06d}").is_dir() and f"saved up to update {N} of {N}" in train.said
    assert not train.receipt().get("artifacts") and not [
        p for p in train.folder().iterdir() if "adapter" in p.name or p.name.startswith(".writing-")]          # nothing bad is left
    train.patch.setattr(experts4bit_adapters, "check_files", real)
    assert train.go_on() == 0, train.said


@pytest.mark.parametrize("schema", ["with the run's name in its manifest", "backend-adapter/1"])
def test_only_its_own_whole_adapter_ends_a_run(train, schema):
    """Two runs were given one --adapter-out: the later one is told whose adapter is there, and goes on once it is moved away."""
    if schema == "backend-adapter/1":                                                # its manifest has no ``run_id``
        train.patch.setattr(experts4bit_adapters, "adapter_schema", lambda: None)
    shared = train.base / "shared"
    train.killed(functools.partial(train, "--adapter-out", str(shared), out="late"), experts4bit_train, "train_update", 3)
    assert train("--adapter-out", str(shared), out="early") == 0, train.said
    early = train.folder("early").name
    assert train.go_on(out="early") == 2 and "There is nothing left to train" in train.said
    assert train.go_on(out="late") == 2
    assert f"{shared} holds the adapter of another run ({early})" in train.said and "Move it away" in train.said
    shared.rename(train.base / "of the early one")
    assert train.go_on(out="late") == 0, train.said
    weights = shared / "adapter.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1])
    shutil.move(train.folder("late") / "kept", train.folder("late") / "saves")
    assert train.go_on(out="late") == 2                                               # damaged later: refused, and not deleted
    assert "not a whole adapter" in train.said and "checksum mismatch: adapter.safetensors" in train.said and weights.exists()
    shutil.rmtree(shared)
    assert train.go_on(out="late") == 0, train.said
    weights.write_bytes(weights.read_bytes()[:-1])                                   # and now no save is left: moving it away helps nobody
    assert train.go_on(out="late") == 2 and "no save left" in train.said and "Move it away" not in train.said and weights.exists()


def test_a_kill_after_the_adapter_was_written_leaves_nothing_behind(train):
    from loggetta import execution

    train.patch.setattr(saving.Saves, "finish", FINISH)
    for out, where in (("a", (saving.Saves, "finish")), ("b", (execution, "grade_load_bound"))):
        train.killed(functools.partial(train, out=out), *where)
        folder, receipt = train.folder(out), bool(list((train.base / out).glob("*.json")))
        assert (folder / "saves").is_dir() and receipt == (out == "a")
        assert train.go_on(out=out) == 2 and "There is nothing left to train" in train.said
        assert "Its saves were still there and are deleted now" in train.said and not (folder / "saves").exists()
        assert ("stopped before its receipt was written" in train.said) == (not receipt)
        assert train.go_on(out=out) == 2 and "saves" not in train.said


@pytest.mark.parametrize("stopped", [False, True], ids=["at the end", "by the next start"])
def test_only_the_runs_own_saves_are_deleted(train, stopped):
    """Someone kept notes and a copy of a save in the folder: they stay, all through the run and after it."""
    train.patch.setattr(saving.Saves, "finish", FINISH)
    train.killed(train, experts4bit_train, "train_update", 3)
    folder = train.folder() / "saves"
    (folder / "notes.txt").write_text("mine")
    for name in ("copy of update-000002", ".writing-notes", ".replaced-notes"):
        (folder / name).mkdir()
        (folder / name / "mine").write_text("mine")
    kept = sorted(p.name for p in folder.iterdir() if not p.name.startswith("update-"))
    if stopped:
        train.killed(train.go_on, saving.Saves, "finish")
    else:
        assert train.go_on() == 0 and f"{folder} holds something this run did not write" in train.said, train.said
    assert train.go_on() == 2 and "There is nothing left to train" in train.said
    assert ("Its saves were still there and are deleted now" in train.said) == stopped
    assert sorted(p.name for p in folder.iterdir()) == kept and (folder / "notes.txt").read_text() == "mine"
    assert all((folder / name / "mine").read_text() == "mine" for name in kept if name != "notes.txt")
    assert train.go_on() == 2 and "Its saves" not in train.said


def test_the_saves_go_only_when_the_disk_has_the_adapters_name(train):
    """A power cut: a file's bytes are flushed when it is written, its folder's entry only when that folder is."""
    import os

    flushed, gone, fsync, rmtree = [], [], os.fsync, shutil.rmtree
    adapter = train.base / "elsewhere" / "adapter"

    def note(fd):
        here = os.fstat(fd)
        flushed.extend(p for p in (adapter, adapter.parent) if p.exists() and adapter.exists() and os.path.samestat(here, p.stat()))
        fsync(fd)

    def remove(path, *a, **k):
        if Path(path).name.startswith("update-") and adapter.exists():
            gone.append(set(flushed))
        rmtree(path, *a, **k)

    train.patch.setattr(saving.Saves, "finish", FINISH)
    train.patch.setattr(os, "fsync", note)
    train.patch.setattr(shutil, "rmtree", remove)
    assert train("--adapter-out", str(adapter)) == 0, train.said
    assert gone == [{adapter, adapter.parent}] * runstate.KEEP

    def refuses(fd):
        if adapter.exists() and os.path.samestat(os.fstat(fd), adapter.parent.stat()):
            raise OSError(22, "Invalid argument")
        fsync(fd)

    adapter.rename(train.base / "first")
    train.patch.setattr(os, "fsync", refuses)
    assert train("--adapter-out", str(adapter), out="again") == 0, train.said         # it has its adapter, and says what stays
    for _ in range(2):                                                                # and at every start after it
        assert len(runstate.saves(train.folder("again") / "saves")) == runstate.KEEP and "WARNING" in train.said and "Invalid argument" in train.said
        assert train.go_on(out="again") == 2 and "There is nothing left to train" in train.said


def test_a_run_goes_on_from_another_folder_and_when_its_own_was_moved(train, tmp_path_factory):
    files, correctness = whole(train)
    train.patch.chdir(train.base)
    train.killed(functools.partial(train, model="base"), experts4bit_train, "train_update", 3)      # a folder, named from here
    old = train.folder()
    train.patch.chdir(tmp_path_factory.mktemp("elsewhere"))
    (train.base / "runs").rename(train.base / "moved")
    assert train.go_on(out="moved") == 0, train.said
    assert train.result("moved") == (files, correctness) and not old.exists()


def test_a_full_disk_stops_a_run_that_begins_and_not_one_that_trains(train, monkeypatch):
    real, state = saving.write, {"calls": 0, "bad": ()}

    def write(*a, **k):
        state["calls"] += 1
        if state["calls"] in state["bad"]:
            raise OSError(28, "No space left on device")
        return real(*a, **k)

    monkeypatch.setattr(saving, "write", write)
    for bad, says, kept in ((1, "the first save could not be written, so the run stops", []),
                            (2, "the save after update 1 could not be written, so the run stops", ["update-000000"])):
        state.update(calls=0, bad=(bad,))
        assert train(out=f"bad{bad}") == 1 and says in train.said and "No space left" in train.said
        saves = train.folder(f"bad{bad}") / "saves"
        assert [p.name for p in saves.iterdir() if saves.is_dir()] == kept if saves.exists() else not kept
    state.update(calls=0, bad=(4, N + 1))                                            # after update 3, and the last one
    assert train() == 0, train.said
    assert "WARNING: no save after update 3" in train.said and "WARNING: no save after update 6" in train.said
    assert sorted(p.name for p in (train.folder() / "kept").iterdir()) == ["update-000004", "update-000005"]


@pytest.mark.parametrize("optimizer", ["adamw", "adamw_8bit"])
def test_the_room_a_run_needs_is_known_before_its_first_update(train, monkeypatch, optimizer):
    """Just enough goes on and one byte less stops, with both numbers; and what is asked for is never less than what it takes."""
    free, needed, expected, real = [1 << 40], [], [], saving.Saves._room_needed
    size = lambda folder: sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())  # noqa: E731

    def note(self):
        (self.path / "saves").mkdir(exist_ok=True)
        (self.path / "saves" / "notes.txt").write_bytes(bytes(1000))                      # someone else's file is no room for a save
        out = real(self)
        needed.append(sum(n for _, n in out))
        (whole, adapter), there = self.most_bytes(), size(self.path / "saves") - 1000
        expected.append(3 * whole - there + adapter)                                  # two kept, one being written, the final one
        return out

    monkeypatch.setattr(saving.Saves, "_room_needed", note)
    monkeypatch.setattr(saving.shutil, "disk_usage", lambda where: SimpleNamespace(free=free[0]))
    assert train("--optimizer", optimizer, out="wide") == 0, train.said
    whole, adapter = train.saves.most_bytes()
    kept = [size(p) for p in (train.folder("wide") / "kept").iterdir()]
    assert max(kept) <= whole < 3 * max(kept) and size(train.folder("wide") / "adapter") <= adapter
    assert needed == expected and len(needed) == 2
    free[0] = max(needed)
    assert train("--optimizer", optimizer, out="enough") == 0, train.said
    free[0] = max(needed) - 1
    assert train("--optimizer", optimizer, out="short") == 1 and "not enough room on the disk" in train.said
    assert f"up to {max(needed) / 1e9:.2f} GB more, and {free[0] / 1e9:.2f} GB are free" in train.said and "--save-minutes 0" in train.said
    assert not (train.folder("short") / "starts.jsonl").exists()


def test_when_a_save_is_due(tmp_path, monkeypatch):
    """Every 30 minutes, later when a save takes more than a hundredth of that, and after the first and last updates."""
    class At:
        updates = 0

    def spaced(step, save, steps=1000, minutes=30.0):
        now, done = [0.0], []
        s = object.__new__(saving.Saves)
        s.at, s.steps, s.minutes, s._first, s._last, s._ended, s._clock = At(), steps, minutes, 1, save, 0.0, lambda: now[0]
        s.path, s.model, s.optimizer, s.identity, s.metadata, s.adapter_files, s._events = tmp_path, None, None, {}, {}, None, []
        s.plan, s.recorded, s.count, s.seconds, s.bytes = a_plan(), None, 0, 0.0, 0

        def write(*_, **__):                                                         # the time a save takes, and nothing written
            now[0] += save
            done.append(s.at.updates)
            return {"bytes": 3, "files": {n: {"bytes": 1} for n in (runstate.ADAPTER, runstate.OPTIMIZER)}}

        monkeypatch.setattr(saving, "write", write)
        for n in range(1, steps + 1):
            now[0] += step
            s.at.updates = n
            s.finished()
        return done, s

    done, s = spaced(10.0, 2.0)
    assert done == [1, 181, 361, 541, 721, 901, 1000]
    s.final_seconds = 7.0
    assert s.later(3 * 1800 + 5) == 5 * 2.0 + 7.0                                    # three on the way, the last one, the adapter
    assert spaced(10.0, 36.0)[0] == [1, 361, 721, 1000]                              # 3,600 s, a hundred times what one takes, from its end
    assert spaced(4000.0, 2.0, steps=5)[0] == [1, 2, 3, 4, 5]                        # an update longer than the spacing
    assert spaced(1.0, 0.5, steps=1)[0] == [1]


def test_a_half_written_line_does_not_hide_the_others(tmp_path):
    s = saving.Saves.new(tmp_path / "r", a_plan(), seed=0, run_id="r", adapter_dir=tmp_path / "a", log=print)
    s._event(event="start", updates=0)
    with open(tmp_path / "r" / "starts.jsonl", "a") as f:
        f.write('{"event": "setup", "upda')
    s.close()
    s = _reopen(tmp_path / "r")
    s._event(event="start", updates=4)
    s.close()
    again = _reopen(tmp_path / "r")
    assert [e["updates"] for e in again._events] == [0, 4] and again.note()["at_updates"] == [4]
    again.close()


def _without(d, k):
    d.pop(k)


@pytest.mark.parametrize("change", [
    lambda m: _without(m, "run_id"), lambda m: _without(m, "adapter_dir"), lambda m: _without(m, "save_minutes"),
    lambda m: _without(m["plan"], "workload"), lambda m: _without(m["plan"], "selected"), lambda m: m["plan"].update(later="x"),
    lambda m: m["plan"]["workload"].update(later="x"), lambda m: m.update(plan=5), lambda m: m.update(seed="x"),
    lambda m: m.update(run_id=5), lambda m: m.update(adapter_dir=None), lambda m: m.update(save_minutes=float("nan"))])
def test_a_plan_that_was_changed_is_refused_in_one_sentence(tmp_path, capsys, change):
    path = tmp_path / "r"
    saving.Saves.new(path, a_plan(), seed=0, run_id="r", adapter_dir=tmp_path / "a", log=print).close()
    was = (path / "plan.json").read_text()
    change(meta := json.loads(was))
    (path / "plan.json").write_text(json.dumps(meta))
    assert cli.main(["train", "--resume", str(path)]) == 2
    said = capsys.readouterr().err
    assert said.startswith("cannot go on: ") and said.count("\n") == 1 and "plan.json" in said
    (path / "plan.json").write_text(was)
    saving.Saves.open(path).close()


@pytest.mark.parametrize("line", ["5", "[]", "{}", '{"event": "other", "updates": 0}', '{"event": "start"}', '{"event": "start", "updates": "x"}',
                                  '{"event": "setup", "updates": 1}', '{"event": "setup", "updates": 1, "setup": 5}'])
def test_a_line_the_run_did_not_write_is_refused_in_one_sentence(tmp_path, capsys, line):
    path = tmp_path / "r"
    with saving.Saves.new(path, a_plan(), seed=0, run_id="r", adapter_dir=tmp_path / "a", log=print) as s:
        s._event(event="start", updates=0)
    was = (path / "starts.jsonl").read_text()
    (path / "starts.jsonl").write_text(was + line + "\n")
    assert cli.main(["train", "--resume", str(path)]) == 2
    said = capsys.readouterr().err
    assert said.startswith("cannot go on: line 2 of ") and said.count("\n") == 1 and "starts.jsonl" in said
    (path / "starts.jsonl").write_text(was)
    _reopen(path).close()                                                            # and the folder is not left locked


def test_a_way_the_plan_does_not_have_is_said_and_measured_again(tmp_path):
    from loggetta.pace import Way

    ways, said = [Way(4, 1, "stock", 3), Way(2, 2, "stock", 2)], []
    s = saving.Saves.new(tmp_path / "r", a_plan(), seed=0, run_id="r", adapter_dir=tmp_path / "a", log=lambda x, **k: said.append(x))
    s.changed(ways[1], "memory")
    assert s.pace(ways)["ways"] == ways[::-1] and s.pace(ways)["measured"] is True and not said
    s.changed(Way(3, 1, "stock", 2), "?")
    assert s.pace(ways)["ways"] == ways and s.pace(ways)["measured"] is False and "not one of its plan's" in said[0]
    s.close()


@pytest.mark.parametrize("minutes", ["nan", "-5", "inf", "-inf"])
def test_minutes_that_are_none_are_refused(minutes, capsys, tmp_path):
    from loggetta import execution

    for argv in (["train", "some/model"], ["train", "--resume", "x"], ["execute", "plan.json"]):
        with pytest.raises(SystemExit) as stop:
            cli.main([*argv, f"--save-minutes={minutes}"])
        said = capsys.readouterr().err
        assert stop.value.code == 2 and "0 or more" in said and "Traceback" not in said
    with pytest.raises(ValueError, match="0 or more"):
        execution.execute(a_plan(), hardware=hw(), out_dir=str(tmp_path / "runs"), save_minutes=float(minutes))
    assert not (tmp_path / "runs").exists()


def _reopen(path):
    return saving.Saves(path, json.loads((path / "plan.json").read_text()), 30, print)


def test_a_backend_without_saves_says_so(monkeypatch, tmp_path):
    from loggetta import execution

    said, ran = [], []

    class Backend:
        NAME = "other"
        run_tag = staticmethod(lambda s: "x")
        executor = staticmethod(lambda kind: lambda plan, **k: ran.append(k) or (_ for _ in ()).throw(RuntimeError("stop")))

    monkeypatch.setattr(execution, "_backend", lambda name: Backend)
    monkeypatch.setattr(execution, "check_here", lambda *a: None)
    monkeypatch.setattr(execution, "check_estimate_env", lambda *a: None)
    with pytest.raises(RuntimeError, match="stop"):
        execution.execute(a_plan(), out_dir=str(tmp_path), save_minutes=30, log=lambda s, **k: said.append(s))
    assert "saves" not in ran[0] and any("other backend does not save its state" in s for s in said) and not list(tmp_path.iterdir())

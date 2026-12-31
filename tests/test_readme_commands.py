"""The README's own commands, as printed and in the order a user meets them, on a CPU with a tiny model: each works, and every path the pages
name is where the files are."""
import functools
import json
import re
import shlex
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora")
pytest.importorskip("bitsandbytes")

from test_execution import hw  # noqa: E402
from test_training_cpu import base  # noqa: E402, F401

ROOT = Path(__file__).resolve().parent.parent
README, PYPI, TRAINING = ((ROOT / f).read_text() for f in ("README.md", "PYPI.md", "docs/TRAINING.md"))


def printed(start, page=README) -> list:
    """The commands on the page that begin with ``start``, without their comments."""
    code = re.findall(r"`(loggetta [^`]+)`", page) + re.findall(r"^(loggetta .+)$", page, re.M)
    return [c.split("  #")[0].strip() for c in code if c.startswith(start)]


@pytest.fixture
def user(base, monkeypatch, capsys):  # noqa: F811
    """Types a printed command in the folder with the rows. Only the model's name and what a CPU needs are put in."""
    from loggetta import cli, hardware
    from loggetta.backends import experts4bit_train

    monkeypatch.setattr(hardware, "probe", lambda **kw: hw())
    monkeypatch.setattr(experts4bit_train, "run", functools.partial(experts4bit_train.run, device="cpu"))
    monkeypatch.chdir(base)
    Path("card.json").write_text(json.dumps(hw().to_dict(), default=str))

    def types(command, **names):
        for a, b in {"Qwen/Qwen3-30B-A3B": "base", "MODEL": "base", **names}.items():
            command = command.replace(a, b)
        argv = shlex.split(command)[1:]
        if argv[0] in ("train", "plan") and "--resume" not in argv:
            argv += ["--hardware", "card.json", "--fix", "expert_kernel=reference", "--fix", "pin=false"]
        rc = cli.main(argv)
        said = capsys.readouterr()
        assert rc == 0, command + "\n" + said.out[-3000:] + said.err[-3000:]
        return said.out
    return types


def test_a_first_run_an_interruption_and_the_adapter(user, monkeypatch):
    from loggetta.backends import experts4bit_adapters

    class Off(BaseException):
        """The machine went off just before the adapter was written."""

    def off(*a, **k):
        raise Off

    (train,), (go_on,) = set(printed("loggetta train Qwen")), printed("loggetta train --resume")
    with monkeypatch.context() as m, pytest.raises(Off):
        m.setattr(experts4bit_adapters, "save_adapter", off)
        user(train)
    (run,) = (p.name for p in Path("receipts").iterdir() if p.is_dir())
    assert "The run goes on after update" in user(go_on, RUN_ID=run)
    # every path of the pages with a run in it, the guide's own default included
    named = set(re.findall(r"[\w./-]*RUN_ID(?:/\w+)?", README + PYPI))
    assert named == {"receipts/RUN_ID/adapter", "receipts/RUN_ID"} and all(Path(p.replace("RUN_ID", run)).is_dir() for p in named)
    assert Path(f"receipts/{run}.json").is_file() and "`receipts/RUN_ID/adapter`" in TRAINING

    (loads,) = re.findall(r"```python\n(.*?)```", README, re.S)
    out = {}
    exec(loads.replace("RUN_ID", run).replace('"cuda"', '"cpu"'), out)
    assert any("lora" in n for n, _ in out["model"].named_parameters())

    (learned,) = re.findall(r"`(--observations [^`]+)`", README)
    from loggetta.execution import load_observations
    assert [o["run_id"] for o in load_observations(learned.split()[1])] == [run]
    user(printed("loggetta plan MODEL --dataset")[0] + " " + learned)


def test_a_saved_plan_trains_the_users_rows(user):
    """The two commands stand in one cell. Without --dataset the first would save the demonstration's plan."""
    (save,), (run,) = (c for c in [[c for c in printed("loggetta plan") if "--out" in c], printed("loggetta execute")])
    user(save)
    user(run)
    receipt = json.loads(next(Path("receipts").glob("*.json")).read_text())
    assert receipt["status"] == "OK" and receipt["data"]["examples_used"] == len(Path("rows.jsonl").read_text().splitlines())


def test_the_saves_can_be_switched_off_as_the_pages_say(user):
    (off,) = set(re.findall(r"`(--save-minutes 0)`", README))
    assert off in PYPI and off in TRAINING
    said = user(printed("loggetta train Qwen")[0] + " " + off)
    assert "saves its state" not in said and next(Path("receipts").glob("*.json"))


def test_the_message_that_names_the_saves_says_how_to_switch_them_off(user):
    (said,) = (x for x in user(printed("loggetta train Qwen")[0]).splitlines() if x.startswith("The run saves its state"))
    assert "--save-minutes 0" in said and "--resume" in said


def test_inspect_as_printed(user):
    for command in printed("loggetta inspect", README):
        if "--torch-index" not in command:                       # that one asks the driver of this very machine
            user(command)

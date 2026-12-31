"""scripts/check_published.py: its described machine and its reading of a plan, without installing anything."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_published", ROOT / "scripts" / "check_published.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_the_described_machine_is_one_the_planner_reads():
    from loggetta.hardware import HardwareProfile

    m = HardwareProfile.from_dict(check.machine(12, 64), origin="a file")
    assert m.gpu(0).memory_total.value == 12 << 30 and m.host.memory_available.value == int(0.85 * 64 * (1 << 30))
    assert m.to_dict()["gpus"][0].keys() == check.machine(12, 64)["gpus"][0].keys()


def test_the_choice_on_file_is_found_and_a_missing_machine_is_named():
    assert check.on_file(12, 64) == "2 parts, layer by layer, experts in host memory"
    assert check.on_file(32, 16) == "in one go, experts on the card"
    with pytest.raises(SystemExit, match="7 GB"):
        check.on_file(7, 64)


def test_a_plan_is_put_in_the_words_of_the_table():
    """By the code that chooses, for the machine the script describes and one with room for the experts."""
    pytest.importorskip("transformers")
    pytest.importorskip("experts4bit_qlora.recipe")
    from loggetta.backends import experts4bit
    from test_choose import pick, qwen

    topo = qwen()
    if why := experts4bit.layer_major_refusal(topo):
        pytest.skip(why)
    for card, host in ((12, 64), (32, 64)):
        plan = json.loads(json.dumps(pick(topo, card, host, 512, used=0.02).to_dict()))
        assert check.in_words(plan) == check.on_file(card, host)


def install(monkeypatch, answers):
    """Run main with every command answered from a list; returns what was asked."""
    asked = []

    class Done:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out

    def run(cmd, **kw):
        asked.append(cmd)
        return Done(*answers.pop(0))

    monkeypatch.setattr(check.venv, "create", lambda *a, **k: None)
    monkeypatch.setattr(check.subprocess, "run", run)
    monkeypatch.setattr(check.time, "sleep", lambda s: None)
    return asked


def test_it_waits_for_the_index_and_stops_at_the_first_fault(monkeypatch, capsys):
    asked = install(monkeypatch, [(1, "ERROR: No matching distribution found"), (0, ""), (1, "x needs y")])
    assert check.main(["0.8.0"]) == 1 and len(asked) == 3
    out = capsys.readouterr().out
    assert "FAILED: the dependencies" in out and "x needs y" in out and "| install from the index | ok |" in out


def test_another_version_or_this_checkout_is_not_a_pass(monkeypatch, capsys):
    for printed in ("0.7.0 /env/site-packages/loggetta/__init__.py", "0.8.0 /checkout/loggetta/__init__.py"):
        install(monkeypatch, [(0, ""), (0, ""), (0, printed)])
        assert check.main(["0.8.0"]) == 1
        assert "expected 0.8.0 from the environment" in capsys.readouterr().out

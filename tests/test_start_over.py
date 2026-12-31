"""The experts on the card as a close fit, and the run that starts over when that was too close."""
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("experts4bit_qlora.recipe")
pytest.importorskip("bitsandbytes")

from test_choose import data, layer_major, machine, one_price_each, packed, qwen  # noqa: E402, F401
from test_execution import hw  # noqa: E402
from test_resume import Command, train  # noqa: E402, F401
from test_training_cpu import base  # noqa: E402, F401

from loggetta import Constraints  # noqa: E402
from loggetta.backends import experts4bit, experts4bit_train  # noqa: E402
from loggetta.choose import choose, way_back  # noqa: E402
from loggetta.execution import StartOver, execute  # noqa: E402
from loggetta.hardware import Fact  # noqa: E402
from loggetta.plan import ExecutionPlan, GiB  # noqa: E402
from loggetta.recipe import freeze_recipe  # noqa: E402

FULL = "CUDA out of memory. Tried to allocate 96.00 MiB. GPU 0 has a total capacity of 23.99 GiB"


@pytest.fixture(scope="module")
def topo():
    return qwen()


@pytest.fixture(scope="module", autouse=True)
def remembered():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(experts4bit, "estimate", one_price_each())
        yield


def pick(topo, free, total=24, host=64, constraints=Constraints(), **k):
    m = machine(total, host)
    m = replace(m, gpus=(replace(m.gpus[0], memory_free=Fact(int(free * GiB), "reported")),))
    profile = data(1000)
    recipe = freeze_recipe(profile, context=40960)
    return choose(topo, m, recipe, constraints, data_profile=packed(profile, recipe.seq_len), **k)


def where(p):
    return p.selected.setup["expert_residency"], p.selected.setup["attn_4bit"]


def test_an_empty_24_gb_card_takes_the_experts_and_knows_its_way_back(topo, layer_major):  # noqa: F811
    p = pick(topo, 23.5)
    back = way_back(p)
    assert where(p) == ("device", False) and where(back) == ("host", False)
    assert p.selected.device_bytes <= p.budget["device"] and p.budget["headroom"] == 0
    reserve = next(ln for ln in p.selected.lines if ln.name.startswith("allocator reserve"))
    assert (reserve.bytes, reserve.basis) == (experts4bit.CLOSE_FIT_ROOM, "policy")
    assert "a close fit" in p.brief() and "starts over by itself with the experts in host memory, all rows at once" in p.brief()
    # the way back is the plan of a machine whose card has no room for them, and learns the same: rows, order, rates and settings
    usual = pick(topo, 23.5, constraints=Constraints(expert_residency=("host",)))
    assert (back.selected.setup, back.workload) == (usual.selected.setup, usual.workload) and "a close fit" not in back.render()
    assert back.provenance["recipe_sha256"] == p.provenance["recipe_sha256"] and way_back(back) is None
    assert ExecutionPlan.from_dict(json.loads(p.to_json())).to_json() == p.to_json()


def test_it_is_a_close_fit_only_where_the_usual_margins_have_no_room(topo):
    large = pick(topo, 31.2, total=32)
    assert where(large) == ("device", False) and way_back(large) is None and "close fit" not in large.render() and large.budget["headroom"] > GiB
    small = pick(topo, 15.8, total=16)
    assert where(small)[0] == "host" and way_back(small) is None
    desktop = pick(topo, 22.9)                              # smaller parts, still on the card
    assert where(desktop) == ("device", False) and desktop.workload.micro_batch < pick(topo, 23.5).workload.micro_batch and way_back(desktop)
    used = pick(topo, 22)
    assert where(used) == ("host", False) and way_back(used) is None
    line = next(r for r in used.reasons if "would save the copies" in r)
    assert float(line.split("needs ")[1].split()[0]) > float(line.split("of the ")[1].split()[0]) and "+ headroom" not in line


def test_what_the_user_says_comes_first(topo):
    assert where(pick(topo, 23.5, constraints=Constraints(headroom=GiB)))[0] == "host"
    assert where(pick(topo, 23.5, constraints=Constraints(expert_residency=("host",))))[0] == "host"
    assert where(pick(topo, 23.5, constraints=Constraints(objective="min_vram")))[0] == "host"
    for c in (Constraints(expert_residency=("device",)), Constraints(fixed={"expert_residency": "device"})):
        typed = pick(topo, 23.5, constraints=c)
        assert where(typed) == ("device", False) and way_back(typed) is None
        assert "the run stops: nothing else is allowed by the settings given" in typed.brief()


def test_without_a_way_back_it_is_offered_and_not_taken(topo):
    p = pick(topo, 23.5, host=16)
    assert p.status == "refused" and any(s.startswith("--experts device would try it") for s in p.refusal["suggestions"])
    assert where(pick(topo, 23.5, host=16, constraints=Constraints(expert_residency=("device",)))) == ("device", False)


def test_a_receipt_that_kept_more_back_counts(topo):
    p = pick(topo, 23.5)
    seen = {"run_id": "r1", "status": "OK", "model": p.model, "setup": p.selected.setup, "hardware": p.hardware, "workload": p.to_dict()["workload"],
            "backend": p.selected.backend, "measured": {"device_peak_bytes": 20 * GiB, "device_reserved_peak_bytes": int(20.4 * GiB)}}
    assert where(pick(topo, 23.5, observations=[seen]))[0] == "device"
    seen["measured"]["device_reserved_peak_bytes"] = 23 * GiB
    assert where(pick(topo, 23.5, observations=[seen]))[0] == "host"


def close_plan(train) -> str:  # noqa: F811
    """A plan of the tiny model with its experts on the card, that carries the one in host memory as its way back."""
    plans = []
    for experts in ("device", "host"):
        out = train.base / f"{experts}.json"
        rc = train.main("plan", str(train.base / "base"), "--dataset", str(train.base / "rows.jsonl"), "--hardware", str(train.base / "card.json"),
                        "--seq", "32", "--rows-per-update", "4", "--steps", "6", "--learning-rate", "0.01", "--experts", experts,
                        "--fix", "expert_kernel=reference", "--fix", "pin=false", "--out", str(out))
        assert rc == 0, train.said
        plans.append(ExecutionPlan.from_dict(json.loads(out.read_text())))
    p = replace(plans[0], provenance={**plans[0].provenance, "way_back": plans[1].to_dict()})
    (train.base / "close.json").write_text(p.to_json())
    return str(train.base / "close.json")


def full_from(monkeypatch, update: int, error=None):
    """The card has no room for update ``update`` and any after it, while the experts are on it."""
    real_run, real_update, seen = experts4bit_train.run, experts4bit_train.train_update, {}

    def run(plan, **k):
        seen["on"], seen["done"] = plan.selected.setup["expert_residency"], set()
        return real_run(plan, **k)

    def train_update(model, rows, *a, **k):
        if seen["on"] == "device" and rows[0] // 4 >= update - 1:
            raise error or torch.cuda.OutOfMemoryError(FULL)
        return real_update(model, rows, *a, **k)

    monkeypatch.setattr(experts4bit_train, "run", run)
    monkeypatch.setattr(experts4bit_train, "train_update", train_update)


@pytest.mark.parametrize("update,minutes", [(1, "30"), (4, "30"), (4, "0")])
def test_a_run_that_was_too_close_leaves_the_plan_to_start_over_with(train, monkeypatch, update, minutes):  # noqa: F811
    plan = ExecutionPlan.from_dict(json.loads(open(close_plan(train)).read()))
    full_from(monkeypatch, update)
    with pytest.raises(StartOver) as e:
        execute(plan, out_dir=str(train.base / "runs"), save_minutes=float(minutes), hardware=hw(), log=lambda *a, **k: None)
    assert "CUDA out of memory" in e.value.why and e.value.options == ["--save-minutes", minutes]
    back = ExecutionPlan.from_dict(json.loads(e.value.plan_file.read_text()))
    note = back.provenance["started_over"]
    assert where(back)[0] == "host" and way_back(back) is None and note["run_id"] == train.folder().name and "experts on device" in note["setup"]
    r = execute(back, out_dir=str(train.base / "runs"), hardware=hw(), log=lambda *a, **k: None)
    assert r["status"] in ("OK", "UNMEASURED") and len(r["correctness"]["losses"]) == 6 and r["plan"]["provenance"]["started_over"] == note


def test_only_the_card_out_of_memory_starts_a_run_over(train, monkeypatch):  # noqa: F811
    plan = ExecutionPlan.from_dict(json.loads(open(close_plan(train)).read()))
    full_from(monkeypatch, 2, RuntimeError("CUDA error: device-side assert triggered"))
    with pytest.raises(RuntimeError, match="assert triggered") as e:
        execute(plan, out_dir=str(train.base / "runs"), hardware=hw(), log=lambda *a, **k: None)
    assert not isinstance(e.value, StartOver) and not list(train.folder().glob("start-over.json"))


def test_the_report_of_a_close_fit_names_its_way_back_and_no_more(train):  # noqa: F811
    assert train.main("execute", close_plan(train), "--out", str(train.base / "runs"), "--save-minutes", "0") in (0, 4), train.said
    back = train.receipt()["plan"]["provenance"]["way_back"]
    assert set(back) == {"setup", "way"} and "experts on host" in back["setup"]


def test_called_from_python_it_says_what_to_run(train, monkeypatch):  # noqa: F811
    path = close_plan(train)
    full_from(monkeypatch, 1)
    assert train.main("execute", path, "--out", str(train.base / "runs")) == 1
    assert "End this process and run: " in train.said and "start-over.json" in train.said


@pytest.mark.skipif(sys.platform == "win32", reason="a process cannot become another there")
def test_the_command_starts_over_in_the_same_process(train, tmp_path):  # noqa: F811
    """The real thing: one process number, one exit code, and a forecast that counts from the first start."""
    path, runs = close_plan(train), train.base / "runs"
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(f"""
        import functools, os, sys, torch
        sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
        from test_execution import hw
        from loggetta import cli, hardware
        from loggetta.backends import experts4bit_train as T
        print("process", os.getpid(), sys.argv[1:3], flush=True)
        hardware.probe = lambda **k: hw()
        run, update, on = T.run, T.train_update, []
        def first(plan, **k):
            on.append(plan.selected.setup["expert_residency"])
            return run(plan, **{{**k, "device": "cpu"}})
        def full(model, rows, *a, **k):
            if on[-1] == "device" and rows[0] >= 8:
                raise torch.cuda.OutOfMemoryError({FULL!r})
            return update(model, rows, *a, **k)
        T.run, T.train_update = first, full
        sys.exit(cli.main())
    """))
    r = subprocess.run([sys.executable, str(driver), "execute", path, "--out", str(runs), "--hours", "5", "--adapter-out", str(tmp_path / "adapter")],
                       capture_output=True, text=True, timeout=300)
    said = r.stdout + r.stderr
    assert r.returncode in (0, 4), said
    first, second = [x.split() for x in r.stdout.splitlines() if x.startswith("process")]
    assert first[1] == second[1], "another process"
    assert "Out of memory with the experts on the card: " in r.stdout and "The run starts over with the experts in host memory." in r.stdout
    assert "started over: experts on device" in r.stdout
    receipt, = [json.loads(p.read_text()) for p in runs.glob("*.json")]
    argv = receipt["provenance"]["argv"]
    assert receipt["setup"]["expert_residency"] == "host" and argv[argv.index("--hours") + 1] == "5.0" and "--began" in argv
    assert (tmp_path / "adapter" / "adapter.safetensors").exists()
    assert len(receipt["correctness"]["losses"]) == 6

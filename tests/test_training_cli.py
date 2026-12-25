"""The CLI saves data choices in plans and routes execution outputs without loading a model in these tests."""
import json
from dataclasses import replace

import pytest

import loggetta
from loggetta.cli import main
from loggetta.execution import execute
from loggetta.backends import experts4bit
from loggetta.plan import ExecutionPlan
from test_execution import a_plan, hw
from test_training_data import Tokenizer


def stub_planner(monkeypatch):
    seen = {}
    def describe(*a, **k):
        seen["described"] = True
        return object()
    monkeypatch.setattr(loggetta, "describe_model", describe)
    monkeypatch.setattr(loggetta, "probe", hw)
    monkeypatch.setattr(loggetta.data, "load_tokenizer", lambda *a, **k: Tokenizer())
    def checkpoint_size(model, *, revision=None):                 # the Hub is not asked from a unit test
        seen["checkpoint_asked"] = (model, revision)
        return {"bytes": 7, "files": 1, "source": "stub"}
    monkeypatch.setattr(loggetta.model, "checkpoint_size", checkpoint_size)
    monkeypatch.setattr(loggetta.model, "context_length", lambda *a, **k: 4096)
    def plan(topology, hardware, workload, constraints, *, observations, data_profile=None, checkpoint=None, recipe=None):
        seen.update(workload=workload, data_profile=data_profile, checkpoint=checkpoint, recipe=recipe)
        return replace(a_plan(), workload=workload, constraints=constraints, data_profile=data_profile)
    def choose(topology, hardware, recipe, constraints, *, micro_batch=None, loop=None, **known):
        seen["loop"] = loop
        return plan(topology, hardware, recipe.workload(micro_batch or 1), constraints, recipe=recipe, **known)
    monkeypatch.setattr(loggetta, "plan", plan)
    monkeypatch.setattr("loggetta.choose.choose", choose)
    return seen


def test_cli_saves_dataset_and_hyperparameters(monkeypatch, tmp_path):
    seen = stub_planner(monkeypatch)
    data = tmp_path / "train.jsonl"
    data.write_text('{"body": "some training data"}\n')
    output = tmp_path / "plan.json"
    assert main(["plan", "org/Model", "--dataset", str(data), "--format", "text", "--text-field", "body",
                 "--shuffle-data", "--repeat-data", "--learning-rate", "0.0001", "--out", str(output)]) == 0
    saved = ExecutionPlan.from_dict(json.loads(output.read_text()))
    assert seen["checkpoint_asked"] == ("org/Model", None)            # the load-time bound's checkpoint size
    assert seen["checkpoint"] == {"bytes": 7, "files": 1, "source": "stub"}
    assert saved.workload.data == seen["workload"].data
    assert saved.workload.data["source"] == str(data)
    assert saved.workload.data["repeat"] and saved.workload.data["shuffle"]
    assert saved.workload.data["text_field"] == "body"
    assert saved.workload.learning_rate == 0.0001


def test_cli_dataset_options_require_source(monkeypatch, capsys):
    stub_planner(monkeypatch)
    assert main(["plan", "org/Model", "--format", "chat"]) == 2
    assert "require --dataset" in capsys.readouterr().err


def test_cli_rejects_dataset_on_serving_plan(monkeypatch, capsys):
    stub_planner(monkeypatch)
    assert main(["plan", "org/Model", "--workload", "serve", "--dataset", "org/corpus"]) == 2
    assert "serving plan" in capsys.readouterr().err


def test_receipt_records_save_failure_instead_of_false_success(monkeypatch, tmp_path):
    seen = {}
    def run(plan, *, seed, log, adapter_dir, run_id):
        seen["adapter_dir"] = adapter_dir
        return {"status": "SAVE_FAILED", "measured": {}, "correctness": {}, "engaged": {}, "data": {},
                "artifacts": {}, "artifact_error": "disk full"}
    monkeypatch.setattr(experts4bit, "executor", lambda kind: run)
    adapter = tmp_path / "chosen-adapter"
    receipt = execute(a_plan(), hardware=hw(), out_dir=str(tmp_path / "runs"), adapter_dir=str(adapter),
                      prov={"sources": {}})
    assert seen["adapter_dir"] == str(adapter)
    assert receipt["status"] == "SAVE_FAILED" and receipt["artifact_error"] == "disk full"
    saved = list((tmp_path / "runs").glob("*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["status"] == "SAVE_FAILED"


def test_cli_execute_forwards_output_without_replanning(monkeypatch, tmp_path):
    from loggetta import execution
    saved = tmp_path / "plan.json"
    saved.write_text(a_plan().to_json())
    seen = {}
    def run(p, **kwargs):
        seen.update(kwargs)
        return {"status": "OK", "run_id": "test-run"}
    monkeypatch.setattr(execution, "execute", run)
    monkeypatch.setattr(execution, "summarize", lambda r: "saved")
    assert main(["execute", str(saved), "--out", str(tmp_path), "--adapter-out", str(tmp_path / "adapter"),
                 "--seed", "17"]) == 0
    assert seen["adapter_dir"] == str(tmp_path / "adapter") and seen["seed"] == 17


def test_cli_hands_the_time_limit_to_a_chosen_run_only(monkeypatch, tmp_path, capsys):
    from loggetta import execution

    asked, saved = [], tmp_path / "plan.json"
    monkeypatch.setattr(execution, "execute", lambda p, **k: asked.append(k["inputs"]) or {"run_id": "run", "status": "OK"})
    monkeypatch.setattr(execution, "summarize", lambda r: "saved")
    plan = a_plan()
    saved.write_text(replace(plan, provenance={**plan.provenance, "choice": {"tried": []}}).to_json())
    assert main(["execute", str(saved), "--hours", "8"]) == 0
    assert asked[0]["hours"] == 8 and asked[0]["started"] > 0
    saved.write_text(plan.to_json())
    assert main(["execute", str(saved), "--hours", "8"]) == 1 and len(asked) == 1
    assert "--hours needs a run planned from --dataset" in capsys.readouterr().err


def test_a_plan_keeps_its_seed_and_refuses_another(monkeypatch, tmp_path):
    from loggetta.execution import PlanNotExecutable
    seen = {}
    def run(plan, *, seed, log, adapter_dir, run_id):
        seen["seed"] = seed
        return {"status": "OK", "measured": {}, "correctness": {}, "engaged": {}, "data": {}}
    monkeypatch.setattr(experts4bit, "executor", lambda kind: run)
    old = a_plan()
    planned = replace(old, workload=replace(old.workload, seed=3))
    for plan, given, used in ((old, None, 0), (old, 17, 17), (planned, None, 3), (planned, 3, 3)):
        assert execute(plan, hardware=hw(), seed=given, prov={"sources": {}})["provenance"]["seed"] == used == seen["seed"]
    with pytest.raises(PlanNotExecutable, match="order of seed 3: for seed 0"):
        execute(planned, hardware=hw(), seed=0, prov={"sources": {}})
    assert "seed" not in old.to_dict()["workload"] and ExecutionPlan.from_dict(planned.to_dict()).workload.seed == 3


def test_cli_profiles_the_dataset_before_planning_and_saves_the_profile(monkeypatch, tmp_path):
    seen = stub_planner(monkeypatch)
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps({"text": "x" * n}) + "\n" for n in (10, 20, 30)))
    output = tmp_path / "plan.json"
    assert main(["plan", "org/Model", "--dataset", str(data), "--epochs", "2", "--out", str(output)]) == 0
    assert seen["data_profile"]["rows"] == 3 and seen["data_profile"]["tokens"] == 63
    assert seen["workload"].epochs == 2
    saved = ExecutionPlan.from_dict(json.loads(output.read_text()))
    assert saved.data_profile == seen["data_profile"]


def test_cli_a_bad_row_fails_before_the_model_is_described(monkeypatch, tmp_path, capsys):
    seen = stub_planner(monkeypatch)
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"text": "fine"}) + "\n" + json.dumps({"text": ""}) + "\n")
    assert main(["plan", "org/Model", "--dataset", str(data)]) == 2
    assert "dataset row 1" in capsys.readouterr().err and "described" not in seen


def test_cli_takes_steps_or_epochs_not_both(monkeypatch, tmp_path, capsys):
    stub_planner(monkeypatch)
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"text": "fine"}) + "\n")
    assert main(["plan", "org/Model", "--dataset", str(data), "--steps", "5", "--epochs", "1"]) == 2
    assert "not both" in capsys.readouterr().err


def test_cli_trains_with_warmup_and_cosine_by_default(monkeypatch, tmp_path):
    seen = stub_planner(monkeypatch)
    assert main(["plan", "org/Model"]) == 0
    assert seen["workload"].lr_schedule == "cosine" and seen["workload"].warmup_steps is None
    assert main(["plan", "org/Model", "--lr-schedule", "constant", "--warmup-steps", "5"]) == 0
    assert seen["workload"].lr_schedule == "constant" and seen["workload"].warmup_steps == 5
    assert main(["plan", "org/Model", "--workload", "serve"]) == 0
    assert seen["workload"].lr_schedule == "constant"                   # a server has no learning rate
def test_cli_a_micro_batch_splits_the_update_and_never_sets_it(monkeypatch, tmp_path, capsys):
    """Saving memory must not change what is learned: only --rows-per-update and --grad-accum say how many rows are an update."""
    seen = stub_planner(monkeypatch)
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps({"text": "x" * 60}) + "\n" for _ in range(40)))

    def run(*options, dataset=True):
        code = main(["plan", "org/Model", "--seq", "1024", *(["--dataset", str(data)] if dataset else []), *options])
        w = seen.pop("workload", None)
        return (w.rows_per_update, w.micro_batch) if code == 0 else capsys.readouterr().err

    assert run()[0] == 8 and run("--micro-batch", "1") == (8, 1) and run("--micro-batch", "4") == (8, 4)
    assert "do not divide an update of 8 rows; these do: 1, 2, 4, 8" in run("--micro-batch", "3")
    assert run("--grad-accum", "3") == (3, 1) and run("--micro-batch", "2", "--grad-accum", "3") == (6, 2)
    assert run("--rows-per-update", "6", "--grad-accum", "2") == (6, 3) and run("--rows-per-update", "6", "--micro-batch", "2") == (6, 2)
    assert "--grad-accum 4 does not make --rows-per-update 6" in run("--rows-per-update", "6", "--grad-accum", "4")
    assert "--micro-batch must be at least 1" in run("--micro-batch", "0")
    for given, rows in (((), (1, 1)), (("--micro-batch", "4"), (4, 4)), (("--rows-per-update", "6", "--micro-batch", "3"), (6, 3))):
        assert run(*given, dataset=False) == rows
    assert run("--loop", "layer-major") == (8, 1) and seen["loop"] == "layer_major" and run() and seen["loop"] is None
    assert run("--loop", "layer-major", "--micro-batch", "2") and seen["recipe"].given == ("--seq 1024", "--micro-batch 2", "--loop layer-major")
    assert "--loop is how a training update runs" in run("--loop", "stock", "--workload", "serve", dataset=False)
    assert "4 rows at a time do not divide an update of 6 rows" in run("--rows-per-update", "6", "--micro-batch", "4", dataset=False)


def test_cli_loss_choice_is_part_of_the_dataset_options(monkeypatch, tmp_path, capsys):
    seen = stub_planner(monkeypatch)
    assert main(["plan", "org/Model", "--loss", "assistant"]) == 2
    assert "require --dataset" in capsys.readouterr().err
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"text": "plain words"}) + "\n")
    assert main(["plan", "org/Model", "--dataset", str(data), "--loss", "all"]) == 0
    assert seen["workload"].data["loss"] == "all" and seen["data_profile"]["loss_mode"] == "all"
    assert main(["plan", "org/Model", "--dataset", str(data), "--loss", "assistant"]) == 2
    assert "plain text has no assistant turns" in capsys.readouterr().err


def test_cli_profiles_isolated_packing_at_the_planned_seq(monkeypatch, tmp_path):
    seen = stub_planner(monkeypatch)
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"instruction": "say hi", "output": "hi"}) + "\n")
    assert main(["plan", "org/Model", "--dataset", str(data), "--seq", "64", "--loss", "all"]) == 0
    assert seen["workload"].data["packing"] == "auto" and seen["data_profile"]["packing_mode"] == "isolated"
    assert seen["data_profile"]["packed"]["seq_len"] == 64
    assert main(["plan", "org/Model", "--dataset", str(data), "--seq", "64", "--loss", "all",
                 "--packing", "concat"]) == 0
    assert seen["data_profile"]["packing_mode"] == "concat" and "packed" not in seen["data_profile"]

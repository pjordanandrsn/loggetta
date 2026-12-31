"""Command line: ``inspect`` (the machine), ``plan`` (an ExecutionPlan; loads nothing), ``execute`` (a saved plan,
through its backend, to an ExecutionReceipt) and ``train`` (plan + execute in one step). The program name is taken
from argv, never spelled here."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

GiB = 1 << 30


def _gib(s):
    return None if s is None else int(float(s) * GiB)


def _parse_fixed(items):
    out = {}
    for it in items or ():
        k, _, v = it.partition("=")
        if not _:
            raise SystemExit(f"--fix expects key=value, got {it!r}")
        low = v.lower()
        out[k] = True if low == "true" else False if low == "false" else int(v) if v.lstrip("-").isdigit() else v
    return out


def _common(p, resume=False):
    p.add_argument("model", nargs="?" if resume else None, help="hub id or local snapshot directory")
    p.add_argument("--revision")
    p.add_argument("--dataset", help="Hub dataset ID or local JSON/JSONL/CSV/Parquet/TXT file")
    p.add_argument("--dataset-config", help="Hub dataset configuration")
    p.add_argument("--dataset-revision", help="Hub dataset revision; use a commit SHA for reproducibility")
    p.add_argument("--split", default="train", help="dataset split (default: train)")
    p.add_argument("--format", choices=("auto", "text", "alpaca", "chat"), default="auto")
    p.add_argument("--text-field", default="text")
    p.add_argument("--messages-field", default="messages")
    p.add_argument("--instruction-field", default="instruction")
    p.add_argument("--input-field", default="input")
    p.add_argument("--output-field", default="output")
    p.add_argument("--shuffle-data", action=argparse.BooleanOptionalAction, default=None,
                   help="train on the rows in an order drawn with --seed (default with --dataset)")
    p.add_argument("--seed", type=int, help="draws the order of the rows and the adapters' first values (default 0)")
    p.add_argument("--repeat-data", action="store_true", help="explicitly allow repeating a short dataset")
    p.add_argument("--packing", choices=("auto", "concat", "isolated"), default="auto",
                   help="auto = isolated for chat and alpaca (each example attends only to itself), concat for text")
    p.add_argument("--loss", choices=("auto", "all", "assistant"), default="auto",
                   help="which tokens train: auto = assistant turns (chat) or the response (alpaca), every token for text")
    p.add_argument("--learning-rate", type=float, help="the peak learning rate (default 2e-4)")
    p.add_argument("--lr-schedule", choices=("cosine", "constant"),
                   help="cosine (default): linear warmup, then cosine decay to 10%% of the peak; constant: no decay")
    p.add_argument("--warmup-steps", type=int, help="linear warmup steps (default: 3%% of the steps under cosine)")
    p.add_argument("--workload", default="train", choices=("train", "serve"))
    p.add_argument("--seq", type=int, help="tokens in a row (default: the shortest usual length that cuts no example of "
                                           "--dataset; 512 for the demonstration)")
    p.add_argument("--rows-per-update", type=int, help="rows behind one optimizer update (default: 8,192 tokens' worth)")
    p.add_argument("--micro-batch", type=int, help="rows run at a time, to save memory; it must divide the update and does not change "
                                                   "it (without --dataset the update is one micro-batch)")
    p.add_argument("--grad-accum", type=int, help="micro-batches behind one update: sets the update to micro-batch (default 1) x "
                                                  "grad-accum rows")
    p.add_argument("--loop", choices=("stock", "layer-major"),
                   help="how one update runs; layer-major copies offloaded experts once an update (default: chosen)")
    p.add_argument("--steps", type=int, help="optimizer steps (default: one pass over --dataset; 20 for the demonstration)")
    p.add_argument("--epochs", type=float, help="passes over --dataset; the planner derives --steps from it")
    p.add_argument("--context", type=int, help="serve: tokens per sequence, prompt + output (default 4096)")
    p.add_argument("--concurrency", type=int, help="serve: sequences decoded together (default 1)")
    p.add_argument("--optimizer", choices=("adamw", "adamw_8bit"), help="default adamw")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--vram", help="device budget in GiB (default: free now)")
    p.add_argument("--ram", help="host budget in GiB (default: available now)")
    p.add_argument("--headroom", help="device headroom in GiB (default: max(0.5, 5%% of budget), more on a card of up to 16 GB)")
    p.add_argument("--experts", choices=("any", "device", "host"), default="any",
                   help="where frozen experts may live")
    p.add_argument("--fix", action="append", metavar="FIELD=VALUE",
                   help="fix a backend setup field (expert mode), e.g. --fix expert_kernel=reference")
    p.add_argument("--objective", default="speed", choices=("speed", "min_vram", "min_ram"))
    p.add_argument("--target-s-per-step", type=float,
                   help="refuse setups whose host-to-device traffic alone provably exceeds this step time")
    p.add_argument("--observations", help="directory of earlier receipts: measured evidence the plan learns from")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--allow-development-executor", action="store_true",
                   help="explicitly permit an executor still awaiting its registered GPU proof")
    p.add_argument("--hardware", help="plan for a saved hardware profile (inspect --json) instead of probing this machine")


def _update(a) -> tuple:
    """``(rows behind an update, rows run at a time)`` from the options, None where the user left it open. ``--micro-batch`` alone says
    nothing about the update."""
    rows, split, accum = a.rows_per_update, a.micro_batch, a.grad_accum
    for name, value in (("--rows-per-update", rows), ("--micro-batch", split), ("--grad-accum", accum)):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be at least 1")
    if accum is None:
        return rows, split
    if rows is None:
        return (split or 1) * accum, split or 1
    if rows != (split or rows // accum) * accum:
        raise ValueError((f"--micro-batch {split} x " if split else "") + f"--grad-accum {accum} does not make --rows-per-update {rows}")
    return rows, rows // accum


def _recipe(a, data: dict):
    """The recipe for the user's data, settled before the hardware is looked at: ``(rows at a time if given, profile, recipe)``."""
    from . import data as data_mod
    from .model import context_length
    from .recipe import freeze_recipe

    if a.workload != "train":
        raise ValueError("training data does not apply to a serving plan")
    rows, split = _update(a)
    settings = {k: getattr(a, k) for k in ("steps", "epochs", "optimizer", "learning_rate", "lr_schedule", "warmup_steps",
                                           "seed") if getattr(a, k) is not None}
    given = tuple(f"--{k.replace('_', '-')} {getattr(a, k)}" for k in
                  ("seq", "rows_per_update", "micro_batch", "grad_accum", "loop", *settings) if getattr(a, k) is not None)
    spec = data_mod.TrainingData.from_dict(data)
    context = context_length(a.model, revision=a.revision, trust_remote_code=a.trust_remote_code)
    tokenizer = data_mod.load_tokenizer(a.model, revision=a.revision, trust_remote_code=a.trust_remote_code)
    with data_mod.encode_dataset(tokenizer, spec, context=context) as encoded:
        recipe = freeze_recipe(encoded.profile, context=context, seq_len=a.seq, rows_per_update=rows, given=given, **settings)
        if encoded.packing == "isolated":
            encoded.profile["packed"] = data_mod.packing_summary(encoded, recipe.seq_len)
        return split, encoded.profile, recipe


def _only_resume(parser, argv, a) -> None:
    """Refuse, by name, whatever stands beside ``--resume``: an interrupted run goes on as it was planned."""
    unset = object()
    given = vars(parser.parse_args(list(argv)[1:], argparse.Namespace(**{x.dest: unset for x in parser._actions if x.dest != "help"})))
    names = {x.dest: x.option_strings[-1] if x.option_strings else x.dest for x in parser._actions}
    more = [names[k] for k, v in given.items() if v is not unset and k in names and k not in ("resume", "save_minutes", "help")
            and not (k == "model" and v is None)]
    if more:
        parser.error(f"--resume goes on with a run as it was planned; leave out {', '.join(more)}, or start a new run")
    if a.save_minutes == 0:
        parser.error("a run that goes on keeps saving: --save-minutes 0 is for a new one")


def _plan(a):
    """Cheapest checks first: the workload and the dataset (read and tokenized, no weights), then the model's config,
    then the plan."""
    from . import Constraints, Workload, data as data_mod, describe_model, plan, probe
    from .execution import load_observations

    data = None
    if Path(a.model).expanduser().is_dir():                      # a run may go on from another folder
        a.model = str(Path(a.model).expanduser().absolute())
    if a.dataset:
        source = a.dataset
        if Path(source).expanduser().exists() or source.startswith((".", "~", "/")):
            source = str(Path(source).expanduser().absolute())
        data = data_mod.TrainingData(source=source, format=a.format, split=a.split, config=a.dataset_config,
                                     revision=a.dataset_revision, text_field=a.text_field,
                                     messages_field=a.messages_field, instruction_field=a.instruction_field,
                                     input_field=a.input_field, output_field=a.output_field,
                                     shuffle=a.shuffle_data is not False, repeat=a.repeat_data, loss=a.loss,
                                     packing=a.packing).to_dict()
    elif (a.dataset_config or a.dataset_revision or a.format != "auto" or a.split != "train"
          or a.shuffle_data is not None or a.repeat_data or a.loss != "auto" or a.packing != "auto" or a.text_field != "text"
          or a.messages_field != "messages"
          or a.instruction_field != "instruction" or a.input_field != "input" or a.output_field != "output"):
        raise ValueError("dataset options require --dataset; omit them all for the Alpaca demonstration")
    if a.epochs is not None and a.steps is not None:
        raise ValueError("use --steps or --epochs, not both: with --epochs the planner derives the steps")
    profile = recipe = None
    loop = a.loop and a.loop.replace("-", "_")
    if loop and a.workload != "train":
        raise ValueError("--loop is how a training update runs: it does not apply to a serving plan")
    if data is None:
        from .recipe import check_split

        rows, split = _update(a)
        split = split or 1
        check_split(rows or split, split)
        w = Workload(kind=a.workload, seq_len=a.seq or 512, micro_batch=split, grad_accum=(rows or split) // split,
                     steps=a.steps if a.steps is not None else 20, epochs=a.epochs,
                     optimizer=a.optimizer or "adamw", context_len=a.context or (4096 if a.workload == "serve" else None),
                     concurrency=a.concurrency or (1 if a.workload == "serve" else None),
                     learning_rate=2e-4 if a.learning_rate is None else a.learning_rate,
                     lr_schedule=(a.lr_schedule or "cosine") if a.workload == "train" else "constant",
                     warmup_steps=a.warmup_steps if a.workload == "train" else None, seed=a.seed, loop=loop or "stock")
    else:                                    # every row validated and tokenized before the model is looked at
        split, profile, recipe = _recipe(a, data)
    topo = describe_model(a.model, revision=a.revision, trust_remote_code=a.trust_remote_code)
    if a.hardware:
        from .hardware import HardwareProfile

        with open(a.hardware) as f:
            hw = HardwareProfile.from_dict(json.load(f), origin=a.hardware)
    else:
        hw = probe()
    c = Constraints(device=a.device, vram_budget=_gib(a.vram), ram_budget=_gib(a.ram), headroom=_gib(a.headroom),
                    expert_residency=None if a.experts == "any" else (a.experts,), fixed=_parse_fixed(a.fix),
                    objective=a.objective, target_s_per_step=a.target_s_per_step,
                    allow_development_executor=a.allow_development_executor)
    from .model import checkpoint_size

    known = dict(observations=load_observations(a.observations), checkpoint=checkpoint_size(a.model, revision=a.revision))
    if recipe is None:
        return plan(topo, hw, w, c, **known)
    from .choose import choose

    return choose(topo, hw, recipe, c, data_profile=profile, micro_batch=split, loop=loop, **known)


#: ``execute`` / ``train`` exit codes by the receipt's status; any status not listed exits 1
EXIT_CODES = {"OK": 0, "UNMEASURED": 4}
EXIT_HELP = ("exit codes (execute, train): 0 trained and checked; 4 trained, but the device check took no driver sample "
             "(status UNMEASURED, e.g. under WSL2: see the receipt's measured.driver_unmeasured); 1 any other status "
             "(ALARM, SAVE_FAILED, SAVED_V1, ...); 2 a refused or invalid plan, or a run that cannot go on. inspect --torch-index: 3 no torch build fits.")


def main(argv=None) -> int:
    from .measure import provenance
    from .saving import MINUTES, checked_minutes

    began = time.time()
    prov = {**provenance(), "taken": "at process start, before the measured code was imported"}
    ap = argparse.ArgumentParser(description="Turn a workload, this machine and constraints into an inspectable "
                                             "execution plan; execute it through its backend; keep the receipt.",
                                 epilog=EXIT_HELP)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("inspect", help="the hardware inventory, and a model's topology if one is given; or, with "
                                        "--adapter, a saved adapter directory, verified")
    pi.add_argument("model", nargs="?")
    pi.add_argument("--json", action="store_true")
    pi.add_argument("--torch-index", action="store_true",
                    help="print only the PyTorch index tag (e.g. cu130) that matches this machine's NVIDIA driver, for "
                         "installing torch before this package (scripts/first_run.sh); exit 3 when none fits")
    pi.add_argument("--adapter", metavar="DIR", help="verify a saved adapter directory and print what it records "
                                                     "(the base facts and fingerprints of a backend-adapter/2 manifest)")
    pp = sub.add_parser("plan", help="the ExecutionPlan: what should run here, why, and what lost; loads no weights")
    _common(pp)
    pp.add_argument("--json", action="store_true")
    pp.add_argument("--out", help="write the plan as JSON here")
    pp.add_argument("-v", "--verbose", action="store_true")
    pe = sub.add_parser("execute", help="run a saved feasible plan (plan --out) through its backend; write a receipt")
    pe.add_argument("plan", help="a plan written by plan --out")
    pe.add_argument("--out", default="receipts", help="receipt directory")
    pe.add_argument("--seed", type=int, help="only for a plan that carries none (default 0)")
    pe.add_argument("--adapter-out", help="fresh adapter directory (default: OUT/RUN_ID/adapter)")
    pe.add_argument("--allow-development-executor", action="store_true",
                    help="explicitly permit an executor still awaiting its registered GPU proof")
    pe.add_argument("--arena", help="serve: the model's NF4 arena (bake it first; execute never bakes one)")
    pe.add_argument("--calib", help="serve: the expert calibration file the placement reads")
    pe.add_argument("--prompt-tokens", type=int, default=None, help="serve: prompt tokens per request (default 1024)")
    pe.add_argument("--new-tokens", type=int, default=None, help="serve: tokens decoded per request (default 64)")
    pt = sub.add_parser("train", help="plan, then execute a feasible plan through its backend and write a receipt")
    _common(pt, resume=True)
    pe.add_argument("--began", type=float, help=argparse.SUPPRESS)      # when a run that starts over first began
    pt.add_argument("--resume", metavar="OUT/RUN_ID", help="go on with the interrupted run in this folder, alone or with --save-minutes: "
                    "everything else is the run's own")
    pt.add_argument("--out", default="receipts", help="receipt directory")
    pt.add_argument("--adapter-out", help="fresh adapter directory (default: OUT/RUN_ID/adapter)")
    for x in (pe, pt):
        x.add_argument("--hours", type=float, help="how long a run with --dataset may take: the forecast, made in its first minutes, "
                       "says when it is longer. Nothing is stopped or changed")
        x.add_argument("--save-minutes", type=float, help="save a training run's state about this often in OUT/RUN_ID, so that it can go "
                       "on after an interruption (default 30; 0 saves nothing)")
    a = ap.parse_args(argv)
    if getattr(a, "save_minutes", None) is not None:
        try:
            checked_minutes(a.save_minutes)
        except ValueError as e:
            ap.error(f"--save-minutes: {e}")
    if a.cmd == "train":
        if a.resume:
            _only_resume(pt, sys.argv[1:] if argv is None else argv, a)
        elif a.model is None:
            pt.error("the following arguments are required: model")

    if a.cmd == "inspect" and a.adapter:
        from . import read_adapter_manifest

        try:
            manifest, lines = read_adapter_manifest(a.adapter)
        except (ValueError, OSError) as e:
            print(f"adapter refused: {e}", file=sys.stderr)
            return 1
        print(json.dumps(manifest, indent=1, sort_keys=True) if a.json else "Adapter\n  " + "\n  ".join(lines))
        return 0

    if a.cmd == "inspect" and a.torch_index:
        from .hardware import probe, torch_build_for_driver

        hw = probe(torch=False)                      # before torch is installed: the driver alone decides
        nv = next((g for g in hw.gpus if g.vendor == "nvidia"), None)
        if nv is None:
            print("no NVIDIA GPU discovered: training here needs CUDA. " + "; ".join(hw.notes), file=sys.stderr)
            return 3
        tag, why = torch_build_for_driver(nv.driver.value, nv.compute_capability.value)
        if tag is None:
            print(f"no torch build fits GPU {nv.index} ({nv.name}): {why}", file=sys.stderr)
            return 3
        print(tag)
        return 0

    if a.cmd == "inspect":
        from .hardware import describe, probe

        hw = probe()
        if a.json:
            print(json.dumps(hw.to_dict(), indent=1, default=str))
        else:
            print(describe(hw))
        if a.model:
            from .model import describe_model

            t = describe_model(a.model)
            print(json.dumps(t.to_dict(), indent=1, default=str) if a.json else "\nModel\n  " + t.summary())
        return 0

    if a.cmd == "train" and a.resume:
        from .execution import resume

        return _finish(lambda: resume(a.resume, save_minutes=a.save_minutes, prov=prov, started=began),
                       str(Path(a.resume).expanduser().absolute().parent), ["--began", str(began)], argv)

    if a.cmd == "execute":
        from .plan import ExecutionPlan

        began = a.began or began
        with open(a.plan) as f:
            p = ExecutionPlan.from_dict(json.load(f))
        if a.allow_development_executor:
            from dataclasses import replace
            p = replace(p, constraints=replace(p.constraints, allow_development_executor=True))
    else:
        try:
            p = _plan(a)
        except (ValueError, OSError) as e:      # OSError: a dataset, tokenizer or hardware file that cannot be read
            print(f"invalid plan: {e}", file=sys.stderr)
            return 2
    if a.cmd == "plan":
        if a.out:
            with open(a.out, "w") as f:
                f.write(p.to_json())
        print(p.to_json() if a.json else p.render(verbose=a.verbose))
        return 0 if p.status == "feasible" else 2

    print(p.brief() if a.cmd == "train" else p.render())
    if p.status != "feasible":
        return 2
    from .execution import execute

    print(f"\nExecuting the selected plan through backend {p.selected.backend}...")

    def run():
        inputs = None
        if p.workload.kind == "serve":
            inputs = {k: getattr(a, k) for k in ("arena", "calib", "prompt_tokens", "new_tokens")
                      if getattr(a, k, None) is not None}
        elif (p.provenance or {}).get("choice"):                 # the run's own start and limit, for its forecast
            inputs = {"started": began, "hours": a.hours}
        elif a.hours:
            raise ValueError("--hours needs a run planned from --dataset: only that one measures itself and makes a forecast")
        minutes = a.save_minutes
        if p.workload.kind == "serve":
            if minutes:
                raise ValueError("--save-minutes is for training")
        elif minutes is None:
            minutes = MINUTES
        return execute(p, out_dir=a.out, adapter_dir=a.adapter_out, seed=a.seed, prov=prov, inputs=inputs, save_minutes=minutes)

    return _finish(run, a.out, ["--began", str(began), *(["--hours", str(a.hours)] if a.hours else [])], argv)


def _become(args: list, argv) -> int:
    """This command anew with ``args``, in place of this process: only its end surely gives back all of the card's memory. Called from
    Python with ``argv``, the process is not this command's to end, and it says what to run."""
    own = [sys.executable, *sys.orig_argv[1:len(sys.orig_argv) - len(sys.argv) + 1]] if argv is None else [sys.executable, "-m", __package__]
    if argv is not None:
        print(f"End this process and run: {' '.join([*own, *args])}", file=sys.stderr)
        return 1
    print("The run starts over with the experts in host memory.\n", flush=True)
    sys.stderr.flush()
    for fd in os.listdir("/proc/self/fd") if os.path.isdir("/proc/self/fd") else ():
        with contextlib.suppress(OSError):
            if int(fd) > 2:
                os.set_inheritable(int(fd), False)          # the driver's too: an open one would keep the card's memory
    os.execv(sys.executable, [*own, *args])


def _finish(run, out, options=(), argv=None) -> int:
    """Run, print the receipt's summary and where it is, and say in the exit code how it went. A run that has to start over becomes
    that new run, with ``options``: the same process, so whoever waits for it notices nothing."""
    from .execution import PlanNotExecutable, StartOver, summarize
    from .pace import OutOfMemory
    from .runstate import StateRefused

    try:
        receipt = run()
    except PlanNotExecutable as e:
        print(f"not executable: {e}", file=sys.stderr)
        return 2
    except StateRefused as e:
        print(f"cannot go on: {e}", file=sys.stderr)
        return 2
    except StartOver as e:
        print(f"\nOut of memory with the experts on the card: {e.why}", flush=True)
        return _become(["execute", str(e.plan_file), "--out", str(out), *e.options, *options], argv)
    except (ValueError, OSError, OutOfMemory) as e:
        print(f"execution failed: {e}", file=sys.stderr)
        return 1
    print("\n" + summarize(receipt))
    print(f"\nreceipt: {out}/{receipt['run_id']}.json")
    return EXIT_CODES.get(receipt["status"], 1)


if __name__ == "__main__":
    sys.exit(main())

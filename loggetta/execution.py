"""Execution: hand a feasible ExecutionPlan to the backend it selected, and write the ExecutionReceipt.

The planner decides what should execute; the backend knows how. ``execute(plan)`` is orchestration around that one
call: it checks that the plan can run on this machine, hands the plan (and with it the selected setup) to the
selected backend's executor, and turns what the backend reports into a receipt. Loading the model, building
adapters, engines and kernels all happen in the backend's packages, never here.

The receipt keeps the plan's estimate and the run's observations side by side and never merges them: every
comparison is ``measured - estimated`` with both numbers present, so a reader can see how good the estimate was.
It embeds the whole plan that produced it, and it is the evidence later plans read (``load_observations``).
Schema ``execution-receipt/1``; field names follow experts4bit-qlora's benchmark-receipt schema where they overlap
(``commit_sha`` lives under ``provenance.sources``, ``status`` uses its vocabulary), so the two can be aggregated.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from . import shareable
from .measure import changed_since, provenance
from .plan import ExecutionPlan

RECEIPT_SCHEMA = "execution-receipt/1"
GiB = 1 << 30


class PlanNotExecutable(RuntimeError):
    pass


def _backend(name: str):
    from .backends import BACKENDS

    b = next((b for b in BACKENDS if b.NAME == name), None)
    if b is None:
        raise PlanNotExecutable(f"the plan selected backend {name!r}, which is not installed here")
    return b


def _executor(backend, kind: str = "train"):
    run = backend.executor(kind)
    if run is None:
        why = getattr(backend, "planned_only_reason", None)
        raise PlanNotExecutable(why(kind) if why else f"{kind!r} plans are planned only: no executor runs them yet "
                                                      "(start the server with the plan's setup by hand)")
    return run


def check_here(plan: ExecutionPlan, hardware=None) -> None:
    """Raise ``PlanNotExecutable`` unless ``plan`` was made for the device it would run on here. A plan made for a
    saved profile of another card (``plan --hardware``) is fine to read, but running it here would write a receipt
    whose hardware names the other card, and later plans would learn this card's overheads under that card's name."""
    from .hardware import gpu_identity, probe

    want = plan.hardware.get("gpu") or {}
    gpu = (hardware or probe(torch=False)).gpu(plan.constraints.device)    # GPU facts only: no torch child
    if gpu is None:
        raise PlanNotExecutable(f"no GPU at index {plan.constraints.device} here; the plan was made for "
                                f"{want.get('name')}")
    here = gpu_identity(gpu)
    if want.get("uuid_hash") and here:          # the card id this install records (hardware.uuid_hash)
        same = want["uuid_hash"] == here
        why = ("it is a different card, or the plan was made by another install (each install has its own card ids, "
               "so a plan carried from another machine or install reads as a different card)")
    elif want.get("uuid") and gpu.uuid:         # a plan saved before card ids: its raw UUID, compared as before
        same, why = want["uuid"] == gpu.uuid, "it is a different card"
    else:
        same, why = want.get("name") == gpu.name, "it is a different model of card"
    if not same:                                # never prints a UUID
        raise PlanNotExecutable(f"the plan was made for a {want.get('name')}, and device {gpu.index} here ({gpu.name}) "
                                f"is not that card: {why}; plan again on this machine")


def compare(plan: ExecutionPlan, measured: dict) -> dict:
    lines = plan.selected.lines
    during = "serving" if plan.workload.kind == "serve" else "training"
    ctx = sum(ln.bytes for ln in lines if ln.where == "device"
              and ln.name.startswith(("CUDA context", "allocator reserve")))
    est_alloc = plan.selected.device_bytes - ctx
    out = {"device_allocator": {"estimated": est_alloc, "measured": measured.get("device_peak_bytes"),
                                "what": f"PyTorch allocator peak during {during} vs the estimate without the context and "
                                        "reserve lines"},
           "device_driver": {"estimated": plan.selected.device_bytes, "measured": measured.get("driver_process_peak_bytes"),
                             "what": "driver-reported process peak vs the full device estimate"},
           "host": {"estimated": plan.selected.host_bytes,
                    "measured": (measured.get("host_required_peak_bytes") or measured.get("host_anon_peak_bytes")
                                 or measured.get("host_peak_bytes")),
                    "what": ("peak of anonymous + shared RSS (pinned memory included, mapped checkpoint pages "
                             "excluded; load transients included) vs the host estimate")
                            if measured.get("host_required_peak_bytes") else
                            "peak RSS (an older receipt: see measured.* for which kind)"}}
    for v in out.values():
        if v["measured"] is not None:
            v["residual"] = v["measured"] - v["estimated"]
            v["ratio"] = round(v["measured"] / v["estimated"], 4) if v["estimated"] else None
    derived = sum(ln.bytes for ln in lines if ln.where == "device" and ln.basis == "derived")
    out["device_allocator"]["derived_part"] = derived
    out["device_allocator"]["heuristic_part"] = sum(ln.bytes for ln in lines if ln.where == "device"
                                                    and ln.basis == "heuristic")
    return out


def check_estimate_env(plan: ExecutionPlan, backend, log=print) -> dict | None:
    """Compare the backend environment switches the plan's estimate read (``provenance.estimate_env``) with this
    process's, and warn when they differ: the run would build a different model than the one priced. None when the plan
    recorded none (older plans, or a backend release with no accessor). Returns what the receipt records."""
    planned = (plan.provenance or {}).get("estimate_env")
    if planned is None:
        return None
    running = getattr(backend, "estimate_env", lambda: None)()
    if running is None:
        running = {}
    differs = sorted(k for k in set(planned) | set(running) if planned.get(k) != running.get(k))
    if differs:
        log("WARNING: this process's backend settings differ from the ones the plan was priced under: "
            + "; ".join(f"{k} planned {planned.get(k)!r}, running {running.get(k)!r}" for k in differs)
            + ". The run builds what this process's settings say, not what the plan priced.")
    return {"planned": planned, "running": running, "differs": differs}


def grade_load_bound(plan: ExecutionPlan, before: dict | None, measured: dict) -> dict | None:
    """The plan's load-time host bound (``planner.load_bound``), what this machine had available right before the
    executor started (``before``), and the run's measured peak RSS (VmHWM: the load included, mapped checkpoint pages
    included). ``held`` is whether the measured peak stayed within the bound; None when either is missing."""
    lb = (plan.provenance or {}).get("load_bound")
    if not lb:
        return None
    peak = measured.get("host_peak_bytes")
    return {**lb, **(before or {}), "measured_peak_bytes": peak,
            "measured_peak_source": "VmHWM over the whole run, the load included",
            "held": None if peak is None else peak <= lb["bound_bytes"]}


def available_before_load(plan: ExecutionPlan, log=print) -> dict | None:
    """What this process could still allocate right before the executor starts (cgroup-aware, as the plan read it),
    logged against the plan's load-time bound. Only when the plan priced one."""
    lb = (plan.provenance or {}).get("load_bound")
    if not lb:
        return None
    from .hardware import _probe_host

    avail = _probe_host().memory_available
    if avail.value is not None and lb["bound_bytes"] > avail.value:
        log(f"load-time host bound {lb['bound_bytes'] / (1 << 30):.2f} GiB exceeds the "
            f"{avail.value / (1 << 30):.2f} GiB available now ({avail.note or avail.source}): the load may page or be OOM-killed")
    return {"available_at_execute_bytes": avail.value, "available_at_execute_source": avail.note or avail.source}


def execute(plan: ExecutionPlan, *, out_dir: str | None = None, seed: int | None = None, log=print,
            prov: dict | None = None, hardware=None, adapter_dir: str | None = None, inputs: dict | None = None) -> dict:
    """Run ``plan`` through its backend and return the receipt (written to ``out_dir`` when given).

    Raises ``PlanNotExecutable``, before anything is loaded, for a refused plan (with the refusal's reasons), a
    workload kind its backend only plans, or a plan made for another device (:func:`check_here`; ``hardware``
    replaces probing this machine), or a ``seed`` other than the plan's own. ``inputs`` are the executor's run inputs beyond the plan (a serve run's arena,
    calibration file and request shape). ``prov`` is :func:`measure.provenance` taken at process start (the CLI does);
    without it, provenance is taken here and is only as good as the claim that nothing changed on disk since the code
    was imported."""
    if plan.status != "feasible":
        raise PlanNotExecutable("refused plan: " + "; ".join(plan.refusal.get("reasons", ())))
    if seed is not None and plan.workload.seed not in (None, seed):
        raise PlanNotExecutable(f"this plan's rows are in the order of seed {plan.workload.seed}: for seed {seed}, make a new plan with it")
    seed = plan.workload.seed if plan.workload.seed is not None else seed or 0
    backend = _backend(plan.selected.backend)
    run = _executor(backend, plan.workload.kind)
    check_here(plan, hardware)
    env_check = check_estimate_env(plan, backend, log)
    prov = prov or {**provenance(), "taken": "at execute(), after import"}
    t0 = time.time()
    model_short = plan.model["model"].rstrip("/").split("/")[-1]
    s = plan.selected.setup
    shape = (f"c{plan.workload.context_len}x{plan.workload.concurrency}" if plan.workload.kind == "serve"
             else f"t{plan.workload.tokens_per_microbatch}")
    run_id = (f"{model_short}-{backend.run_tag(s)}"
              f"-{shape}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}")
    target = str(Path(adapter_dir) if adapter_dir is not None else Path(out_dir or "runs") / run_id / "adapter")
    # every executor takes run_id explicitly (the experts4bit trainer writes it into a backend-adapter/2 manifest); a
    # signature check would silently drop it behind a wrapper that hides the parameter
    before = available_before_load(plan, log)
    result = run(plan, seed=seed, log=log, adapter_dir=target, run_id=run_id, **(inputs or {}))
    receipt = {
        "schema": RECEIPT_SCHEMA, "run_id": run_id, "status": result["status"], "backend": backend.NAME,
        "model": plan.model, "workload": {**plan.workload.__dict__,
                                          "tokens_per_microbatch": plan.workload.tokens_per_microbatch},
        "setup": s, "hardware": plan.hardware, "plan": plan.to_dict(),
        "measured": result["measured"], "correctness": result["correctness"], "engaged": result["engaged"],
        "data": result["data"], "comparison": compare(plan, result["measured"]),
        "provenance": {**prov, "runtime_seconds": time.time() - t0, "seed": seed,
                       "changed_during_run": changed_since(prov)},
    }
    if env_check is not None:
        receipt["provenance"]["estimate_env"] = env_check
    graded = grade_load_bound(plan, before, result["measured"])
    if graded is not None:
        receipt["load_bound"] = graded
    if "artifacts" in result:
        receipt["artifacts"] = result["artifacts"]
    if "artifact_error" in result:
        receipt["artifact_error"] = result["artifact_error"]
    if result.get("pace"):
        receipt["pace"] = pace = dict(result["pace"])
        pace["actual_seconds"] = time.time() - ((inputs or {}).get("started") or t0)
        if not pace["chosen_way_held"]:      # the planned way failed part-way: what it reached is no peak to learn from
            receipt["licensed_for"] = ["context", "host_growth", "baseline"]
    receipt = shareable.record(receipt)         # no local path in a shared record (provenance, model, adapter, notes)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{run_id}.json"), "w") as f:
            json.dump(receipt, f, indent=1, sort_keys=True, default=str)
    return receipt


def load_observations(path: str | None) -> list:
    """Receipts in ``path`` (a directory of ``*.json``), newest first by their recorded start time, for the planner to
    learn runtime overheads from."""
    if not path or not os.path.isdir(path):
        return []
    out = []
    for name in os.listdir(path):
        if name.endswith(".json"):
            try:
                with open(os.path.join(path, name)) as f:
                    r = json.load(f)
            except (OSError, ValueError):
                continue
            if r.get("schema") == RECEIPT_SCHEMA:
                out.append(r)
    return sorted(out, key=lambda r: (r.get("provenance", {}).get("started_at") or "", r.get("run_id") or ""),
                  reverse=True)


def summarize(receipt: dict) -> str:
    m, c, cmp = receipt["measured"], receipt["correctness"], receipt["comparison"]
    g = lambda n: "n/a" if n is None else f"{n / GiB:.2f} GiB"  # noqa: E731
    rows = [f"Run {receipt['run_id']}: {receipt['status']}"]
    if (receipt.get("workload") or {}).get("kind") == "serve":
        req = receipt.get("data") or {}
        b1 = m.get("decode_step_ms_b1")
        rows += [f"  served     {req.get('count', '?')} request(s) of {req.get('prompt_tokens', '?')} prompt + "
                 f"{req.get('new_tokens', '?')} new tokens; load {m.get('load_seconds')} s, decode {m.get('generate_seconds')} s",
                 "  decode     " + (f"{m.get('tokens_per_s'):.1f} tokens/s" if m.get("tokens_per_s") is not None else "n/a")
                 + "  [measured]",
                 "  one stream " + (f"decode step median {b1:.2f} ms over {m.get('decode_steps_b1')} steps  [measured]"
                                    if b1 is not None else f"decode step ABSENT: {m.get('decode_step_note', 'not traced')}")]
    else:
        frozen_kind = "dense" if "frozen_dense_bytes_unchanged" in c else "expert"
        rows += [f"  step time  median {m['s_per_step_median']:.2f} s (steps {m['timed_steps']}), "
                 f"{m['tokens_per_s']:.0f} tokens/s  [measured]",
                 f"  loss       {c['losses'][0]:.4f} -> {c['losses'][-1]:.4f}; first third {c['loss_first_third_mean']:.4f}, "
                 f"last third {c['loss_last_third_mean']:.4f}; finite={c['all_finite']}",
                 f"  integrity  sampled frozen {frozen_kind} bytes unchanged={c[f'frozen_{frozen_kind}_bytes_unchanged']}; "
                 f"adapters moved={c['adapters_moved']}"]
    pace = receipt.get("pace")
    if pace:
        from .choose import describe
        from .plan import Workload
        from .pace import clock_text

        for u in pace["ways"] if len(pace["ways"]) > 1 else ():
            w = Workload(micro_batch=u["micro_batch"], grad_accum=u["parts"], loop=u["loop"])
            rows.append(f"  updates    {u['from_update']} to {u['to_update']}: {describe(w)} ({u['why']})")
        rows.append(f"  time       {clock_text(pace['actual_seconds'])} from start to saved adapter" + "".join(
            f"; forecast after update {f['after_update']}: {clock_text(f['total_seconds'])}"
            + (", saving not counted" if f["saves_seconds"] is None else "") for f in pace["forecasts"]))
        out = pace["out_of_memory"]
        if out["any"]:
            rows.append(f"  memory     ran out: {out['training']} in training, {out['probe']} while trying rows, {out['trial']} in a trial")
    rows.append("  memory                      estimated   measured   residual")
    for k, v in cmp.items():
        res = v.get("residual")
        rows.append(f"    {k:24s} {g(v['estimated']):>10s} {g(v['measured']):>10s} "
                    f"{('n/a' if res is None else f'{res / GiB:+.2f} GiB'):>10s}")
    adapter = receipt.get("artifacts", {}).get("adapter")
    if adapter:
        rows.append(f"  adapter   {adapter['path']} ({adapter['tensor_count']} tensors; {adapter.get('format', 'runtime format')})")
    if receipt.get("measured", {}).get("driver_unmeasured"):
        rows.append(f"  device check NOT RUN (status UNMEASURED): {receipt['measured']['driver_unmeasured']}")
    lb = receipt.get("load_bound")
    if lb:
        verdict = {True: "held", False: "EXCEEDED", None: "not graded"}[lb.get("held")]
        rows.append(f"  load bound {g(lb['bound_bytes'])} [inferred bound] vs peak RSS {g(lb.get('measured_peak_bytes'))} "
                    f"[measured]: {verdict}; available before load {g(lb.get('available_at_execute_bytes'))}")
    if receipt.get("artifact_error"):
        saved = bool((receipt.get("artifacts") or {}).get("adapter"))       # a note about a saved adapter, not a failure
        rows.append(f"  adapter {'NOTE' if saved else 'save FAILED'}: {receipt['artifact_error']}")
    return "\n".join(rows)

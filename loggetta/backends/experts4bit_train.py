"""Execute a feasible experts4bit training plan, measuring what the plan estimated.

The model is built by ``experts4bit_qlora.recipe.prepare_qlora_training`` from exactly the setup the plan selected,
so the run executes what was priced. Everything model-shaped (loading, the 4-bit expert stores, adapters, the fused
engines, offload, kernels) is experts4bit-qlora's and comes from that one call. What is here is the measurement
around it: the data, a deliberately plain loop (AdamW, gradient accumulation, clip 1.0) on fixed-shape packed blocks,
timing, memory sampling, and the integrity checks a receipt records. Fixed shapes make peak memory and step time
comparable across runs and with the plan.

One check reads experts4bit-qlora's storage directly: ``_expert_digest`` hashes the frozen expert bytes by the
attribute and buffer names of ``ExpertsNbit`` and of the offload handles' host homes.
"""
from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import math
import os
import statistics
import time

from ..pace import OutOfMemory, out_of_memory, text_of

GiB = 1 << 30
PROMPT = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"


def packed_blocks(tokenizer, n_blocks: int, seq_len: int, dataset="tatsu-lab/alpaca", seed: int = 0):
    """``n_blocks`` rows of ``seq_len`` token ids: alpaca examples in dataset order, joined by EOS, cut into blocks."""
    from datasets import load_dataset

    ds = load_dataset(dataset, split="train")
    ids, need, i = [], n_blocks * seq_len, 0
    eos = tokenizer.eos_token_id
    while len(ids) < need:
        ex = ds[i % len(ds)]
        ids += tokenizer(PROMPT.format(**ex), add_special_tokens=False)["input_ids"] + [eos]
        i += 1
    return [ids[k * seq_len:(k + 1) * seq_len] for k in range(n_blocks)], {"dataset": dataset, "examples_used": i}


#: The buffers experts4bit-qlora's ``compress_expert_absmax_`` stores in place of one projection's fp32 absmax
#: (``<which>_absmax_q`` / ``_s`` / ``_off`` / ``_code``, every release since 0.49.0). It is the default for resident
#: ``grouped_nf4`` training, and it leaves a guard under the old ``<which>_absmax`` name that raises on any use.
_COMPRESSED_ABSMAX = ("_absmax_q", "_absmax_s", "_absmax_off", "_absmax_code")


def _stored_expert_tensors(base) -> dict:
    """What one ``ExpertsNbit`` stack STORES for its frozen weights: the packed codes and, per projection, the absmax as
    it is held -- the fp32 buffer, or the double-quantized payload when experts4bit-qlora compressed it. Nothing is
    decompressed: the digest is of the stored bytes. Without compression the names, and so the digest, are as before."""
    out = {n: getattr(base, n) for n in ("gate_up_proj", "down_proj")}
    for which in ("gate_up", "down"):
        if which + _COMPRESSED_ABSMAX[0] in base._buffers:
            out.update({which + s: base._buffers[which + s] for s in _COMPRESSED_ABSMAX})
        else:
            out[which + "_absmax"] = getattr(base, which + "_absmax")
    return out


def _expert_digest(model, layers=(0, -1)) -> dict:
    """sha256 of the frozen expert bytes as stored (packed codes + absmax, fp32 or double-quantized) of a few stacks,
    wherever they live: on the card, or in the host home. With a home, the card holds a passing copy: none, the whole
    stack, or, after an update that ran in one part, only the experts its tokens went to. That copy is never read."""
    import torch
    from experts4bit_qlora import ExpertsNbit, offload_handles

    bases = [m for m in model.modules() if isinstance(m, ExpertsNbit)]
    homes = {id(h.base): h.home for h in offload_handles(model)}    # one per layer under host residency, else empty
    out = {}
    for li in layers:
        home = homes.get(id(bases[li]))
        tensors = _stored_expert_tensors(bases[li]) if home is None else dict(home)
        sha = hashlib.sha256()
        for n in sorted(tensors):
            if tensors[n] is not None:
                sha.update(tensors[n].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        out[f"stack[{li}]"] = sha.hexdigest()
    return out


def link_h2d(n_bytes: int = 256 << 20, reps: int = 5) -> dict:
    """Measured pinned host-to-device copy bandwidth (GB/s, median of ``reps``), before anything else uses the GPU."""
    import statistics as st

    import torch

    src = torch.empty(n_bytes, dtype=torch.uint8).pin_memory()
    dst = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    rates = []
    for _ in range(reps):
        t = time.perf_counter()
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        rates.append(n_bytes / (time.perf_counter() - t) / 1e9)
    del src, dst
    torch.cuda.empty_cache()
    return {"link_h2d_gbps": st.median(rates), "link_h2d_probe": f"{n_bytes >> 20} MiB pinned x{reps}, median"}


#: a run whose training passed its integrity checks: its adapter is saved. UNMEASURED trained normally; only the
#: driver-side device check had no sample.
TRAINED_STATUSES = ("OK", "UNMEASURED")


def run(plan, *, seed: int = 0, warmup: int = 2, log=print, adapter_dir: str | None = None,
        run_id: str | None = None, device: str = "cuda", started: float | None = None, hours: float | None = None,
        saves=None) -> dict:
    """Prepare user data, build the selected setup, train, then export reusable native adapters.

    ``device="cpu"`` runs the same path without a card, for tests: no link or device peak is measured, and the receipt
    has None for them. No command offers it. ``started`` (the command's own start) and ``hours`` (the user's limit) are for
    the forecast of a run whose way was chosen (:mod:`..pace`). ``saves`` is the run's folder (:class:`..saving.Saves`) when it
    saves its state on the way, or goes on from there; what makes it the same run is compared as soon as it is known.

    Data validation/tokenization precedes model loading. Adapter export happens after training measurement, so
    save-time allocations do not change the meaning of historical training peaks and step timings.
    """
    import torch
    from transformers import AutoTokenizer
    from experts4bit_qlora.recipe import QLoRASetup, prepare_qlora_training

    from ..data import TrainingData, prepare_data
    from ..measure import DriverMemorySampler, proc_status
    from ..pace import Way
    from .experts4bit import loss_rule
    from .experts4bit_adapters import V2Unavailable, adapter_schema, save_adapter, v2_preflight, validate_target

    target = validate_target(adapter_dir) if adapter_dir is not None else None
    spec = TrainingData.from_dict(plan.workload.data)
    if plan.workload.data is None:
        log("No dataset supplied: using the documented Alpaca demonstration, repeated as needed.", flush=True)
    tok = AutoTokenizer.from_pretrained(plan.model["model"], revision=plan.model.get("revision"))
    t_data = time.perf_counter()
    n_blocks = plan.workload.total_rows
    epochs = getattr(plan.workload, "epochs", None)
    # a plan made from a data profile re-reads the data and refuses to go on if it is not what was planned
    with prepare_data(tok, n_blocks, plan.workload.seq_len, spec, seed=seed,
                      cache_dir=str(saves.path) if saves is not None else str(target.parent) if target is not None else None,
                      expect=getattr(plan, "data_profile", None),
                      max_passes=math.ceil(epochs) if epochs and not spec.repeat else None) as prepared:
        data_seconds = time.perf_counter() - t_data
        log(f"Data ready: {prepared.info['tokens']} tokens from {prepared.info['examples_used']} rows; "
            f"{prepared.info['passes']} pass(es); {prepared.info['loss']}.", flush=True)
        if saves is not None:
            _know_before_load(saves, plan, prepared, seed)
        torch.manual_seed(seed)
        is_cuda = torch.device(device).type == "cuda"
        if is_cuda:
            torch.cuda.set_device(plan.constraints.device)
            torch.zeros(1, device="cuda")
        meas = {"host_baseline_bytes": proc_status().get("VmRSS"), **(link_h2d() if is_cuda else {}),
                "data_prepare_seconds": data_seconds, "data_token_cache_bytes": prepared.info["token_cache_bytes"]}
        with DriverMemorySampler() as smi:
            t0 = time.time()
            with loss_rule(plan.workload):
                prep = prepare_qlora_training(plan.model["model"], QLoRASetup(**plan.selected.setup), device=device,
                                              revision=plan.model.get("revision"))
            meas["load_seconds"] = time.time() - t0
            meas["load_device_peak_bytes"] = torch.cuda.max_memory_allocated() if is_cuda else None
            meas["host_anon_after_load_bytes"] = proc_status().get("RssAnon")
            preflight = None
            if target is not None and adapter_schema() is not None:
                # everything a backend-adapter/2 manifest records is known now: refuse before the first step, not
                # after the run (the base is frozen, so its fingerprint now is the trained-on base's)
                t_pf = time.perf_counter()
                try:
                    preflight = v2_preflight(prep.model, dict(plan.selected.setup), prep.report, run_id=run_id)
                except V2Unavailable as exc:
                    from ..execution import PlanNotExecutable
                    raise PlanNotExecutable(f"NOT_RUN, refused before the first training step: {exc}") from None
                meas["adapter_preflight_seconds"] = time.perf_counter() - t_pf
            if saves is not None:
                _know_loaded_base(saves, plan, preflight, log)
                _saves_are_adapters(saves, prep, tok, plan, preflight, prepared.info, seed)
                saves.final_seconds = meas.get("adapter_preflight_seconds", 0.0)
            before = loss_branch_counters()
            out = train_loop(prep.model, prep.trainable, plan.model["model"], plan.workload, smi, meas,
                             revision=plan.model.get("revision"), seed=seed, warmup=warmup, log=log,
                             prepared_data=prepared, device=device,
                             pace={"ways": Way.from_plan(plan), "started": started, "hours": hours}, saves=saves)
        out["engaged"] = dict(prep.report)
        if before is not None:
            with loss_rule(plan.workload):
                out["engaged"]["chunked_lm_loss"] = loss_branch(prep.model, before, loss_branch_counters())
        if target is not None:
            out["artifacts"] = {}
            if out["status"] not in TRAINED_STATUSES:
                out["artifact_error"] = "integrity checks failed; no reusable adapter was exported"
            else:
                save_start = time.perf_counter()
                try:
                    out["artifacts"]["adapter"] = save_adapter(prep.model, tok, target, plan, data=out["data"],
                                                                report=prep.report, seed=seed, run_id=run_id,
                                                                preflight=preflight, continued=out.get("continued"), log=log)
                    if out["artifacts"]["adapter"].get("v2_refused"):
                        # trained tensors were kept as /1: always reported; the status says SAVED_V1 unless a status
                        # that matters more (UNMEASURED) already stands
                        out["artifact_error"] = ("saved as backend-adapter/1, not /2: "
                                                 + out["artifacts"]["adapter"]["v2_refused"])
                        if out["status"] == "OK":
                            out["status"] = "SAVED_V1"
                except (OSError, ValueError, RuntimeError) as exc:
                    out["status"] = "SAVE_FAILED"
                    out["artifact_error"] = f"{type(exc).__name__}: {exc}"
                out["measured"]["adapter_save_seconds"] = time.perf_counter() - save_start
        return out


#: the setup's fields that say how an update runs and not what is learned
_HOW = ("expert_residency", "pin", "expert_kernel", "dgrad", "keep_moe_layers")


def _know_before_load(saves, plan, prepared, seed: int) -> None:
    """What makes this run the one it is, as far as it is known before the weights are read; and what is only noted."""
    from ..measure import provenance
    from ..runstate import rows_digest

    w = plan.workload
    saves.know(**{"model": plan.model["model"], "revision": plan.model.get("revision"), "seed": seed, "updates": w.steps,
                  "rows in an update": w.rows_per_update, "adapter and base settings": {
                      k: v for k, v in plan.selected.setup.items() if k not in _HOW},
                  "rows": rows_digest(tokens=prepared.blocks, mask=getattr(prepared, "mask", None),
                                      positions=getattr(prepared, "positions", None))})
    if saves.state is not None:
        _know_base_files(saves, plan)                        # they are on this disk, so before minutes of loading
    now = provenance(modules=())
    saves.recorded = {**{f"version of {k}": v for k, v in now.get("versions", {}).items()},
                      **{f"switch {k}": now["e4b_env"]["values"].get(k, "set") for k in now["e4b_env"]["names"]},
                      **{f"setup {k}": plan.selected.setup[k] for k in _HOW if k in plan.selected.setup}}


def _base_files(plan) -> str | None:
    """experts4bit-qlora's fingerprint of the base's files; None while they are not on this disk, or with a release that has none."""
    try:
        from experts4bit_qlora.resume import base_fingerprint

        from ..model import local_snapshot

        model = plan.model["model"]
        return base_fingerprint(model if os.path.isdir(model) else str(local_snapshot(model, plan.model.get("revision"))))
    except (ImportError, OSError, ValueError):
        return None


def _know_base_files(saves, plan) -> bool:
    """Compare the base's files with those the run began with. False when they cannot be: no fingerprint now, or none at its start."""
    files = _base_files(plan)
    if files is None or (saves.state is not None and "base files" not in saves.state["identity"]):
        return False
    saves.know(**{"base files": files})
    return True


def _know_loaded_base(saves, plan, preflight, log) -> None:
    """The base: its files, and the bytes it was quantized to, by the fingerprints a ``backend-adapter/2`` manifest records."""
    if not _know_base_files(saves, plan):
        log("The base's files are not compared when this run is continued: this experts4bit-qlora, or the one it began with, has no "
            "fingerprint for them." + (" The quantized weights are compared after loading." if preflight else ""))
    if preflight is not None:
        saves.know(**{"base as quantized": {scope: [f["scheme_id"], f["sha256"], f["modules"]]
                                            for scope, f in preflight["fingerprints"].items()}})


def _saves_are_adapters(saves, prep, tokenizer, plan, preflight, data: dict, seed: int) -> None:
    """Every save opens with ``load_adapter``, as the final adapter does."""
    from .experts4bit_adapters import SCHEMA_V1, SCHEMA_V2, complete_save, file_metadata

    saves.metadata = file_metadata(SCHEMA_V1 if preflight is None else SCHEMA_V2)
    saves.adapter_files = functools.partial(complete_save, model=prep.model, tokenizer=tokenizer, plan=plan, data=data,
                                            report=prep.report, seed=seed, preflight=preflight)


def loss_branch_counters():
    """experts4bit-qlora's chunked-LM-loss counters (``CHUNKED_LM_LOSS_STATS``: training forwards that took the chunked
    loss, ran stock under the size gate, ran stock otherwise, ...), as numbers; None when the installed release has none."""
    try:
        from experts4bit_qlora.engines import chunked_lm_loss as C
    except ImportError:
        return None
    return {k: v for k, v in C.CHUNKED_LM_LOSS_STATS.items() if isinstance(v, int) and not isinstance(v, bool)}


def loss_branch(model, before: dict, after: dict | None) -> dict:
    """Which loss branch this run's training forwards took, COUNTED (the counters' change over the training loop), with
    what the size gate read: its threshold, the chunk size and the head width. A row near the gate then states its
    branch from its own counters instead of having it inferred from a peak. Recording never fails a run that trained."""
    rec = {"source": "experts4bit_qlora CHUNKED_LM_LOSS_STATS, counted over this run's training loop"}
    try:
        from experts4bit_qlora.engines import chunked_lm_loss as C

        calls = {k: (after or {}).get(k, 0) - before.get(k, 0) for k in sorted(set(before) | set(after or {}))}
        chunked, small, stock = (calls.get(k, 0) for k in ("chunked_calls", "small_calls", "stock_calls"))
        rec["branch"] = ("not counted: no training forward reached the chunked-loss patch" if not chunked + small + stock
                         else "chunked" if chunked and not small + stock else "stock" if not chunked else "mixed")
        rec["calls"] = calls
        rec["gate_bytes"] = C.chunked_lm_loss_min_bytes()
        rec["chunk_tokens"] = C.chunked_lm_loss_requested()
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
        width = getattr(head, "out_features", None)
        rec["logits_width"] = int(width) if isinstance(width, int) else None
        refused = C.CHUNKED_LM_LOSS_STATS.get("refused")
        if refused:
            # e4b's registry of model classes it refused to patch, for the whole process (not a per-run count)
            rec["refused_in_process"] = dict(refused)
    except Exception as exc:                          # noqa: BLE001 - metadata about a finished run, never its failure
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def driver_unmeasured(smi, is_cuda: bool) -> str | None:
    """Why a CUDA run's driver-reported process peak is unknown, as the receipt states it, or None when it was sampled
    (or the run was not on CUDA). Without that peak the plan's device estimate was never checked against the driver."""
    why = smi.unmeasured_reason() if is_cuda else None
    return (f"{why}: the driver-reported process peak was not sampled, so the plan's device estimate was not checked "
            "against it (the allocator peaks are measured)") if why else None


def run_status(ok: bool, meas: dict) -> str:
    """ALARM when an integrity check failed; else UNMEASURED when the device check had no driver sample (a status must
    never claim what was not measured); else OK."""
    return "ALARM" if not ok else "UNMEASURED" if meas.get("driver_unmeasured") else "OK"


class NonFiniteLoss(ValueError):
    pass


def train_update(model, rows, micro_batch: int, blocks, masks=None, positions=None, device="cuda",
                 loop: str = "stock") -> float | None:
    """The forward and backward of ONE optimizer update over ``rows`` (row numbers into ``blocks``), ``micro_batch`` rows at a
    time; the update's loss, or None when no token in it trains. Gradients add up in ``.grad``; the caller steps.

    How the rows are split changes nothing that is learned: every micro-batch's mean loss is weighted by its share of the
    update's trained tokens, so the gradient is the mean over all of them for every split. A micro-batch with none is left out
    (the mean over no target is not a number). ``loop`` is the workload's (:class:`plan.Workload`)."""
    import torch

    parts = [rows[i:i + micro_batch] for i in range(0, len(rows), micro_batch)]
    if masks is None:                       # every token trains and rows are equally long: a part's share is its rows'
        even = len(parts) if len(rows) % micro_batch == 0 else None
        shares = [len(p) / len(rows) for p in parts]
    else:                                   # a row's first token is never a target: labels shift by one
        even = None
        counts = [int(masks[p[0]:p[-1] + 1, 1:].sum()) for p in parts]
        total = sum(counts)
        if total == 0:
            return None
        shares = [n / total for n in counts]

    def batch(part) -> dict:
        at = slice(part[0], part[-1] + 1)
        ids = torch.tensor(blocks[at], dtype=torch.long, device=device)
        labels = ids if masks is None else ids.masked_fill(torch.tensor(masks[at], device=device) == 0, -100)
        return {"input_ids": ids, "labels": labels, **({} if positions is None else {
            "position_ids": torch.tensor(positions[at], dtype=torch.long, device=device)})}

    trained = [(p, s) for p, s in zip(parts, shares) if s]
    if loop == "layer_major" and len(trained) > 1:          # one part has nothing to share a layer with
        from experts4bit_qlora.engines.layer_major import layer_major_step

        weights = [s for _, s in trained]
        losses = layer_major_step(model, [batch(p) for p, _ in trained], weights)
        acc = sum(float(x) * s for x, s in zip(losses, weights))
        if not math.isfinite(acc):
            raise NonFiniteLoss
        return acc
    acc = 0.0
    for part, share in trained:
        loss = model(**batch(part), **({} if positions is None else {"use_cache": False})).loss
        if not torch.isfinite(loss):
            raise NonFiniteLoss
        if even:
            (loss / even).backward()
            acc += float(loss.detach()) / even
        else:
            (loss * share).backward()
            acc += float(loss.detach()) * share
    return acc


#: the most bytes of adapters that torch's AdamW updates at once, unless one tensor is larger: about a layer of a 30B MoE
UPDATE_BYTES = 64 << 20


def in_groups(params, most: int | None = None) -> list:
    """``params``, in their order, as parameter groups of at most ``most`` bytes (:data:`UPDATE_BYTES`) for torch's AdamW.

    On a card it updates a whole group at once and makes a copy as large as the group to do so. In one group that is a copy of all
    adapters, in the optimizer step, where running out of memory leaves some weights changed and others not. The update of each
    tensor is the same, bit for bit. bitsandbytes' 8-bit AdamW goes one tensor at a time and needs none of this."""
    most = UPDATE_BYTES if most is None else most
    groups, size = [], 0
    for p in params:
        if not groups or size + p.nbytes > most:
            groups.append({"params": []})
            size = 0
        groups[-1]["params"].append(p)
        size += p.nbytes
    return groups


def train_loop(model, trainable, model_id, w, smi, meas, *, revision=None, seed=0, warmup=2, log=print,
               prepared_data=None, device="cuda", frozen_digest=None, frozen_kind="expert", pace=None, saves=None) -> dict:
    """The measured loop, shared by every arm that must be comparable: fixed-shape packed blocks, configurable AdamW learning rate,
    gradient accumulation, clip 1.0. Fills ``meas`` and returns the correctness record. ``pace`` holds the ways a chosen plan may
    run an update in (:class:`..pace.Runner`'s ``ways``, ``started``, ``hours``); without any, every update runs as ``w`` says.
    With ``saves`` (:class:`..saving.Saves`) the run starts where its newest save stands, and goes back there when an optimizer
    step runs out of memory half done."""
    import torch
    from transformers import AutoTokenizer

    from ..measure import proc_status
    from ..recipe import GRAD_CLIP, WEIGHT_DECAY
    from ..runstate import Position, step_times

    if prepared_data is None:
        # Legacy direct benchmark arms retain the original demo data path. User execution always supplies
        # prevalidated data from run(), including for the demo, so malformed data fails before loading weights.
        if w.data is not None:
            raise ValueError("custom data must be prepared before the model loads")
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        blocks, data_info = packed_blocks(tok, w.total_rows, w.seq_len, seed=seed)
    else:
        blocks, data_info = prepared_data.blocks, prepared_data.info
    is_cuda = torch.device(device).type == "cuda"
    sync = torch.cuda.synchronize if is_cuda else lambda: None
    digest = frozen_digest or _expert_digest
    digest_before = digest(model)
    b_norm = lambda: sum(float(p.detach().float().norm()) for n, p in model.named_parameters()  # noqa: E731
                         if p.requires_grad and "lora_B" in n)
    b_norm_before = b_norm()
    torch.manual_seed(seed)
    if w.optimizer == "adamw_8bit":
        import bitsandbytes as bnb

        opt = bnb.optim.AdamW8bit(trainable, lr=w.learning_rate, weight_decay=WEIGHT_DECAY)
    else:
        opt = torch.optim.AdamW(in_groups(trainable), lr=w.learning_rate, weight_decay=WEIGHT_DECAY)
    from ..schedule import describe as describe_lr, learning_rates

    lrs = learning_rates(w)
    meas.update(lr_schedule=describe_lr(w), lr_first=lrs[0], lr_peak=max(lrs), lr_last=lrs[-1])
    at = Position(start={"digest": digest_before, "b_norm": b_norm_before})
    if saves is not None:
        at = saves.begin(model, opt, at, w.steps, **{"learning rates": [
            describe_lr(w), hashlib.sha256(repr(lrs).encode()).hexdigest()[:16]]})
        digest_before, b_norm_before = at.start["digest"], at.start["b_norm"]
        if pace and pace["ways"]:
            pace = {**pace, **saves.pace(pace["ways"])}
    began, looked, waiting = at.updates, False, QUERY_KEY
    model.train()
    sync()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    smi_floor = smi.peak
    # a loss mask (1 = trained) beside the blocks; None trains every token, exactly as before masks existed
    masks = getattr(prepared_data, "mask", None) if prepared_data is not None else None
    # isolated packing: positions restart at 0 for each example; transformers then masks attention per example, but
    # only when no KV cache exists, so the call says use_cache=False rather than trusting the model's config
    positions = getattr(prepared_data, "positions", None) if prepared_data is not None else None

    def update(at: int, way):
        """Update ``at`` up to its optimizer step: clipping is part of it, so memory that runs out there leaves the weights alone too."""
        try:
            loss = train_update(model, w.update_rows(at), way.micro_batch, blocks, masks, positions, device, way.loop)
        except NonFiniteLoss:
            raise NonFiniteLoss(f"non-finite loss at step {at + 1}; training stopped before an optimizer update" if at == step else
                                f"non-finite loss on the rows of step {at + 1}, tried ahead of their turn; training stopped after "
                                f"step {step + 1}") from None
        if loss is not None:
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP, error_if_nonfinite=True)
        return loss

    step = began
    runner = _runner(update, opt, w, masks, positions, device, log, **pace) if pace and pace["ways"] else None
    if runner is not None:
        runner.used[0]["from_update"] = began + 1
    while at.updates < w.steps:
        step = at.updates
        sync()
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        acc = update(step, w) if runner is None else runner.update(step)
        if acc is None:                                      # nothing in this step trains: no update
            at.updates, at.skipped = step + 1, at.skipped + 1
        else:
            for group in opt.param_groups:
                group["lr"] = lrs[step]
            failed = None
            try:
                with contextlib.nullcontext() if runner is None else _whole_step(step):
                    opt.step()
            except HalfStep as half:
                if saves is None:
                    raise
                failed = half.error
            if failed is not None:                           # outside the handler: what the failed step held is gone
                _clear(opt, is_cuda)
                at = saves.back()
                runner.step_failed(step, failed, at.updates)
                continue
            sync()
            at.updates = step + 1
            at.step_seconds.append(time.time() - ts)
            at.losses.append(acc)
            if waiting and lrs[step] > 0:                    # a warm-up may begin at 0, and then nothing has moved yet
                waiting = () if trains_query_and_key(w.update_rows(step), blocks, masks, positions) else QUERY_KEY
                if not looked or not waiting:
                    looked = True
                    every_adapter_moved(model, step, waiting)
            if step == began or (step + 1) % 5 == 0 or step + 1 == w.steps:
                log(f"  step {step + 1}/{w.steps}  loss {acc:.4f}  {at.step_seconds[-1]:.2f}s  "
                    f"peak {(torch.cuda.max_memory_allocated() / GiB if is_cuda else 0):.2f} GiB", flush=True)
            if runner is not None:
                runner.finished(step, at.step_seconds[-1])
        if saves is not None:
            saves.finished()
    losses, step_s = at.losses, at.step_seconds
    if not losses:
        raise ValueError("no optimizer step had a token to train on under the loss mask")
    record = None if runner is None else runner.record()
    if runner is None or not is_cuda:
        planned = top = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()) if is_cuda else (None, None)
    else:                                                 # the plan priced one way: its own peak is what checks the estimate
        planned, top = runner.peaks[runner.ways[0]], tuple(map(max, *runner.peaks.values(), (0, 0)))
    meas.update(device_peak_bytes=planned[0], device_reserved_peak_bytes=planned[1])
    time.sleep(2 * smi.interval)                          # let the sampler see the end state
    meas["driver_process_peak_bytes"] = smi.peak or None
    meas["driver_samples"] = smi.samples
    if getattr(smi, "found_by_block", False):             # listed under the host's process number (measure.DriverMemorySampler._find)
        meas["driver_found_by_block"] = True
    unmeasured = driver_unmeasured(smi, is_cuda)
    if unmeasured:
        meas["driver_unmeasured"] = unmeasured
    meas["driver_peak_before_training_bytes"] = smi_floor or None
    if smi.peak and is_cuda:
        meas["cuda_context_bytes"] = smi.peak - top[1]
    meas["host_peak_bytes"] = proc_status().get("VmHWM")
    meas["host_anon_peak_bytes"] = smi.anon_peak or None
    meas["host_shmem_peak_bytes"] = smi.shmem_peak or None
    meas["host_file_peak_bytes"] = smi.file_peak or None
    meas["host_required_peak_bytes"] = smi.required_peak or None
    timed = step_times(at, warmup)
    meas.update(step_seconds=step_s, s_per_step_median=statistics.median(timed),
                tokens_per_s=w.tokens_per_microbatch * w.grad_accum / statistics.median(timed),
                timed_steps=f"{warmup + 1 if len(step_s) > warmup else 1}..{w.steps}" if len(at.starts) == 1 else
                f"{len(timed)} of {w.steps}: without the first {warmup} after each start")
    digest_after = digest(model)
    b_norm_after = b_norm()
    third = max(1, len(losses) // 3)
    correctness = {
        "losses": losses,
        "all_finite": all(math.isfinite(x) for x in losses),
        "loss_first_third_mean": statistics.mean(losses[:third]),
        "loss_last_third_mean": statistics.mean(losses[-third:]),
        "loss_decreased": statistics.mean(losses[-third:]) < statistics.mean(losses[:third]),
        f"frozen_{frozen_kind}_bytes_unchanged": bool(digest_before) and digest_before == digest_after,
        f"frozen_{frozen_kind}_digest": digest_after,
        f"frozen_{frozen_kind}_checked_stacks": list(digest_before),
        "adapter_B_norm_before": b_norm_before,
        "adapter_B_norm_after": b_norm_after,
        "adapters_moved": b_norm_after > b_norm_before,
        "steps_without_trained_tokens": at.skipped,
    }
    ok = correctness["all_finite"] and correctness[f"frozen_{frozen_kind}_bytes_unchanged"] and correctness["adapters_moved"]
    status = run_status(ok, meas)
    return {"measured": meas, "correctness": correctness, "data": data_info, "status": status,
            **({} if record is None else {"pace": record}),
            **({} if saves is None else {"saves": saves.record(), "continued": saves.note()})}


class UntrainedAdapters(ValueError):
    pass


#: the projections whose adapters may rightly get no gradient (:func:`trains_query_and_key`)
QUERY_KEY = ("q_proj", "k_proj")


def trains_query_and_key(rows, blocks, masks=None, positions=None) -> bool:
    """Whether an update over ``rows`` surely has something to teach the adapters of query and key. They learn from how attention is shared
    out between earlier tokens. A prediction that sees one token, or equal ones, has nothing to share out, and their gradient is rightly
    zero. So one trained token must have two different ones right before it, in its own example (``positions``). That is cautious: it also
    passes over a token whose last two are equal while an earlier one differs, and the check waits for the next update."""
    import numpy as np

    at = slice(rows[0], rows[-1] + 1)
    ids = np.asarray(blocks[at])
    seen = ids[:, 1:-1] != ids[:, :-2]                       # column i: what the token in column i + 2 sees right before it
    if positions is not None:
        seen = seen & (np.asarray(positions[at])[:, 2:] >= 2)
    if masks is not None:
        seen = seen & (np.asarray(masks[at])[:, 2:] != 0)
    return bool(seen.any())


def every_adapter_moved(model, step: int, waiting=()) -> None:
    """Every trained ``lora_B`` starts at zero, and the first update with a learning rate changes it; ``waiting`` names the projections it
    may have had nothing to teach. One that is still all zero gets no gradient: the run would end well and leave a part of the model
    untrained. A layer's experts share one tensor, so an expert that no token has reached yet does not count."""
    import torch

    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
    moved = torch.stack([p.detach().any() for _, p in trained]).tolist() if trained else []
    still = [n for (n, _), ok in zip(trained, moved) if not ok and not set(waiting) & set(n.split("."))]
    if still:
        raise UntrainedAdapters(
            f"after update {step + 1}, {len(still)} of {len(trained)} trained adapters are still all zero: {', '.join(still[:3])}"
            f"{', ...' if len(still) > 3 else ''}. They get no gradient, so the run would leave them untrained; it stops here. The fault is in the "
            "software and not in your data: use the newest experts4bit-qlora and grouped-nf4-gemm, and leave out any --fix")


class HalfStep(OutOfMemory):
    """An optimizer step ran out of memory: some weights may have changed and others not, so the run cannot go on from them."""

    def __init__(self, step: int, error):
        self.error = error.with_traceback(None)              # its frames hold what the step had on the card
        super().__init__(f"out of memory inside the optimizer step of update {step + 1}: some weights have changed and others "
                         f"have not, so the run stops. The error: {text_of(error)}")


@contextlib.contextmanager
def _whole_step(step: int):
    try:
        yield
    except RuntimeError as error:
        if not out_of_memory(error):
            raise
        raise HalfStep(step, error) from None


def _clear(opt, is_cuda: bool) -> None:
    """Give back what a failed update left: its gradients, then cycles, then the blocks they held."""
    import torch

    opt.zero_grad(set_to_none=True)
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()


def _runner(update, opt, w, masks, positions, device, log, *, ways, **k):
    """The :class:`..pace.Runner` that runs this loop's ``update(step, way)``; ``k`` are its own settings."""
    import torch

    from ..pace import Rows, Runner

    is_cuda = torch.device(device).type == "cuda"

    def clear(everything: bool) -> None:
        opt.zero_grad(set_to_none=True)
        if everything:
            _clear(opt, is_cuda)

    def random():
        cpu, card = torch.get_rng_state(), torch.cuda.get_rng_state() if is_cuda else None

        def put_back() -> None:
            torch.set_rng_state(cpu)
            if card is not None:
                torch.cuda.set_rng_state(card)

        return put_back

    def peak():
        if not is_cuda:
            return None
        now = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        torch.cuda.empty_cache()                             # or the next way's reserved peak would hold this one's blocks
        torch.cuda.reset_peak_memory_stats()
        return now

    try:
        from experts4bit_qlora.engines.layer_major import LayerMajorDriftError, LayerMajorNotReproducibleError

        k["refusals"] = NotImplementedError, LayerMajorDriftError, LayerMajorNotReproducibleError
    except ImportError:                                      # no layer-major step here, so none that refuses
        pass
    return Runner(ways, Rows(w, masks, positions), update, clear=clear, random=random, peak=peak, log=log, **k)

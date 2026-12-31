"""How to run a settled recipe on this machine: a pure function of the recipe, the model and the hardware.

The recipe (:mod:`.recipe`) says which rows form each update. A machine may run an update's rows all at once or a few at a
time, through the stock loop or layer by layer, with the experts on the card or in host memory. :func:`choose` prices every
such way with the planner, drops those that break a memory margin, and takes the one that evidence ranks fastest. Attention
in 4 bits changes what is learned, so it is taken only when nothing else fits. Prices are estimates; nothing here is
measured on the machine.

On a card of more than 16 GB the experts may also go on the card as a close fit, with less room than any other way keeps. Such a plan
carries the way it would otherwise have been, and a run that runs out of memory starts over in that one (:func:`way_back`).
"""
from __future__ import annotations

import math
from dataclasses import replace

from .plan import Constraints, ExecutionPlan, GiB
from .recipe import ROW_LENGTHS, UPDATE_TOKENS, splits, too_long


def ways(recipe, backend_ways, *, micro_batch=None, loop=None) -> list:
    """Every workload that runs ``recipe``'s updates. ``backend_ways(parts)`` says which loops a backend offers for an
    update in that many parts; ``micro_batch`` and ``loop`` are the user's, and then nothing else is tried."""
    out = []
    for m in [micro_batch] if micro_batch else splits(recipe.rows_per_update):
        base = recipe.workload(m)
        out += [replace(base, loop=lp) for lp in backend_ways(base.grad_accum) if loop in (None, lp)]
    return out


def describe(w) -> str:
    rows = "all rows at once" if w.grad_accum == 1 else f"{w.micro_batch} row(s) at a time, {w.grad_accum} parts"
    return rows + (", layer by layer" if w.loop == "layer_major" else "")


def choose(topology, hardware, recipe, constraints: Constraints = Constraints(), **k) -> ExecutionPlan:
    """The plan for ``recipe`` on ``hardware``: feasible with the way that ranks first, or refused with what would fit. ``k`` are
    :func:`_choose`'s."""
    from .planner import small_card

    gpu = hardware.gpu(constraints.device)
    if gpu is None or small_card(gpu) or constraints.headroom is not None or constraints.objective != "speed":
        return _choose(topology, hardware, recipe, constraints, **k)
    k["prices"] = {}
    close = _choose(topology, hardware, recipe, constraints, close_fit=True, **k)
    if close.status == "feasible" and not _on_card(close):
        return close
    usual = _choose(topology, hardware, recipe, constraints, **k)
    asked = constraints.fixed.get("expert_residency") == "device" or constraints.expert_residency == ("device",)
    if _on_card(usual) or close.status == "refused" and not asked:      # room by every margin; or no room, and what it says is by the usual ones
        return usual
    if close.status == "refused":
        return close
    if usual.status == "refused" and not asked:
        more = "--experts device would try it with the experts on the card, a close fit: if memory runs out, the run stops"
        return replace(usual, refusal={**usual.refusal, "suggestions": [*usual.refusal.get("suggestions", ()), more]})
    p, n = close, close.provenance["choice"]["reasons"]
    said = (f"the experts on the card are a close fit, about {p.selected.device_bytes / GiB:.1f} of {p.budget['device'] / GiB:.1f} GiB. If memory runs "
            "out, " + ("the run stops: nothing else is allowed by the settings given" if usual.status == "refused" else
                       f"the run starts over by itself with the experts in host memory, {describe(usual.workload)}"))
    choice = {**p.provenance["choice"], "reasons": n + 1}
    back = {} if usual.status == "refused" else {"way_back": replace(usual, alternatives=()).to_dict()}
    return replace(p, reasons=(*p.reasons[:n], said, *p.reasons[n:]), provenance={**p.provenance, "choice": choice, **back})


def _on_card(p) -> bool:
    return p.status == "feasible" and p.selected.setup.get("expert_residency") == "device"


def way_back(p) -> ExecutionPlan | None:
    """The plan a run of ``p`` starts over with when it runs out of memory, or None when ``p`` has none."""
    back = (p.provenance or {}).get("way_back")
    return ExecutionPlan.from_dict(back) if back else None


def _choose(topology, hardware, recipe, constraints, *, backends=None, observations=(), data_profile=None,
            checkpoint=None, micro_batch=None, loop=None, close_fit=False, prices=None) -> ExecutionPlan:
    """The plan by one set of margins. ``close_fit`` and ``prices`` are :func:`.planner.plan`'s."""
    from .backends import BACKENDS
    from .model import Refused
    from .planner import loop_refusal, plan, small_card

    backends = BACKENDS if backends is None else backends
    admitted = [] if isinstance(topology, Refused) else [b for b in backends if b.refusal(topology) is None]

    whole = [b.loss_in_chunks_refusal(topology) for b in admitted if hasattr(b, "loss_in_chunks_refusal")]
    if not small_card(hardware.gpu(constraints.device)):
        whole = []
    in_chunks = True if None in whole else None

    def offered(parts):                                     # a model nobody takes still gets one plan: the refusal in full
        seen = [w for b in admitted for w in getattr(b, "ways", lambda *a: ["stock"])(topology, parts)]
        return list(dict.fromkeys(seen)) or ["stock"]

    def rank(p):
        s, b = p.selected, next(b for b in backends if b.NAME == p.selected.backend)
        own = getattr(b, "update_rank", lambda setup, w: (*s.rank, w.grad_accum))(s.setup, p.workload)
        if constraints.objective != "speed":
            return (*s.rank, *own)
        return (*getattr(b, "learned_rank", lambda setup: ())(s.setup), *own)

    def try_all(r, profile, micro_batch=micro_batch, loop=loop):
        plans = []
        for w in ways(r, offered, micro_batch=micro_batch, loop=loop):
            p = plan(topology, hardware, replace(w, loss_in_chunks=in_chunks), constraints, backends=backends, observations=observations, data_profile=profile,
                     checkpoint=checkpoint, recipe=r, close_fit=close_fit, prices=prices)
            plans.append(p)
            if p.status == "refused" and "closest" not in p.refusal:      # the data, the model or the card itself: no way changes that
                return plans
        return plans

    plans = try_all(recipe, data_profile)
    if not plans:
        raise ValueError(loop_refusal(admitted, topology, recipe.rows_per_update))
    last = plans[-1]
    if last.status == "refused" and "closest" not in last.refusal:
        return last
    fits = sorted((p for p in plans if p.status == "feasible"), key=rank)
    tried = [_entry(p) for p in plans]
    if fits:
        best = fits[0]
        said = [f"an update's {recipe.rows_per_update} row(s): {describe(best.workload)}; {len(fits)} of {len(plans)} ways to run it fit"]
        said += ["every loss is taken in chunks, as on every card of up to 16 GB: an update's logits are never whole on the card" if why is None
                 else f"the loss is not always taken in chunks, as it would be on a card of up to 16 GB: {why}" for why in whole]
        if len(fits) > 1:
            other = best.selected.label() != fits[1].selected.label()
            said.append(f"next in line: {describe(fits[1].workload)}" + (f", {fits[1].selected.label()}" if other else ""))
        hint = getattr(next(b for b in backends if b.NAME == best.selected.backend), "faster_if", None)
        if hint and constraints.objective == "speed" and "attn_4bit" not in constraints.fixed:
            others = [(c.setup, p.workload) for p in fits for c in (p.selected, *p.alternatives) if c.feasible]
            said += [x for x in [hint((best.selected.setup, best.workload), others)] if x]
        on_card = [c for p in plans for c in p.alternatives if c.rejected and _priced(c) and c.setup.get("expert_residency") == "device"]
        if best.selected.setup.get("expert_residency") == "host" and on_card and "expert_residency" not in constraints.fixed:
            least = min(on_card, key=lambda c: c.device_bytes)
            headroom = " + headroom" if least.bounds.get("device_headroom_bytes", 1) else ""
            said.append(f"experts on the card would save the copies, but the smallest such way needs {least.device_bytes / GiB:.2f} GiB{headroom} of "
                        f"the {best.budget['device'] / GiB:.2f} GiB budget")
        n = len(recipe.reasons)
        return replace(best, reasons=(*best.reasons[:n], *said, *best.reasons[n:]),
                       provenance={**best.provenance, "choice": {"tried": tried, "next": _entry(fits[1]) if len(fits) > 1 else None,
                                                                "reasons": n + len(said), "same_model": _same_model(plans, best, rank)}})

    closest = min(plans, key=_smallest)
    refused = lambda reasons, suggestions: replace(  # noqa: E731
        closest, refusal={**closest.refusal, "reasons": reasons, "suggestions": suggestions},
        provenance={**closest.provenance, "choice": {"tried": tried, "next": None}})
    too_slow = [c for p in plans for c in p.alternatives if c.rejected and all(r.startswith("host-to-device traffic") for r in c.rejected)]
    if too_slow:                                            # it would fit: the user's time per step is what no way reaches
        best = min(too_slow, key=lambda c: c.bounds["s_per_step_lower_bound"])
        return refused([f"no way that fits reaches {constraints.target_s_per_step:g} s a step: {best.rejected[0]}"],
                       [f"--target-s-per-step {_up(best.bounds['s_per_step_lower_bound'])} or more, or leave it out"])
    if _smallest(closest) == NO_PRICE:                      # no setup was priced, so memory is not what stands in the way
        return refused(closest.refusal["reasons"], [])

    # Nothing fits. Say what would, and never cut a row on our own.
    isolated = (data_profile or {}).get("packing_mode") == "isolated"
    own_update = any(g.startswith(("--rows-per-update", "--grad-accum")) for g in recipe.given)

    def fits_at(n, micro_batch=micro_batch, loop=loop):
        """The same command with ``--seq n``: every setting of the user's holds there too, unless it is left out here."""
        rows = recipe.rows_per_update if own_update else max(1, UPDATE_TOKENS // n)
        if rows % (micro_batch or 1):
            return False
        shorter = recipe if n == recipe.seq_len else replace(
            recipe, seq_len=n, rows_per_update=rows, **(dict(steps=1, epochs=None) if isolated else dict(steps=None, epochs=1.0)))
        return any(p.status == "feasible" for p in try_all(shorter, _at_length(data_profile, n), micro_batch, loop))

    fitting = [n for n in ROW_LENGTHS if n < recipe.seq_len and fits_at(n)]
    freer, under = None, ""
    if micro_batch or loop:                                 # what the settings for the split cost, if they are what stands in the way
        typed = " and ".join(x for x in (micro_batch and f"--micro-batch {micro_batch}", loop and f"--loop {loop.replace('_', '-')}") if x)
        longer = [n for n in {*ROW_LENGTHS, recipe.seq_len} if (fitting[-1] if fitting else 0) < n <= recipe.seq_len]
        freer = max((n for n in longer if fits_at(n, None, None)), default=None)
        under = f" with {typed}" if freer else ""
    # only the usual lengths were tried, and a length between them may be priced above a longer one
    why = (f"this machine holds rows of {fitting[-1]:,} tokens{under}, and no longer usual length" if fitting
           else f"no usual row length fits this machine{under}")
    reasons = [f"no way to run an update of {recipe.rows_per_update} row(s) of {recipe.seq_len:,} tokens fits; {len(plans)} were tried, "
               f"the closest: {describe(closest.workload)}, {closest.refusal['reasons'][0]}"]
    suggestions = [s for s in closest.refusal.get("suggestions", ()) if "more device memory" in s or "more host memory" in s]
    longest = (data_profile or {}).get("lengths", {}).get("max", 0)
    if fitting and isolated and longest > fitting[-1]:
        first, *choices = too_long(data_profile, fitting[-1], why, reversed(fitting)).splitlines()
        reasons.insert(0, first)
        suggestions = choices + suggestions
    elif fitting:
        reasons.insert(0, why)
        suggestions.insert(0, f"--seq {fitting[-1]} fits"
                           + (": the text is split at other places, none is lost" if data_profile and not isolated else ""))
    else:
        reasons.insert(0, why)
    if freer:
        suggestions.insert(0, f"leave out {typed}: then rows of {freer:,} tokens fit")
    return refused(reasons, suggestions)


def _same_model(plans, best, rank) -> list:
    """The ways that need no other loaded model than ``best``'s setup, in order of speed, with their prices: what a run may
    change to while it runs (:mod:`.pace`)."""
    same = [(replace(p, selected=c), c) for p in plans for c in (p.selected, *p.alternatives)
            if c is not None and c.backend == best.selected.backend and c.setup == best.selected.setup and _priced(c)]
    return [{"micro_batch": p.workload.micro_batch, "grad_accum": p.workload.grad_accum, "loop": p.workload.loop,
             "device_bytes": c.device_bytes, "fits": c.feasible} for p, c in sorted(same, key=lambda x: rank(x[0]))]


def _at_length(profile, n: int):
    """``profile`` as if packed at ``n`` tokens, for a price. How many rows that makes is not known here, so no smaller last update is priced."""
    if profile is None or profile.get("packing_mode") != "isolated":
        return profile
    return {**profile, "packed": {**profile["packed"], "seq_len": n, "rows": 1 << 30}}


def _priced(c) -> bool:
    """Whether a candidate that does not fit was refused for its size. One the backend cannot run has no price, only overheads."""
    return all(r.startswith(("device ", "host ")) for r in c.rejected)


NO_PRICE = (1 << 62, 0)


def _smallest(p) -> tuple:
    """The least memory any setup of a refused plan needs."""
    return min(((c.device_bytes, c.host_bytes) for c in p.alternatives if _priced(c)), default=NO_PRICE)


def _up(seconds: float) -> str:
    """Two decimals, never below ``seconds``."""
    return f"{math.ceil(seconds * 100) / 100:.2f}"


def _entry(p) -> dict:
    w, s = p.workload, p.selected
    out = {"micro_batch": w.micro_batch, "parts": w.grad_accum, "loop": w.loop, "fits": s is not None}
    if s is not None:
        return {**out, "setup": s.label(), "device_gib": round(s.device_bytes / GiB, 2), "host_gib": round(s.host_bytes / GiB, 2)}
    return {**out, "why": p.refusal["reasons"][0]}

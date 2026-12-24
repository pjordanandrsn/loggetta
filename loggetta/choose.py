"""How to run a settled recipe on this machine: a pure function of the recipe, the model and the hardware.

The recipe (:mod:`.recipe`) says which rows form each update. A machine may run an update's rows all at once or a few at a
time, through the stock loop or layer by layer, with the experts on the card or in host memory. :func:`choose` prices every
such way with the planner, drops those that break a memory margin, and takes the one that evidence ranks fastest. Attention
in 4 bits changes what is learned, so it is taken only when nothing else fits. Prices are estimates; nothing here is
measured on the machine.
"""
from __future__ import annotations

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


def choose(topology, hardware, recipe, constraints: Constraints = Constraints(), *, backends=None, observations=(), data_profile=None,
           checkpoint=None, micro_batch=None, loop=None) -> ExecutionPlan:
    """The plan for ``recipe`` on ``hardware``: feasible with the way that ranks first, or refused with what would fit."""
    from .backends import BACKENDS
    from .model import Refused
    from .planner import plan

    backends = BACKENDS if backends is None else backends
    admitted = [] if isinstance(topology, Refused) else [b for b in backends if b.refusal(topology) is None]

    def offered(parts):                                     # a model nobody takes still gets one plan: the refusal in full
        seen = [w for b in admitted for w in getattr(b, "ways", lambda *a: ["stock"])(topology, parts)]
        return list(dict.fromkeys(seen)) or ["stock"]

    def rank(p):
        s, b = p.selected, next(b for b in backends if b.NAME == p.selected.backend)
        own = getattr(b, "update_rank", lambda setup, w: (*s.rank, w.grad_accum))(s.setup, p.workload)
        if constraints.objective != "speed":
            return (*s.rank, *own)
        return (*getattr(b, "learned_rank", lambda setup: ())(s.setup), *own)

    def try_all(r, profile):
        plans = []
        for w in ways(r, offered, micro_batch=micro_batch if r is recipe else None, loop=loop):
            p = plan(topology, hardware, w, constraints, backends=backends, observations=observations, data_profile=profile,
                     checkpoint=checkpoint, recipe=r)
            plans.append(p)
            if p.status == "refused" and "closest" not in p.refusal:      # the data, the model or the card itself: no way changes that
                return plans
        return plans

    plans = try_all(recipe, data_profile)
    if not plans:
        why = [w for b in admitted for w in [getattr(b, "layer_major_refusal", lambda t: None)(topology)] if w]
        if not any(hasattr(x, "ways") for x in admitted):
            why = ["only experts kept in host memory gain from it, so only a mixture-of-experts model takes it"]
        raise ValueError("--loop layer-major cannot run here: " + (why[0] if why else
                         f"it needs an update in at least two parts, and this one of {recipe.rows_per_update} row(s) runs in one"))
    last = plans[-1]
    if last.status == "refused" and "closest" not in last.refusal:
        return last
    fits = sorted((p for p in plans if p.status == "feasible"), key=rank)
    tried = [_entry(p) for p in plans]
    if fits:
        best = fits[0]
        said = [f"an update's {recipe.rows_per_update} row(s): {describe(best.workload)}; {len(fits)} of {len(plans)} ways to run it fit"]
        if len(fits) > 1:
            other = best.selected.label() != fits[1].selected.label()
            said.append(f"next in line: {describe(fits[1].workload)}" + (f", {fits[1].selected.label()}" if other else ""))
        hint = getattr(next(b for b in backends if b.NAME == best.selected.backend), "faster_if", None)
        if hint and constraints.objective == "speed" and "attn_4bit" not in constraints.fixed:
            others = [(c.setup, p.workload) for p in fits for c in (p.selected, *p.alternatives) if c.feasible]
            said += [x for x in [hint((best.selected.setup, best.workload), others)] if x]
        on_card = [c for p in plans for c in p.alternatives if _priced(c) and c.setup.get("expert_residency") == "device"]
        if best.selected.setup.get("expert_residency") == "host" and on_card and "expert_residency" not in constraints.fixed:
            need = min(c.device_bytes for c in on_card)
            said.append(f"experts on the card would save the copies, but the smallest such way needs {need / GiB:.2f} GiB + headroom of the "
                        f"{best.budget['device'] / GiB:.2f} GiB budget")
        n = len(recipe.reasons)
        return replace(best, reasons=(*best.reasons[:n], *said, *best.reasons[n:]),
                       provenance={**best.provenance, "choice": {"tried": tried, "next": _entry(fits[1]) if len(fits) > 1 else None}})

    # Nothing fits. Say what would, and never cut a row on our own.
    closest = min(plans, key=_smallest)
    lengths = [n for n in ROW_LENGTHS if n < recipe.seq_len]
    fitting = []
    isolated = (data_profile or {}).get("packing_mode") == "isolated"
    own_update = any(g.startswith(("--rows-per-update", "--grad-accum")) for g in recipe.given)
    for n in reversed(lengths):
        shorter = replace(recipe, seq_len=n, rows_per_update=recipe.rows_per_update if own_update else max(1, UPDATE_TOKENS // n),
                          **(dict(steps=1, epochs=None) if isolated else dict(steps=None, epochs=1.0)))
        got = try_all(shorter, _at_length(data_profile, n))
        if any(p.status == "feasible" for p in got):
            fitting = [m for m in lengths if m <= n]
            break
    why = f"this machine holds rows of {fitting[-1]:,} tokens at most" if fitting else "no usual row length fits this machine"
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
    return replace(closest, refusal={**closest.refusal, "reasons": reasons, "suggestions": suggestions},
                   provenance={**closest.provenance, "choice": {"tried": tried, "next": None}})


def _at_length(profile, n: int):
    """``profile`` as if packed at ``n`` tokens, for a price: how many rows that makes does not matter to one update."""
    if profile is None or profile.get("packing_mode") != "isolated":
        return profile
    return {**profile, "packed": {**profile["packed"], "seq_len": n, "rows": 1 << 30}}


def _priced(c) -> bool:
    """Whether a candidate that does not fit was refused for its size. One the backend cannot run has no price, only overheads."""
    return all(r.startswith(("device ", "host ")) for r in c.rejected)


def _smallest(p) -> tuple:
    """The least memory any setup of a refused plan needs."""
    return min(((c.device_bytes, c.host_bytes) for c in p.alternatives if _priced(c)), default=(1 << 62, 0))


def _entry(p) -> dict:
    w, s = p.workload, p.selected
    out = {"micro_batch": w.micro_batch, "parts": w.grad_accum, "loop": w.loop, "fits": s is not None}
    if s is not None:
        return {**out, "setup": s.label(), "device_gib": round(s.device_bytes / GiB, 2), "host_gib": round(s.host_bytes / GiB, 2)}
    return {**out, "why": p.refusal["reasons"][0]}

"""The recipe: everything that decides what a training run learns, settled from the data before any hardware is looked at.

:func:`freeze_recipe` takes no hardware argument, so a recipe cannot depend on the machine. It fixes the rows (their length,
order, packing, loss mask and positions, through the data options and the seed), which rows form each optimizer update, the
passes over the data, the optimizer and the learning rates. What a machine may still choose is how an update is computed: where
the experts live, how the update's whole rows are split into micro-batches, which loop runs them
(:func:`loggetta.backends.experts4bit_train.train_update` weights each part by its trained tokens, so every split has the same
gradient up to rounding). That promise is about the recipe, not about identical weights.

A setting the user gives always wins, and :attr:`Recipe.given` names it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

#: row lengths tried in order: the shortest that cuts no example; past the last, multiples of :data:`ROW_STEP`
ROW_LENGTHS = (512, 1024, 2048, 4096, 8192)
ROW_STEP = 1024
#: rows of running text (concatenated packing): documents run on across rows at any length, so none cuts nothing
TEXT_ROW_LENGTH = 2048
#: tokens behind one optimizer update; a longer row is an update by itself
UPDATE_TOKENS = 8192


class RecipeRefused(ValueError):
    """The data cannot be trained on as it is without cutting it, and nobody asked for that."""


@dataclass(frozen=True)
class Recipe:
    seq_len: int
    rows_per_update: int
    optimizer: str
    learning_rate: float
    lr_schedule: str
    warmup_steps: int | None
    epochs: float | None
    steps: int | None                   # None: the epochs decide
    data: dict
    seed: int = 0                       # the order of the rows, and the adapters' first values
    encoded_sha256: str | None = None   # every example's ids and loss mask, in source order
    given: tuple = ()                   # settings the user gave
    reasons: tuple = ()

    def digest(self) -> str:
        """Two plans with one digest train on the same rows in the same updates at the same rates, on any machine."""
        d = {k: v for k, v in asdict(self).items() if k not in ("given", "reasons")}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    def workload(self, micro_batch: int = 1):
        """This recipe with each update run ``micro_batch`` rows at a time."""
        from .plan import Workload

        if self.rows_per_update % micro_batch:
            raise ValueError(f"{micro_batch} rows at a time do not divide an update of {self.rows_per_update}")
        return Workload(seq_len=self.seq_len, micro_batch=micro_batch, grad_accum=self.rows_per_update // micro_batch,
                        optimizer=self.optimizer, learning_rate=self.learning_rate, lr_schedule=self.lr_schedule,
                        warmup_steps=self.warmup_steps, epochs=self.epochs, data=self.data, seed=self.seed,
                        **({} if self.steps is None else {"steps": self.steps}))


def splits(rows_per_update: int) -> list:
    """The micro-batch sizes that divide an update into equal groups of whole rows, largest first."""
    return [m for m in range(rows_per_update, 0, -1) if rows_per_update % m == 0]


def freeze_recipe(profile: dict, *, context: int | None = None, seq_len: int | None = None,
                  rows_per_update: int | None = None, steps: int | None = None, epochs: float | None = None,
                  optimizer: str = "adamw", learning_rate: float = 2e-4, lr_schedule: str = "cosine",
                  warmup_steps: int | None = None, seed: int = 0, given: tuple = ()) -> Recipe:
    """The recipe for the data of ``profile`` (:func:`loggetta.data.encode_dataset`) on a model that takes ``context`` tokens.

    Whatever is None is chosen, with its reason: the shortest row length that cuts no example, updates of
    :data:`UPDATE_TOKENS`, one pass over the data. Raises :class:`RecipeRefused` when an example is longer than the model takes."""
    longest, why = profile["lengths"]["max"], []
    isolated = profile.get("packing_mode") == "isolated"
    if seq_len is None and not isolated:
        seq_len = min(TEXT_ROW_LENGTH, context or TEXT_ROW_LENGTH, profile["tokens"])
        why.append(f"rows of {seq_len:,} tokens: running text is packed end to end, so documents continue from row to row")
    elif seq_len is None:
        if context is not None and longest > context:
            raise RecipeRefused(too_long(profile, context, f"this model takes {context:,} tokens at most", [context]))
        seq_len = next((n for n in ROW_LENGTHS if n >= longest), -(-longest // ROW_STEP) * ROW_STEP)
        seq_len = min(seq_len, context or seq_len)
        why.append(f"rows of {seq_len:,} tokens: the longest example has {longest:,}, so none is cut")
    if rows_per_update is None:
        rows_per_update = max(1, UPDATE_TOKENS // seq_len)
        why.append(f"{rows_per_update} row(s) an update: {rows_per_update * seq_len:,} tokens")
    if steps is None and epochs is None:
        epochs = 1.0
        why.append("one pass over the data")
    if given:
        why.append("given by you, not chosen: " + ", ".join(given))
    return Recipe(seq_len=seq_len, rows_per_update=rows_per_update, optimizer=optimizer, learning_rate=learning_rate,
                  lr_schedule=lr_schedule, warmup_steps=warmup_steps, epochs=None if epochs is None else float(epochs),
                  steps=steps, data=profile["options"], seed=seed, encoded_sha256=profile.get("encoded_sha256"), given=tuple(given),
                  reasons=tuple(why))


def too_long(profile: dict, limit: int, why: str, offers) -> str:
    """Why rows of the data do not fit ``limit`` tokens, first line first: which rows, then what each shorter length in
    ``offers`` would cut, with the option to type. Nothing is cut unless the user types one."""
    rows, tokens = profile["rows"], profile["loss_tokens"]
    over = [(row, n) for row, n in profile.get("longest", ()) if n > limit]
    count = _cut(profile, limit)
    named = ", ".join(f"row {row} ({n:,} tokens)" for row, n in over)
    more = count["examples"] - len(over) if count else 0
    lines = [f"{(count or {}).get('examples', len(over)):,} of {rows:,} examples are longer than {limit:,} tokens: "
             f"{named}{f' and {more:,} more' if more > 0 else ''}; {why}"]
    for n in offers:
        c = _cut(profile, n)
        if c:
            lines.append(f"--seq {n} cuts {c['examples']:,} example(s) and leaves out {c['loss_tokens']:,} of {tokens:,} "
                         f"trained tokens ({c['loss_tokens'] / max(1, tokens):.1%})")
    lines.append("or take those rows out of the data")
    return "\n".join(lines)


def _cut(profile: dict, n: int) -> dict | None:
    return next((c for c in profile.get("cuts", ()) if c["seq_len"] == n), None)

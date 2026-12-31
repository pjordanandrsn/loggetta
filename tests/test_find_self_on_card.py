"""In a container the driver may list this process under the number it has on the host. Many do. Before 0.8.0, training
worked, the adapter was saved, and the run ended UNMEASURED with exit code 4. The process is found by a block it takes and gives back."""
import contextlib
import os
import sys
import time
import types

import pytest

from loggetta import measure
from loggetta.measure import BLOCK, DriverMemorySampler

ME, MIB = str(os.getpid()), 1 << 20


class Card:
    """What the driver lists, before, while and after the block is held."""

    def __init__(self, monkeypatch, before, during=None, after=None, block=None, initialized=True):
        self.now, self.during, self.after, self.taken = before, during, after, 0
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(
            is_initialized=lambda: initialized, current_device=lambda: 0)))
        monkeypatch.setattr(measure.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        monkeypatch.setattr(measure.subprocess, "run", lambda *a, **k: types.SimpleNamespace(
            stdout="".join(f"{p}, {mib}\n" for p, mib in self.now)))
        monkeypatch.setattr(measure, "driver_block", block or self.block)

    @contextlib.contextmanager
    def block(self, device):
        self.taken, before = self.taken + 1, self.now
        self.now = self.during if self.during is not None else before
        yield
        self.now = self.after if self.after is not None else before


def sampled(**k):
    with DriverMemorySampler(interval=0.01) as s:
        time.sleep(0.05)
    return s


def test_a_process_listed_under_its_own_number_takes_no_block(monkeypatch):
    card = Card(monkeypatch, [("77", 900), (ME, 300)])
    s = sampled()
    assert (card.taken, s.found_by_block, s.peak) == (0, False, 300 * MIB) and s.unmeasured_reason() is None


def test_a_process_listed_under_the_hosts_number_is_found(monkeypatch):
    card = Card(monkeypatch, [("77", 900), ("2960789", 104)], during=[("77", 900), ("2960789", 298)])
    s = sampled()
    assert (card.taken, s.found_by_block, s.peak) == (1, True, 104 * MIB), "the block itself is never in the peak"
    assert s.unmeasured_reason() is None


@pytest.mark.parametrize("before, during, after", [
    ([("77", 900)], [("77", 900)], None),                                              # we are not listed at all
    ([("77", 900)], [("77", 900), ("88", 194)], None),                                 # a program that began just then
    ([("77", 900)], [("77", 1100)], None),                                             # grew by something else
    ([("77", 900)], [("77", 1094)], [("77", 1094)]),                                   # grew by as much, and kept it
    ([("77", 900), ("78", 10)], [("77", 1094), ("78", 204)], None),                    # two that moved alike
    ([("77", 900)], [("77", 1094)], []),                                               # gone afterwards
    ([("77", "[N/A]")], None, None),                                                   # numbers, but no memory
    ([], None, None),                                                                  # WSL2: nothing is listed
])
def test_nothing_is_taken_for_ours_when_it_is_not_certain(monkeypatch, before, during, after):
    Card(monkeypatch, before, during, after)
    s = sampled()
    assert (s.found_by_block, s.samples, s.peak) == (False, 0, 0)
    assert s.unmeasured_reason().startswith(f"nvidia-smi answered {s.reads} time(s) but never listed")


@pytest.mark.parametrize("error", [OSError("libcuda.so.1: cannot open shared object file"), AttributeError("cuMemAlloc_v2"),
                                   measure.subprocess.TimeoutExpired("nvidia-smi", 10)])
def test_a_driver_that_gives_no_block_never_stops_the_run(monkeypatch, error):
    def refuse(device):
        raise error

    Card(monkeypatch, [("77", 900)], block=refuse)
    s = sampled()
    assert not s.found_by_block and s.samples == 0


def test_one_lost_answer_does_not_leave_the_run_unmeasured(monkeypatch):
    card = Card(monkeypatch, [("2960789", 104)], during=[("2960789", 298)])
    asked = []

    @contextlib.contextmanager
    def busy_once(device):
        asked.append(device)
        if len(asked) == 1:
            raise OSError("cuMemAlloc_v2 ended with 2")
        with card.block(device):
            yield

    monkeypatch.setattr(measure, "driver_block", busy_once)
    s = sampled()
    assert (len(asked), s.found_by_block, s.peak) == (2, True, 104 * MIB)


@pytest.mark.parametrize("initialized", [False, None])
def test_no_card_is_touched_before_the_program_uses_one(monkeypatch, initialized):
    card = Card(monkeypatch, [("77", 900)], initialized=initialized)
    if initialized is None:
        monkeypatch.delitem(sys.modules, "torch")
    assert not sampled().found_by_block and card.taken == 0


class Driver:
    """libcuda as far as :func:`measure.driver_block` calls it."""

    def __init__(self, fails=None):
        self.said, self.fails = [], fails

    def __getattr__(self, name):
        if not name.startswith("cu"):
            raise AttributeError(name)
        return lambda *a: self.said.append(name) or (2 if name == self.fails else 0)


ALL = ["cuDeviceGet", "cuDevicePrimaryCtxRetain", "cuCtxPushCurrent_v2", "cuMemAlloc_v2", "cuMemFree_v2", "cuCtxPopCurrent_v2",
       "cuDevicePrimaryCtxRelease_v2"]


def test_the_block_and_the_context_are_given_back(monkeypatch):
    driver = Driver()
    monkeypatch.setattr(measure.ctypes, "CDLL", lambda name: driver)
    with pytest.raises(KeyError):
        with measure.driver_block(0):
            assert driver.said == ALL[:4]
            raise KeyError
    assert driver.said == ALL


@pytest.mark.parametrize("fails, undone", [("cuDeviceGet", []), ("cuDevicePrimaryCtxRetain", []), ("cuCtxPushCurrent_v2", ALL[-1:]),
                                           ("cuMemAlloc_v2", ALL[-2:])])
def test_a_refusal_undoes_what_was_done_before_it(monkeypatch, fails, undone):
    driver = Driver(fails)
    monkeypatch.setattr(measure.ctypes, "CDLL", lambda name: driver)
    with pytest.raises(OSError, match=f"{fails} ended with 2"):
        with measure.driver_block(0):
            pytest.fail("the body ran without a block")
    assert driver.said == ALL[:ALL.index(fails) + 1] + undone


def test_the_block_is_an_odd_size():
    assert BLOCK == 194 * MIB

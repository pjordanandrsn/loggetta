#!/usr/bin/env python3
"""After publishing: does the version on the index install in a clean environment, and does its first plan come out right?

    python scripts/check_published.py 0.8.0
    python scripts/check_published.py 0.8.0 --find-links wheels/       # a rehearsal with wheels that are not on the index yet

No GPU is needed: the plan is made for a described machine with a 12 GB card, and its choice is compared with the one in
docs/CHOICES.md. It downloads the package, its dependencies, and Qwen3-30B-A3B's config and tokenizer; no weights.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import venv
from pathlib import Path

MODEL, REVISION = "Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
CHOICES = Path(__file__).resolve().parent.parent / "docs" / "CHOICES.md"
GIB = 1 << 30


def machine(card: int, host: int) -> dict:
    """A described machine, in the form ``loggetta inspect --json`` saves: 4% of the card and 15% of the host already taken."""
    def fact(value, source="reported"):
        return {"value": value, "source": source, "note": ""}

    gpu = {"index": 0, "vendor": "nvidia", "name": f"a described {card} GB card", "compute_capability": fact([8, 6]),
           "memory_total": fact(card * GIB), "memory_free": fact(int(card * 0.96 * GIB)), "driver": fact("580.65.06"),
           "pcie_gen_max": fact(4), "pcie_width_max": fact(16), "pcie_gen_current": fact(4), "pcie_width_current": fact(16),
           "arch": None, "uuid_hash": None}
    return {"gpus": [gpu], "platform": "Linux x86_64", "notes": [], "torch": None,
            "host": {"cpu_model": fact("a described cpu"), "cpus": fact(8), "memory_total": fact(host * GIB),
                     "memory_available": fact(int(host * 0.85 * GIB)), "memory_limit": fact(host * GIB),
                     "c_compiler": fact(None, "unknown")}}


def rows(n: int = 3000) -> str:
    return "".join(json.dumps({"messages": [{"role": "user", "content": f"Say {i} in words."},
                                            {"role": "assistant", "content": "word " * (20 + i % 40)}]}) + "\n" for i in range(n))


def on_file(card: int, host: int, page: str | None = None) -> str:
    """The choice docs/CHOICES.md gives this machine for rows of 512 tokens."""
    for line in (CHOICES.read_text() if page is None else page).splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == str(card) and str(host) in re.split(r",\s*", cells[1]):
            return cells[2]
    raise SystemExit(f"docs/CHOICES.md has no row for a {card} GB card with {host} GB of host memory")


def in_words(plan: dict) -> str:
    """What the plan chose, in that table's words."""
    setup, work = plan["selected"]["setup"], plan["workload"]
    words = ["in one go" if work["grad_accum"] == 1 else f"{work['grad_accum']} parts"]
    if work.get("loop") == "layer_major":                       # a plan file names the loop only when it is not the usual one
        words.append("layer by layer")
    words.append("experts on the card" if setup["expert_residency"] == "device" else "experts in host memory")
    if setup["attn_4bit"]:
        words.append("4-bit attention")
    return ", ".join(words)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("version")
    p.add_argument("--wait", type=int, default=15, help="minutes the index may take to show the version (default 15)")
    p.add_argument("--find-links", metavar="DIR", help="wheels to use beside the index, to rehearse before publishing")
    a = p.parse_args(argv)
    beside = ["--find-links", str(Path(a.find_links).resolve())] if a.find_links else []
    done = []

    def step(name, cmd, cwd, env):
        t = time.monotonic()
        r = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        done.append((name, r.returncode, time.monotonic() - t))
        return r

    def end(problem=""):
        print("\n| step | result | seconds |\n| :--- | :--- | ---: |")
        for name, rc, s in done:
            print(f"| {name} | {'ok' if rc == 0 else f'exit {rc}'} | {s:.0f} |")
        print(f"\n**{'FAILED: ' + problem if problem else 'This version installs, and its first plan is the one on file.'}**")
        return 1 if problem else 0

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # nothing of this checkout, of the user's site or of pip's cache may help the install along
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PIP_"))}
        env.update(PYTHONNOUSERSITE="1", PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
        venv.create(d / "env", with_pip=True)
        python, loggetta = (str(d / "env" / "bin" / x) for x in ("python", "loggetta"))
        until = time.monotonic() + 60 * a.wait
        while True:
            r = step("install from the index", [python, "-m", "pip", "install", "-q", *beside, f"loggetta=={a.version}"], d, env)
            if r.returncode == 0 or "No matching distribution" not in r.stdout or time.monotonic() > until:
                break
            done.pop()                                          # the index has not caught up yet
            time.sleep(30)
        if r.returncode:
            return end("the install:\n" + r.stdout[-1500:])
        r = step("dependencies agree", [python, "-m", "pip", "check"], d, env)
        if r.returncode:
            return end("the dependencies:\n" + r.stdout[-1500:])
        r = step("version", [python, "-c", "import loggetta; print(loggetta.__version__, loggetta.__file__)"], d, env)
        if r.returncode or not r.stdout.startswith(a.version + " ") or "site-packages" not in r.stdout:
            return end(f"expected {a.version} from the environment, got: {r.stdout.strip()[-300:]}")
        r = step("inspect", [loggetta, "inspect"], d, env)
        if r.returncode:
            return end("inspect:\n" + r.stdout[-1500:])
        (d / "rows.jsonl").write_text(rows())
        (d / "machine.json").write_text(json.dumps(machine(12, 64)))
        r = step("plan for a 12 GB card", [loggetta, "plan", MODEL, "--revision", REVISION, "--dataset", "rows.jsonl",
                                           "--hardware", "machine.json", "--out", "plan.json"], d, env)
        if r.returncode:
            return end("the plan:\n" + r.stdout[-3000:])
        chosen, expected = in_words(json.loads((d / "plan.json").read_text())), on_file(12, 64)
        print(f"chosen for a 12 GB card: {chosen}")
        return end("" if chosen == expected else f"docs/CHOICES.md says: {expected}")


if __name__ == "__main__":
    sys.exit(main())

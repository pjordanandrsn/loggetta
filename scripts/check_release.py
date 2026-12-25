#!/usr/bin/env python3
"""Before publishing: are these the files to publish, and is their code the code that was tested?

    python scripts/check_release.py files/ --tag v0.8.0 [--out dist/]

``files/`` holds what hangs on the draft release, and nothing else: the wheel, the source archive, and the wheel that was tested, its name
beginning with ``tested-``. The publishing job runs this command on them and uploads exactly the first two (``--out`` copies them there). Run it
yourself before you publish the draft: ``gh release download v0.8.0 --dir files``.

Refused: a changelog whose newest section is not this version with a real date, a note left in ``changelog.d``, a figure still to be measured,
times that are not the same on the three pages, a version that is not the same everywhere, runtime versions other than the changelog's **Needs**
line, any difference from the tested wheel other than the text of its page on the index, a tested wheel other than the one docs/TIMES.md names,
and any file of the source archive that is neither this commit's nor written by the build. Standard library and git; it publishes nothing.

``--built`` compares a fresh build of this commit with it and asks nothing else: CI does that at every push.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from email import message_from_string
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLANK, TESTED = re.compile(r"to(?:\s|&nbsp;|[-_])+measure|\btbd\b", re.I), "tested-"
RUNTIME = ("experts4bit-qlora", "grouped-nf4-gemm")
#: the pages with the times, and what the first column of their table is called; the times are in the column that ends in TIME
PAGES, TIME = {"README.md": "Your card", "PYPI.md": "Your card", "docs/TIMES.md": "Card"}, "start to saved adapter"
#: what the build writes into a source archive by itself
EGG, SETUP_CFG = "loggetta.egg-info/", b"[egg_info]\ntag_build = \ntag_date = 0\n\n"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(wheel) -> tuple:
    """A wheel's files by digest, what its metadata makes an installer do, and its metadata with the page."""
    with zipfile.ZipFile(wheel) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise SystemExit(f"REFUSED: {Path(wheel).name} holds {', '.join(twice)} more than once")
        info = next(n for n in names if n.endswith(".dist-info/METADATA")).rsplit("/", 1)[0]
        meta = message_from_string(z.read(f"{info}/METADATA").decode())
        # RECORD repeats the digests, METADATA is compared field by field, and WHEEL names the build tool too
        files = {n: digest(z.read(n)) for n in names if n not in (f"{info}/RECORD", f"{info}/METADATA", f"{info}/WHEEL")}
        fields = sorted(meta.items()) + [x for x in z.read(f"{info}/WHEEL").decode().splitlines() if not x.startswith("Generator:")]
    return files, fields, meta


def archive(sdist, folder: str) -> tuple:
    """A source archive's files by their names under its one folder, and the entries that no archive of ours has: a path outside that folder,
    a name that comes twice, a link."""
    files, strange = {}, []
    with tarfile.open(sdist) as t:
        for m in t.getmembers():
            top, _, name = m.name.partition("/")
            outside = top != folder or (m.name != folder and {"", ".", ".."} & set(name.split("/")))
            if outside or name in files or not (m.isfile() or m.isdir()):
                strange.append(m.name)
            elif m.isfile():
                files[name] = t.extractfile(m).read()
    return files, strange


def required(text: str) -> set:
    """The requirements in a requires.txt, each with the extra it belongs to."""
    out, extra = set(), None
    for line in filter(None, text.split("\n")):
        if line.startswith("["):
            extra = line.strip("[]")
        else:
            out.add((line, extra))
    return out


def generated(source: dict, files: dict, meta) -> dict:
    """The files of a source archive that the build writes, each with whether it says what it must."""
    text = {n: data.decode(errors="replace") for n, data in source.items() if n.startswith(EGG) or n == "PKG-INFO"}
    page = message_from_string(text.get("PKG-INFO", ""))
    asked = {re.fullmatch(r"(.+?)(?:; extra == \"(.+)\")?", x).groups() for x in meta.get_all("Requires-Dist") or []}
    return {"PKG-INFO": sorted(page.items()) == sorted(meta.items()) and page.get_payload() == meta.get_payload(),
            "setup.cfg": source.get("setup.cfg") == SETUP_CFG,
            f"{EGG}PKG-INFO": text.get(f"{EGG}PKG-INFO") == text.get("PKG-INFO"),
            f"{EGG}SOURCES.txt": set(text.get(f"{EGG}SOURCES.txt", "").split("\n")) - {""} <= source.keys(),
            f"{EGG}dependency_links.txt": not text.get(f"{EGG}dependency_links.txt", "").strip(),
            f"{EGG}requires.txt": required(text.get(f"{EGG}requires.txt", "")) == asked,
            **{f"{EGG}{x}": {digest(source.get(f"{EGG}{x}", b""))} == {d for n, d in files.items() if n.endswith(f".dist-info/{x}")}
               for x in ("entry_points.txt", "top_level.txt")}}


def newest(changelog: str) -> tuple:
    """``(heading, text)`` of the changelog's first section."""
    parts = re.split(r"^## (.+)$", changelog, maxsplit=2, flags=re.M)
    return (parts[1].strip(), parts[2]) if len(parts) > 1 else ("", "")


def dated(heading: str, version: str) -> bool:
    found = re.fullmatch(rf"{re.escape(version)} — (\d{{4}}-\d\d-\d\d)", heading)
    try:
        return bool(found and datetime.date.fromisoformat(found[1]))
    except ValueError:
        return False


def floors(meta) -> dict:
    """The lowest runtime versions an installer accepts; the requirement as written where it is not a plain ``>=``."""
    out = {}
    for line in meta.get_all("Requires-Dist") or []:
        name, rest = re.match(r"([\w.-]+)\s*(?:\[[^\]]*\])?\s*(.*)", line).groups()
        if name in RUNTIME:
            plain = re.fullmatch(r">=\s*([\d.]+)", rest)
            out[name] = plain[1] if plain else rest or "any"
    return out


def committed(root: Path) -> dict:
    """The files of the commit that is checked out, by digest. One that was changed since stops the check: nothing could be compared with it."""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout  # noqa: E731
    if changed := git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"REFUSED: this checkout has changes that are not committed:\n{changed}")
    return {n: digest((root / n).read_bytes()) for n in git("ls-files", "-z").split("\0") if n}


def table(page: str, first: str) -> dict:
    """The page's table whose first column is called ``first``: for each row its first cell, then the others by their headings. Nothing for a
    first cell that comes twice: nobody could say which row counts."""
    out, head = {}, None
    for line in page.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else None
        if head and not cells:
            break
        if head and set(cells[0]) - set(":- "):
            out[cells[0]] = {} if cells[0] in out else dict(zip(head[1:], cells[1:]))
        elif cells and cells[0] == first:
            head = cells
    return out


def times(page: str, first: str) -> dict:
    return {card: next((v for k, v in row.items() if k.lower().endswith(TIME)), None) for card, row in table(page, first).items()}


def built_from(root: Path, files: dict, meta, sdist) -> list:
    """What is in the wheel or in the source archive and does not come from the commit that is checked out, and what of it is missing there."""
    own, package = committed(root), {n: d for n, d in files.items() if ".dist-info/" not in n}
    here = {n: d for n, d in own.items() if n.startswith("loggetta/")}
    out = [f"{n} in the wheel is not the one at this commit" for n in sorted(package.keys() | here.keys()) if package.get(n) != here.get(n)]
    source, strange = archive(sdist, f"loggetta-{meta['Version']}")
    out += [f"{n} has no place in the source archive" for n in strange]
    out += [f"{n} is missing from the source archive" for n in sorted({*here, "LICENSE", "PYPI.md", "pyproject.toml", "PKG-INFO"} - source.keys())]
    written = generated(source, files, meta)
    return out + [f"{n} in the source archive is not {'what the build writes' if n in written else 'the one at this commit'}" for n, data in sorted(source.items())
                  if not (written[n] if n in written else own.get(n) == digest(data))]


def texts(root: Path = ROOT) -> dict:
    """Every page that a reader of the release may open, by name."""
    return {f.relative_to(root).as_posix(): f.read_text() for f in (*root.glob("*.md"), *(root / "docs").rglob("*.md"))}


def blanks(pages: dict) -> list:
    return [f"{name} still says {found[0]!r}" for name, page in sorted(pages.items()) if (found := BLANK.search(page))]


def problems(wheel, sdist, tested, tag: str, root: Path = ROOT) -> list:
    files, fields, meta = read(wheel)
    version, out = meta["Version"], []
    if tag != f"v{version}":
        out.append(f"the tag is {tag}, the wheel {version}")

    heading, section = newest((root / "CHANGELOG.md").read_text())
    if not dated(heading, version):
        out.append(f"the newest section of CHANGELOG.md is '{heading}', not {version} with its date")
    left = [f.name for f in sorted((root / "changelog.d").glob("*"))] if (root / "changelog.d").is_dir() else []
    if left:
        out.append(f"changelog.d still holds {', '.join(left)}")
    for name, where in (("pyproject.toml", r'^version = "(.+)"$'), ("loggetta/__init__.py", r'^__version__ = "(.+)"$')):
        found = re.search(where, (root / name).read_text(), re.M)
        if not found or found[1] != version:
            out.append(f"{name} says {found[1] if found else 'no version'}, the wheel {version}")
    said = re.search(r"^\*\*Needs\*\* (.+)$", section, re.M)
    said = dict(re.findall(r"([a-z][\w-]+) (\d+(?:\.\d+)+)", said[1])) if said else {}
    if set(said) != set(RUNTIME) or said != floors(meta):
        out.append(f"the changelog's Needs line says {said or 'nothing'}, the wheel asks for {floors(meta)}")

    pages = texts(root)
    said = {name: times(pages[name], first) for name, first in PAGES.items()}
    if not all(said["README.md"].values()) or any(t != said["README.md"] for t in said.values()) or not said["README.md"]:
        out.append(f"the times are not the same on the three pages: {said}")
    if digest(Path(tested).read_bytes()) not in pages["docs/TIMES.md"]:
        out.append(f"docs/TIMES.md does not name the tested wheel by its sha256, {digest(Path(tested).read_bytes())}")
    pages["the wheel's page"] = meta.get_payload()
    out += blanks(pages)
    if pages["the wheel's page"].strip() != pages["PYPI.md"].strip():
        out.append("the wheel's page is not PYPI.md: build it again")

    was, had, _ = read(tested)
    out += [f"{n} is not as it was tested" for n in sorted(files.keys() | was.keys()) if files.get(n) != was.get(n)]
    if fields != had:
        out.append(f"the metadata changed since the test: {[x for x in fields if x not in had] + [x for x in had if x not in fields]}")
    return out + built_from(root, files, meta, sdist)


def chosen(folder: Path, tag: str) -> tuple:
    """The wheel, the source archive and the tested wheel. Any other content of the folder is an error."""
    v = tag.removeprefix("v")
    wheel, sdist = f"loggetta-{v}-py3-none-any.whl", f"loggetta-{v}.tar.gz"
    expected, there = {wheel, sdist, TESTED + wheel}, {f.name for f in folder.iterdir()} if folder.is_dir() else set()
    if there != expected:
        raise SystemExit("\n".join([f"REFUSED: {n} is missing" for n in sorted(expected - there)]
                                   + [f"REFUSED: {n} does not belong here" for n in sorted(there - expected)]))
    return folder / wheel, folder / sdist, folder / (TESTED + wheel)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", type=Path, help="the folder with the release's three files")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--tag", help="the release's tag, such as v0.8.0")
    what.add_argument("--built", action="store_true", help="the folder holds a fresh build of this commit, a wheel and a source archive: compare them with it")
    p.add_argument("--out", type=Path, metavar="DIR", help="a new folder for the two files to upload")
    a = p.parse_args(argv)
    if a.built:
        (wheel,), (sdist,) = a.files.glob("*.whl"), a.files.glob("*.tar.gz")
        files, _, meta = read(wheel)
        three, found = (wheel, sdist), built_from(ROOT, files, meta, sdist)
    else:
        three = chosen(a.files, a.tag)
        found = problems(*three, a.tag)
    for x in found:
        print(f"REFUSED: {x}")
    if found:
        return 1
    for role, f in zip(("built",) * 2 if a.built else ("to publish", "to publish", "tested"), three):
        print(f"{role}: {f.name}, sha256 {digest(f.read_bytes())}")
    if a.out:
        a.out.mkdir()
        for f in three[:2]:
            shutil.copy(f, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

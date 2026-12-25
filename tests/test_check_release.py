"""scripts/check_release.py refuses what must not be published, and only that; and the publishing job uploads what it let through."""
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_release", ROOT / "scripts" / "check_release.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
INFO, EGG = "loggetta-0.8.0.dist-info", "loggetta.egg-info"
PAGE = "# Loggetta\n\n| Your card | What it picks | 1,750 short examples, start to saved adapter |\n| :--- | :--- | ---: |\n| 12 GB | 4 parts | 90 min |\n"
TIMES = "| Card | Host memory | Start to saved adapter | Peak |\n| :--- | ---: | ---: | ---: |\n| 12 GB | 32 GB | 90 min | 11 GB |\n\nTested: sha256 `{}`\n"
SCRIPTS = "[console_scripts]\nloggetta = loggetta.cli:main\n"
NEEDS = "**Needs** experts4bit-qlora 0.61.0 and grouped-nf4-gemm 0.54.0 or later."
WHEEL, SDIST = "loggetta-0.8.0-py3-none-any.whl", "loggetta-0.8.0.tar.gz"


def meta(version="0.8.0", page=PAGE, e4b=">=0.61.0", gnf4=">=0.54.0"):
    return (f"Metadata-Version: 2.4\nName: loggetta\nVersion: {version}\nRequires-Dist: experts4bit-qlora[fast,train]{e4b}\n"
            f"Requires-Dist: grouped-nf4-gemm{gnf4}\nRequires-Dist: datasets\nProvides-Extra: test\nRequires-Dist: pytest>=7; extra == \"test\"\n\n{page}")


PACKAGE = {"loggetta/__init__.py": '__version__ = "0.8.0"\n', "loggetta/plan.py": "x = 1\n"}


class Release:
    """A finished commit in ``root`` and the release's three files in ``root/files``; each part can be spoiled."""

    def __init__(self, root):
        self.root, self.files = root, root / "files"
        self.files.mkdir()
        (root / "docs").mkdir()
        self.git("init", "-q")
        self.wheel(C.TESTED + WHEEL, {f"{INFO}/METADATA": meta(page="12 GB: TO MEASURE\n")}, package=PACKAGE)
        self.names_the_tested_one()
        for name, text in {"CHANGELOG.md": f"# Changelog\n\n## 0.8.0 — 2027-01-02\n\n{NEEDS}\n\n## 0.7.0 — 2026-10-24\n", "README.md": PAGE,
                           "PYPI.md": PAGE, "pyproject.toml": 'name = "loggetta"\nversion = "0.8.0"\n', "LICENSE": "MIT\n", **PACKAGE}.items():
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_text(text)
        self.commit()
        self.wheel(WHEEL)
        self.sdist()

    def git(self, *a):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", *a], check=True)

    def commit(self):
        self.git("add", "-A", "--", ".", ":!files", ":!files.kept")
        self.git("commit", "-q", "--allow-empty", "-m", "x")

    def names_the_tested_one(self):
        (self.root / "docs" / "TIMES.md").write_text(TIMES.format(C.digest((self.files / (C.TESTED + WHEEL)).read_bytes())))

    def edit(self, name, old, new):
        text = (self.root / name).read_text()
        assert old in text
        (self.root / name).write_text(text.replace(old, new, 1))
        self.commit()

    def package(self):
        return {f"loggetta/{f.name}": f.read_text() for f in (self.root / "loggetta").glob("*.py")}

    def wheel(self, name, changed=None, package=None):
        files = {**(package or self.package()), f"{INFO}/METADATA": meta(), f"{INFO}/RECORD": name, **(changed or {})}
        files = {f"{INFO}/WHEEL": f"Wheel-Version: 1.0\nGenerator: {name}\nTag: py3-none-any\n",
                 f"{INFO}/entry_points.txt": SCRIPTS, f"{INFO}/top_level.txt": "loggetta\n", **files}
        with zipfile.ZipFile(self.files / name, "w") as z:
            for n, text in files.items():
                if text is not None:
                    z.writestr(n, text)

    def sdist(self, changed=None, more=(), info=None):
        """What the build writes, and these changes; ``more``: entries by their whole name, a None for a link."""
        info = info or meta()
        folder = f"loggetta-{re.search('^Version: (.+)$', info, re.M)[1]}"
        own = {n: (self.root / n).read_text() for n in ("pyproject.toml", "LICENSE", "PYPI.md", "README.md")}
        asked = [x.split(": ")[1] for x in info.splitlines() if x.startswith("Requires-Dist") and ";" not in x]
        files = {**self.package(), **own, "PKG-INFO": info, "setup.cfg": "[egg_info]\ntag_build = \ntag_date = 0\n\n", f"{EGG}/PKG-INFO": info,
                 f"{EGG}/entry_points.txt": SCRIPTS, f"{EGG}/top_level.txt": "loggetta\n", f"{EGG}/dependency_links.txt": "\n",
                 f"{EGG}/requires.txt": "\n".join([*asked, "", "[test]", "pytest>=7", ""]), f"{EGG}/SOURCES.txt": "PYPI.md\nloggetta/plan.py\n", **(changed or {})}
        with tarfile.open(self.files / SDIST, "w:gz") as t:
            top = tarfile.TarInfo(folder)
            top.type = tarfile.DIRTYPE
            t.addfile(top)
            for n, text in [(f"{folder}/{n}", text) for n, text in files.items() if text is not None] + list(more):
                m = tarfile.TarInfo(n)
                if text is None:
                    m.type, m.linkname = tarfile.SYMTYPE, "/etc/passwd"
                m.size = len((text or "").encode())
                t.addfile(m, io.BytesIO((text or "").encode()))

    def problems(self, tag="v0.8.0"):
        return C.problems(self.files / WHEEL, self.files / SDIST, self.files / (C.TESTED + WHEEL), tag, self.root)


@pytest.fixture
def release(tmp_path):
    return Release(tmp_path)


def test_only_the_page_may_change_after_the_test(release):
    assert release.problems() == []


@pytest.mark.parametrize("files,said", [
    ({"loggetta/plan.py": "x = 2\n"}, "loggetta/plan.py is not as it was tested"),
    ({"loggetta/plan.py": None}, "loggetta/plan.py is not as it was tested"),
    ({"loggetta/more.py": ""}, "loggetta/more.py is not as it was tested"),
    ({f"{INFO}/entry_points.txt": "[console_scripts]\nloggetta = other:main\n"}, "entry_points.txt is not as it was tested"),
    ({f"{INFO}/WHEEL": "Wheel-Version: 1.0\nGenerator: new\nTag: cp312-none-any\n"}, "the metadata changed"),
    ({f"{INFO}/METADATA": meta() .replace("Requires-Dist: datasets", "Requires-Dist: datasets>=4")}, "the metadata changed"),
])
def test_a_difference_from_the_tested_wheel_is_refused(release, files, said):
    release.wheel(WHEEL, files)
    assert any(said in x for x in release.problems())


def unreleased(r):
    r.edit("CHANGELOG.md", "## 0.8.0", "## Unreleased\n\n- one thing more\n\n## 0.8.0")


def forgotten(r, version="0.8.0", floors=False, e4b=">=0.49.0"):
    """The last commit was not made: the wheel, the tested one and the checkout agree with each other."""
    old = meta(version, e4b=e4b) if floors else meta(version)
    for name, where in (("pyproject.toml", 'version = "'), ("loggetta/__init__.py", '__version__ = "')):
        r.edit(name, f"{where}0.8.0", f"{where}{version}")
    r.wheel(C.TESTED + WHEEL, {f"{INFO}/METADATA": old})
    r.names_the_tested_one()
    r.commit()
    r.wheel(WHEEL, {f"{INFO}/METADATA": old})
    r.sdist(info=old)


def a_later_wheel_as_the_tested_one(r):
    shutil.copy(r.files / WHEEL, r.files / (C.TESTED + WHEEL))


def times_moved(r, page, new="80 min"):
    r.edit(page, "90 min", new)
    r.wheel(WHEEL, {f"{INFO}/METADATA": meta(page=(r.root / "PYPI.md").read_text())})
    r.sdist(info=meta(page=(r.root / "PYPI.md").read_text()))


@pytest.mark.parametrize("spoil,said", [
    (lambda r: ((r.root / "changelog.d").mkdir(), (r.root / "changelog.d" / "one-more.md").write_text("### One more")), ["changelog.d still holds one-more.md"]),
    (unreleased, ["the newest section of CHANGELOG.md is 'Unreleased'", "Needs line says nothing"]),
    (lambda r: r.edit("CHANGELOG.md", "2027-01-02", "2026-99-99"), ["the newest section of CHANGELOG.md is '0.8.0 — 2026-99-99'"]),
    (lambda r: r.edit("CHANGELOG.md", " — 2027-01-02", " (not released yet)"), ["is '0.8.0 (not released yet)', not 0.8.0 with its date"]),
    (lambda r: r.edit("CHANGELOG.md", "0.8.0 — ", "0.8.1 — "), ["is '0.8.1 — 2027-01-02', not 0.8.0"]),
    (lambda r: forgotten(r, "0.7.0", floors=True), ["the tag is v0.8.0, the wheel 0.7.0", "not 0.7.0 with its date", "Needs line"]),
    (lambda r: forgotten(r, floors=True), ["Needs line says {'experts4bit-qlora': '0.61.0', 'grouped-nf4-gemm': '0.54.0'}, the wheel asks for "
                                           "{'experts4bit-qlora': '0.49.0', 'grouped-nf4-gemm': '0.54.0'}"]),
    (lambda r: forgotten(r, floors=True, e4b=""), ["'experts4bit-qlora': 'any'"]),
    (lambda r: forgotten(r, floors=True, e4b="<1,>=0.61.0"), ["'experts4bit-qlora': '<1,>=0.61.0'"]),
    (lambda r: r.edit("CHANGELOG.md", NEEDS, ""), ["Needs line says nothing"]),
    (lambda r: r.edit("pyproject.toml", "0.8.0", "0.7.0"), ["pyproject.toml says 0.7.0", "pyproject.toml in the source archive is not the one at this commit"]),
    (lambda r: r.edit("loggetta/__init__.py", "0.8.0", "0.7.0"), ["loggetta/__init__.py says 0.7.0", "in the wheel is not the one at this commit", "in the source archive"]),
    # one file more in both wheels, beside the package
    (lambda r: ([r.wheel(n, {"startup.pth": "import os"}) for n in (WHEEL, C.TESTED + WHEEL)], r.names_the_tested_one(), r.commit()),
     ["startup.pth in the wheel is not the one at this commit"]),
    (lambda r: r.edit("PYPI.md", "# Loggetta", "# Logs"), ["the wheel's page is not PYPI.md", "PYPI.md in the source archive"]),
    (lambda r: r.edit("loggetta/plan.py", "1", "2"), ["loggetta/plan.py in the wheel is not the one at this commit", "loggetta/plan.py in the source archive"]),
    # blank figures, in any case and across a line's end
    (lambda r: r.edit("README.md", "# Loggetta", "# Loggetta: to measure"), ["README.md still says 'to measure'", "README.md in the source archive"]),
    (lambda r: r.edit("docs/TIMES.md", "Tested", "Records: To\n  Measure\n\nTested"), ["docs/TIMES.md still says 'To\\n  Measure'"]),
    (lambda r: r.edit("docs/TIMES.md", "Tested", "Records: TO&nbsp;MEASURE\n\nTested"), ["docs/TIMES.md still says 'TO&nbsp;MEASURE'"]),
    (lambda r: r.edit("docs/TIMES.md", "Tested", "Records: to-measure\n\nTested"), ["docs/TIMES.md still says 'to-measure'"]),
    (lambda r: r.edit("CHANGELOG.md", "## 0.7.0", "12 GB: TBD\n\n## 0.7.0"), ["CHANGELOG.md still says 'TBD'"]),
    # the same times on the three pages, and all of them
    (lambda r: times_moved(r, "docs/TIMES.md"), ["the times are not the same on the three pages"]),
    (lambda r: times_moved(r, "PYPI.md"), ["the times are not the same on the three pages"]),
    (lambda r: times_moved(r, "README.md"), ["the times are not the same on the three pages"]),
    (lambda r: times_moved(r, "docs/TIMES.md", "90 min | |\n| 16 GB | 32 GB | 70 min"), ["the times are not the same on the three pages"]),
    (lambda r: r.edit("docs/TIMES.md", "| 12 GB | 32 GB | 90 min", "| 12 GB | 32 GB | 70 min | 11 GB |\n| 12 GB | 32 GB | 90 min"), ["the times are not the same"]),
    (lambda r: [times_moved(r, page, "90 min |\n| 12 GB | 4 parts | 90 min") for page in ("README.md", "PYPI.md")], ["the times are not the same"]),
    (lambda r: [times_moved(r, page, "") for page in C.PAGES], ["the times are not the same on the three pages"]),
    # the tested wheel is the one that the page with the times names
    (a_later_wheel_as_the_tested_one, ["docs/TIMES.md does not name the tested wheel by its sha256"]),
    # the source archive: this commit's files, what the build writes, and nothing else
    (lambda r: r.sdist({"loggetta/plan.py": "x = 2\n"}), ["loggetta/plan.py in the source archive is not the one at this commit"]),
    (lambda r: r.sdist({"loggetta/plan.py": None, f"{EGG}/SOURCES.txt": ""}), ["loggetta/plan.py is missing from the source archive"]),
    (lambda r: r.sdist({"pyproject.toml": "x"}), ["pyproject.toml in the source archive"]),
    (lambda r: r.sdist({"PYPI.md": PAGE + "more\n"}), ["PYPI.md in the source archive is not the one at this commit"]),
    (lambda r: r.sdist({"README.md": PAGE + "more\n"}), ["README.md in the source archive is not the one at this commit"]),
    (lambda r: r.sdist({"setup.py": "import os\n"}), ["setup.py in the source archive is not the one at this commit"]),
    (lambda r: r.sdist({"loggetta/more.py": ""}), ["loggetta/more.py in the source archive is not the one at this commit"]),
    (lambda r: r.sdist({"setup.cfg": "[options]\nsetup_requires = other\n"}), ["setup.cfg in the source archive is not what the build writes"]),
    (lambda r: r.sdist({"PKG-INFO": meta(e4b=">=0.49.0"), f"{EGG}/PKG-INFO": meta(e4b=">=0.49.0")}), ["PKG-INFO in the source archive is not what the build writes"]),
    (lambda r: r.sdist({f"{EGG}/PKG-INFO": meta(e4b=">=0.49.0")}), [f"{EGG}/PKG-INFO in the source archive"]),
    (lambda r: r.sdist({f"{EGG}/entry_points.txt": "[console_scripts]\nloggetta = other:main\n"}), [f"{EGG}/entry_points.txt in the source archive"]),
    (lambda r: r.sdist({f"{EGG}/top_level.txt": "other\n"}), [f"{EGG}/top_level.txt in the source archive"]),
    (lambda r: r.sdist({f"{EGG}/requires.txt": "other\n"}), [f"{EGG}/requires.txt in the source archive"]),
    (lambda r: r.sdist({f"{EGG}/requires.txt": "experts4bit-qlora[fast,train]>=0.61.0\ngrouped-nf4-gemm>=0.54.0\ndatasets\npytest>=7\n"}),
     [f"{EGG}/requires.txt in the source archive"]),
    (lambda r: r.sdist({f"{EGG}/dependency_links.txt": "https://example.org/x\n"}), [f"{EGG}/dependency_links.txt in the source archive"]),
    (lambda r: r.sdist({f"{EGG}/SOURCES.txt": "other.py\n"}), [f"{EGG}/SOURCES.txt in the source archive"]),
    (lambda r: r.sdist({f"{EGG}/more.txt": ""}), [f"{EGG}/more.txt in the source archive is not the one at this commit"]),
    (lambda r: r.sdist(more=[("outside.py", "x")]), ["outside.py has no place in the source archive"]),
    (lambda r: r.sdist(more=[("/abs.py", "x")]), ["/abs.py has no place in the source archive"]),
    (lambda r: r.sdist(more=[("loggetta-0.8.0/../up.py", "x")]), ["loggetta-0.8.0/../up.py has no place in the source archive"]),
    (lambda r: r.sdist(more=[("loggetta-0.8.0/PYPI.md", PAGE)]), ["loggetta-0.8.0/PYPI.md has no place in the source archive"]),
    (lambda r: r.sdist(more=[("loggetta-0.8.0/link", None)]), ["loggetta-0.8.0/link has no place in the source archive"]),
], ids=lambda x: x[0][:60] if isinstance(x, list) else "")
def test_an_unfinished_release_is_refused(release, spoil, said):
    spoil(release)
    found = release.problems()
    assert [s for s in said if not any(s in x for x in found)] == [] and len(found) == len(said), found


@pytest.mark.parametrize("name", [WHEEL, C.TESTED + WHEEL])
def test_a_wheel_with_a_name_twice_is_refused(release, name):
    with zipfile.ZipFile(release.files / name, "a") as z, pytest.warns(UserWarning, match="Duplicate name"):
        z.writestr("loggetta/plan.py", "x = 1\n")
    with pytest.raises(SystemExit, match=f"REFUSED: {re.escape(name)} holds loggetta/plan.py more than once"):
        release.problems()


def test_a_checkout_with_changes_is_no_measure(release):
    """What is compared is the commit, not what lies in the folder: a file that is in no commit counts for nothing, a changed one stops the check."""
    (release.root / "setup.py").write_text("import os\n")
    release.sdist({"setup.py": "import os\n"})
    assert release.problems() == ["setup.py in the source archive is not the one at this commit"]
    release.sdist()
    (release.root / "loggetta" / "plan.py").write_text("x = 3\n")
    with pytest.raises(SystemExit, match="changes that are not committed(.|\n)*loggetta/plan.py"):
        release.problems()


def test_another_tag_is_refused(release):
    assert release.problems("v0.8.1") == ["the tag is v0.8.1, the wheel 0.8.0"]


def test_this_repository_is_read_by_the_same_rules():
    """The patterns fit the files they are for: the newest section names the runtimes, and older ones are dated."""
    changelog = (ROOT / "CHANGELOG.md").read_text()
    heading, section = C.newest(changelog)
    assert re.match(r"\d+\.\d+\.\d+ ", heading) and set(re.findall(r"([a-z][\w-]+) \d", re.search(r"^\*\*Needs\*\* .*", section, re.M)[0])) == set(C.RUNTIME)
    older = C.newest(changelog.split(f"## {heading}")[1])[0]
    assert C.dated(older, older.split()[0]) and not C.dated("2.0.0 — 2026-02-30", "2.0.0")
    asked = "".join(f"Requires-Dist: {x}\n" for x in re.findall(r'^  "([^"]+)",$', (ROOT / "pyproject.toml").read_text(), re.M))
    assert set(C.floors(C.message_from_string(asked + "\n"))) == set(C.RUNTIME) and "any" not in C.floors(C.message_from_string(asked + "\n")).values()
    pages = {name: C.times((ROOT / name).read_text(), first) for name, first in C.PAGES.items()}
    assert set(map(tuple, pages.values())) == {("12 GB", "16 GB", "24 GB", "32 GB")} and all(all(t.values()) for t in pages.values()), pages
    assert "sha256" in (ROOT / "docs" / "TIMES.md").read_text()


# ---- the publishing job, all but the upload ---------------------------------------------------------------------------------------------


def job(name="pypi-reserve.yml") -> dict:
    return pytest.importorskip("yaml").safe_load((ROOT / ".github" / "workflows" / name).read_text())


def test_nothing_but_a_published_release_uploads_and_nothing_is_built():
    w = job()
    started, first, last = w[True], w["jobs"]["check"], w["jobs"]["publish"]                # YAML reads "on" as true
    steps = last["steps"]
    assert started == {"release": {"types": ["published"]}} and last["needs"] == "check"
    assert not any(re.search(r"\bbuild\b(?!s)|pip wheel|setup\.py", s.get("run", "")) for s in first["steps"] + steps)
    upload = [i for i, s in enumerate(steps) if "gh-action-pypi-publish" in s.get("uses", "")]
    assert re.search(r"gh-action-pypi-publish@[0-9a-f]{40}$", steps[-1]["uses"])             # a commit, not a branch that moves
    assert upload == [len(steps) - 1] and steps[-1]["with"] == {"packages-dir": "dist/"} and "check_release.py" in steps[-2]["run"]
    assert not any("continue-on-error" in s or "if" in s for s in first["steps"] + steps)
    # packages from the index run only where there is no right to publish
    assert w["permissions"] == {"contents": "read"} and "permissions" not in first and last["permissions"]["id-token"] == "write"
    assert "pip install" in str(first["steps"]) and not re.search(r"\bpip\b|npm|curl", str(steps))
    # the check from outside waits for the upload, and has no start of its own on a release
    after = w["jobs"]["after"]
    assert after["needs"] == "publish" and after["uses"] == "./.github/workflows/after-publishing.yml"
    assert set(job("after-publishing.yml")[True]) == {"workflow_call", "workflow_dispatch"}


def run_job(release, tmp_path, between=lambda kept: None):
    """The own commands of the two jobs, all but the installs and the upload, each job in its own copy of the checkout, with a ``gh`` that hands
    out the release's files. ``between`` may change those after the first job. ``(exit code, output, the second job's checkout)``."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "gh").write_text(f'#!/bin/sh\n[ "$*" = "release download v0.8.0 --dir files" ] && cp -r {release.files}.kept files\n')
    (bin_ / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    shutil.copy(bin_ / "python", bin_ / "python3")
    for f in bin_.iterdir():
        f.chmod(0o755)
    kept = release.files.rename(f"{release.files}.kept")
    (release.root / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "check_release.py", release.root / "scripts")
    release.commit()
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "TAG": "v0.8.0", "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"), "GITHUB_OUTPUT": str(tmp_path / "output")}
    assert job()["jobs"]["check"]["outputs"] == {"sums": "${{ steps.files.outputs.sums }}"}
    for name in ("check", "publish"):
        steps = [s for s in job()["jobs"][name]["steps"] if "run" in s][:2]
        assert "gh release download" in steps[0]["run"] and "check_release.py" in steps[1]["run"]
        here = tmp_path / name
        shutil.copytree(release.root, here, ignore=shutil.ignore_patterns("*.kept"))
        for s in steps:
            r = subprocess.run(["bash", "-e", "-c", s["run"]], cwd=here, env=env, text=True, capture_output=True)
            if r.returncode:
                return r.returncode, r.stdout + r.stderr, tmp_path / "publish"
        if name == "check":
            assert steps[1]["id"] == "files"
            env["SUMS"] = (tmp_path / "output").read_text().removeprefix("sums<<END\n").removesuffix("\nEND\n")
            assert len(env["SUMS"].splitlines()) == 2
            between(kept)
    return r.returncode, r.stdout + r.stderr, here


def test_the_job_uploads_exactly_the_two_files_that_were_checked(tmp_path_factory):
    release = Release(tmp_path_factory.mktemp("checkout"))
    code, said, here = run_job(release, tmp_path_factory.mktemp("job"))
    assert code == 0, said
    kept = Path(f"{release.files}.kept")
    assert {f.name: f.read_bytes() for f in (here / "dist").iterdir()} == {n: (kept / n).read_bytes() for n in (WHEEL, SDIST)}


def test_files_exchanged_after_the_check_are_not_uploaded(tmp_path_factory):
    """Both sets are good ones: the same release packed again has other bytes."""
    release = Release(tmp_path_factory.mktemp("checkout"))
    packed_again = Release(tmp_path_factory.mktemp("again"))
    packed_again.wheel(WHEEL, {f"{INFO}/RECORD": "packed again"})
    assert packed_again.problems() == []
    code, said, _ = run_job(release, tmp_path_factory.mktemp("job"), lambda kept: shutil.copy(packed_again.files / WHEEL, kept))
    assert code == 1 and "REFUSED: other files than the checked ones" in said, said


@pytest.mark.parametrize("spoil,said", [
    (lambda r: (r.files / (C.TESTED + WHEEL)).unlink(), f"tested-{WHEEL} is missing"),
    (lambda r: (r.files / WHEEL).unlink(), f"REFUSED: {WHEEL} is missing"),
    (lambda r: (r.files / SDIST).unlink(), f"{SDIST} is missing"),
    (lambda r: (r.files / "loggetta-0.8.0-cp312-none-any.whl").write_text(""), "loggetta-0.8.0-cp312-none-any.whl does not belong here"),
    (lambda r: r.wheel(WHEEL, {"loggetta/plan.py": "x = 2\n"}), "loggetta/plan.py is not as it was tested"),
], ids=["no tested wheel", "no wheel", "no source archive", "one file more", "another code"])
def test_the_job_stops_before_the_upload(tmp_path_factory, spoil, said):
    release = Release(tmp_path_factory.mktemp("checkout"))
    spoil(release)
    code, output, here = run_job(release, tmp_path_factory.mktemp("job"))
    assert code != 0 and said in output and not here.exists()

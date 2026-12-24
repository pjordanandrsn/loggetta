"""Hardware inventory: what this machine offers, and how each number is known.

Every value is a :class:`Fact` carrying its source:

* ``reported`` -- the driver or the kernel said so (``nvidia-smi``, ``/proc``, cgroup files);
* ``measured`` -- this package timed or allocated something to get it;
* ``inferred`` -- derived from other facts or a stated default (it says from what);
* ``user`` -- the caller supplied it, and it overrides discovery.

Nothing here imports torch: an inventory must be cheap enough to take before deciding whether to load anything.
What the installed torch says about CUDA is asked in a child process (:func:`probe_torch`), so this process neither
imports torch nor initialises CUDA. Discovery that fails yields ``None`` with a note, never a guess. Multiple GPUs are
a list from the start; no code below assumes there is exactly one.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

GiB = 1 << 30

#: the per-install key that turns a GPU's UUID into the card id plans and receipts record (:func:`uuid_hash`). Created on
#: first use, owner-only, and never written into any plan, receipt or log. The directory is named after this package's
#: own directory, so a rename moves it with the package.
KEY_FILE = Path.home() / ".local" / "state" / Path(__file__).resolve().parent.name / "gpu-id.key"
UUID_HASH_PREFIX = "hmac-sha256:"


KEY_BYTES = 32
#: how long a reader waits for a key another process is still placing: KEY_READ_TRIES reads, KEY_READ_WAIT_S apart
KEY_READ_TRIES, KEY_READ_WAIT_S = 50, 0.02


def _read_key(path: Path) -> bytes:
    """An existing key, owner-only: a wider mode is narrowed to 0600 (the key is this user's). Only a key of exactly
    :data:`KEY_BYTES` bytes is ever used. The name only ever holds a whole key (:func:`install_key` links it into place
    after writing it), so a short read is retried briefly and then refused, never used."""
    for attempt in range(KEY_READ_TRIES):
        if os.stat(path).st_mode & 0o077:
            os.chmod(path, 0o600)
        key = path.read_bytes()
        if len(key) == KEY_BYTES:
            return key
        if attempt + 1 < KEY_READ_TRIES:
            time.sleep(KEY_READ_WAIT_S)
    raise RuntimeError(f"the card-id key file holds {len(key)} bytes, not {KEY_BYTES}: move it aside and a new one is "
                       f"made (plans made with the old key will then ask to be made again)")


def install_key(path: Path | None = None) -> bytes:
    """This install's key (:data:`KEY_BYTES` random bytes from :mod:`secrets`), created owner-only (0600) in an
    owner-only directory (0700) the first time it is asked for. Never printed, logged or written into a plan or receipt.

    A first use writes the key to a private temporary file, flushes it to disk, and then hard-links it to the key's
    name. ``os.link`` refuses an existing name, so when several processes start at once exactly one whole key wins and
    every other process reads that one: the name never holds a partial key, and no key is ever replaced (``rename``
    would replace it, which is why it is not used). A filesystem without hard links fails closed."""
    path = Path(path or KEY_FILE)
    if path.exists():
        return _read_key(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    key = secrets.token_bytes(KEY_BYTES)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:             # another process placed its key first: use theirs, so both hash alike
            return _read_key(path)
        except OSError as e:
            raise RuntimeError(f"cannot place the card-id key at {path.name}: this filesystem refused a hard link "
                               f"({e.strerror or e}), and the key is never put in place any other way") from e
        return key
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def uuid_hash(uuid: str | None, key: bytes | None = None) -> str | None:
    """The card id a plan or receipt records in place of the GPU's UUID: a truncated HMAC-SHA256 of the UUID under this
    install's key. Stable for one card on one install, so a plan still recognizes the card it was made for; not
    reversible without the key, and not comparable across installs, so a shared receipt does not name the card."""
    if not uuid:
        return None
    k = key if key is not None else install_key()
    return UUID_HASH_PREFIX + hmac.new(k, str(uuid).encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def gpu_identity(gpu) -> str | None:
    """The card id to record or compare for ``gpu``: the one it was loaded with, else its UUID's hash."""
    return getattr(gpu, "uuid_hash", None) or uuid_hash(getattr(gpu, "uuid", None))


@dataclass(frozen=True)
class Fact:
    value: object
    source: str            # "reported" | "measured" | "inferred" | "user"
    note: str = ""

    def __bool__(self):
        return self.value is not None


def _fact(value, source, note=""):
    return Fact(value, source if value is not None else "unknown", note)


@dataclass(frozen=True)
class GPU:
    index: int
    vendor: str
    name: str
    uuid: str | None
    compute_capability: Fact
    memory_total: Fact
    #: free right now, as the driver reports it -- other processes' allocations already subtracted
    memory_free: Fact
    driver: Fact
    pcie_gen_max: Fact
    pcie_width_max: Fact
    pcie_gen_current: Fact
    pcie_width_current: Fact
    #: the GPU architecture where the vendor names one that is not a compute capability (AMD: ``gfx942``). An AMD GPU's
    #: ``compute_capability`` stays unknown on purpose: ROCm's capability tuple is a gfx number (gfx942 reports
    #: ``(9, 4)``), and every gate that reads it is written for sm numbers.
    arch: str | None = None
    #: the card id (:func:`uuid_hash`) of a GPU loaded from a saved profile, which keeps no UUID; None when probed here
    uuid_hash: str | None = None


@dataclass(frozen=True)
class Host:
    cpu_model: Fact
    #: CPUs this process may use: a cgroup quota beats the visible core count
    cpus: Fact
    memory_total: Fact
    #: what THIS process tree can still allocate: the cgroup limit minus usage with reclaimable page cache added back,
    #: else MemAvailable. ``free``/psutil report the host, which a container cannot have.
    memory_available: Fact
    memory_limit: Fact
    #: the C compiler Triton would use, checked the way Triton uses it (a shared object built against Python.h): its
    #: name when that works, None with the reason when it does not. Triton compiles a helper at startup, and the training
    #: and serving kernels are Triton kernels. "unknown" (not probed: no NVIDIA GPU, or a profile saved before this
    #: field) never refuses.
    c_compiler: Fact = field(default_factory=lambda: Fact(None, "unknown", "not probed"))


@dataclass(frozen=True)
class TorchCuda:
    """What the installed torch reports about CUDA, as torch itself answered in a child process. A torch wheel is
    built for one CUDA version, and a driver older than that version leaves ``torch.cuda.is_available()`` False even
    though ``nvidia-smi`` lists the GPU."""
    #: ``torch.__version__``; None when torch is not installed
    version: str | None
    #: ``torch.version.cuda``: the CUDA version this build targets; None for a CPU-only build or when it was not asked
    cuda: str | None
    #: ``torch.cuda.is_available()``; None when it could not be asked (the note says why)
    available: bool | None
    device_count: int | None
    #: torch's own warning when CUDA is unavailable (e.g. "The NVIDIA driver on your system is too old"), or why torch
    #: could not be asked
    note: str = ""
    #: ``CUDA_VISIBLE_DEVICES`` as the asked torch saw it (None: unset); "" or a bad index hides every GPU from torch
    visible_devices: str | None = None


@dataclass(frozen=True)
class HardwareProfile:
    gpus: tuple
    host: Host
    platform: str
    notes: tuple = ()
    #: the installed torch's CUDA facts (:func:`probe_torch`), asked only when an NVIDIA GPU is discovered; None when
    #: not asked, and in profiles saved before this field existed
    torch: TorchCuda | None = None

    def gpu(self, index: int = 0) -> GPU | None:
        for g in self.gpus:
            if g.index == index:
                return g
        return None

    def to_dict(self) -> dict:
        """The profile as ``inspect --json`` saves it. Each GPU carries its card id (``uuid_hash``), never its UUID."""
        d = asdict(self)
        for g, gpu in zip(d["gpus"], self.gpus):
            g.pop("uuid", None)
            g["uuid_hash"] = gpu_identity(gpu)
        return d

    @classmethod
    def from_dict(cls, d: dict, *, origin: str | None = None) -> "HardwareProfile":
        """Rebuild a profile saved with :meth:`to_dict` (``inspect --json``), e.g. to plan for another machine.
        ``origin`` is recorded in ``notes`` so a plan says it was made for hardware it did not probe itself."""
        def fact(x):
            v = x["value"]
            return Fact(tuple(v) if isinstance(v, list) else v, x["source"], x.get("note", ""))

        gpus = tuple(GPU(**{"uuid": None,          # a profile saved with a card id keeps no UUID; an older one keeps it
                            **{k: (fact(v) if isinstance(v, dict) and "source" in v else v) for k, v in g.items()}})
                     for g in d["gpus"])
        host = Host(**{k: fact(v) for k, v in d["host"].items()})
        notes = tuple(d.get("notes", ())) + ((f"profile loaded from {origin}, not probed by this process",)
                                             if origin else ())
        t = d.get("torch")
        return cls(gpus=gpus, host=host, platform=d["platform"], notes=notes, torch=TorchCuda(**t) if t else None)


# ---------------------------------------------------------------------------------------------------------------- GPU

_SMI_FIELDS = ("index", "uuid", "name", "compute_cap", "memory.total", "memory.free", "driver_version",
               "pcie.link.gen.max", "pcie.link.width.max", "pcie.link.gen.current", "pcie.link.width.current")


def _num(s):
    s = s.strip()
    if s in ("", "[N/A]", "N/A", "[Not Supported]"):
        return None
    try:
        return float(s) if "." in s else int(s)
    except ValueError:
        return None


def parse_nvidia_smi(csv_text: str) -> list:
    """Parse ``nvidia-smi --query-gpu=<_SMI_FIELDS> --format=csv,noheader,nounits`` output into :class:`GPU` rows."""
    gpus = []
    for line in csv_text.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) != len(_SMI_FIELDS):
            continue
        row = dict(zip(_SMI_FIELDS, cols))
        cc = row["compute_cap"]
        cap = tuple(int(x) for x in cc.split(".")) if cc and cc[0].isdigit() else None
        mib = lambda k: (_num(row[k]) * (1 << 20)) if _num(row[k]) is not None else None  # noqa: E731
        pcie_note = "the current link can train down at idle; read it under load before trusting it"
        gpus.append(GPU(
            index=int(row["index"]), vendor="nvidia", name=row["name"], uuid=row["uuid"] or None,
            compute_capability=_fact(cap, "reported", "nvidia-smi compute_cap"),
            memory_total=_fact(mib("memory.total"), "reported", "nvidia-smi"),
            memory_free=_fact(mib("memory.free"), "reported", "nvidia-smi, at probe time"),
            driver=_fact(row["driver_version"] or None, "reported"),
            pcie_gen_max=_fact(_num(row["pcie.link.gen.max"]), "reported"),
            pcie_width_max=_fact(_num(row["pcie.link.width.max"]), "reported"),
            pcie_gen_current=_fact(_num(row["pcie.link.gen.current"]), "reported", pcie_note),
            pcie_width_current=_fact(_num(row["pcie.link.width.current"]), "reported", pcie_note),
        ))
    return gpus


def _probe_gpus(notes: list) -> tuple:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        notes.append("no nvidia-smi on PATH: no NVIDIA GPU discovered")
        return _probe_amd_gpus(notes)
    try:
        out = subprocess.run([smi, f"--query-gpu={','.join(_SMI_FIELDS)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (subprocess.SubprocessError, OSError) as e:
        notes.append(f"nvidia-smi failed: {e}")
        return ()
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = parse_nvidia_smi(out)
    if vis is not None:
        notes.append(f"CUDA_VISIBLE_DEVICES={vis!r}: indices here are nvidia-smi's, not the process's")
    return tuple(gpus)


def _amd_gpu(index, name, arch, total, used, uuid, driver, source) -> GPU:
    unknown = _fact(None, "unknown")
    return GPU(index=int(index), vendor="amd", name=name or "AMD GPU", uuid=uuid or None,
               compute_capability=_fact(None, "unknown", "AMD: ROCm's capability tuple is a gfx number, not an sm "
                                                         "number, so it is not recorded as one"),
               memory_total=_fact(total, "reported", source),
               memory_free=_fact(total - used if total is not None and used is not None else None, "reported",
                                 f"{source}, at probe time"),
               driver=_fact(driver or None, "reported"), pcie_gen_max=unknown, pcie_width_max=unknown,
               pcie_gen_current=unknown, pcie_width_current=unknown, arch=arch or None)


def parse_amdsmi(devices: list) -> list:
    """:class:`GPU` rows from amdsmi's per-device answers: ``[{"asic": amdsmi_get_gpu_asic_info(h), "vram":
    amdsmi_get_gpu_vram_usage(h) (MiB), "uuid": ..., "driver": amdsmi_get_gpu_driver_info(h)}]``, any of them may be
    missing or empty."""
    gpus = []
    for i, d in enumerate(devices):
        asic, vram, drv = d.get("asic") or {}, d.get("vram") or {}, d.get("driver") or {}
        mib = lambda k: int(vram[k]) * (1 << 20) if isinstance(vram.get(k), (int, float)) else None  # noqa: E731
        arch = asic.get("target_graphics_version")
        gpus.append(_amd_gpu(i, asic.get("market_name"), str(arch) if arch else None, mib("vram_total"),
                             mib("vram_used"), d.get("uuid"), drv.get("driver_version"), "amdsmi"))
    return gpus


def parse_rocm_smi(json_text: str) -> list:
    """:class:`GPU` rows from ``rocm-smi --showproductname --showmeminfo vram --showuniqueid --showdriverversion
    --json``. Its keys differ between ROCm releases, so each value is looked up by a case-insensitive fragment."""
    import json

    try:
        data = json.loads(json_text)
    except ValueError:
        return []
    gpus = []
    for key in sorted((k for k in data if str(k).lower().startswith("card")),
                      key=lambda k: int("".join(c for c in k if c.isdigit()) or 0)):
        row = {str(k).lower(): v for k, v in data[key].items()}

        def get(*frags):
            return next((v for k, v in row.items() if all(f in k for f in frags)), None)

        num = lambda v: int(v) if str(v).strip().isdigit() else None  # noqa: E731
        index = int("".join(c for c in key if c.isdigit()) or 0)
        gpus.append(_amd_gpu(index, get("card series") or get("market name") or get("card sku"), get("gfx version"),
                             num(get("vram total memory")), num(get("vram total used")), get("unique id"),
                             data.get("system", {}).get("Driver version"), "rocm-smi"))
    return gpus


def _probe_amd_gpus(notes: list) -> tuple:
    """AMD GPUs through amdsmi's Python API, else ``rocm-smi --json``. They are recorded so a plan can refuse them in
    words, not planned on: no AMD card has run the suites."""
    try:
        import amdsmi
    except Exception:
        amdsmi = None
    if amdsmi is not None:
        try:
            amdsmi.amdsmi_init()
            try:
                devices = []
                for h in amdsmi.amdsmi_get_processor_handles():
                    d = {}
                    for k, call in (("asic", "amdsmi_get_gpu_asic_info"), ("vram", "amdsmi_get_gpu_vram_usage"),
                                    ("uuid", "amdsmi_get_gpu_device_uuid"), ("driver", "amdsmi_get_gpu_driver_info")):
                        try:
                            d[k] = getattr(amdsmi, call)(h)
                        except Exception:
                            d[k] = None
                    devices.append(d)
            finally:
                amdsmi.amdsmi_shut_down()
            if devices:
                notes.append("AMD GPU(s) discovered through amdsmi")
                return tuple(parse_amdsmi(devices))
        except Exception as e:
            notes.append(f"amdsmi failed: {e}")
    smi = shutil.which("rocm-smi")
    if smi is not None:
        try:
            out = subprocess.run([smi, "--showproductname", "--showmeminfo", "vram", "--showuniqueid",
                                  "--showdriverversion", "--json"], capture_output=True, text=True, timeout=20,
                                 check=True).stdout
            gpus = parse_rocm_smi(out)
            if gpus:
                notes.append("AMD GPU(s) discovered through rocm-smi")
                return tuple(gpus)
        except (subprocess.SubprocessError, OSError) as e:
            notes.append(f"rocm-smi failed: {e}")
    if os.path.exists("/dev/kfd"):
        notes.append("/dev/kfd exists (an AMD ROCm device) but neither amdsmi nor rocm-smi described it")
        return (_amd_gpu(0, "AMD GPU (ROCm /dev/kfd)", None, None, None, None, None, "/dev/kfd"),)
    notes.append("no AMD GPU discovered (amdsmi, rocm-smi, /dev/kfd)")
    return ()


# -------------------------------------------------------------------------------------------------------------- torch

#: Run by ``sys.executable`` in a child process: torch's own CUDA answer, with any warning it gives while answering.
_TORCH_PROBE = """\
import json, warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import torch
    ok = bool(torch.cuda.is_available())
    n = torch.cuda.device_count() if ok else 0
print(json.dumps({"version": torch.__version__, "cuda": torch.version.cuda, "available": ok, "device_count": n,
                  "warnings": [str(w.message) for w in caught]}))
"""

#: The oldest Linux driver each CUDA major version runs on (minor-version compatibility: 13.x needs 580, 12.x 525,
#: 11.x 450). A torch wheel built for CUDA 13.0 therefore needs driver 580 or later.
MIN_DRIVER_FOR_CUDA = {13: 580, 12: 525, 11: 450}


#: The PyTorch CUDA builds a first install chooses between, in order of preference (the newest torch first): (index
#: tag, CUDA version, the oldest driver it runs on). Each must publish a torch the backend stack accepts (grouped-nf4-gemm requires torch 2.8 or later).
#: Read from download.pytorch.org on 2026-10-22: torch 2.14.1 for cu130 and cu126, 2.13.0 for cu129; the newest cu118
#: torch is 2.7.1, below that floor. The driver minimum is CUDA's (minor-version compatibility: 13.x needs 580, 12.x
#: 525). ``first_run.sh`` asks the installed torch about the GPU afterwards, so a stale row fails loudly, never silently.
TORCH_BUILDS = (("cu130", (13, 0), 580), ("cu126", (12, 6), 525), ("cu129", (12, 9), 525))
#: GPUs from compute capability 10.0 (Blackwell: sm_100, sm_120) have kernels only in builds for CUDA 12.8 or later
#: (the CUDA toolkit added those architectures in 12.8), and need a driver from the 570 series or later.
BLACKWELL_CC, BLACKWELL_MIN_CUDA, BLACKWELL_MIN_DRIVER = (10, 0), (12, 8), 570
TORCH_INDEX_URL = "https://download.pytorch.org/whl/{tag}"


def torch_build_for_driver(driver, compute_capability=None) -> tuple:
    """``(tag, reason)``: the first PyTorch CUDA build in :data:`TORCH_BUILDS` that this NVIDIA driver runs and that
    carries kernels for this GPU's architecture, or ``(None, reason)`` naming why none fits. Read before torch is
    installed, so it uses only what ``nvidia-smi`` reports (the driver version and the compute capability)."""
    have = _driver_major(driver)
    if have is None:
        return None, f"the NVIDIA driver version could not be read ({driver!r})"
    cc = tuple(compute_capability) if compute_capability else None
    blackwell = cc is not None and cc >= BLACKWELL_CC
    if blackwell and have < BLACKWELL_MIN_DRIVER:
        return None, (f"compute capability {cc[0]}.{cc[1]} (Blackwell) needs driver {BLACKWELL_MIN_DRIVER} or later; "
                      f"this one is {have}: update the NVIDIA driver")
    for tag, cuda, need in TORCH_BUILDS:
        if blackwell and cuda < BLACKWELL_MIN_CUDA:
            continue
        if have >= need:
            why = f"driver {have} runs CUDA {cuda[0]}.{cuda[1]} builds (needs {need} or later)"
            if blackwell:
                why += (f"; compute capability {cc[0]}.{cc[1]} needs a build for CUDA "
                        f"{BLACKWELL_MIN_CUDA[0]}.{BLACKWELL_MIN_CUDA[1]} or later")
            return tag, why
    oldest = min(need for _, _, need in TORCH_BUILDS)
    return None, (f"driver {have} is older than every supported torch build needs: the oldest needs driver {oldest} "
                  f"or later; update the NVIDIA driver")


def parse_torch_probe(text: str, version: str | None = None) -> TorchCuda:
    """The child's last line as :class:`TorchCuda`; ``version`` (from package metadata) stands in when it is unreadable."""
    for line in reversed((text or "").strip().splitlines()):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and "available" in d:
            warned = [" ".join(w.split()) for w in d.get("warnings") or () if w]
            note = ""
            if warned and not d["available"]:
                # the warning that names a cause the refusal knows (Error 804) wins over the first one, and the kept
                # 400 characters start just before it, so a long warning cannot cut it off
                hit = next(((w, m) for w in warned for m in [_COMPAT_REFUSED.search(w)] if m), None)
                note = hit[0][max(0, hit[1].start() - 200):][:400] if hit else warned[0][:400]
            return TorchCuda(version=d.get("version"), cuda=d.get("cuda"), available=bool(d["available"]),
                             device_count=d.get("device_count"), note=note)
    return TorchCuda(version=version, cuda=None, available=None, device_count=None,
                     note="torch's CUDA answer could not be read")


def probe_torch(timeout: float = 180) -> TorchCuda:
    """Ask the installed torch, in a child process, which CUDA it was built for and whether it can use a GPU here."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("torch")
    except PackageNotFoundError:
        return TorchCuda(version=None, cuda=None, available=None, device_count=None, note="torch is not installed")
    try:
        r = subprocess.run([sys.executable, "-c", _TORCH_PROBE], capture_output=True, text=True, timeout=timeout,
                           check=False)
    except (subprocess.SubprocessError, OSError) as e:
        return TorchCuda(version=installed, cuda=None, available=None, device_count=None,
                         note=f"asking torch about CUDA failed: {e}")
    t = parse_torch_probe(r.stdout, installed)
    if t.available is None and getattr(r, "returncode", 0):
        err = " ".join((r.stderr or "").strip().splitlines()[-1:])[:400]
        t = replace(t, note=f"importing torch failed (exit {r.returncode}): {err}")
    return replace(t, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))       # the child inherits this process's


def _driver_major(driver) -> int | None:
    head = str(driver or "").split(".")[0]
    return int(head) if head.isdigit() else None


#: torch's note when the process loaded the CUDA forward-compatibility library on a GPU that does not support it
_COMPAT_REFUSED = re.compile(r"Error 804\b|forward compatibility was attempted on non supported HW", re.IGNORECASE)


def torch_cuda_problem(t: TorchCuda | None, gpu: GPU | None):
    """``(reason, remedies)`` when torch is installed and an NVIDIA GPU is present but torch cannot use it, else None.
    Only a definite ``available is False`` counts: a torch that could not be asked is not proof of anything."""
    if t is None or t.version is None or t.available is not False or gpu is None or gpu.vendor != "nvidia":
        return None
    driver = gpu.driver.value
    built = f"built for CUDA {t.cuda}" if t.cuda else "a CPU-only build"
    says = t.note.rstrip().rstrip(".")
    reason = (f"torch {t.version} ({built}) cannot use GPU {gpu.index} ({gpu.name}, driver {driver}): "
              f"torch.cuda.is_available() is False" + (f"; torch says: {says}" if says else ""))
    remedies = []
    cuda_major = int(t.cuda.split(".")[0]) if t.cuda and t.cuda.split(".")[0].isdigit() else None
    need, have = MIN_DRIVER_FOR_CUDA.get(cuda_major), _driver_major(driver)
    if _COMPAT_REFUSED.search(says):
        # Error 804 (cudaErrorCompatNotSupportedOnDevice): the process loaded NVIDIA's CUDA forward-compatibility
        # library (cuda-compat), which this GPU does not support (NVIDIA lists datacenter GPUs, select server RTX cards
        # and Jetson boards). Neither GPU
        # visibility nor the torch build's driver minimum is the cause, so neither remedy below applies
        reason += ("; Error 804 means this process loaded NVIDIA's CUDA forward-compatibility library (cuda-compat), "
                   "which this GPU does not support: GPU visibility is not the cause")
        return reason, [
            f"run in an image or environment whose CUDA the installed driver ({driver}) supports natively, with no "
            "forward-compatibility library: nvidia-smi's \"CUDA Version\" names the newest it supports",
            "or take the forward-compatibility directory (cuda-compat, often under /usr/local/cuda/compat) off "
            "LD_LIBRARY_PATH, so the host driver's own libcuda is the one loaded",
            f"or update the host NVIDIA driver to one that supports CUDA {t.cuda} natively" if t.cuda else
            "or update the host NVIDIA driver",
            "reinstalling torch in this environment will not change it while that library is loaded",
        ]
    if t.cuda and need and have is not None and have >= need:     # the build fits the driver: the cause is elsewhere
        vis = "unset" if t.visible_devices is None else repr(t.visible_devices)
        reason += (f"; driver {have} meets CUDA {cuda_major}.x's minimum ({need}), so the build is not the cause; "
                   f"CUDA_VISIBLE_DEVICES is {vis}")
        return reason, [f"make GPU {gpu.index} visible to this process: check CUDA_VISIBLE_DEVICES (now {vis}), and "
                        "that a container was started with GPU access (e.g. docker run --gpus all)",
                        ("torch's own message above names the cause; " if says else "")
                        + "reinstalling torch will not change it"]
    if need and have is not None and have < need:
        older = max((m for m, d in MIN_DRIVER_FOR_CUDA.items() if d <= have), default=None)
        reason += f"; CUDA {cuda_major}.x needs driver {need} or later on Linux"
        target = (f"a torch build for CUDA {older}.x (driver {have} runs one)" if older else
                  "a torch build whose CUDA version this driver supports")
    elif t.cuda is None:
        target = "a CUDA build of torch that this driver supports"
    else:
        target = "the torch build that matches this driver"
    remedies.append(f"in a fresh virtual environment, install {target} FIRST, from its own index "
                    "(pip install torch --index-url https://download.pytorch.org/whl/<build>; pytorch.org lists "
                    f"each build), then pip install {__package__.split('.')[0]}")
    remedies.append(f"installing another torch over this one does nothing: pip counts torch {t.version.split('+')[0]} "
                    "as already satisfied whatever CUDA it was built for, so start from a fresh environment (or "
                    "pip install --force-reinstall from the build's index)")
    if need and have is not None and have < need:
        remedies.append(f"or update the NVIDIA driver to {need} or later, which runs this build as installed")
    return reason, remedies


# --------------------------------------------------------------------------------------------------------------- host

def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def cgroup_memory(root: str = "/sys/fs/cgroup") -> dict:
    """``{"limit", "usage", "reclaimable", "version"}`` for this container, or ``{}`` when unlimited/unreadable.

    v2 (``memory.max``) and v1 (``memory/memory.limit_in_bytes``) both occur in practice. The page cache is counted
    in usage by both and is reclaimable, so it is reported separately rather than treated as used.
    """
    layouts = (("v2", "memory.max", "memory.current", "memory.stat", "file"),
               ("v1", "memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat", "cache"))
    for ver, lim, cur, stat, key in layouts:
        raw = _read(os.path.join(root, lim))
        if raw is None:
            continue
        if raw == "max" or not raw.isdigit() or int(raw) >= (1 << 62):
            return {}
        usage = _read(os.path.join(root, cur))
        cache = 0
        for line in (_read(os.path.join(root, stat)) or "").splitlines():
            k, _, v = line.partition(" ")
            if k == key and v.isdigit():
                cache = int(v)
        return {"limit": int(raw), "usage": int(usage) if usage and usage.isdigit() else None,
                "reclaimable": cache, "version": ver}
    return {}


def cgroup_cpus(root: str = "/sys/fs/cgroup"):
    raw = _read(os.path.join(root, "cpu.max"))                         # v2: "<quota> <period>" or "max <period>"
    if raw:
        q, _, p = raw.partition(" ")
        if q.isdigit() and p.isdigit():
            return int(q) / int(p)
    q, p = _read(os.path.join(root, "cpu/cpu.cfs_quota_us")), _read(os.path.join(root, "cpu/cpu.cfs_period_us"))
    if q and p and q.lstrip("-").isdigit() and int(q) > 0 and p.isdigit():
        return int(q) / int(p)
    return None


def _meminfo() -> dict:
    out = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        k, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            out[k] = int(parts[0]) * 1024
    return out


def _probe_host(root: str = "/sys/fs/cgroup") -> Host:
    mi = _meminfo()
    cg = cgroup_memory(root)
    cpu_model = None
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
    quota = cgroup_cpus(root)
    visible = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if quota is not None:
        cpus = Fact(min(quota, visible or quota), "reported", f"cgroup CPU quota {quota:g} (visible cores {visible})")
    else:
        cpus = _fact(visible, "reported", "scheduler affinity")
    if cg:
        avail = max(0, cg["limit"] - (cg["usage"] or 0) + cg["reclaimable"])
        note = (f"cgroup {cg['version']}: limit - usage + reclaimable page cache "
                f"({cg['reclaimable'] / GiB:.1f} GiB of it is page cache)")
        free = mi.get("MemAvailable")
        if free is not None and free < avail:              # a limit promises nothing: the machine itself has less to give
            avail, note = free, f"/proc/meminfo MemAvailable: less than the cgroup limit leaves ({avail / GiB:.1f} GiB)"
        mem_avail = Fact(avail, "reported", note)
        limit = Fact(cg["limit"], "reported", f"cgroup {cg['version']} memory limit")
    else:
        mem_avail = _fact(mi.get("MemAvailable"), "reported", "/proc/meminfo MemAvailable")
        limit = Fact(None, "unknown", "no cgroup memory limit found")
    return Host(cpu_model=_fact(cpu_model, "reported"), cpus=cpus,
                memory_total=_fact(mi.get("MemTotal"), "reported", "/proc/meminfo (the host's, not the container's)"),
                memory_available=mem_avail, memory_limit=limit)


def probe(*, gpu_memory: dict | None = None, ram_available: int | None = None,
          torch: bool = True) -> HardwareProfile:
    """Take the inventory. ``gpu_memory`` (``{index: bytes}``) and ``ram_available`` override discovery as ``user`` facts.
    With an NVIDIA GPU discovered, the installed torch is asked about CUDA too (``torch=False`` skips it)."""
    notes: list = []
    gpus = list(_probe_gpus(notes))
    for i, g in enumerate(gpus):
        if gpu_memory and g.index in gpu_memory:
            gpus[i] = replace(g, memory_free=Fact(int(gpu_memory[g.index]), "user", "caller-supplied budget"))
    host = _probe_host()
    if ram_available is not None:
        host = replace(host, memory_available=Fact(int(ram_available), "user", "caller-supplied"))
    nvidia = any(g.vendor == "nvidia" for g in gpus)
    t = probe_torch() if torch and nvidia else None
    if nvidia:
        host = replace(host, c_compiler=probe_c_compiler())
    return HardwareProfile(gpus=tuple(gpus), host=host, platform=f"{platform.system()} {platform.machine()}",
                           notes=tuple(notes), torch=t)


def probe_c_compiler(timeout_s: float = 60.0) -> Fact:
    """The C compiler Triton would pick (triton/runtime/build.py: ``CC`` if set, even empty, else gcc, else clang), tested
    the way Triton uses it: build a shared object against this Python's ``Python.h``, found through the same sysconfig
    scheme (``posix_local`` read as ``posix_prefix``). A name on PATH is not enough: a box can have gcc but no Python
    headers, or a ``cc`` that cannot link. Not covered: Triton also links its helper with ``-lcuda``; a box whose libcuda
    cannot be linked still fails later.

    Nothing recorded carries a path: the compiler is recorded by NAME, and the compiler's own diagnostics keep only the
    basenames of any absolute paths in them (the temporary file, the include chain, a home directory)."""
    import re
    import sysconfig
    import tempfile

    cc = os.environ.get("CC")
    if cc is None:
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            return Fact(None, "reported", "no C compiler: CC is unset and neither gcc nor clang is on PATH")
    if not cc.strip():
        return Fact(None, "reported", "CC is set but empty, and Triton uses it as set")
    name = os.path.basename(cc)
    scheme = sysconfig.get_default_scheme()
    include = sysconfig.get_paths(scheme="posix_prefix" if scheme == "posix_local" else scheme).get("include") or ""

    def no_paths(text: str, known: list) -> str:
        # the probe's own strings first, literally, longest first: the temp dir, the include dir, CC, the home directory
        for s, tag in sorted(known, key=lambda k: -len(k[0] or "")):
            if s and len(s) > 1:                                  # whole paths only: a home dir must not eat a longer sibling
                text = re.sub(re.escape(s.rstrip("/")) + r"(?=/|\s|$|['\":,)])", tag, text)
        text = re.sub(r"(?<=-[ILl])/", " /", text)              # a path glued to a flag (-I/...) is still a path
        return re.sub(r"(?<![\w.])/(?:[^\s:'\"()<>,]+/)*([^\s:'\"()<>,/]*)", r"\1", text)

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "probe.c")
        with open(src, "w") as f:
            f.write("#include <Python.h>\nint compiler_probe(void) { return 0; }\n")
        try:
            r = subprocess.run([cc, src, "-shared", "-fPIC", "-I", include, "-o", os.path.join(d, "probe.so")],
                               capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.SubprocessError) as e:
            return Fact(None, "reported", f"{name} could not be run: {type(e).__name__}")
    if r.returncode != 0:
        known = [(d, "<tmp>"), (include, "<include>"), (cc, name), (os.path.expanduser("~"), "~")]
        err = no_paths(" ".join((r.stderr or r.stdout or "").split()), known)[-300:]
        return Fact(None, "reported", f"{name} could not build a shared object against Python.h (exit {r.returncode})"
                    + (f": {err}" if err else ""))
    return Fact(name, "reported", "built a shared object against Python.h, as Triton does at startup")


def c_compiler_problem(host: Host, gpu) -> tuple[str, list] | None:
    """``(reason, remedies)`` when this machine definitely cannot build what Triton compiles at startup, else None. Only a
    definite answer from this machine refuses; "unknown" never does."""
    f = getattr(host, "c_compiler", None)
    if gpu is None or gpu.vendor != "nvidia" or f is None or f.source != "reported" or f.value is not None:
        return None
    return (f"no working C compiler: {f.note}. The training and serving kernels are Triton kernels, and Triton "
            "compiles a small helper against Python.h the first time it runs, so the run would fail after the download",
            ["install a C compiler and this Python's headers, e.g. apt-get install build-essential python3-dev (or "
             "the python3.X-dev matching this interpreter), then plan again",
             "or set CC to a compiler that can build a shared object against Python.h"])


def describe(hw: HardwareProfile) -> str:
    """The inventory as text, each value with its source."""
    def gb(f):
        return "unknown" if f.value is None else f"{f.value / GiB:.1f} GiB"
    lines = ["Hardware"]
    if not hw.gpus:
        lines.append("  GPU: none discovered")
    for g in hw.gpus:
        cc = g.compute_capability.value
        lines.append(f"  GPU {g.index}: {g.name}  (sm_{cc[0]}{cc[1]}, driver {g.driver.value})" if cc else
                     f"  GPU {g.index}: {g.name}  (AMD {g.arch or 'arch unknown'}: not yet supported)"
                     if g.vendor == "amd" else f"  GPU {g.index}: {g.name}")
        lines.append(f"    memory: {gb(g.memory_total)} total, {gb(g.memory_free)} free now [{g.memory_free.source}]")
        if g.pcie_gen_max:
            lines.append(f"    PCIe: gen{g.pcie_gen_current.value} x{g.pcie_width_current.value} now, "
                         f"gen{g.pcie_gen_max.value} x{g.pcie_width_max.value} max [reported]")
    t = hw.torch
    if t is not None:
        if t.version is None:
            lines.append("  torch: not installed")
        else:
            asked = ("unknown" if t.available is None else str(t.available)
                     + (f", {t.device_count} device(s)" if t.available else ""))
            lines.append(f"  torch: {t.version} ({f'built for CUDA {t.cuda}' if t.cuda else 'no CUDA build'}); "
                         f"torch.cuda.is_available() {asked} [reported by torch, in a child process]")
        if t.note:
            lines.append(f"    torch says: {t.note}" if t.available is False else f"    note: {t.note}")
        nv = next((g for g in hw.gpus if g.vendor == "nvidia"), None)
        if nv is not None:
            tag, why = torch_build_for_driver(nv.driver.value, nv.compute_capability.value)
            lines.append(f"    torch build for this driver: {tag} ({why}); install it first: pip install torch "
                         f"--index-url {TORCH_INDEX_URL.format(tag=tag)}" if tag else
                         f"    torch build for this driver: none ({why})")
        problem = torch_cuda_problem(t, nv)
        if problem:
            lines.append("    a CUDA plan is refused here until torch can use the GPU:")
            lines += [f"      - {r}" for r in problem[1]]
    h = hw.host
    lines.append(f"  CPU: {h.cpu_model.value}; {h.cpus.value:g} usable [{h.cpus.note}]")
    lines.append(f"  RAM: {gb(h.memory_available)} available to this process [{h.memory_available.source}: "
                 f"{h.memory_available.note}]; limit {gb(h.memory_limit)}; host total {gb(h.memory_total)}")
    cc = getattr(h, "c_compiler", None)
    if cc is not None and cc.source == "reported":
        lines.append(f"  C compiler (Triton builds a helper with it): {cc.value} [{cc.note}]" if cc.value else
                     f"  C compiler: NONE WORKING [{cc.note}]; a CUDA plan is refused here until one can build "
                     "against Python.h (e.g. apt-get install build-essential python3-dev)")
    lines += [f"  note: {n}" for n in hw.notes]
    return "\n".join(lines)

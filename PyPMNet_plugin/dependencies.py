"""
Dependency management for the PyPMNet PyMOL plugin.

This module is deliberately lightweight: at import time it pulls in ONLY the
Python standard library plus PyQt5 (which always ships with PyMOL). It must be
safe to import *before* the heavy scientific dependencies (PyTorch, RDKit, ...)
are installed, because its whole job is to let a non-expert user install those
from inside PyMOL with a couple of clicks.

What every PyMOL provides (never installed here): numpy, PyQt5, pymol.

What the Schrödinger bundle provides but an open-source PyMOL may not: scipy,
Biopython, tqdm. They are looked for like the rest and installed only where
they are missing, so a bundled copy is never touched.

What we install on demand: see DEPENDENCIES below. Most packages come from pip.
Open Babel is usually already bundled with PyMOL; when it is not, a conda PyMOL
gets it from conda-forge (into PyMOL's own prefix, never into whichever
environment happens to be active in the shell), and any other PyMOL gets the
official wheels the Open Babel project publishes on PyPI (Python 3.10+;
'openbabel-wheel' covers 3.8 and 3.9). The methods of one package are tried in
order, and once one has succeeded no other is run on top of it: pip over conda
and conda over pip both "succeed" while silently overwriting each other's files.

Every installation command is run where it can be watched and stopped: in a
process group of its own, with its output streamed live, a time limit per
attempt, a shorter one for conda's "Solving environment" phase (the classic
solver can sit there for an hour on a Schrödinger bundle), and a Stop button
that sends SIGINT (Ctrl-Break on Windows) so that conda rolls its transaction
back instead of being killed half-way. Afterwards the package is imported in a
fresh process of PyMOL's interpreter: a manager that exits 0 having written the
files somewhere PyMOL does not look leaves nothing else to tell the difference.
"""
from __future__ import annotations

import codecs
import importlib
import importlib.metadata
import importlib.util
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import threading
import time
from dataclasses import dataclass, field

try:  # normal case: imported as part of the plugin package
    from . import openmp_macos
except ImportError:  # direct/script import (tests, manual runs)
    import openmp_macos

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

# PyTorch wheel indices. No version cap: earlier versions of this file capped
# torch<2.6 because torch 2.6 flipped torch.load()'s default to
# weights_only=True, which breaks loading the bundled model.tar checkpoint (it
# stores an OmegaConf config and score-distribution arrays alongside the
# tensors). That is now handled at the call site (src/pmnet/module.py passes
# weights_only=False explicitly), so the cap is no longer needed -- and it
# must stay gone, because each new torch release is what adds support for new
# GPU architectures. Concretely: torch 2.5.1 (the capped version) has no
# compiled kernels *at all* for an NVIDIA Blackwell GPU (compute capability
# sm_120) -- `torch.cuda.is_available()` still returns True, but every actual
# op on the device raises "no kernel image is available for execution on the
# device". Capping the version here would silently reintroduce that failure
# on any future GPU generation torch hasn't shipped kernels for yet at the
# time this file was last touched.
#
# The CPU-only index keeps the download small on machines with no GPU to use
# anyway. cu128 is the CUDA build we install when a GPU *is* present: as of
# this writing it is the newest widely-used CUDA line, with compiled kernels
# spanning Turing through Blackwell (sm_75 .. sm_120) plus a PTX fallback for
# whatever comes after -- confirmed on an RTX PRO Blackwell card, where cu121
# (one CUDA line older) could not run a single kernel on the device.
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"


def gpu_detected() -> bool:
    """Best-effort detection of an NVIDIA GPU, usable before torch even exists.

    This has to work without importing torch — its whole purpose is deciding
    which torch wheel to install — so it looks for OS-level signs that an
    NVIDIA driver is loaded: `nvidia-smi` on PATH (most reliable when
    present), and on Linux the /proc interface the driver always exposes once
    loaded, which still works when nvidia-smi itself isn't on PATH.
    """
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            proc = subprocess.run(
                [exe, "-L"], capture_output=True, text=True, timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return True
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            return bool(os.listdir("/proc/driver/nvidia/gpus"))
        except OSError:
            pass
    return False


def torch_build_mismatches_gpu() -> bool:
    """True when a GPU is present but the installed torch can't actually use it.

    Two failure modes, both fixed by reinstalling torch against a newer CUDA
    index rather than, say, a driver update:

    1. `torch.version.cuda` is None: a CPU-only wheel on a GPU machine. This
       is the original failure that motivated this check — earlier versions
       of this installer always fetched the CPU-only wheel regardless of
       hardware, so the "Use GPU" checkbox in the modeling panel stayed
       disabled forever with no reinstall path offered.

    2. A CUDA build is installed, `torch.cuda.is_available()` even returns
       True, but it ships no compiled kernels for this GPU's architecture —
       every real op then raises "no kernel image is available for execution
       on the device". Confirmed happening in practice: torch 2.5.1+cu121 on
       an NVIDIA Blackwell GPU reports CUDA as available and then fails on
       the very first kernel launch. `is_available()` alone cannot see this,
       so this probes with one real (and cheap) kernel launch instead of
       trusting it.
    """
    if not gpu_detected():
        return False
    try:
        import torch
    except ImportError:
        return False
    if getattr(getattr(torch, "version", None), "cuda", None) is None:
        return True
    try:
        if not torch.cuda.is_available():
            # Ambiguous (could be a driver issue a torch reinstall won't fix),
            # but offering the one-click reinstall is cheap and harmless if
            # it turns out not to be the actual cause.
            return True
        (torch.zeros(1, device="cuda") + 1).cpu()
    except RuntimeError:
        return True
    except Exception:
        return False
    return False


def _torch_index(has_gpu: bool) -> str | None:
    """Pick the PyTorch wheel index for this machine.

    macOS has no CUDA build at all (the default PyPI wheel is already
    CPU/MPS) and the CPU index does not host macOS wheels, so macOS always
    uses the default PyPI index. On Linux/Windows the default PyPI wheel is
    the large CUDA build, so we substitute the CPU-only index on machines
    with no GPU to keep that install light — but, unlike before, only then;
    a detected GPU now gets the CUDA index instead of being silently
    downgraded to CPU-only.
    """
    if sys.platform == "darwin":
        return None
    return TORCH_CUDA_INDEX if has_gpu else TORCH_CPU_INDEX


# Time limits, in seconds. One attempt of one package: pip downloads of the CUDA
# torch run to a few GB, so the overall limit is generous. The "Solving
# environment" phase of conda is the one that hangs (see _ChildRun), so it has a
# limit of its own: 5 minutes with libmamba, 10 with the classic solver.
INSTALL_TIMEOUT = 3600.0
OPENBABEL_INSTALL_TIMEOUT = 1200.0
CONDA_SOLVE_TIMEOUT_LIBMAMBA = 300.0
CONDA_SOLVE_TIMEOUT_CLASSIC = 600.0
# How long conda is given to roll its transaction back after SIGINT before it is
# asked more firmly (SIGTERM), and how long after that it is left alone. It is
# never sent SIGKILL: a half-written environment is worse than a stray process.
ROLLBACK_WAIT = 30.0
TERMINATE_WAIT = 10.0

# Where Open Babel comes from. On a conda PyMOL conda goes first: the bundle's
# own Open Babel, when there is one, is a conda package, and keeping to one
# manager keeps its records true. Elsewhere pip, with the official wheels.
OPENBABEL_CONDA_CHANNEL = "conda-forge"
OPENBABEL_PIP_SPEC = "openbabel>=3.2,<4"            # official wheels, Python 3.10+
OPENBABEL_PIP_SPEC_OLD_PYTHON = "openbabel-wheel>=3.1,<4"  # Python 3.8 and 3.9
OPENBABEL_IMPORTS = ["openbabel.openbabel", "openbabel.pybel"]


def openbabel_pip_spec(version: tuple[int, int]) -> str:
    """The PyPI requirement that has a wheel for this Python."""
    return OPENBABEL_PIP_SPEC if version >= (3, 10) else OPENBABEL_PIP_SPEC_OLD_PYTHON


@dataclass
class InstallMethod:
    """One way of installing one package: the command, and its time limits."""
    manager: str              # "conda" or "pip"
    command: list[str]
    timeout: float = INSTALL_TIMEOUT
    solve_timeout: float | None = None   # conda only

    def __str__(self) -> str:
        return shlex.join(self.command)


@dataclass
class Dependency:
    import_name: str          # name used by `import ...`
    friendly_name: str        # shown in the UI
    pip_spec: list[str]       # arguments passed to `pip install` (empty: no pip method)
    required: bool = True     # required vs. optional (speed-only) packages
    index_url: str | None = None
    note: str = ""
    # When set, a conda PyMOL installs the package with conda first (from
    # `conda_channel`, into sys.prefix); pip_spec is the method that follows,
    # and the only one where PyMOL is not a conda environment.
    conda_spec: list[str] | None = None
    conda_channel: str = "conda-forge"
    # Forces pip to replace an already-installed package even though its
    # version already satisfies pip_spec. Needed to swap a CPU-only (or
    # older-CUDA) torch already on disk for the right CUDA build: the
    # version spec alone (e.g. plain "torch") is satisfied either way, so
    # pip would otherwise see it as already satisfied and skip it, index
    # change notwithstanding.
    force: bool = False
    # Further pip flags, e.g. --only-binary=:all: for a package whose source
    # distribution must never be compiled here.
    pip_flags: list[str] = field(default_factory=list)
    # The modules that have to import for the package to count as installed;
    # [import_name] when not given. Open Babel names two, because two are used.
    verify_imports: list[str] | None = None
    timeout: float = INSTALL_TIMEOUT

    @property
    def modules(self) -> list[str]:
        return self.verify_imports or [self.import_name]

    def _pip_method(self, env: dict) -> InstallMethod:
        # --no-user: without it pip falls back to ~/.local when PyMOL's folder is
        # not writable, silently, and the package then leaks into every PyMOL
        # with the same Python. A permission error is better than that.
        cmd = [
            env["interpreter"], "-m", "pip", "install",
            "--no-input", "--disable-pip-version-check", "--no-user",
        ]
        if self.force:
            cmd.append("--force-reinstall")
        cmd += self.pip_flags
        cmd += self.pip_spec
        if self.index_url:
            cmd += ["--index-url", self.index_url]
        return InstallMethod("pip", cmd, timeout=self.timeout)

    def _conda_method(self, env: dict) -> InstallMethod:
        # --prefix: conda installs into the environment which is active
        # otherwise, and the one active in the shell that started PyMOL is not
        # the one PyMOL runs in. --override-channels: the user's ~/.condarc
        # (other channels, strict priority) is theirs, not this command's.
        # --solver=libmamba only when the plugin is there; an older conda
        # refuses the flag outright, and classic is what it has anyway.
        cmd = [
            *env["conda_launcher"], "install", "--yes",
            "--prefix", env["prefix"],
            "--override-channels", "--channel", self.conda_channel,
        ]
        if env["libmamba"]:
            cmd.append("--solver=libmamba")
        cmd += self.conda_spec or []
        return InstallMethod(
            "conda", cmd, timeout=self.timeout,
            solve_timeout=(CONDA_SOLVE_TIMEOUT_LIBMAMBA if env["libmamba"]
                           else CONDA_SOLVE_TIMEOUT_CLASSIC))

    def methods(self, env: dict | None = None) -> list[InstallMethod]:
        """The ways this package can be installed here, in the order to try them."""
        env = env or installation_environment()
        out: list[InstallMethod] = []
        if self.conda_spec is not None and env["conda_launcher"]:
            out.append(self._conda_method(env))
        if self.pip_spec and env["interpreter"]:
            out.append(self._pip_method(env))
        return out

    def install_command_str(self, env: dict | None = None) -> str:
        """Shell-safe rendering of the install command(s), for display / copy-paste."""
        methods = self.methods(env)
        if not methods:
            return f"# no way found to install {self.friendly_name} into {sys.prefix}"
        return "\n# or, failing that:\n".join(str(m) for m in methods)

    def is_installed(self) -> bool:
        """Whether the modules are there, as seen by this process (cheap: no import)."""
        try:
            return all(importlib.util.find_spec(m) is not None for m in self.modules)
        except (ImportError, ValueError):
            return False

    def importable_in_fresh_process(self, interpreter: str | None = None) -> tuple[bool, str]:
        """Whether the modules import in a new process of PyMOL's interpreter.

        Asked after an installation, where this process cannot tell: it may
        already have tried and failed, and a compiled extension written to disk
        a moment ago is not always seen by an interpreter that is already up.
        """
        return importable_in_fresh_process(self.modules, interpreter)


def _keep_numpy() -> list[str]:
    """The requirement that holds numpy at the version PyMOL already has.

    Given to pip next to a package that depends on numpy, it makes pip choose a
    release that works with this numpy instead of replacing it.
    """
    try:
        return [f"numpy=={importlib.metadata.version('numpy')}"]
    except importlib.metadata.PackageNotFoundError:
        return []


# NOTE: numpy, PyQt5 and pymol come with every PyMOL and are intentionally
# absent here so we never clobber them. scipy, Biopython and tqdm come with the
# Schrödinger bundle, but not with every open-source build (VinciMol has no
# tqdm), so they are listed: a package that is present is never reinstalled.
# OpenBabel is usually bundled too, but some PyMOL builds ship without the
# Python bindings, so we install it on demand: conda-forge on a conda PyMOL, the
# official wheels from PyPI elsewhere (see the module docstring).
def _build_dependencies() -> list[Dependency]:
    """Build the dependency list, choosing the torch wheel for THIS machine.

    A function, not a module-level constant: GPU presence has to be checked
    fresh each time (e.g. right before the installer dialog opens), not once
    at import time, otherwise a GPU-equipped machine would still get stuck
    with whatever was decided when this module first loaded.
    """
    has_gpu = gpu_detected()
    return [
        Dependency(
            "openbabel", "Open Babel",
            pip_spec=[openbabel_pip_spec(sys.version_info[:2])], required=True,
            conda_spec=["openbabel"], conda_channel=OPENBABEL_CONDA_CHANNEL,
            # Wheels only: the 'openbabel' source distribution on PyPI needs the
            # C++ library and a compiler, and would fail after minutes instead
            # of at once. The wheel has no dependencies of its own.
            pip_flags=["--only-binary=:all:", "--no-deps"],
            verify_imports=list(OPENBABEL_IMPORTS),
            timeout=OPENBABEL_INSTALL_TIMEOUT,
            note="Chemical toolbox for ligand I/O & scoring. Usually already "
                 "bundled with PyMOL; otherwise installed from conda-forge "
                 "(conda PyMOL) or from the official wheels on PyPI.",
        ),
        Dependency(
            "torch", "PyTorch (CUDA)" if has_gpu else "PyTorch (CPU-only)",
            ["torch"], required=True, index_url=_torch_index(has_gpu),
            note=(
                "NVIDIA GPU detected: installs the CUDA build so the "
                "modeling panel's \"Use GPU\" option works."
                if has_gpu else
                "CPU build: small download, no GPU needed."
            ),
        ),
        Dependency(
            "rdkit", "RDKit", ["rdkit>=2023.3.1"], required=True,
            note="Cheminformatics toolkit (ligand 3D prep & scoring).",
        ),
        Dependency(
            "omegaconf", "OmegaConf", ["omegaconf>=2.3.0"], required=True,
            note="Reads the neural-network configuration.",
        ),
        Dependency(
            # Cap < 0.3: 0.2.0 is verified compatible; the 0.1->0.2 jump already
            # renamed a public symbol, so pin away from unseen future majors.
            "molvoxel", "MolVoxel", ["molvoxel>=0.2.0,<0.3"], required=True,
            note="Molecular voxelization.",
        ),
        Dependency(
            "scipy", "SciPy", ["scipy", *_keep_numpy()], required=True,
            note="Distance searches (clash model, poses). Usually already "
                 "bundled with PyMOL.",
        ),
        Dependency(
            "Bio", "Biopython", ["biopython>=1.83"], required=True,
            note="Reads and writes protein structures. Usually already "
                 "bundled with PyMOL.",
        ),
        Dependency(
            "tqdm", "tqdm", ["tqdm"], required=True,
            note="Progress reporting of the modeling. Usually already "
                 "bundled with PyMOL.",
        ),
        Dependency(
            "numba", "Numba", ["numba>=0.59"], required=False,
            note="Optional speed-up. Without it the plugin still works "
                 "(falls back to NumPy), just slower.",
        ),
    ]


# Snapshot at import time, kept for callers that only need the package names
# (tests, docs); anything that installs goes through _build_dependencies().
DEPENDENCIES: list[Dependency] = _build_dependencies()


# --------------------------------------------------------------------------- #
# Detection helpers (no PyQt5 needed to call these)
# --------------------------------------------------------------------------- #
def invalidate() -> None:
    """Refresh the import system so freshly pip-installed packages are seen."""
    importlib.invalidate_caches()


def _find_spec_ok(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _python_interpreter(prefix: str | None = None) -> str | None:
    """A Python executable of the installation PyMOL imports from, or None.

    sys.executable is the obvious candidate, but in a frozen build it is the
    launcher of the program rather than a Python, so it is taken only when it
    looks like one; then the usual places inside the prefix.
    """
    prefix = prefix or sys.prefix
    candidates: list[str] = []
    if sys.executable and os.path.basename(sys.executable).lower().startswith("python"):
        candidates.append(sys.executable)
    major, minor = sys.version_info[:2]
    if os.name == "nt":
        candidates += [os.path.join(prefix, "python.exe"),
                       os.path.join(prefix, "Scripts", "python.exe")]
    else:
        candidates += [os.path.join(prefix, "bin", f"python{major}.{minor}"),
                       os.path.join(prefix, "bin", "python3"),
                       os.path.join(prefix, "bin", "python")]
    for candidate in candidates:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _conda_launcher(prefix: str, interpreter: str | None) -> list[str] | None:
    """Command prefix that invokes the conda of this prefix, or None.

    `python -m conda` first: it works in every bundle, while the bin/conda
    launcher of some (PyMOL 2.5.5) has a shebang pointing at the build machine.
    The conda on PATH is never used: it belongs to whichever installation the
    user's shell is set up for, and may know nothing of this one.
    """
    if interpreter and _find_spec_ok("conda"):
        return [interpreter, "-m", "conda"]
    if os.name == "nt":
        names = [os.path.join(prefix, "condabin", "conda.bat"),
                 os.path.join(prefix, "Scripts", "conda.exe")]
    else:
        names = [os.path.join(prefix, "condabin", "conda"),
                 os.path.join(prefix, "bin", "conda")]
    for candidate in names:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return [candidate]
    return None


def installation_environment() -> dict:
    """The installation PyMOL imports from, as the install methods need it.

    'prefix'          sys.prefix
    'interpreter'     a Python of that prefix, or None (frozen launcher)
    'is_conda'        whether the prefix is a conda environment (conda-meta/)
    'conda_launcher'  how to run its conda, or None when there is none
    'libmamba'        whether the libmamba solver plugin is installed
    'version'         (major, minor) of this Python
    'writable'        whether site-packages can be written without admin rights
    """
    prefix = sys.prefix
    interpreter = _python_interpreter(prefix)
    is_conda = os.path.isdir(os.path.join(prefix, "conda-meta"))
    return {
        "prefix": prefix,
        "interpreter": interpreter,
        "is_conda": is_conda,
        "conda_launcher": _conda_launcher(prefix, interpreter) if is_conda else None,
        "libmamba": _find_spec_ok("conda_libmamba_solver"),
        "version": sys.version_info[:2],
        "writable": site_packages_writable(),
    }


def conda_available() -> bool:
    """True if PyMOL is a conda environment with a conda that can install into it."""
    return installation_environment()["conda_launcher"] is not None


# Variables a conda active in the parent shell leaves behind. A child conda
# reads them as "the active environment", which is not the one asked for with
# --prefix, and a child pip may pick a wrong prefix up from them too.
_CONDA_SHELL_VARIABLES = ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL",
                          "CONDA_PROMPT_MODIFIER")


def child_environment(base: dict | None = None) -> dict:
    """The environment an installation command is run with."""
    env = dict(os.environ if base is None else base)
    for name in _CONDA_SHELL_VARIABLES:
        env.pop(name, None)
    env["PYTHONUNBUFFERED"] = "1"   # output arrives as it is printed
    return env


def importable_in_fresh_process(modules: list[str], interpreter: str | None = None,
                                timeout: float = 120.0) -> tuple[bool, str]:
    """Whether these modules import in a new process of PyMOL's interpreter.

    Returns (True, "") or (False, what the interpreter said).
    """
    interpreter = interpreter or _python_interpreter()
    if not interpreter:
        return False, "no Python executable of this installation was found to ask"
    code = "import " + ", ".join(modules)
    try:
        proc = subprocess.run(
            [interpreter, "-c", code], capture_output=True, text=True,
            timeout=timeout, env=child_environment(),
        )
    except Exception as exc:
        return False, str(exc)
    if proc.returncode == 0:
        return True, ""
    return False, (proc.stderr or proc.stdout or "").strip()


# --------------------------------------------------------------------------- #
# Running one installation command where it can be watched and stopped
# --------------------------------------------------------------------------- #
# Phrases a package manager prints at the start of a phase. Shown in the
# dialog's status line, and "Solving environment" gets a time limit of its
# own: every Schrödinger PyMOL bundle is built with `conda uninstall --force`,
# so the classic solver finds the environment "inconsistent" and can solve for
# an hour or more; libmamba does not have the problem.
CONDA_PHASES = ("Collecting package metadata", "Solving environment",
                "Downloading and Extracting", "Preparing transaction",
                "Verifying transaction", "Executing transaction",
                "Rolling back transaction")
PIP_PHASES = ("Collecting ", "Downloading ", "Installing collected packages",
              "Successfully installed")
SOLVING_PHASE = "Solving environment"


def phase_of(text: str) -> str | None:
    """The phase a line of output announces, or None."""
    for phrase in CONDA_PHASES + PIP_PHASES:
        if phrase in text:
            return phrase.strip()
    return None


def split_output(buffer: str) -> tuple[list[str], str]:
    """Complete lines of a stream, and the partial line still being written.

    conda redraws its progress bars with carriage returns, so a line is what
    stands after its last '\\r': one line per bar at its final state, not one
    per redraw. The partial line (after the last '\\n') is returned as it stands
    now, for a status line.
    """
    *complete, rest = buffer.split("\n")
    lines = [line.rstrip("\r").split("\r")[-1] for line in complete]
    return lines, rest


_EOF = object()


class _ChildRun:
    """One installation command: output streamed live, time limits, a stop.

    The child is started in a process group of its own, so that a stop reaches
    conda and whatever it spawned. A stop is SIGINT (Ctrl-Break on Windows):
    conda answers it with "Rolling back transaction" and leaves the environment
    as it was, whichever phase it is in -- which a kill does not. If it has not
    exited after ROLLBACK_WAIT it gets SIGTERM, and after TERMINATE_WAIT more it
    is left alone, never SIGKILLed, and reported as still running.
    """

    def __init__(self, command: list[str], *, on_line=None, on_status=None,
                 timeout: float = INSTALL_TIMEOUT, solve_timeout: float | None = None,
                 rollback_wait: float = ROLLBACK_WAIT, terminate_wait: float = TERMINATE_WAIT,
                 env: dict | None = None):
        self.command = list(command)
        self.on_line = on_line or (lambda text: None)
        self.on_status = on_status or (lambda phase, elapsed: None)
        self.timeout = timeout
        self.solve_timeout = solve_timeout
        self.rollback_wait = rollback_wait
        self.terminate_wait = terminate_wait
        self.env = child_environment(env)
        self.phase: str | None = None
        self.reason = ""          # "", "stopped", "timeout", "solve-timeout", "error"
        self.returncode: int | None = None
        self.still_running = False
        self._proc: subprocess.Popen | None = None
        self._stop = threading.Event()

    # -- the stop, from any thread ----------------------------------------- #
    def stop(self) -> None:
        self._stop.set()

    def _interrupt(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)   # needs the new process group
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def _terminate(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                proc.terminate()
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    # -- the run, in the calling thread ----------------------------------- #
    @staticmethod
    def _read(stream, out: "queue.Queue") -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        fd = stream.fileno()
        try:
            while True:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                out.put(decoder.decode(chunk))
        except OSError:
            pass
        finally:
            out.put(decoder.decode(b"", final=True))
            out.put(_EOF)

    def run(self) -> tuple[int | None, str]:
        """Runs the command to its end, or to a stop. Returns (returncode, reason)."""
        popen_kwargs: dict = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True
        try:
            self._proc = subprocess.Popen(
                self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=self.env, **popen_kwargs,
            )
        except Exception as exc:
            self.on_line(f"ERROR: {exc}")
            self.reason = "error"
            return None, self.reason

        chunks: queue.Queue = queue.Queue()
        reader = threading.Thread(target=self._read, args=(self._proc.stdout, chunks),
                                  daemon=True)
        reader.start()

        started = time.monotonic()
        phase_since = started
        buffer = ""
        interrupted_at: float | None = None
        terminated_at: float | None = None
        eof = False

        while not eof:
            try:
                chunk = chunks.get(timeout=0.5)
            except queue.Empty:
                chunk = ""
            if chunk is _EOF:
                eof = True
                chunk = ""
            if chunk:
                lines, buffer = split_output(buffer + chunk)
                for line in lines:
                    self.on_line(line)
                for text in lines + [buffer.split("\r")[-1]]:
                    phase = phase_of(text)
                    if phase and phase != self.phase:
                        self.phase = phase
                        phase_since = time.monotonic()

            now = time.monotonic()
            self.on_status(self.phase, now - started)

            if not self.reason:
                if self._stop.is_set():
                    self.reason = "stopped"
                elif now - started > self.timeout:
                    self.reason = "timeout"
                elif (self.solve_timeout is not None and self.phase == SOLVING_PHASE
                      and now - phase_since > self.solve_timeout):
                    self.reason = "solve-timeout"
                if self.reason:
                    self.on_line(f"[{self.reason}] interrupting {self.command[0]} "
                                 "and waiting for it to roll back...")
                    self._interrupt()
                    interrupted_at = now
            elif interrupted_at is not None and terminated_at is None \
                    and now - interrupted_at > self.rollback_wait:
                self.on_line("still running after the interrupt; terminating it.")
                self._terminate()
                terminated_at = now
            elif terminated_at is not None and now - terminated_at > self.terminate_wait:
                self.on_line("it did not stop; it is left running in the background.")
                self.still_running = True
                break

        if buffer.strip():
            self.on_line(buffer.split("\r")[-1])
        if self.still_running:
            self.returncode = self._proc.poll()
        else:
            try:
                self.returncode = self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.still_running = True
                self.returncode = None
        return self.returncode, self.reason


def missing_dependencies(required_only: bool = False) -> list[Dependency]:
    invalidate()
    all_deps = _build_dependencies()
    deps = [d for d in all_deps if d.required] if required_only else all_deps
    return [d for d in deps if not d.is_installed()]


def all_required_present() -> bool:
    return len(missing_dependencies(required_only=True)) == 0


def site_packages_writable() -> bool:
    """Best-effort check of whether pip can install without elevated rights."""
    try:
        target = sysconfig.get_paths().get("purelib", "")
        return bool(target) and os.access(target, os.W_OK)
    except Exception:
        return True


# --------------------------------------------------------------------------- #
# Installer (background thread + dialog)
# --------------------------------------------------------------------------- #
def install_dependency(dep: Dependency, env: dict, *, log, status=None,
                       stop_requested=None, set_current=None) -> bool:
    """Installs one package, trying its methods in order. True when it is in.

    A method that exits non-zero, or is interrupted at a time limit, leaves
    nothing behind (conda rolls back, pip never got to write), so the next one
    is tried. A method that exits 0 is the last one run, whatever the check
    afterwards says: another manager on top would overwrite its files and the
    package records would no longer say what loads.
    """
    status = status or (lambda text: None)
    stop_requested = stop_requested or (lambda: False)
    set_current = set_current or (lambda run: None)

    methods = dep.methods(env)
    if not methods:
        log(f"No way was found to install {dep.friendly_name} into {env['prefix']}: "
            "no Python executable and no conda belong to this installation.")
        log("Install it into that Python by hand, then restart PyMOL.")
        log(f"[FAILED] {dep.friendly_name} (cannot install automatically).")
        return False

    for n, method in enumerate(methods):
        if stop_requested():
            return False
        log("$ " + str(method))
        run = _ChildRun(
            method.command, on_line=log,
            on_status=lambda phase, elapsed, _m=method: status(
                f"{dep.friendly_name}: {phase or _m.manager + ' running'} "
                f"\u00b7 {int(elapsed)} s"),
            timeout=method.timeout, solve_timeout=method.solve_timeout,
        )
        set_current(run)
        if stop_requested():
            set_current(None)
            return False
        ret, reason = run.run()
        set_current(None)

        if reason == "stopped":
            log(f"[STOPPED] {dep.friendly_name}.")
            return False

        if ret == 0:
            invalidate()
            ok, said = dep.importable_in_fresh_process(env["interpreter"])
            if ok:
                log(f"[OK] {dep.friendly_name} installed.")
                return True
            log(f"{method.manager} reported success, but {' and '.join(dep.modules)} "
                f"cannot be imported by the Python PyMOL runs ({env['interpreter']}). "
                f"It said:\n{said}")
            log(f"[FAILED] {dep.friendly_name} (installed where PyMOL does not look). "
                "No other method is tried on top of it.")
            return False

        why = reason or f"exit code {ret}"
        if run.still_running:
            why += ", still running"
        if n + 1 < len(methods):
            log(f"{method.manager} did not install {dep.friendly_name} ({why}); "
                f"trying {methods[n + 1].manager} instead.")
        else:
            log(f"[FAILED] {dep.friendly_name} ({why}).")
    return False


class _InstallWorker(QThread):
    line = pyqtSignal(str)              # one line of installer output
    status = pyqtSignal(str)            # phase and elapsed time, for the status line
    pkg_started = pyqtSignal(str)       # friendly name
    done = pyqtSignal(bool, list)       # (all_required_ok, failed_required_names)

    def __init__(self, deps: list[Dependency], apply_openmp: bool = True):
        super().__init__()
        self.deps = deps
        # macOS: collapse the duplicate OpenMP runtime once torch is on disk, so
        # the modeling is not stuck at one thread. See openmp_macos.
        self.apply_openmp = apply_openmp
        self.stopped = False
        self._current: _ChildRun | None = None
        self._lock = threading.Lock()

    def request_stop(self) -> None:
        """Asks the running command to stop (from the GUI thread) and runs nothing further."""
        self.stopped = True
        with self._lock:
            run = self._current
        if run is not None:
            run.stop()

    def _set_current(self, run: _ChildRun | None) -> None:
        with self._lock:
            self._current = run

    def run(self):
        failed_required: list[str] = []
        env = installation_environment()
        for dep in self.deps:
            if self.stopped:
                break
            self.pkg_started.emit(dep.friendly_name)
            installed = install_dependency(
                dep, env, log=self.line.emit, status=self.status.emit,
                stop_requested=lambda: self.stopped, set_current=self._set_current,
            )
            if not installed and dep.required:
                failed_required.append(dep.friendly_name)

        # Runs last: it can only work once the torch wheel is actually on disk.
        # A failure here is never fatal -- the plugin just stays at one thread --
        # so it does not contribute to failed_required.
        if self.apply_openmp and openmp_macos.is_supported() and not self.stopped:
            self.line.emit("\n=== Configuring OpenMP (modeling speed) ===")
            openmp_macos.unify(log=self.line.emit)

        self.done.emit(len(failed_required) == 0 and not self.stopped, failed_required)


class DependencyInstallerDialog(QDialog):
    """A small wizard that lists missing packages and installs them via pip
    (or conda, for OpenBabel)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PyPMNet — Install Dependencies")
        self.setMinimumWidth(640)
        self.setMinimumHeight(440)

        self._worker: _InstallWorker | None = None
        self._close_when_done = False
        self.installed_ok = all_required_present()
        self._env = installation_environment()

        layout = QVBoxLayout(self)

        intro = QLabel(
            "PyPMNet needs a few Python packages that are not bundled with PyMOL. "
            "They will be installed into PyMOL's own Python environment. Required "
            "packages are pre-selected; click <b>Install</b> to download them."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self._missing = missing_dependencies(required_only=False)
        self._checks: dict[str, tuple[QCheckBox, Dependency]] = {}

        if not self._missing:
            layout.addWidget(QLabel("✅  All dependencies are already installed."))
        else:
            for dep in self._missing:
                tag = " (required)" if dep.required else " (optional)"
                cb = QCheckBox(f"{dep.friendly_name}{tag} — {dep.note}")
                # Required packages are always installed (checked + locked);
                # optional ones (e.g. Numba) start unchecked so the install
                # stays light unless the user opts in.
                cb.setChecked(dep.required)
                if dep.required:
                    cb.setEnabled(False)
                self._checks[dep.import_name] = (cb, dep)
                layout.addWidget(cb)

        # macOS: the duplicate OpenMP runtime is a separate, independently
        # applicable fix -- the packages can all be present and modeling still be
        # stuck at one thread (e.g. after a torch upgrade restored the vendored
        # Intel copy, or after PyMOL.app was renamed and an old absolute link
        # dangles). Surface it here so it is fixable without reinstalling. This
        # is the on-disk question (needs_unify); whether *this* session may
        # multithread is decided separately, on what is loaded (is_unified).
        self._openmp_pending = openmp_macos.needs_unify()
        if openmp_macos.is_supported():
            self._openmp_label = QLabel(
                openmp_macos.status_line()
                + ("  Click <b>Install</b> to fix it." if self._openmp_pending else "")
            )
            self._openmp_label.setWordWrap(True)
            layout.addWidget(self._openmp_label)
        else:
            self._openmp_label = None

        # A PyMOL whose Python cannot be found (a frozen launcher, no conda):
        # nothing can be installed from here, and the commands say so.
        unreachable = [d for d in self._missing if not d.methods(self._env)]
        if unreachable:
            no_way = QLabel(
                "⚠️  No Python executable or conda belonging to this PyMOL was "
                "found, so " + ", ".join(d.friendly_name for d in unreachable)
                + " cannot be installed from here. Install into "
                f"{self._env['prefix']} by hand, then restart PyMOL."
            )
            no_way.setWordWrap(True)
            layout.addWidget(no_way)

        if not site_packages_writable():
            warn = QLabel(
                "⚠️  PyMOL's package folder may not be writable by your "
                "user. If installation fails with a permission error, run the "
                "install commands (“Show commands”) in a terminal with the "
                "right permissions."
            )
            warn.setWordWrap(True)
            layout.addWidget(warn)

        # An NVIDIA GPU is present, but the torch already on disk is a
        # CPU-only build (e.g. installed before this detection existed) — the
        # "Use GPU" checkbox in the modeling panel has no way to find it.
        # Offer a direct, one-click fix instead of forcing a full uninstall.
        self._torch_gpu_mismatch = torch_build_mismatches_gpu()
        if self._torch_gpu_mismatch:
            gpu_warn = QLabel(
                "⚠️  An NVIDIA GPU was detected, but the installed PyTorch is "
                "the CPU-only build, so \"Use GPU (CUDA)\" in the modeling "
                "panel stays disabled. Click <b>Reinstall PyTorch (GPU)</b> "
                "below to fetch the CUDA build."
            )
            gpu_warn.setWordWrap(True)
            layout.addWidget(gpu_warn)
            self.gpu_reinstall_btn = QPushButton("Reinstall PyTorch (GPU)")
            self.gpu_reinstall_btn.clicked.connect(self._start_gpu_reinstall)
            layout.addWidget(self.gpu_reinstall_btn)
        else:
            self.gpu_reinstall_btn = None

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # indeterminate
        self.progress.hide()
        layout.addWidget(self.progress)

        # Which phase the manager is in and for how long: the one thing that
        # tells a slow download from a solver that will never finish.
        self.status = QLabel("")
        self.status.setStyleSheet("color: gray")
        self.status.hide()
        layout.addWidget(self.status)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Installation output will appear here…")
        layout.addWidget(self.log, 1)

        buttons = QHBoxLayout()
        self.cmd_btn = QPushButton("Show commands")
        self.cmd_btn.clicked.connect(self._show_commands)
        self.install_btn = QPushButton("Install")
        self.install_btn.clicked.connect(self._start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip(
            "Interrupts the running pip or conda command (conda rolls its "
            "transaction back) and installs nothing further."
        )
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.cmd_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.close_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addWidget(self.install_btn)
        layout.addLayout(buttons)

        if not self._missing and not self._openmp_pending:
            self.install_btn.setEnabled(False)

    # -- helpers ----------------------------------------------------------- #
    def _selected(self) -> list[Dependency]:
        return [
            dep for _, (cb, dep) in self._checks.items()
            if dep.required or cb.isChecked()
        ]

    def _append(self, text: str) -> None:
        self.log.appendPlainText(text)
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _show_commands(self) -> None:
        deps = self._selected()
        body = "\n\n".join(d.install_command_str(self._env) for d in deps) \
            or "(nothing to install)"
        QMessageBox.information(
            self, "Install commands",
            "You can also run these in a terminal:\n\n" + body,
        )

    def _running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _begin(self, worker: _InstallWorker) -> None:
        """Wires a worker to the log and the status line, and starts it."""
        self.progress.show()
        self.status.setText("starting...")
        self.status.show()
        self.stop_btn.setText("Stop")
        self.stop_btn.setEnabled(True)
        self._worker = worker
        worker.line.connect(self._append)
        worker.status.connect(self.status.setText)
        worker.pkg_started.connect(
            lambda name: self._append(f"\n=== Installing {name} ===")
        )
        worker.start()

    def _end(self) -> None:
        self.progress.hide()
        self.status.hide()
        self.stop_btn.setEnabled(False)
        self.stop_btn.setText("Stop")

    # -- stopping ---------------------------------------------------------- #
    def _stop(self) -> None:
        if self._running():
            self.stop_btn.setEnabled(False)
            self.stop_btn.setText("Stopping…")
            self.status.setText("stopping: waiting for the command to roll back...")
            self._worker.request_stop()

    def reject(self) -> None:
        # Close, or Escape, while installing: stop first, close when the
        # command has rolled back. Never leave conda running behind a closed
        # window, and never kill the thread (see openmp_macos / PyMod notes:
        # a Python thread terminated mid-interpreter takes the GIL with it).
        if self._running():
            self._close_when_done = True
            self._stop()
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._running():
            event.ignore()
            self.reject()
            return
        super().closeEvent(event)

    # -- actions ----------------------------------------------------------- #
    def _start(self) -> None:
        deps = self._selected()
        # Nothing to install is still worth running when only the OpenMP fix is pending.
        if not deps and not self._openmp_pending:
            self.reject()
            return
        self.install_btn.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.cmd_btn.setEnabled(False)
        if self.gpu_reinstall_btn is not None:
            self.gpu_reinstall_btn.setEnabled(False)
        for cb, _ in self._checks.values():
            cb.setEnabled(False)

        worker = _InstallWorker(deps)
        worker.done.connect(self._on_done)
        self._begin(worker)

    def _on_done(self, success: bool, failed: list) -> None:
        self._end()
        self.close_btn.setEnabled(True)
        self.cmd_btn.setEnabled(True)
        if self.gpu_reinstall_btn is not None:
            self.gpu_reinstall_btn.setEnabled(True)
        self.installed_ok = all_required_present()

        # Re-read the OpenMP state: the worker may just have changed it.
        self._openmp_pending = openmp_macos.needs_unify()
        if self._openmp_label is not None:
            self._openmp_label.setText(openmp_macos.status_line())

        if self._worker is not None and self._worker.stopped:
            self._append("\nInstallation stopped. Nothing was left half-installed.")
            self.install_btn.setEnabled(True)
            for cb, dep in self._checks.values():
                cb.setEnabled(not dep.required)
            if self._close_when_done:
                super().reject()
            return

        if success and self.installed_ok:
            self._append(
                "\nAll required dependencies are installed. If the plugin does "
                "not open immediately, restart PyMOL once."
            )
            QMessageBox.information(
                self, "Done",
                "Required dependencies installed successfully.\n\n"
                "If PyPMNet does not open right away, restart PyMOL once.",
            )
            self.accept()
        else:
            self.install_btn.setEnabled(True)
            QMessageBox.warning(
                self, "Some installs failed",
                "These required packages could not be installed:\n  - "
                + "\n  - ".join(failed or ["(unknown)"])
                + "\n\nCheck the log above. You may need to run the pip "
                  "commands in a terminal with the right permissions.",
            )

    def _start_gpu_reinstall(self) -> None:
        self.install_btn.setEnabled(False)
        self.gpu_reinstall_btn.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.cmd_btn.setEnabled(False)

        # force=True: whatever torch is already on disk satisfies the bare
        # "torch" spec just fine, so without it pip would see the install as
        # already satisfying the spec and skip it entirely — the index
        # change alone would never take effect.
        dep = Dependency(
            "torch", "PyTorch (CUDA)", ["torch"],
            required=True, index_url=TORCH_CUDA_INDEX, force=True,
            note="Reinstalling with CUDA support (NVIDIA GPU detected).",
        )
        self._gpu_dep = dep
        worker = _InstallWorker([dep], apply_openmp=False)
        worker.done.connect(self._on_gpu_reinstall_done)
        self._begin(worker)

    def _on_gpu_reinstall_done(self, success: bool, failed: list) -> None:
        self._end()
        self.close_btn.setEnabled(True)
        self.cmd_btn.setEnabled(True)
        self.install_btn.setEnabled(bool(self._missing) or self._openmp_pending)
        self._torch_gpu_mismatch = torch_build_mismatches_gpu()

        if self._worker is not None and self._worker.stopped:
            self._append("\nReinstallation stopped.")
            self.gpu_reinstall_btn.setEnabled(True)
            if self._close_when_done:
                super().reject()
            return

        if success:
            self._append("\nPyTorch reinstalled with CUDA support.")
            QMessageBox.information(
                self, "Done",
                "PyTorch was reinstalled with CUDA support.\n\n"
                "Restart PyMOL for it to take effect — the CPU-only build is "
                "already loaded in this session's memory, so the \"Use GPU\" "
                "checkbox will not pick it up until then.",
            )
            self.gpu_reinstall_btn.setEnabled(False)
            self.gpu_reinstall_btn.setText("PyTorch (GPU) installed — restart PyMOL")
        else:
            self.gpu_reinstall_btn.setEnabled(True)
            QMessageBox.warning(
                self, "Reinstall failed",
                "Could not reinstall PyTorch with CUDA support. Check the "
                "log above — you can also run the command yourself:\n\n"
                + self._gpu_dep.install_command_str(self._env),
            )


# --------------------------------------------------------------------------- #
# Entry points used by plugin.py
# --------------------------------------------------------------------------- #
def ensure_required(parent=None) -> bool:
    """
    Return True if every *required* dependency is importable.

    If something is missing, open the installer dialog first and re-check after
    it closes. Used to gate the main GUI so it never imports torch/rdkit/etc.
    before they exist.
    """
    if all_required_present():
        return True
    DependencyInstallerDialog(parent).exec_()
    return all_required_present()


def open_installer(parent=None) -> None:
    """Always open the installer/checker dialog (bound to its own menu item)."""
    DependencyInstallerDialog(parent).exec_()

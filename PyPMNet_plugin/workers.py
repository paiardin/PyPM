"""How many scoring workers this machine should run by default. [PLUGIN]

Why this exists
---------------
`screening.run_screening` fans out with `multiprocessing.Pool(cpus)`, and the dialog
used to open that spin box on **1** every time: the value was read as
`getattr(self, "selected_cpus", 1)` and nothing persisted it, so every new PyMOL session
started single-process on a multi-core machine. Measured 3 Nov 2026 on an M1 Pro
(10 cores), 200 DEKOIS decoys against `1eve_E20_16`:

    workers   1      4      8      10
    wall      40.6s  12.5s  8.8s   9.3s
    speedup   1.00x  3.24x  4.60x  4.38x

So the cost of that `1` was a factor of 4.6, and nobody was told.

Why not simply hardcode 8
-------------------------
8 is right for THIS machine and wrong almost everywhere else. Three reasons the number
has to be asked of the machine rather than carried around:

* **Not every core is equal.** The M1 Pro's 10 cores are 8 performance + 2 efficiency.
  10 workers lost to 8 above because the run cannot finish until the two on the slow
  cores finish. `openmp_macos.thread_budget()` reached the same conclusion for the
  modeling step by a different route (26.9 s with 8 threads against 34.5 s with 10).
* **Hyperthreading lies.** On Intel/AMD, `os.cpu_count()` counts logical processors, so
  an 8-core chip reports 16. Scoring is pure computation and gains nothing from the
  second thread of a core; it only adds contention.
* **A container is not its host.** On a cluster node `os.cpu_count()` reports the host's
  cores even when the job owns two of them.

Bias
----
Every branch below degrades to something **conservative**, because the two errors are not
symmetric: too few workers is a slower run the user can fix in the spin box, too many is
contention or swapping, which is worse than not having raised it at all. A platform we
cannot interrogate therefore gets the cautious answer, never an optimistic guess.

Nothing here changes a score. It changes how many processes divide the same work.
See `openmp_macos` for the *other* parallelism (torch's thread pool during modeling),
which is a separate budget on purpose: lifting both at once oversubscribes the machine.
"""

from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from typing import NamedTuple

# Resident memory of one screening worker, measured 4 Nov 2026 in PyMOL's own python:
# `import screening` costs 79 MB now that `pharmacophore_model` imports `pmnet.typing`
# (and with it torch) only under TYPE_CHECKING; before that change it was 248 MB.
# Rounded up for the model and the ligand that follow, with the same margin as before.
WORKER_RSS_MB = 110

# Left to PyMOL itself, the pharmacophore model in the parent process, and the OS.
# PyMOL with a loaded structure and the plugin's windows is comfortably over 1 GB.
RESERVED_RAM_MB = 3072

# Never propose more than this by default, however large the machine. A bigger pool
# still has to ship every molecule through a pipe and collect every result in one
# parent; past this the parent is the bottleneck, not the cores.
MAX_DEFAULT_WORKERS = 16


@lru_cache(maxsize=None)
def _sysctl_int(key: str) -> int | None:
    """One integer `sysctl` key, or None when it is missing or unreadable.

    Cached: the dialog asks for the default and for the tooltip text, each of which walks
    this module, and a cold pass spawned six `sysctl` processes for 78 ms of lag every
    time the Screening Settings window opened. Core counts and installed RAM do not
    change while PyMOL is running.
    """
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", key],
            capture_output=True, text=True, timeout=5, check=False,
        )
        value = int(out.stdout.strip())
        return value if value > 0 else None
    except Exception:
        return None


def _macos_cores() -> tuple[int, bool] | None:
    """(cores, performance_only) on a Mac, or None if sysctl could not be read.

    `hw.perflevel0.physicalcpu` is the performance-core count and exists only on Apple
    Silicon, which is exactly the distinction that made 8 beat 10 above. When it answers,
    the efficiency cores are excluded from the count and `performance_only` is True.
    Intel Macs have no perflevel keys and fall through to `hw.physicalcpu`, which already
    excludes hyperthreads but names no spare class of core.
    """
    perf = _sysctl_int("hw.perflevel0.physicalcpu")
    if perf is not None:
        return perf, True
    physical = _sysctl_int("hw.physicalcpu")
    if physical is not None:
        return physical, False
    return None


@lru_cache(maxsize=1)
def _linux_cores() -> int | None:
    """Cores this process may actually use, halved when SMT is on; None if unreadable.

    `sched_getaffinity` is what respects `taskset` and a cpuset, so a job pinned to two
    CPUs of a 64-core node sees two. It does NOT see a cgroup v2 CPU *quota*, which is a
    time budget rather than a mask; a run under such a quota will simply be throttled.
    """
    try:
        allowed = len(os.sched_getaffinity(0))
    except Exception:
        return None
    if allowed <= 0:
        return None
    try:
        with open("/sys/devices/system/cpu/smt/active") as fh:
            if fh.read().strip() == "1":
                allowed = max(1, allowed // 2)
    except Exception:
        pass  # no SMT knob: treat what we were given as real cores
    return allowed


class CoreInfo(NamedTuple):
    """What we managed to learn about this machine's cores.

    `headroom` is how many of `count` to leave to the parent process and the UI, and it
    depends on HOW the count was obtained, not on its size. The mistake worth naming:
    on Apple Silicon `count` is already only the performance cores, and the efficiency
    cores the plugin refuses to score on are exactly the slack the parent needs — so
    subtracting two more there would give 6 on a machine measured fastest at 8.
    """

    count: int
    kind: str
    headroom: int


def core_info() -> CoreInfo:
    """Cores worth putting a scoring worker on, and how much to hold back. count >= 1.

    Windows has no stdlib way to tell physical cores from logical ones without psutil,
    which the plugin does not require. Rather than trust a count that doubles on any
    hyperthreaded chip, the fallback halves it and says so: under-using a rare non-SMT
    machine costs a slower run the spin box can fix, while over-committing an ordinary
    SMT one costs contention and WORKER_RSS_MB per phantom worker. If that proves too cautious
    for real Windows users, `GetLogicalProcessorInformationEx` can count physical cores
    through ctypes and belongs here.
    """
    if sys.platform == "darwin":
        found = _macos_cores()
        if found is not None:
            cores, performance_only = found
            # Apple Silicon: the efficiency cores are already excluded and serve as the
            # parent's slack. Intel Macs have no such class, so they keep one core back.
            if performance_only:
                return CoreInfo(cores, "performance cores", 0)
            return CoreInfo(cores, "physical cores", 1)
    elif sys.platform.startswith("linux"):
        cores = _linux_cores()
        if cores is not None:
            return CoreInfo(cores, "available cores", 1)
    logical = max(1, int(os.cpu_count() or 1))
    return CoreInfo(max(1, logical // 2), "cores (hyperthreading assumed)", 1)


def usable_cores() -> int:
    """Cores worth putting a scoring worker on, before headroom. Always >= 1."""
    return core_info().count


@lru_cache(maxsize=1)
def total_ram_mb() -> int | None:
    """Physical RAM in MB, or None when it cannot be read.

    Total, not free: a default must be the same on Monday and Friday, and free memory at
    the instant the dialog opens says more about the user's browser than about the run.
    `RESERVED_RAM_MB` is what turns the total into a usable figure.
    """
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            return int(out.stdout.strip()) // (1024 * 1024)
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) // 1024
            return None
        if os.name == "nt":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys) // (1024 * 1024)
    except Exception:
        return None
    return None


def ram_budget() -> int | None:
    """How many workers the RAM allows, or None when the RAM could not be read."""
    total = total_ram_mb()
    if not total:
        return None
    return max(1, (total - RESERVED_RAM_MB) // WORKER_RSS_MB)


def default_workers() -> int:
    """The number the screening dialog should open on. Always >= 1.

    Cores minus the headroom that `core_info` chose for how the count was obtained,
    capped by the RAM and by `MAX_DEFAULT_WORKERS`. Two cores or fewer get one worker
    whatever the arithmetic says: the parent has to feed every task and collect every
    result, and on such a machine it is competing for the only core there is.
    """
    info = core_info()
    budget = 1 if info.count <= 2 else max(1, info.count - info.headroom)
    allowed_by_ram = ram_budget()
    if allowed_by_ram is not None:
        budget = min(budget, allowed_by_ram)
    return max(1, min(budget, MAX_DEFAULT_WORKERS))


def explain() -> str:
    """One line for the tooltip and the screening log: the number and where it came from."""
    info = core_info()
    chosen = default_workers()
    note = f"default {chosen} of {info.count} {info.kind}"
    allowed_by_ram = ram_budget()
    if allowed_by_ram is not None and allowed_by_ram < info.count:
        note += f"; RAM allows {allowed_by_ram} ({total_ram_mb()} MB total)"
    return note

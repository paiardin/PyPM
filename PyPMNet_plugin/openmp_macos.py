"""
macOS only: remove the duplicate OpenMP runtime so modeling can use all cores.

Background
----------
The installer pip-installs PyTorch into PyMOL's own Python. The macOS torch
wheel vendors **Intel** OpenMP (`libiomp5.dylib`), while PyMOL.app ships **LLVM**
OpenMP (`libomp.dylib`) -- and PyMOL's numpy already loads the latter. With two
OpenMP runtimes in one process, PyMOL segfaults (SIGSEGV in
`__kmp_suspend_initialize_thread`) the moment torch spawns its CPU thread pool.

The historical workaround was to cap torch at one thread, which avoids the pool
entirely. It is stable but costs ~3.6x on the pharmacophore modeling, which is
~95% CNN inference.

Note that PyMOL itself already exposes `Contents/lib/libiomp5.dylib` as a
*symlink* to `libomp.dylib`: on PyMOL's side there is only ever ONE runtime,
published under both names. The genuine duplicate is torch's own vendored copy.
Pointing that copy at PyMOL's `libomp` collapses the two runtimes back into one,
which removes the crash and lets modeling use every core. This is the same
substitution conda-forge performs routinely for its own torch builds.

Safety model
------------
`unify()` never overwrites anything: each replaced file is first renamed to
`<name>.pypmnet-orig`, so `restore()` can always put the original back.

Two different questions are answered from two different places:

* "May torch spawn a thread pool *now*?" -- `is_unified()` -- is answered from
  memory, never from the files. It asks dyld which OpenMP images are mapped
  into this process. The files only describe what the *next* PyMOL would
  load, and they can disagree with the running process in both directions:
  `unify()` applied from the installer after torch was already imported with
  the Intel copy, or a torch living somewhere the disk scan never looked. In
  both cases the files said "safe" while two runtimes were loaded, and the
  pool crashed PyMOL. Anything the process cannot determine counts as unsafe:
  `recommended_threads()` returns 1 unless torch is imported and exactly one
  runtime is mapped.

* "Does the install need fixing?" -- `needs_unify()` -- is answered from
  disk, because disk is what `unify()` changes. The scan starts from where
  torch is actually importable, not only from sysconfig's purelib.

Links are *relative* whenever torch lives inside PyMOL.app, so renaming or
moving the app as a whole keeps `import torch` working. `repair_links()`
re-points the links an older version left behind (absolute, hence dangling
after a rename) and is cheap enough to run at every plugin launch, before
torch is imported.
"""
from __future__ import annotations

import contextlib
import ctypes
import glob
import importlib.util
import os
import re
import shlex
import sys
import sysconfig

# Suffix appended to the original Intel OpenMP library when we replace it.
BACKUP_SUFFIX = ".pypmnet-orig"

_LIBIOMP_PATTERNS = (
    # torch's own lib dir, and the delocate-style vendored dirs pip wheels use
    # (torch's macOS wheel puts the copy that actually gets loaded in
    # functorch/.dylibs, not torch/lib -- so match both shapes generically).
    os.path.join("*", "lib", "libiomp5*.dylib"),
    os.path.join("*", ".dylibs", "libiomp5*.dylib"),
    # Native arm64 torch wheels vendor LLVM's libomp instead of Intel's: a
    # second copy of the *same* runtime is still a second runtime. Scoped to
    # torch's own directories so no unrelated package's libomp is rewritten.
    os.path.join("torch", "lib", "libomp*.dylib"),
    os.path.join("torch", ".dylibs", "libomp*.dylib"),
    os.path.join("functorch", ".dylibs", "libomp*.dylib"),
)

# Packages whose macOS wheels vendor an OpenMP runtime. Their *importable*
# location seeds the disk scan, so a torch outside sysconfig's purelib (a user
# site, a --target dir, a second site-packages earlier on sys.path) is found
# as well -- that is the torch that will actually be loaded.
_VENDORING_PACKAGES = ("torch", "functorch")

# Basenames an OpenMP runtime is shipped under on macOS: LLVM (libomp,
# libomp5), Intel (libiomp5, libiomp5md) and GCC (libgomp.1). Anchored on
# ".dylib" so a backup we renamed is never mistaken for a live copy, and tight
# enough to leave libomptarget alone.
_OPENMP_BASENAME = re.compile(
    r"^lib(?:omp|omp5|iomp5|iomp5md|gomp)(?:[.-]\d+)*\.dylib$"
)


def is_supported() -> bool:
    """True only on macOS, where the duplicate-runtime problem exists."""
    return sys.platform == "darwin"


# --------------------------------------------------------------------------- #
# Where things are on disk
# --------------------------------------------------------------------------- #
def pymol_libomp() -> str | None:
    """Absolute, resolved path of PyMOL's LLVM OpenMP, or None if this build lacks it."""
    if not is_supported():
        return None
    candidate = os.path.normpath(
        os.path.join(os.path.dirname(sys.executable), "..", "lib", "libomp.dylib")
    )
    return os.path.realpath(candidate) if os.path.isfile(candidate) else None


def _search_roots() -> list[str]:
    """site-packages-like directories to scan: sysconfig's, plus wherever
    torch and functorch are importable from (that one is authoritative)."""
    roots: list[str] = []
    paths = sysconfig.get_paths()
    for key in ("purelib", "platlib"):
        if paths.get(key):
            roots.append(paths[key])
    for name in _VENDORING_PACKAGES:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            spec = None
        for location in (spec.submodule_search_locations or ()) if spec else ():
            roots.append(os.path.dirname(location))
    unique: list[str] = []
    seen: set[str] = set()
    for root in roots:
        key = os.path.realpath(root)
        if key not in seen and os.path.isdir(root):
            seen.add(key)
            unique.append(root)
    return unique


def _candidate_paths() -> list[str]:
    """Every vendored libiomp5 location -- real file, link, or dangling link."""
    found: set[str] = set()
    for root in _search_roots():
        for pattern in _LIBIOMP_PATTERNS:
            for path in glob.glob(os.path.join(root, pattern)):
                if os.path.islink(path) or os.path.isfile(path):
                    found.add(path)
    return sorted(found)


def _bundle_root(libomp: str) -> str:
    """The `Contents` directory of the PyMOL.app that owns `libomp`."""
    return os.path.dirname(os.path.dirname(libomp))


def _link_target(libomp: str, path: str) -> str:
    """What the link at `path` must point to.

    Relative when the link lives inside the same PyMOL.app as libomp, so the
    bundle can be renamed or moved as a whole and the link still resolves.
    Absolute otherwise (a torch in a user site, say), where no relative path
    would survive either side moving.
    """
    link_dir = os.path.realpath(os.path.dirname(path))
    bundle = _bundle_root(libomp)
    try:
        inside = os.path.commonpath([bundle, link_dir]) == bundle
    except ValueError:
        inside = False
    return os.path.relpath(libomp, link_dir) if inside else libomp


def _link_ok(path: str, libomp: str) -> bool:
    """A link that resolves to libomp *and* is written the way we write it now."""
    try:
        return (
            os.path.islink(path)
            and os.path.exists(path)
            and os.path.samefile(path, libomp)
            and os.readlink(path) == _link_target(libomp, path)
        )
    except OSError:
        return False


def _relink(path: str, libomp: str) -> None:
    """Replace the link at `path` (never a real file) with one at libomp.

    Built beside the old link and swapped in with one rename, so an
    interruption never leaves torch without its library.
    """
    tmp = path + ".pypmnet-new"
    with contextlib.suppress(FileNotFoundError):
        os.remove(tmp)
    os.symlink(_link_target(libomp, path), tmp)
    os.replace(tmp, path)


def duplicate_runtimes() -> list[str]:
    """Vendored Intel OpenMP copies that are still *real files*.

    A copy we already redirected is a symlink, so it is not reported here. An
    empty list means no second runtime would be loaded from these files.
    """
    if not is_supported():
        return []
    return [
        p for p in _candidate_paths()
        if not os.path.islink(p) and os.path.isfile(p)
    ]


def stale_links() -> list[str]:
    """Links from an earlier `unify()` that must be rewritten.

    Dangling (PyMOL.app was renamed or moved after the fix: `import torch`
    fails with a dyld error until they are re-pointed), resolving elsewhere,
    or absolute where a relative link is wanted so the *next* rename does not
    break them either.
    """
    libomp = pymol_libomp()
    if libomp is None:
        return []
    return [p for p in _candidate_paths() if os.path.islink(p) and not _link_ok(p, libomp)]


def dangling_links() -> list[str]:
    """The subset of `stale_links()` that no longer resolves at all."""
    return [p for p in stale_links() if not os.path.exists(p)]


def needs_unify() -> bool:
    """True if the files on disk still need `unify()`: a duplicate copy or a
    stale link. This is the installer's question; `is_unified()` is torch's."""
    if not is_supported() or pymol_libomp() is None:
        return False
    return bool(duplicate_runtimes() or stale_links())


# --------------------------------------------------------------------------- #
# What is loaded in this process
# --------------------------------------------------------------------------- #
def _loaded_images() -> list[str] | None:
    """Paths of every Mach-O image dyld has mapped into this process, or None
    when dyld cannot be asked (never on a real macOS; the fallback is 'unsafe')."""
    try:
        dyld = ctypes.CDLL(None)
        count = dyld._dyld_image_count
        count.restype = ctypes.c_uint32
        count.argtypes = []
        name = dyld._dyld_get_image_name
        name.restype = ctypes.c_char_p
        name.argtypes = [ctypes.c_uint32]
        images: list[str] = []
        for i in range(count()):
            raw = name(i)
            if raw:
                images.append(os.fsdecode(raw))
        return images
    except (OSError, AttributeError, UnicodeDecodeError):
        return None


def loaded_runtimes() -> list[str] | None:
    """Distinct OpenMP runtimes mapped into this process right now, or None if
    that cannot be read.

    One entry per real file: PyMOL's `libiomp5.dylib -> libomp.dylib` and a
    redirected torch copy both collapse onto `libomp.dylib`. Two entries mean
    two runtimes, whatever the files on disk say.
    """
    if not is_supported():
        return []
    images = _loaded_images()
    if images is None:
        return None
    return sorted({
        os.path.realpath(p) for p in images
        if _OPENMP_BASENAME.match(os.path.basename(p))
    })


def is_unified() -> bool:
    """True if it is safe to let torch spawn a multithreaded pool *in this process*.

    Judged on what dyld has mapped, never on the files: the files describe
    the next PyMOL, not this one. Until torch is imported nothing is loaded
    that could tell, so the answer is False; so is "dyld could not be asked".
    """
    if not is_supported():
        return True
    if "torch" not in sys.modules:
        return False
    runtimes = loaded_runtimes()
    return runtimes is not None and len(runtimes) <= 1


def thread_budget() -> int:
    """Threads modeling gets once a single runtime is confirmed.

    Two cores are left to the UI and to macOS: on Apple Silicon those are the
    efficiency cores, and measurements on an M1 Pro (10 cores) showed 8
    threads beating 10 (26.9 s vs 34.5 s), because the OpenMP pool waits on
    its slowest worker.
    """
    return max(1, (os.cpu_count() or 2) - 2)


def recommended_threads() -> int | None:
    """Threads modeling may use, or None to leave torch's default untouched.

    Returns 1 whenever a second runtime is mapped in this process, or when
    that cannot be established -- multithreading would segfault PyMOL there.
    """
    if not is_supported():
        return None  # Linux/Windows: torch's own default is already correct.
    if not is_unified():
        return 1
    return thread_budget()


@contextlib.contextmanager
def modeling_threads():
    """Raise torch's thread count for the duration of one modeling run.

    Scoped on purpose. The plugin keeps `OMP_NUM_THREADS=1` as a *global*
    default (set in plugin.py before torch loads) because screening fans out
    with `multiprocessing.Pool(cpus)`; a global lift would give every worker a
    full thread pool and oversubscribe the machine. Only the CNN inference,
    which runs alone in a single worker thread, opts back in.

    The decision is taken *after* torch is imported, on the runtimes that are
    mapped at that moment.
    """
    if not is_supported():
        yield None
        return
    try:
        import torch
    except ImportError:
        yield None
        return
    n = recommended_threads()
    if n is None:
        yield None
        return
    previous = torch.get_num_threads()
    if n != previous:
        torch.set_num_threads(n)
    try:
        yield n
    finally:
        torch.set_num_threads(previous)


# --------------------------------------------------------------------------- #
# Changing the files
# --------------------------------------------------------------------------- #
def _rel(path: str) -> str:
    """Path as shown in the log: relative to its site-packages.

    Resolves the directory, not the path itself: `path` is usually a link to
    libomp, and following it would land outside site-packages.
    """
    where = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
    for root in _search_roots():
        real_root = os.path.realpath(root)
        if where.startswith(real_root + os.sep):
            return os.path.relpath(where, real_root)
    return path


def manual_commands() -> list[str]:
    """Shell equivalent of `unify()`, for when site-packages needs admin rights."""
    libomp = pymol_libomp()
    if libomp is None:
        return []
    cmds = [
        f"mv {shlex.quote(p)} {shlex.quote(p + BACKUP_SUFFIX)} && "
        f"ln -s {shlex.quote(_link_target(libomp, p))} {shlex.quote(p)}"
        for p in duplicate_runtimes()
    ]
    cmds += [
        f"rm -f {shlex.quote(p)} && "
        f"ln -s {shlex.quote(_link_target(libomp, p))} {shlex.quote(p)}"
        for p in stale_links()
    ]
    return cmds


def _fail(emit, path: str, exc: OSError) -> None:
    emit(f"[OpenMP] FAILED on {path}: {exc}")
    emit("[OpenMP] Modeling stays at 1 thread. To apply it manually, run:")
    for cmd in manual_commands():
        emit("  " + cmd)


def unify(log=None) -> tuple[bool, int]:
    """Redirect every vendored Intel OpenMP copy at PyMOL's libomp, and rewrite
    any link an earlier run left absolute or dangling.

    Returns (ok, n_changed). Idempotent: with nothing left to do it reports
    success without touching the filesystem. Never raises.
    """
    emit = log or (lambda _msg: None)
    if not is_supported():
        return True, 0

    libomp = pymol_libomp()
    if libomp is None:
        emit("[OpenMP] PyMOL's libomp.dylib was not found; leaving torch at 1 thread.")
        return False, 0

    duplicates = duplicate_runtimes()
    stale = stale_links()
    if not duplicates and not stale:
        emit("[OpenMP] Single OpenMP runtime already -- nothing to do.")
        return True, 0

    changed = 0
    for path in duplicates:
        backup = path + BACKUP_SUFFIX
        try:
            if os.path.exists(backup):
                # A previous attempt left a backup; the current file is the one
                # to discard, so keep the untouched original as the backup.
                os.remove(path)
            else:
                os.rename(path, backup)
            os.symlink(_link_target(libomp, path), path)
            changed += 1
            emit(f"[OpenMP] {_rel(path)} -> libomp.dylib")
        except OSError as exc:
            # Roll this one back so we never leave a package without its library.
            if not os.path.lexists(path) and os.path.exists(backup):
                with contextlib.suppress(OSError):
                    os.rename(backup, path)
            _fail(emit, path, exc)
            return False, changed

    for path in stale:
        try:
            _relink(path, libomp)
            changed += 1
            emit(f"[OpenMP] re-pointed {_rel(path)} at libomp.dylib")
        except OSError as exc:
            _fail(emit, path, exc)
            return False, changed

    when = (
        "after the next PyMOL restart (this session already loaded PyTorch)"
        if "torch" in sys.modules else "from the next modeling run"
    )
    emit(
        f"[OpenMP] Unified {changed} OpenMP runtime(s). Pharmacophore modeling "
        f"will use {thread_budget()} threads {when}."
    )
    return True, changed


def repair_links(log=None) -> int:
    """Re-point stale links only; a real Intel copy is left alone (that is
    `unify()`, applied from the installer on request).

    Meant for plugin launch, before torch is imported: after PyMOL.app is
    renamed or moved, the links an earlier `unify()` left behind dangle and
    `import torch` dies with a dyld error. A few stat() calls when there is
    nothing to do. Returns the number of links rewritten; never raises.
    """
    emit = log or (lambda _msg: None)
    if not is_supported():
        return 0
    libomp = pymol_libomp()
    if libomp is None:
        return 0
    fixed = 0
    for path in stale_links():
        try:
            _relink(path, libomp)
            fixed += 1
            emit(f"[OpenMP] re-pointed {_rel(path)} at libomp.dylib")
        except OSError as exc:
            emit(f"[OpenMP] could not re-point {path}: {exc}")
    return fixed


def restore(log=None) -> tuple[bool, int]:
    """Undo `unify()`, putting the original Intel OpenMP copies back."""
    emit = log or (lambda _msg: None)
    if not is_supported():
        return True, 0
    restored = 0
    ok = True
    for root in _search_roots():
        for pattern in _LIBIOMP_PATTERNS:
            for backup in glob.glob(os.path.join(root, pattern + BACKUP_SUFFIX)):
                original = backup[: -len(BACKUP_SUFFIX)]
                try:
                    if os.path.islink(original):
                        os.remove(original)
                    os.rename(backup, original)
                    restored += 1
                    emit(f"[OpenMP] restored {os.path.relpath(original, root)}")
                except OSError as exc:
                    emit(f"[OpenMP] FAILED to restore {original}: {exc}")
                    ok = False
    return ok, restored


def status_line() -> str:
    """One-line summary for the installer dialog."""
    if not is_supported():
        return ""
    if pymol_libomp() is None:
        return "OpenMP: PyMOL's libomp.dylib not found — modeling runs on 1 thread."
    duplicates = duplicate_runtimes()
    if duplicates:
        return (
            f"OpenMP: {len(duplicates)} duplicate runtime(s) from the PyTorch "
            "wheel — modeling is capped at 1 thread (about 3.6x slower)."
        )
    dangling = dangling_links()
    if dangling:
        return (
            f"OpenMP: {len(dangling)} link(s) from an earlier fix point at a "
            "PyMOL.app path that no longer exists (was the app renamed or moved?) "
            "— PyTorch cannot load until they are re-pointed."
        )
    if stale_links():
        return (
            "OpenMP: the fix is in place with absolute links — rewrite them as "
            "relative so renaming PyMOL.app keeps working."
        )
    budget = thread_budget()
    if "torch" not in sys.modules:
        return f"OpenMP: single runtime ✓ — modeling will use {budget} threads."
    runtimes = loaded_runtimes()
    if runtimes is None:
        return (
            "OpenMP: could not read which libraries this session loaded — "
            "modeling stays at 1 thread."
        )
    if len(runtimes) <= 1:
        return f"OpenMP: single runtime ✓ — modeling uses {budget} threads."
    return (
        f"OpenMP: fixed on disk, but this PyMOL session already loaded "
        f"{len(runtimes)} runtimes — modeling stays at 1 thread until PyMOL "
        "is restarted."
    )

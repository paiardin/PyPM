import os
import re
import sys


def _find_openbabel_libdir():
    """
    Return the bundled OpenBabel format-plugin directory, or None if not found.

    PyMOL ships the format plugins under Contents/lib/openbabel/<version>/. The
    <version> subdir name is not stable across PyMOL / conda-forge builds (a
    conda-installed OpenBabel may land a different version there), so we discover
    it instead of hard-coding "3.1.0": pick the version dir that actually holds
    plugin shared libraries, and the highest version if several are present.
    """
    lib_root = os.path.normpath(os.path.join(
        os.path.dirname(sys.executable),  # .../PyMOL.app/Contents/bin
        "..", "lib", "openbabel",
    ))
    try:
        version_dirs = [
            os.path.join(lib_root, name)
            for name in os.listdir(lib_root)
            if os.path.isdir(os.path.join(lib_root, name))
        ]
    except OSError:
        return None
    if not version_dirs:
        return None

    def _has_plugins(d):
        try:
            return any(n.endswith((".so", ".dylib")) for n in os.listdir(d))
        except OSError:
            return False

    def _version_key(d):
        return tuple(int(x) for x in re.findall(r"\d+", os.path.basename(d)))

    candidates = [d for d in version_dirs if _has_plugins(d)] or version_dirs
    return max(candidates, key=_version_key)


# macOS only: OMP_NUM_THREADS=1 is the safe *global* default for this process.
#
# Two reasons, and they are independent:
#  1. If the pip PyTorch wheel's vendored Intel OpenMP (libiomp5.dylib) is still
#     present alongside PyMOL's LLVM OpenMP (libomp.dylib), the two runtimes
#     collide the moment torch spawns its CPU thread pool and PyMOL segfaults
#     (SIGSEGV in __kmp_suspend_initialize_thread). One thread never creates the
#     pool. openmp_macos.unify() removes that duplicate; until it has run, this
#     cap is what keeps PyMOL alive.
#  2. Even once unified, screening fans out with multiprocessing.Pool(cpus), so a
#     process-wide thread pool would oversubscribe the machine.
#
# The pharmacophore modeling opts back in for the duration of one run via
# openmp_macos.modeling_threads(), which raises torch's thread count at runtime
# *only* when dyld reports a single OpenMP runtime mapped in this process (the
# files on disk are not consulted for that: they describe the next PyMOL, not
# this one). torch.set_num_threads() overrides this env var at runtime, so the
# two coexist by design.
#
# These are read when the OpenMP runtime first initializes, so they MUST be set
# before torch is imported -- i.e. here, at plugin load, before the lazy gui
# import below. setdefault() means we never clobber a deliberate user value.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # OpenBabel ships its format plugins inside PyMOL.app; without pointing
    # BABEL_LIBDIR at them, plugin discovery returns empty/malformed strings and
    # pybel crashes with "not enough values to unpack" before any plugin code
    # runs. Discover the version-specific plugin dir rather than hard-coding it.
    # setdefault-style: never clobber a BABEL_LIBDIR the user set deliberately,
    # and don't set a bogus value if discovery finds nothing.
    if "BABEL_LIBDIR" not in os.environ:
        _ob_plugins = _find_openbabel_libdir()
        if _ob_plugins:
            os.environ["BABEL_LIBDIR"] = _ob_plugins

from pymol.plugins import addmenuitemqt

# NOTE: We must NOT import gui.py (or anything that pulls in torch / rdkit /
# omegaconf / molvoxel) at module load time. Those packages may not be
# installed yet, and PyMOL imports this module at startup. Importing them here
# would make the plugin fail to register and leave the user with no way to
# install them. Everything heavy is imported lazily, *after* the dependency
# check passes.

dialog = None


def __init_plugin__(app=None):
    # Single menu entry. It opens the workflow, installing any missing
    # dependencies first (see the gate in show_dialog). The installer can also
    # be re-opened later from the plugin window's Help menu.
    addmenuitemqt("PyPMNet", show_dialog)


def show_dialog():
    from . import dependencies

    # Gate the heavy GUI behind a dependency check. If required packages are
    # missing, this opens the installer; we only continue once they're present.
    if not dependencies.ensure_required(parent=None):
        return

    # macOS: if PyMOL.app was renamed or moved after the OpenMP fix was applied
    # by an older plugin version, torch's libiomp5 links point at a path that no
    # longer exists and `import torch` dies with a dyld error. Re-point them
    # (relatively, so the next rename is harmless) before anything imports
    # torch. A few stat() calls when there is nothing to do; never raises.
    if sys.platform == "darwin":
        from . import openmp_macos

        openmp_macos.repair_links(log=print)

    try:
        from .gui import PMNetGUI  # safe now: torch/rdkit/etc. are installed
    except Exception as exc:
        # Freshly installed compiled packages (e.g. torch) can occasionally
        # need a clean interpreter before they import. Guide the user instead
        # of dumping a traceback.
        from PyQt5.QtWidgets import QMessageBox

        if isinstance(exc, ModuleNotFoundError):
            # A module the dependency check does not know about: a restart alone
            # does not bring it, so say what is missing and where it belongs.
            text = (
                f"PyPMNet could not load: {exc}\n\n"
                "If you have just installed the dependencies, restart PyMOL "
                "once. If this message comes back, the package that provides "
                "the module has to be installed into PyMOL's own Python:\n\n"
                f"{sys.prefix}"
            )
        else:
            text = (
                "Dependencies are installed, but the plugin could not load yet:"
                f"\n\n{exc}\n\nPlease restart PyMOL and open PyPMNet again."
            )
        QMessageBox.warning(None, "PyPMNet", text)
        return

    global dialog
    if dialog is None:
        # PyMOL's main window as parent: the plugin window belongs to PyMOL and
        # goes away with it, while remaining a top-level window of its own.
        try:
            from pymol.gui import get_qtwindow
            pymol_window = get_qtwindow()
        except Exception:
            pymol_window = None
        dialog = PMNetGUI(parent=pymol_window)
    dialog.show()

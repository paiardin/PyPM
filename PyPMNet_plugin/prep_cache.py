"""Prepared 3D libraries kept between screenings. [PLUGIN]

Why this exists
---------------
Every screening used to prepare its library into a fresh temporary folder and delete it
when the results window closed (`gui.PreparedLibrary`). Screening the same catalogue
against a second model, or again after changing the feature selection, the weights or
the penalty, paid the whole preparation a second time. Measured 4 Nov 2026 on the dev Mac
with DEKOIS decoys: 260 ms per molecule when the input is already 3D, 6.2 s per molecule
when every molecule is regenerated at 10 conformers. On a 10,000-molecule catalogue that
is 43 minutes, or 17 hours, repaid on every run.

The preparation is deterministic: `generate_3d_conformers` seeds ETKDG with a fixed
`random_seed`, and two runs give byte-identical files in both modes (checked by MD5 over
200 and 22 output files). Reusing the files therefore changes no number in any result.

What the key is made of
-----------------------
A prepared library is reused only when everything that shaped it is the same:

* the source library: for every molecule file under the input (recursively, same
  extensions the preparation reads), its path relative to the input, its size and its
  modification time in nanoseconds. The input's own name and location do not count, so two
  folders with the same name but different files never collide, and a copy that keeps the
  timestamps is recognised. Size plus mtime is the same bet `make`, `rsync` and git's index
  make; hashing the contents would read the whole library (hundreds of MB) on every run;
* the three preparation settings the dialog exposes (`num_conformers`, `regenerate_all`,
  `uniform_conformers`); the others are defaults of `prepare_database_3d`;
* a fingerprint of the preparation code (`prepare_ligands.py`) and the RDKit version, so a
  change to the preparation invalidates every entry on its own.

Where it lives and how it is bounded
------------------------------------
Under the platform cache folder (`~/Library/Caches/PyPMNet/prepared_libraries` on macOS):
regenerable data, excluded from backups and from iCloud, never inside Documents and never
in `$TMPDIR` (which `PreparedLibrary.sweep_stale` cleans). `PYPMNET_PREP_CACHE_DIR`
overrides the folder; `PYPMNET_PREP_CACHE=0` disables the cache altogether.

An entry is `<key>/manifest.json` plus `<key>/molecules/`. A preparation writes into
`<key>.tmp-<pid>-<random>/` and the folder is renamed into place only when it is complete,
so a cancelled or crashed preparation never becomes an entry, and two PyMOL windows
preparing the same library at once cannot corrupt each other (the second to finish finds
the entry in place and drops its own copy). The total size is capped (2 GB by default);
past the cap the least recently used entries go first, never the one just made.

Nothing here touches the engine. A cache hit skips `prepare_database_3d`; everything
downstream reads the same files it would have read.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

FORMAT = 1
MANIFEST = "manifest.json"
MOLECULES = "molecules"
DEFAULT_MAX_MB = 2048
ENV_DIR = "PYPMNET_PREP_CACHE_DIR"
ENV_ENABLED = "PYPMNET_PREP_CACHE"
_STAGING_MARK = ".tmp-"

# Molecule files the preparation reads. Kept in step with
# `prepare_ligands.LIBRARY_EXTENSIONS` without importing it (that module imports RDKit).
LIBRARY_EXTENSIONS = (".sdf", ".mol", ".mol2", ".smi", ".smiles", ".ism", ".can")

# The fields of `prepare_ligands.PreparationResult` the GUI reads back after a
# preparation, in the order of its constructor. `cancelled` is not among them: a cancelled
# preparation is never committed.
_RESULT_FIELDS = ("total", "converted", "failed", "desalted", "stereo_expanded", "notes",
                  "repaired", "copied_unparsed", "topped_up", "truncated", "top_up_failed")


def enabled() -> bool:
    """False when `PYPMNET_PREP_CACHE` is 0/no/off; everything else means on."""
    return os.environ.get(ENV_ENABLED, "1").strip().lower() not in ("0", "no", "off", "false")


def default_cache_dir() -> Path:
    env = os.environ.get(ENV_DIR)
    if env:
        return Path(env).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "PyPMNet" / "prepared_libraries"


def library_signature(input_path, extensions=LIBRARY_EXTENSIONS) -> tuple[str, int]:
    """(sha256 hex, file count) of the molecule files under `input_path`.

    A directory is walked recursively; a single file is its own library. Each file counts
    by relative path, size and mtime (ns). Files with other extensions are ignored, as the
    preparation ignores them, so a README dropped next to the molecules changes nothing.
    """
    root = Path(input_path)
    exts = tuple(e.lower() for e in extensions)
    if root.is_file():
        files = [root]
        base = root.parent
    else:
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        base = root
    h = hashlib.sha256()
    for f in files:
        st = f.stat()
        h.update(f"{f.relative_to(base).as_posix()}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest(), len(files)


def code_fingerprint(prepare_ligands_path=None) -> str:
    """sha256 of the preparation code plus the RDKit version: either change invalidates all.

    The preparation code is `prepare_ligands.py` and, since 2 Dec 2026, `ionization.py`
    next to it (the charge state the records are written in), so a library prepared
    neutral is never served from the cache once records are ionised, nor the reverse.
    """
    path = Path(prepare_ligands_path) if prepare_ligands_path else (
        Path(__file__).resolve().parent / "src" / "pmnet" / "scoring" / "prepare_ligands.py")
    h = hashlib.sha256()
    try:
        h.update(path.read_bytes())
    except OSError:
        h.update(b"no-source")
    try:
        h.update(b"\0" + (path.parent / "ionization.py").read_bytes())
    except OSError:
        pass
    try:
        import rdkit
        version = str(rdkit.__version__)
    except Exception:
        version = "rdkit-unknown"
    h.update(b"\0" + version.encode())
    return h.hexdigest()


def cache_key(signature: str, settings: dict, fingerprint: str) -> str:
    """One name for one (library, settings, code) triple: 24 hex characters."""
    payload = json.dumps({"format": FORMAT, "signature": signature, "fingerprint": fingerprint,
                          "settings": {k: settings[k] for k in sorted(settings)}},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def result_to_manifest(result) -> dict:
    """The counters the GUI needs back, as plain JSON types."""
    out = {}
    for i, name in enumerate(_RESULT_FIELDS):
        value = result[i] if i < 4 else getattr(result, name, 0 if name != "notes" else [])
        if name == "failed":
            value = [[str(p), str(r)] for p, r in (value or [])]
        elif name == "notes":
            value = [str(n) for n in (value or [])]
        else:
            value = int(value)
        out[name] = value
    return out


def result_from_manifest(data: dict):
    """A `PreparationResult` rebuilt from `result_to_manifest`'s output."""
    from src.pmnet.scoring.prepare_ligands import PreparationResult
    failed = [(p, r) for p, r in data.get("failed", [])]
    return PreparationResult(
        int(data.get("total", 0)), int(data.get("converted", 0)), failed,
        int(data.get("desalted", 0)), cancelled=False,
        stereo_expanded=int(data.get("stereo_expanded", 0)), notes=list(data.get("notes", [])),
        repaired=int(data.get("repaired", 0)), copied_unparsed=int(data.get("copied_unparsed", 0)),
        topped_up=int(data.get("topped_up", 0)), truncated=int(data.get("truncated", 0)),
        top_up_failed=int(data.get("top_up_failed", 0)),
    )


def _dir_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


@dataclass
class CacheEntry:
    key: str
    root: Path            # <cache>/<key>
    manifest: dict

    @property
    def molecules(self) -> Path:
        return self.root / MOLECULES

    @property
    def created(self) -> str:
        return str(self.manifest.get("created", ""))

    @property
    def n_molecules(self) -> int:
        return int(self.manifest.get("result", {}).get("total", 0))

    @property
    def bytes(self) -> int:
        return int(self.manifest.get("bytes", 0))

    @property
    def last_used(self) -> float:
        try:
            return (self.root / MANIFEST).stat().st_mtime
        except OSError:
            return 0.0

    def source_label(self) -> str:
        return str(self.manifest.get("source", {}).get("path", ""))


class PreparedLibraryCache:
    """The on-disk cache. `None` from `open_default()` means «prepare into a temp as before»."""

    def __init__(self, root, max_bytes: int = DEFAULT_MAX_MB * 2 ** 20):
        self.root = Path(root)
        self.max_bytes = int(max_bytes)

    @classmethod
    def open_default(cls, max_mb: int | None = None):
        """The platform cache, or None when disabled or when its folder cannot be made."""
        if not enabled():
            return None
        root = default_cache_dir()
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / f".write-test-{os.getpid()}"
            probe.write_text("ok")
            probe.unlink()
        except OSError as e:
            print(f"[PyPMNet] prepared-library cache unavailable ({root}): {e}")
            return None
        return cls(root, (max_mb or DEFAULT_MAX_MB) * 2 ** 20)

    # ----------------------------------------------------------------- lookup
    def _read(self, key: str) -> CacheEntry | None:
        root = self.root / key
        try:
            data = json.loads((root / MANIFEST).read_text())
        except (OSError, ValueError):
            return None
        if not data.get("complete") or data.get("format") != FORMAT or not (root / MOLECULES).is_dir():
            return None
        return CacheEntry(key, root, data)

    def lookup(self, key: str) -> CacheEntry | None:
        """The complete entry for `key`, marked as used now; None otherwise."""
        entry = self._read(key)
        if entry is not None:
            try:
                os.utime(entry.root / MANIFEST, None)
            except OSError:
                pass
        return entry

    # ---------------------------------------------------------------- staging
    def stage(self, key: str) -> Path:
        """A fresh folder to prepare into; returns its `molecules/` path."""
        staging = self.root / f"{key}{_STAGING_MARK}{os.getpid()}-{uuid.uuid4().hex[:8]}"
        (staging / MOLECULES).mkdir(parents=True)
        return staging / MOLECULES

    @staticmethod
    def _staging_root(molecules_dir) -> Path:
        staging = Path(molecules_dir).parent
        if _STAGING_MARK not in staging.name:
            raise ValueError(f"not a staging folder: {staging}")
        return staging

    def discard(self, molecules_dir) -> None:
        """Drop a staging folder (cancelled, failed, or beaten to the entry)."""
        try:
            shutil.rmtree(self._staging_root(molecules_dir), ignore_errors=True)
        except ValueError:
            pass

    def commit(self, key: str, molecules_dir, result, settings: dict, source: dict,
               fingerprint: str) -> CacheEntry:
        """Turn a staging folder into the entry for `key`.

        If the entry already exists (another window finished first) the staging copy is
        dropped and the existing entry returned: the files are identical by construction.
        """
        staging = self._staging_root(molecules_dir)
        manifest = {
            "format": FORMAT, "key": key, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": dict(source), "settings": dict(settings), "fingerprint": fingerprint,
            "result": result_to_manifest(result), "bytes": _dir_bytes(staging), "complete": True,
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=1))
        final = self.root / key
        if not final.exists():
            try:
                os.rename(staging, final)
            except OSError:
                pass  # lost the race: fall through to the existing entry
        if final.exists() and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        entry = self._read(key)
        if entry is None:
            raise RuntimeError(f"prepared-library cache entry unreadable after commit: {final}")
        return entry

    # ------------------------------------------------------------- bookkeeping
    def entries(self) -> list[CacheEntry]:
        """Complete entries, least recently used first."""
        out = []
        try:
            names = os.listdir(self.root)
        except OSError:
            return out
        for name in names:
            if _STAGING_MARK in name or name.startswith("."):
                continue
            entry = self._read(name)
            if entry is not None:
                out.append(entry)
        out.sort(key=lambda e: e.last_used)
        return out

    def total_bytes(self) -> int:
        return sum(e.bytes for e in self.entries())

    def evict(self, keep: str | None = None) -> int:
        """Delete least recently used entries until the total fits; returns how many."""
        entries = self.entries()
        total = sum(e.bytes for e in entries)
        removed = 0
        for entry in entries:
            if total <= self.max_bytes:
                break
            if entry.key == keep:
                continue
            shutil.rmtree(entry.root, ignore_errors=True)
            total -= entry.bytes
            removed += 1
        return removed

    def clear(self) -> tuple[int, int]:
        """Delete every complete entry; returns (entries, bytes)."""
        n = size = 0
        for entry in self.entries():
            shutil.rmtree(entry.root, ignore_errors=True)
            n += 1
            size += entry.bytes
        return n, size

    def sweep_stale(self, process_is_alive) -> int:
        """Delete staging folders whose owning process is gone (a crash mid-preparation)."""
        removed = 0
        try:
            names = os.listdir(self.root)
        except OSError:
            return 0
        for name in names:
            if _STAGING_MARK not in name:
                continue
            pid_text = name.split(_STAGING_MARK, 1)[1].split("-", 1)[0]
            if pid_text.isdigit() and not process_is_alive(int(pid_text)):
                shutil.rmtree(self.root / name, ignore_errors=True)
                removed += 1
        return removed


# Disk cost of a prepared molecule, measured 4 Nov 2026 on DEKOIS ACHE decoys (~27 heavy
# atoms): 62 KB for a molecule copied through in keep mode (one supplier conformer, the
# repaired/desalted record rewritten by RDKit), 36 KB for one regenerated at 10 conformers.
# The regenerated cost is modelled as a fixed part plus a per-conformer part; the numbers
# are for an estimate shown before Run, not for accounting.
KEPT_BYTES_PER_MOLECULE = 62 * 1024
GENERATED_BASE_BYTES = 12 * 1024
GENERATED_BYTES_PER_CONFORMER = int(2.4 * 1024)


def estimate_bytes(total: int, needs_3d: int, mode: int, num_conformers: int) -> int:
    """Rough size on disk of the prepared library for the dialog's three modes.

    `mode` is the dialog's index: 0 keep as supplied, 1 keep and top up to `num_conformers`,
    2 regenerate every molecule. `needs_3d` molecules (2D or SMILES) are generated in every
    mode.
    """
    total = max(0, int(total))
    needs_3d = max(0, min(int(needs_3d), total))
    n = max(1, int(num_conformers))
    generated = GENERATED_BASE_BYTES + GENERATED_BYTES_PER_CONFORMER * n
    if mode == 2:
        return total * generated
    kept = total - needs_3d
    per_kept = KEPT_BYTES_PER_MOLECULE + (GENERATED_BYTES_PER_CONFORMER * (n - 1) if mode == 1 else 0)
    return kept * per_kept + needs_3d * generated


def free_bytes(path) -> int | None:
    """Free space on the volume holding `path` (or its nearest existing parent); None if unknown."""
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return int(shutil.disk_usage(p).free)
    except OSError:
        return None


def describe_bytes(n: int) -> str:
    if n >= 2 ** 30:
        return f"{n / 2 ** 30:.1f}".rstrip("0").rstrip(".") + " GB"
    if n >= 2 ** 20:
        return f"{n / 2 ** 20:.0f} MB"
    return f"{n / 2 ** 10:.0f} KB"

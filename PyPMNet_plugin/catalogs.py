"""Ready-made molecule catalogues for virtual screening.

A catalogue is a folder with a `manifest.json` and a `molecules/` sub-folder holding one
SDF per molecule, already in 3D, with the molecule's name on the title line. The GUI
offers the installed catalogues next to "Browse Database Folder"; picking one simply
points `selected_db_path` at `molecules/`, so nothing downstream changes — the catalogue
is an ordinary library that happens to come with its numbers already known.

Two places are searched: the `catalogs/` folder shipped inside the plugin and a per-user
folder (`user_catalog_dir()`), so a catalogue can be installed without touching the
plugin tree. `PYPMNET_CATALOG_DIRS` (os.pathsep-separated) overrides both, for tests.

Why one file per molecule and a filled title line: the scorer reads every record of a
file as a conformer of the first one (`Ligand.load_from_file`), so a vendor SDF holding
thousands of molecules has to be split; and when a file is copied through the preparation
untouched, the only identity that survives is its title line, which vendors often leave
empty (e-Drug3D, COCONUT) or fill with a running index (NCI). `build_catalog` does both
once, at build time, and writes the manifest the GUI reads.

The ranked score is the best conformer's score, so a one-conformer catalogue is
comparable with a user library prepared at ten conformers, up to sampling depth — which
is why the GUI's default conformer mode leaves a catalogue's records exactly as supplied.

A catalogue is *ready* when its `molecules/` folder IS the output of the plugin's own
preparation (`prepare_database_3d`): salts stripped, records RDKit refuses repaired,
one molecule per file, every record checked to be 3D. `prepare_catalog` does that in
place and records it in the manifest (`prepared`), and the GUI then screens the folder
directly, with no preparation step and nothing written to the cache (see
`screens_as_shipped`). A catalogue without that block is still usable: it is prepared
at each run like any folder, which on a ready-made 3D set is a read-and-copy pass.

Licensing is the hard constraint, not the code: only redistributable sources may be
shipped or downloaded by the plugin (PubChem, NCI Open Database, COCONUT, e-Drug3D via
Zenodo). Vendor catalogues (MolPort, Enamine, Mcule, ZINC "major portions") may be built
by the user from their own download with the CLI below, never bundled.

CLI:
    python catalogs.py list
    python catalogs.py build --source vendor.sdf[.gz] [--source ...] --dest catalogs/<id> \\
        --id <id> --name "<name>" --version <v> [--license ...] [--source-url ...] \\
        [--citation ...] [--description ...] [--name-tag TAG ...] [--per-file] \\
        [--prepare [--conformers N] [--mode keep|top-up|regenerate]]
    python catalogs.py prepare --catalog catalogs/<id> [--conformers N] [--mode ...]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
MOLECULES_SUBDIR = "molecules"
ENV_DIRS = "PYPMNET_CATALOG_DIRS"
BUNDLED_DIR = Path(__file__).resolve().parent / "catalogs"

# Tags a vendor SDF commonly uses for the molecule's name or identifier, tried in this
# order when the title line is empty. e-Drug3D: `name` (INN) and `ID`; PubChem:
# `PUBCHEM_COMPOUND_CID`; NCI: `NSC`; ZINC: `zinc_id`; MolPort: `MOLPORTID`; COCONUT:
# `coconut_id`.
DEFAULT_NAME_TAGS = (
    "name", "NAME", "Name", "GENERIC_NAME", "INN", "ID", "id", "PUBCHEM_COMPOUND_CID",
    "NSC", "zinc_id", "ZINC_ID", "MOLPORTID", "coconut_id", "COCONUT_ID", "CATALOG_ID",
)


class CatalogError(Exception):
    """A catalogue folder that cannot be used, with the reason."""


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #

def user_catalog_dir() -> Path:
    """Per-user catalogue folder, outside the plugin tree so it survives reinstalls."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "PyPMNet" / "catalogs"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "pypmnet" / "catalogs"


def catalog_dirs() -> list[Path]:
    env = os.environ.get(ENV_DIRS)
    if env:
        return [Path(p).expanduser() for p in env.split(os.pathsep) if p]
    return [BUNDLED_DIR, user_catalog_dir()]


@dataclass
class Catalog:
    id: str
    name: str
    version: str
    description: str
    license: str
    source_url: str
    citation: str
    root: Path
    molecules_dir: Path
    total_molecules: int
    needs_3d: int
    conformers_min: int
    conformers_max: int
    built: str
    origin: str = "user"          # "bundled" | "user"
    notes: list[str] = field(default_factory=list)
    # The manifest's `prepared` block when `molecules/` is the preparation's own output
    # (see `prepare_catalog`), else None. The GUI skips the preparation on such a
    # catalogue in keep mode; everything else treats it like any folder.
    prepared: dict | None = None

    @property
    def manifest_path(self) -> Path:
        return self.root / MANIFEST_NAME

    @property
    def is_prepared(self) -> bool:
        return isinstance(self.prepared, dict) and isinstance(self.prepared.get("result"), dict)

    @property
    def prepared_on(self) -> str:
        return str(self.prepared.get("on", "")) if self.is_prepared else ""

    @property
    def conformers_label(self) -> str:
        if self.conformers_min == self.conformers_max:
            return str(self.conformers_min)
        return f"{self.conformers_min}–{self.conformers_max}"

    @property
    def label(self) -> str:
        """Short text for the database label in the main window."""
        return f"{self.name} ({self.total_molecules} molecules, catalogue)"


_REQUIRED = ("id", "name", "total_molecules")


def load_catalog(root: Path, origin: str = "user") -> Catalog:
    """Read and validate one catalogue folder. Raises `CatalogError`."""
    root = Path(root)
    mpath = root / MANIFEST_NAME
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CatalogError(f"{root}: no {MANIFEST_NAME}")
    except (OSError, ValueError) as e:
        raise CatalogError(f"{mpath}: unreadable manifest ({e})")
    if not isinstance(data, dict):
        raise CatalogError(f"{mpath}: manifest is not a JSON object")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise CatalogError(f"{mpath}: manifest lacks {', '.join(missing)}")
    version = int(data.get("manifest_version", 1))
    if version > MANIFEST_VERSION:
        raise CatalogError(f"{mpath}: manifest version {version} is newer than this plugin understands")
    mol_rel = str(data.get("molecules", MOLECULES_SUBDIR))
    molecules_dir = (root / mol_rel).resolve()
    if not molecules_dir.is_dir():
        raise CatalogError(f"{root}: molecules folder {mol_rel!r} is missing")
    try:
        next(molecules_dir.iterdir())
    except StopIteration:
        raise CatalogError(f"{root}: molecules folder {mol_rel!r} is empty")
    try:
        total = int(data["total_molecules"])
        needs_3d = int(data.get("needs_3d", 0))
        cmin = int(data.get("conformers_min", 1))
        cmax = int(data.get("conformers_max", cmin))
    except (TypeError, ValueError) as e:
        raise CatalogError(f"{mpath}: counts are not integers ({e})")
    if total <= 0:
        raise CatalogError(f"{mpath}: total_molecules must be positive")
    notes = data.get("notes") or []
    if not isinstance(notes, list):
        notes = [str(notes)]
    prepared = data.get("prepared")
    if not isinstance(prepared, dict):
        prepared = None
    return Catalog(
        id=str(data["id"]), name=str(data["name"]), version=str(data.get("version", "")),
        description=str(data.get("description", "")), license=str(data.get("license", "")),
        source_url=str(data.get("source_url", "")), citation=str(data.get("citation", "")),
        root=root, molecules_dir=molecules_dir, total_molecules=total, needs_3d=needs_3d,
        conformers_min=cmin, conformers_max=cmax, built=str(data.get("built", "")),
        origin=origin, notes=[str(n) for n in notes], prepared=prepared,
    )


def discover_catalogs(dirs: list[Path] | None = None) -> tuple[list[Catalog], list[str]]:
    """(catalogues, problems): every usable catalogue, plus one line per folder that is
    not — a broken manifest is reported, not silently skipped."""
    if dirs is None:
        dirs = catalog_dirs()
    found: list[Catalog] = []
    problems: list[str] = []
    for i, d in enumerate(dirs):
        d = Path(d)
        origin = "bundled" if (i == 0 and not os.environ.get(ENV_DIRS)) else "user"
        if not d.is_dir():
            continue
        for sub in sorted(d.iterdir()):
            if not sub.is_dir() or sub.name.startswith("."):
                continue
            if not (sub / MANIFEST_NAME).exists():
                continue
            try:
                found.append(load_catalog(sub, origin))
            except CatalogError as e:
                problems.append(str(e))
    return found, problems


def seed_scan(catalog: Catalog) -> None:
    """Tell the library scanner the catalogue's counts, so the GUI does not re-parse it."""
    from src.pmnet.scoring.prepare_ligands import seed_library_scan
    seed_library_scan(catalog.molecules_dir, catalog.total_molecules, catalog.needs_3d, True)


def screens_as_shipped(catalog, library_path, regenerate_all: bool, uniform_conformers: bool) -> bool:
    """Whether a run on `library_path` can skip the preparation and screen the catalogue's
    `molecules/` folder as it is.

    True only when all of these hold: the library IS that catalogue's folder (the user
    may have browsed elsewhere since picking it), the catalogue was prepared in place
    (`prepare_catalog`), its manifest says nothing needs 3D generation, and the run's
    conformer mode is "keep existing 3D" — the only mode under which the preparation is
    a no-op on such a folder. Topping up or regenerating conformers still prepares.
    """
    if catalog is None or not getattr(catalog, "is_prepared", False):
        return False
    if regenerate_all or uniform_conformers:
        return False
    if int(getattr(catalog, "needs_3d", 0) or 0) > 0:
        return False
    if not library_path:
        return False
    try:
        return Path(library_path).resolve() == Path(catalog.molecules_dir).resolve()
    except OSError:
        return False


# --------------------------------------------------------------------------- #
# building
# --------------------------------------------------------------------------- #

_TAG_HEADER = re.compile(r"^>\s*<([^>]+)>")


def _split_records(text: str) -> list[str]:
    """Raw MDL records of an SDF, each normalised to LF and ending in `$$$$\\n`.

    Byte-preserving on purpose: coordinates, charges and vendor tags are copied through
    exactly; only the line endings and the title line are touched.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for chunk in text.split("$$$$\n"):
        if chunk.strip() == "":
            continue
        body = chunk.rstrip("\n")
        # An SDF data item is `> <TAG>`, its value lines, then a BLANK line; the blank
        # line is part of the format, not padding. Drop it and RDKit folds the `$$$$`
        # into the last tag's value — and writes it back out as a second terminator, so
        # a one-record file came out of the preparation with every record doubled.
        has_tags = any(line.startswith(">") for line in body.split("\n"))
        out.append(body + ("\n\n" if has_tags else "\n") + "$$$$\n")
    return out


def _iter_source_records(path: Path):
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return _split_records(text)


def _record_tags(block: str) -> dict[str, str]:
    tags: dict[str, str] = {}
    lines = block.split("\n")
    i = 0
    while i < len(lines):
        m = _TAG_HEADER.match(lines[i])
        if m:
            key = m.group(1).strip()
            vals = []
            i += 1
            while i < len(lines) and lines[i].strip() != "" and not lines[i].startswith("$$$$"):
                vals.append(lines[i])
                i += 1
            tags.setdefault(key, " ".join(v.strip() for v in vals).strip())
        i += 1
    return tags


def _record_title(block: str) -> str:
    return block.split("\n", 1)[0].strip()


def _set_title(block: str, title: str) -> str:
    first, _, rest = block.partition("\n")
    # An MDL title line is free text but must stay on one line and, by convention, under
    # 80 characters; a longer name is kept in full in the file name's manifest entry.
    clean = " ".join(title.split())[:80]
    return clean + "\n" + rest


def _parse_block(block: str):
    """RDKit molecule for the 2D/3D check, or None when RDKit refuses the record."""
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        return Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
    except Exception:
        return None


def _is_2d(block: str) -> bool | None:
    """True/False for the record's dimensionality, None when it cannot be read."""
    from src.pmnet.scoring.prepare_ligands import mol_is_probably_2d
    mol = _parse_block(block)
    if mol is None:
        return None
    return mol_is_probably_2d(mol)


def _sanitizes(block: str) -> bool:
    """Whether RDKit accepts the record's chemistry (valences, aromaticity).

    Only informative: the preparation step repairs what it can and copies the rest
    through for OpenBabel, which the scorer uses anyway. But the manifest should say how
    many records will take that path (e-Drug3D: 23 of 2118).
    """
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        return Chem.MolFromMolBlock(block, sanitize=True, removeHs=False) is not None
    except Exception:
        return False


@dataclass
class BuildReport:
    dest: Path
    molecules: int = 0
    records: int = 0
    needs_3d: int = 0
    unparsed: int = 0            # records RDKit could not read (still written verbatim)
    unsanitizable: int = 0       # readable, but RDKit rejects the chemistry (repaired/copied later)
    conformers_min: int = 0
    conformers_max: int = 0
    untitled: int = 0            # molecules whose name had to be invented
    sources: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    prepared: "PrepareReport | None" = None   # set by `build_catalog(prepare=True)`

    def summary(self) -> str:
        conf = (str(self.conformers_min) if self.conformers_min == self.conformers_max
                else f"{self.conformers_min}–{self.conformers_max}")
        return (f"{self.molecules} molecules from {self.records} records "
                f"({conf} conformer(s) each); {self.needs_3d} need 3D generation; "
                f"{self.unparsed} record(s) RDKit cannot read; {self.unsanitizable} it rejects "
                f"chemically; {self.untitled} named "
                f"from the file. -> {self.dest}")


def _choose_title(block: str, tags: dict[str, str], name_tags, fallback: str,
                  prefer_tags: bool = False) -> tuple[str, bool]:
    """(title, invented). The title line wins unless `prefer_tags`; then the first
    non-empty name tag wins and the title is only a fallback — for vendors whose title
    line holds a leftover of their modelling pipeline (e-Drug3D: `_c001` on 422 records)
    while the real name sits in a tag."""
    title = _record_title(block)
    tagged = next((tags[t].strip() for t in name_tags if tags.get(t, "").strip()), "")
    if prefer_tags and tagged:
        return tagged, False
    if title:
        return title, False
    if tagged:
        return tagged, False
    return fallback, True


def build_catalog(
    sources,
    dest,
    *,
    catalog_id: str,
    name: str,
    version: str = "",
    description: str = "",
    license: str = "",
    source_url: str = "",
    citation: str = "",
    name_tags=DEFAULT_NAME_TAGS,
    prefer_tags: bool = False,
    one_molecule_per_file: bool = False,
    overwrite: bool = False,
    progress_cb=None,
    prepare: bool = False,
    num_conformers: int = 10,
    regenerate_all: bool = False,
    uniform_conformers: bool = False,
) -> BuildReport:
    """Turn vendor SDF files into a catalogue folder with a manifest.

    `sources`: SDF files (optionally gzipped) or directories of them. By default every
    RECORD is one molecule (the vendor-catalogue convention). With
    `one_molecule_per_file=True` every source FILE is one molecule and its records are
    that molecule's conformers (a prepared library, such as the PharmacoNet example set).
    Records are copied byte for byte except for the line endings and the title line,
    which is filled from `name_tags` when empty.

    `prepare=True` then runs `prepare_catalog` on the result with the three conformer
    settings, so the catalogue is screened as shipped (the report's `prepared`).
    """
    from src.pmnet.scoring.prepare_ligands import _NameAllocator, _safe_filename

    dest = Path(dest)
    mol_dir = dest / MOLECULES_SUBDIR
    if dest.exists():
        if not overwrite:
            raise CatalogError(f"{dest} exists; pass overwrite=True to rebuild it")
        shutil.rmtree(dest)
    mol_dir.mkdir(parents=True)

    files: list[Path] = []
    for s in sources:
        s = Path(s)
        if s.is_dir():
            files.extend(sorted(p for p in s.rglob("*") if p.is_file()
                                and p.name.lower().endswith((".sdf", ".sdf.gz", ".mol"))))
        else:
            files.append(s)
    if not files:
        raise CatalogError("no source files")

    rep = BuildReport(dest=dest, sources=[f.name for f in files])
    names = _NameAllocator(mol_dir)
    conf_counts: list[int] = []

    def write(path: Path, blocks: list[str]):
        tmp = path.with_suffix(path.suffix + ".part")
        with open(tmp, "w", encoding="utf-8", newline="\n") as w:
            w.write("".join(blocks))
        os.replace(tmp, path)

    done = 0
    for f in files:
        records = _iter_source_records(f)
        if not records:
            rep.notes.append(f"{f.name}: no records")
            continue
        if one_molecule_per_file:
            tags = _record_tags(records[0])
            title, invented = _choose_title(records[0], tags, name_tags, f.name.split(".")[0], prefer_tags)
            blocks = [_set_title(b, title) for b in records]
            dims = [_is_2d(b) for b in blocks]
            rep.records += len(blocks)
            rep.unparsed += sum(1 for d in dims if d is None)
            rep.unsanitizable += sum(1 for b, d in zip(blocks, dims) if d is not None and not _sanitizes(b))
            rep.needs_3d += int(any(d is True for d in dims))
            rep.untitled += int(invented)
            conf_counts.append(len(blocks))
            write(names.allocate(_safe_filename(title), ".sdf"), blocks)
            rep.molecules += 1
            done += 1
            if progress_cb:
                progress_cb(done, len(files))
            continue
        for k, block in enumerate(records, start=1):
            tags = _record_tags(block)
            fallback = f"{f.name.split('.')[0]}" + (f" #{k}" if len(records) > 1 else "")
            title, invented = _choose_title(block, tags, name_tags, fallback, prefer_tags)
            block = _set_title(block, title)
            dim = _is_2d(block)
            rep.records += 1
            rep.unparsed += int(dim is None)
            rep.unsanitizable += int(dim is not None and not _sanitizes(block))
            rep.needs_3d += int(dim is True)
            rep.untitled += int(invented)
            conf_counts.append(1)
            write(names.allocate(_safe_filename(title), ".sdf"), [block])
            rep.molecules += 1
        done += 1
        if progress_cb:
            progress_cb(done, len(files))

    if rep.molecules == 0:
        shutil.rmtree(dest, ignore_errors=True)
        raise CatalogError("no molecules found in the sources")
    rep.conformers_min = min(conf_counts)
    rep.conformers_max = max(conf_counts)
    if rep.unparsed:
        rep.notes.append(f"{rep.unparsed} record(s) RDKit could not read were kept verbatim; "
                         "the preparation step repairs or reports them")
    if rep.unsanitizable:
        rep.notes.append(f"{rep.unsanitizable} record(s) RDKit reads but rejects chemically "
                         "(valence/aromaticity); the preparation step repairs them when it can, "
                         "otherwise copies them through for OpenBabel")

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "id": catalog_id,
        "name": name,
        "version": version,
        "description": description,
        "license": license,
        "source_url": source_url,
        "citation": citation,
        "molecules": MOLECULES_SUBDIR,
        "total_molecules": rep.molecules,
        "needs_3d": rep.needs_3d,
        "conformers_min": rep.conformers_min,
        "conformers_max": rep.conformers_max,
        "records": rep.records,
        "unparsed_records": rep.unparsed,
        "unsanitizable_records": rep.unsanitizable,
        "built": _dt.date.today().isoformat(),
        "builder": "PyPMNet catalogs.py",
        "source_files": len(rep.sources),
        # A prepared library has one source file per molecule: list a few, not thousands.
        "sources": rep.sources if len(rep.sources) <= 20 else rep.sources[:20] + ["…"],
        "notes": rep.notes,
    }
    _write_manifest(dest, manifest)
    if prepare:
        rep.prepared = prepare_catalog(
            dest, num_conformers=num_conformers, regenerate_all=regenerate_all,
            uniform_conformers=uniform_conformers, progress_cb=progress_cb)
    return rep


def _write_manifest(dest: Path, manifest: dict) -> None:
    path = Path(dest) / MANIFEST_NAME
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# preparing in place
# --------------------------------------------------------------------------- #

PREPARING_SUBDIR = "molecules.preparing"
RETIRED_SUBDIR = "molecules.unprepared"


@dataclass
class PrepareReport:
    root: Path
    molecules: int = 0
    records: int = 0
    needs_3d: int = 0
    unparsed: int = 0
    unsanitizable: int = 0
    conformers_min: int = 0
    conformers_max: int = 0
    converted: int = 0
    desalted: int = 0
    repaired: int = 0
    copied_unparsed: int = 0
    stereo_expanded: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    before: int = 0              # molecules the catalogue held before

    def summary(self) -> str:
        conf = (str(self.conformers_min) if self.conformers_min == self.conformers_max
                else f"{self.conformers_min}–{self.conformers_max}")
        return (f"{self.molecules} molecules ready ({conf} conformer(s) each) from {self.before}; "
                f"{self.converted} given 3D, {self.desalted} desalted, {self.repaired} repaired, "
                f"{self.stereo_expanded} split into stereoisomers, {len(self.failed)} failed "
                f"(absent). -> {self.root / MOLECULES_SUBDIR}")


def _count_molecule_files(mol_dir: Path) -> dict:
    """The manifest's counts for a folder of one-molecule SDF files, read the way `build`
    reads a prepared library (`--per-file`): every record of a file is a conformer."""
    molecules = records = needs_3d = unparsed = unsanitizable = 0
    conf_counts: list[int] = []
    for f in sorted(p for p in mol_dir.iterdir() if p.is_file() and p.suffix.lower() == ".sdf"):
        blocks = _iter_source_records(f)
        if not blocks:
            continue
        dims = [_is_2d(b) for b in blocks]
        molecules += 1
        records += len(blocks)
        unparsed += sum(1 for d in dims if d is None)
        unsanitizable += sum(1 for b, d in zip(blocks, dims) if d is not None and not _sanitizes(b))
        needs_3d += int(any(d is True for d in dims))
        conf_counts.append(len(blocks))
    return {
        "total_molecules": molecules, "records": records, "needs_3d": needs_3d,
        "unparsed_records": unparsed, "unsanitizable_records": unsanitizable,
        "conformers_min": min(conf_counts) if conf_counts else 0,
        "conformers_max": max(conf_counts) if conf_counts else 0,
    }


def _preparation_code_stamp() -> dict:
    """What prepared the folder: the preparation module's hash and the RDKit version.
    Informative only — a later plugin never refuses a catalogue over it."""
    import hashlib
    src = Path(__file__).resolve().parent / "src" / "pmnet" / "scoring" / "prepare_ligands.py"
    try:
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
    except OSError:
        digest = ""
    try:
        import rdkit
        version = str(rdkit.__version__)
    except Exception:
        version = ""
    try:  # how the records are charged (2 Dec 2026: ionised at pH 7.4 by default)
        from src.pmnet.scoring.prepare_ligands import charge_model_label
        charges = charge_model_label()
    except Exception:
        charges = ""
    return {"prepare_ligands_sha256": digest, "rdkit_version": version, "charge_state": charges}


def prepare_catalog(
    root,
    *,
    num_conformers: int = 10,
    regenerate_all: bool = False,
    uniform_conformers: bool = False,
    progress_cb=None,
    should_cancel=None,
) -> PrepareReport:
    """Run the plugin's preparation over a catalogue's `molecules/` and make the output
    the catalogue's molecules, so a screening needs no preparation step.

    Same call the GUI makes (`prepare_database_3d`, default: keep existing 3D, salts
    stripped, unspecified stereocentres enumerated), into `molecules.preparing/`; on
    success the old folder is dropped, the new one takes its name and the manifest gets
    its counts recomputed plus a `prepared` block holding the settings, the preparation's
    own counters (`result`, the shape the GUI logs) and the code that did it. Molecules
    the preparation could not handle are absent from the catalogue and listed in
    `prepared.result.failed`; the manifest's notes say how many. Idempotent in keep mode:
    preparing a prepared catalogue copies it through.

    Raises `CatalogError` when nothing came out (or the run was cancelled); the
    catalogue is then left as it was.
    """
    from src.pmnet.scoring.prepare_ligands import prepare_database_3d
    from prep_cache import result_to_manifest

    cat = load_catalog(root)
    root = Path(root)
    staging = root / PREPARING_SUBDIR
    retired = root / RETIRED_SUBDIR
    for d in (staging, retired):
        if d.exists():
            shutil.rmtree(d)
    staging.mkdir()
    settings = {"num_conformers": int(num_conformers), "regenerate_all": bool(regenerate_all),
                "uniform_conformers": bool(uniform_conformers)}
    try:
        result = prepare_database_3d(
            str(cat.molecules_dir), str(staging), progress_cb=progress_cb,
            should_cancel=should_cancel, **settings)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if getattr(result, "cancelled", False) or result[0] == 0:
        shutil.rmtree(staging, ignore_errors=True)
        raise CatalogError(f"{root}: preparation "
                           + ("cancelled" if getattr(result, "cancelled", False) else "produced nothing")
                           + "; the catalogue is unchanged")
    counts = _count_molecule_files(staging)
    if counts["total_molecules"] == 0:
        shutil.rmtree(staging, ignore_errors=True)
        raise CatalogError(f"{root}: preparation wrote no molecule file; the catalogue is unchanged")

    # Swap: the old folder steps aside, the new one takes its name, then the old one goes.
    # The manifest is written only once the new folder is in place, so a crash in between
    # leaves either the old catalogue or a consistent new one.
    old = cat.molecules_dir
    os.replace(old, retired)
    os.replace(staging, old)

    data = json.loads(cat.manifest_path.read_text(encoding="utf-8"))
    data.update(counts)
    notes = [n for n in (data.get("notes") or []) if "the preparation step" not in str(n)]
    failed = list(result[2])
    if failed:
        shown = "; ".join(f"{p}: {r}" for p, r in failed[:5]) + (" …" if len(failed) > 5 else "")
        notes.append(f"{len(failed)} molecule(s) could not be prepared and are absent: {shown}")
    if getattr(result, "copied_unparsed", 0):
        notes.append(f"{result.copied_unparsed} record(s) RDKit cannot read were kept as they are "
                     "(not desalted); OpenBabel reads them at screening time")
    data["notes"] = notes
    data["prepared"] = {
        "on": _dt.date.today().isoformat(),
        "settings": settings,
        "result": result_to_manifest(result),
        **_preparation_code_stamp(),
    }
    _write_manifest(root, data)
    shutil.rmtree(retired, ignore_errors=True)

    return PrepareReport(
        root=root, molecules=counts["total_molecules"], records=counts["records"],
        needs_3d=counts["needs_3d"], unparsed=counts["unparsed_records"],
        unsanitizable=counts["unsanitizable_records"], conformers_min=counts["conformers_min"],
        conformers_max=counts["conformers_max"], converted=int(result[1]), desalted=int(result[3]),
        repaired=int(getattr(result, "repaired", 0)),
        copied_unparsed=int(getattr(result, "copied_unparsed", 0)),
        stereo_expanded=int(getattr(result, "stereo_expanded", 0)),
        failed=[(str(p), str(r)) for p, r in failed], notes=list(getattr(result, "notes", [])),
        before=cat.total_molecules,
    )


# --------------------------------------------------------------------------- #
# ionisation in place (2 Dec 2026)
# --------------------------------------------------------------------------- #

def _ionize_file(path_str: str):
    """Pool worker: put every record of one prepared SDF in its ionisation state.

    Returns (path, status, records, net_charge). `status` is "ionised" (file rewritten),
    "unchanged" (already in its state, file untouched), "inconsistent" (the conformers
    would not all end in the same state and atom order: file untouched) or "unreadable".
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    from src.pmnet.scoring.prepare_ligands import _write_records, ionize_charges

    path = Path(path_str)
    try:
        mols = list(Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True))
    except Exception:
        return path_str, "unreadable", 0, ""
    if not mols or any(m is None for m in mols):
        return path_str, "unreadable", len(mols), ""
    out = [ionize_charges(m) for m in mols]
    changed = [c for _m, c in out]
    if not any(changed):
        return path_str, "unchanged", len(mols), ""
    states = {
        (tuple(a.GetAtomicNum() for a in m.GetAtoms()), tuple(a.GetFormalCharge() for a in m.GetAtoms()))
        for m, _c in out
    }
    if not all(changed) or len(states) != 1:
        return path_str, "inconsistent", len(mols), ""
    _write_records(path, [(m, None) for m, _c in out])
    return path_str, "ionised", len(mols), f"{Chem.GetFormalCharge(out[0][0]):+d}"


def ionize_catalog(root, *, cpus: int | None = None, progress_cb=None) -> dict:
    """Put the records of a prepared catalogue in their ionisation state, in place.

    Since 2 Dec 2026 the preparation writes molecules as they are at pH 7.4
    (`prepare_ligands.CHARGE_MODEL`); the catalogues prepared before were neutral. This
    changes ONLY the charges and the hydrogens that move with them
    (`prepare_ligands.ionize_charges`): files, molecule order, conformers, heavy-atom
    coordinates, titles and tags stay as they are, and no file is regrouped -- unlike a
    full `prepare`, which re-runs the grouping and can split a file differently under
    another RDKit version. A file whose conformers would not all reach the same state is
    left untouched and listed. The manifest's `prepared` block records the charge state.
    Idempotent: a second run finds every file unchanged.
    """
    import multiprocessing

    from src.pmnet.scoring import ionization
    from src.pmnet.scoring.prepare_ligands import charge_model_label

    cat = load_catalog(root)
    root = Path(root)
    files = sorted(str(p) for p in cat.molecules_dir.glob("*.sdf"))
    results = []
    with multiprocessing.Pool(cpus or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for i, r in enumerate(pool.imap_unordered(_ionize_file, files, chunksize=8), start=1):
            results.append(r)
            if progress_cb:
                progress_cb(i, len(files))
    counts: dict[str, int] = {}
    for _p, status, _n, _q in results:
        counts[status] = counts.get(status, 0) + 1
    odd = sorted(Path(p).name for p, status, _n, _q in results if status in ("inconsistent", "unreadable"))

    data = json.loads(cat.manifest_path.read_text(encoding="utf-8"))
    prepared = data.get("prepared") if isinstance(data.get("prepared"), dict) else None
    previous = (prepared or data).get("ionised_in_place")
    if not counts.get("ionised") and not odd and isinstance(previous, dict) and (
        previous.get("charge_state") == charge_model_label()
    ):
        # nothing changed: keep the stamp of the run that did the work
        return {"files": len(files), **counts, "left_as_they_were": odd}
    stamp = {
        "on": _dt.date.today().isoformat(),
        "charge_state": charge_model_label(),
        "ionization_version": ionization.IONIZATION_VERSION,
        "files_ionised": counts.get("ionised", 0),
        "files_unchanged": counts.get("unchanged", 0),
        "files_left_as_they_were": odd,
    }
    if prepared is not None:
        prepared["charge_state"] = stamp["charge_state"]
        prepared["ionised_in_place"] = stamp
        data["prepared"] = prepared
    else:
        data["ionised_in_place"] = stamp
    notes = [n for n in (data.get("notes") or []) if not str(n).startswith("Ionised in place")]
    notes.append(
        f"Ionised in place on {stamp['on']} ({stamp['charge_state']}): {stamp['files_ionised']} molecule file(s) "
        f"changed charge state, {stamp['files_unchanged']} were already in it"
        + (f"; left as they were: {', '.join(odd[:10])}" + (" ..." if len(odd) > 10 else "") if odd else "")
    )
    data["notes"] = notes
    _write_manifest(root, data)
    return {"files": len(files), **counts, "left_as_they_were": odd}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser("catalogs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show the installed catalogues")
    b = sub.add_parser("build", help="build a catalogue folder from vendor SDF files")
    b.add_argument("--source", action="append", required=True, help="SDF / SDF.GZ file or folder (repeatable)")
    b.add_argument("--dest", required=True, help="catalogue folder to create")
    b.add_argument("--id", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--version", default="")
    b.add_argument("--description", default="")
    b.add_argument("--license", default="")
    b.add_argument("--source-url", default="")
    b.add_argument("--citation", default="")
    b.add_argument("--name-tag", action="append", help="SDF tag to take the name from when the title is empty (repeatable, tried in order)")
    b.add_argument("--prefer-tag", action="store_true", help="take the name from the tag even when the title line is not empty")
    b.add_argument("--per-file", action="store_true", help="one molecule per source FILE (records are its conformers)")
    b.add_argument("--overwrite", action="store_true")
    b.add_argument("--prepare", action="store_true",
                   help="then run the plugin's preparation in place, so the catalogue is screened as shipped")
    pr = sub.add_parser("prepare", help="run the plugin's preparation over an existing catalogue, in place")
    pr.add_argument("--catalog", required=True, help="catalogue folder (holds manifest.json) or installed id")
    io = sub.add_parser("ionize", help="put a prepared catalogue's records in their pH 7.4 charge state, in place")
    io.add_argument("--catalog", required=True, help="catalogue folder (holds manifest.json) or installed id")
    io.add_argument("--cpus", type=int, default=None, help="worker processes (default: all but one)")
    for sp in (b, pr):
        sp.add_argument("--conformers", type=int, default=10,
                        help="conformers to generate where generation happens (default 10)")
        sp.add_argument("--mode", choices=("keep", "top-up", "regenerate"), default="keep",
                        help="keep existing 3D (default), top supplier ensembles up to N, or regenerate all")
    args = ap.parse_args(argv)

    def conformer_flags(a):
        return {"num_conformers": a.conformers, "regenerate_all": a.mode == "regenerate",
                "uniform_conformers": a.mode == "top-up"}

    def print_prepared(rep: PrepareReport):
        print(rep.summary())
        for p, r in rep.failed[:20]:
            print("failed:", p, "-", r)
        if len(rep.failed) > 20:
            print(f"... and {len(rep.failed) - 20} more")

    if args.cmd == "list":
        cats, problems = discover_catalogs()
        for c in cats:
            ready = f"ready ({c.prepared_on})" if c.is_prepared else "prepared at each run"
            print(f"{c.id:24s} {c.total_molecules:>8d} mol  {c.conformers_label:>5s} conf  "
                  f"[{c.origin}] {ready}  {c.name} {c.version}  {c.license}")
        for p in problems:
            print("problem:", p)
        if not cats:
            print("no catalogues installed; folders searched:", *catalog_dirs())
        return 0

    if args.cmd == "ionize":
        root = Path(args.catalog)
        if not (root / MANIFEST_NAME).exists():
            cats, _problems = discover_catalogs()
            match = next((c for c in cats if c.id == args.catalog), None)
            if match is None:
                print(f"no catalogue folder or installed id {args.catalog!r}", file=sys.stderr)
                return 2
            root = match.root
        summary = ionize_catalog(
            root, cpus=args.cpus,
            progress_cb=lambda d, t: print(f"\r{d}/{t} file(s)", end="", file=sys.stderr))
        print(file=sys.stderr)
        print(json.dumps(summary, indent=1))
        return 0

    if args.cmd == "prepare":
        root = Path(args.catalog)
        if not (root / MANIFEST_NAME).exists():
            cats, _problems = discover_catalogs()
            match = next((c for c in cats if c.id == args.catalog), None)
            if match is None:
                print(f"no catalogue folder or installed id {args.catalog!r}", file=sys.stderr)
                return 2
            root = match.root
        rep_p = prepare_catalog(
            root, progress_cb=lambda d, t: print(f"\r{d}/{t} molecule(s)", end="", file=sys.stderr),
            **conformer_flags(args))
        print(file=sys.stderr)
        print_prepared(rep_p)
        return 0

    rep = build_catalog(
        args.source, args.dest, catalog_id=args.id, name=args.name, version=args.version,
        description=args.description, license=args.license, source_url=args.source_url,
        citation=args.citation, name_tags=tuple(args.name_tag) if args.name_tag else DEFAULT_NAME_TAGS,
        prefer_tags=args.prefer_tag, one_molecule_per_file=args.per_file, overwrite=args.overwrite,
        progress_cb=lambda d, t: print(f"\r{d}/{t}", end="", file=sys.stderr),
        prepare=args.prepare, **conformer_flags(args),
    )
    print(file=sys.stderr)
    print(rep.summary())
    for n in rep.notes:
        print("note:", n)
    if rep.prepared is not None:
        print_prepared(rep.prepared)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())

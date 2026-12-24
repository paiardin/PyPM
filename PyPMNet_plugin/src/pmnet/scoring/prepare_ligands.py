"""Turn a user library (.sdf / .mol2 / .mol / SMILES) into a flat folder of 3D SDF
files, one per molecule, ready for `screening.run_screening`.

The contract with the scorer is narrow and unforgiving: PharmacoNet's
`Ligand.load_from_file` reads EVERY record of a file as a conformer of the FIRST one
and averages the per-conformer score over them (`GraphMatcher._run_average`). So a
prepared file must hold exactly one molecule, its records must be genuine conformers
of that molecule in a consistent atom order, and every molecule of the input must end
up either in a file or in the failure list. Everything in this module exists to make
those three things true for the shapes real libraries actually come in.
"""

from pathlib import Path
import re
import shutil

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.Chem.MolStandardize import rdMolStandardize


# --------------------------------------------------------------------------- #
# SMILES files
# --------------------------------------------------------------------------- #

# Columns are separated by whitespace, comma or semicolon: a catalogue exported from a
# spreadsheet and renamed .smi is comma-separated, and `split(None, 1)` used to hand the
# whole "CCO,ethanol" to the SMILES parser, which rejected it. A name may itself contain
# a comma, so only the FIRST separator run is a column break.
_SMI_SEPARATOR = re.compile(r"[\s,;]+")

# A header row is not a molecule. Without this the first line of a ChEMBL/ZINC style
# export became an "invalid SMILES" failure row in the results CSV and inflated the
# molecule count by one.
_SMI_HEADER_TOKENS = {
    "smiles", "smi", "smiles_string", "canonical_smiles", "isomeric_smiles",
    "structure", "mol", "molecule", "compound",
}


def _read_smiles_records(path) -> tuple[list[tuple[str, str | None]], str | None]:
    """(entries, error): the (smiles, name) pairs of a SMILES file, and why it was cut short.

    Blank lines, '#' comments and a leading header row are skipped. Errors are
    contained per line: a single unreadable byte must not truncate the rest of the file
    (`errors="replace"`), and `utf-8-sig` swallows the BOM a spreadsheet export puts in
    front of the first SMILES.

    An I/O failure is RETURNED, not just printed (F5-11). A `.smi` that cannot be opened,
    or that stops early on a read error, used to contribute zero molecules and no failure
    row, so the run looked complete and the integrity check below still balanced: the
    whole file disappeared in silence. The caller now has something to report.
    """
    out: list[tuple[str, str | None]] = []
    try:
        f = open(path, encoding="utf-8-sig", errors="replace")
    except OSError as e:
        print(f"[3D PREP] cannot read {path}: {e}")
        return out, (str(e).splitlines() or [""])[0].strip() or type(e).__name__
    with f:
        first_data_line = True
        while True:
            try:
                line = f.readline()
            except Exception as e:  # decoding is already tolerant; this is I/O
                print(f"[3D PREP] {path}: read stopped early: {e}")
                reason = (str(e).splitlines() or [""])[0].strip() or type(e).__name__
                return out, f"read stopped early: {reason}"
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = _SMI_SEPARATOR.split(line, 1)
            if first_data_line:
                first_data_line = False
                if parts[0].lower() in _SMI_HEADER_TOKENS:
                    continue
            out.append((parts[0], parts[1].strip() if len(parts) > 1 else None))
    return out, None


def read_smiles_lines(path) -> list[tuple[str, str | None]]:
    """The entries of a SMILES file. Counting callers that cannot report an error use this."""
    return _read_smiles_records(path)[0]


# --------------------------------------------------------------------------- #
# output names
# --------------------------------------------------------------------------- #

def _safe_filename(name: str) -> str:
    """Make a filesystem-safe stem from a molecule name."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:80] or "mol"


class _NameAllocator:
    """Hands out unique file names in the output directory.

    The previous `_unique_path` probed the filesystem with `exists()` for every
    candidate, which is O(n) per name and therefore quadratic over a catalogue whose
    molecules share a title — measured 26 ms per name with 3000 same-named files. A set
    of the names already handed out makes it O(1). Names are compared case-insensitively
    because the filesystem here is.
    """

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        try:
            self.taken = {p.name.lower() for p in out_dir.iterdir()}
        except OSError:
            self.taken = set()
        self._counters: dict[str, int] = {}

    def allocate(self, stem: str, suffix: str) -> Path:
        candidate = f"{stem}{suffix}"
        if candidate.lower() not in self.taken:
            self.taken.add(candidate.lower())
            return self.out_dir / candidate
        n = self._counters.get(stem, 0)
        while True:
            n += 1
            candidate = f"{stem}_{n}{suffix}"
            if candidate.lower() not in self.taken:
                self._counters[stem] = n
                self.taken.add(candidate.lower())
                return self.out_dir / candidate


# --------------------------------------------------------------------------- #
# identity
# --------------------------------------------------------------------------- #

NAME_TAG = "PYPMNET_NAME"
SOURCE_TAG = "PYPMNET_SOURCE"
REC_TAG = "_pypmnet_record"  # 1-based position in the source file (internal, not written)
STEREO_TAG = "PYPMNET_STEREO"  # isomeric SMILES, when the molecule came from stereo enumeration


def stamp_identity(mol: Chem.Mol, name: str, source: str) -> Chem.Mol:
    """Record where this molecule came from, inside the prepared file itself.

    Nothing else carries the identity: the prepared library is a flat temp folder of
    generated file names, so the results table used to show a file stem — «ethanol» and
    «ethanol_1» for two different molecules that merely shared a name — and the
    persistent CSV pointed at temp paths that are deleted when the window closes. Both
    tags travel with the molecule and survive export.
    """
    try:
        if name:
            mol.SetProp("_Name", name)
            mol.SetProp(NAME_TAG, name)
        if source:
            mol.SetProp(SOURCE_TAG, source)
    except Exception:
        pass
    return mol


# --------------------------------------------------------------------------- #
# telling molecules apart, and conformers together
# --------------------------------------------------------------------------- #

def _canonical_key(mol: Chem.Mol) -> str | None:
    """Constitution fingerprint: stereo-blind, used as a fallback key."""
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)), isomericSmiles=False)
    except Exception:
        return None


def _stereo_key(mol: Chem.Mol) -> str | None:
    """Constitution + stereochemistry, ignoring nitrogen.

    A stereo-aware key is what keeps two enantiomers shipped as two records of one SDF
    from being merged into a single row (which loses one of them entirely). The reason
    the key cannot be a plain isomeric SMILES is pyramidal nitrogen: it inverts freely,
    so the records of a GENUINE conformer ensemble disagree on it and the ensemble would
    be split. Clearing the chiral tag on N keeps real stereoisomers apart while leaving
    nitrogen inversion — and ring puckering, which never inverts a carbon centre —
    invisible to the key.

    Returns None if the molecule cannot be canonicalized, in which case the caller falls
    back to `_canonical_key`.
    """
    try:
        m = Chem.RemoveHs(Chem.Mol(mol))
        for atom in m.GetAtoms():
            if atom.GetAtomicNum() == 7:
                atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        return Chem.MolToSmiles(m, isomericSmiles=True)
    except Exception:
        return None


def _record_key(mol: Chem.Mol):
    """(structure, title) — two records are the same molecule only if BOTH agree.

    The title has to be part of the key. Without it, a catalogue that lists the same
    compound under several IDs — different suppliers, different salt forms, plain
    duplicates — collapsed onto ONE row: a 2000-record file of 10 distinct structures
    came out as 10 molecules, and 1990 catalogue entries vanished from the ranking with
    the counts still adding up. Titles are the only thing in an SDF that says "these are
    separate entries".

    The cost is the opposite mistake: a supplier ensemble whose conformers are titled
    individually ("drug_conf1", "drug_conf2") is split into one molecule per conformer.
    That is the better failure of the two — it shows up as several visible rows instead
    of silently deleting results, and each row still carries a valid score.
    """
    structure = _stereo_key(mol) or _canonical_key(mol)
    if structure is None:
        return None
    try:
        title = (mol.GetProp("_Name") or "").strip()
    except Exception:
        title = ""
    return (structure, title)


def _canonical_atom_order(mol: Chem.Mol) -> Chem.Mol:
    """Renumber `mol` onto RDKit's canonical atom order.

    `Ligand.load_from_file` takes the topology from the FIRST record and the coordinates
    from all of them, checking only that the atom COUNTS match. Two records of the same
    molecule written in different atom orders therefore had every conformer's
    coordinates applied to the wrong atoms — silently: measured 95.44 instead of 97.55
    on two identical aspirin records, no warning anywhere. Putting every record of a
    group through the same canonical order makes the assumption true instead of assumed.
    Chirality is excluded so the order does not depend on stereo perception.
    """
    try:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True, includeChirality=False))
        renumbered = Chem.RenumberAtoms(mol, sorted(range(len(ranks)), key=lambda i: ranks[i]))
        # RenumberAtoms does not carry the molecule properties over, and `_Name` is the
        # title line: without this the molecule lost its identity on the way out.
        for prop in mol.GetPropNames(includePrivate=True, includeComputed=False):
            try:
                renumbered.SetProp(prop, mol.GetProp(prop))
            except Exception:
                pass
        return renumbered
    except Exception:
        return mol


def _atom_signature(mol: Chem.Mol) -> tuple:
    return tuple(atom.GetAtomicNum() for atom in mol.GetAtoms())


def _heavy_signature(mol: Chem.Mol) -> tuple:
    """`_atom_signature` restricted to the heavy atoms, in the same order.

    Hydrogens are the one part of an atom order that legitimately differs between two
    records of the same molecule: a supplier writes them explicitly or not, and RDKit's
    `AddHs`/`RemoveHs` round trip inside `generate_3d_conformers` decides for itself.
    The scorer never sees them either way — `Ligand.load_from_file` calls `removeh()` on
    every record (`ligand.py:76-88`) — so the heavy atoms are what has to line up.
    """
    return tuple(atom.GetAtomicNum() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1)


def _drop_hydrogens(mol: Chem.Mol):
    """`Chem.RemoveHs` that keeps the molecule properties, or None if RDKit refuses.

    RemoveHs preserves the relative order of the atoms it keeps, so the heavy-atom order
    of the result is the heavy-atom order of the input — which is the whole reason this
    is usable to put a mixed ensemble on one footing.
    """
    try:
        bare = Chem.RemoveHs(Chem.Mol(mol))
    except Exception:
        return None
    for prop in mol.GetPropNames(includePrivate=True, includeComputed=False):
        try:
            bare.SetProp(prop, mol.GetProp(prop))
        except Exception:
            pass
    return bare


def group_conformers(mols: list) -> list[list[int]]:
    """Split the records of ONE file into groups that are genuinely the same molecule.

    Returns groups of INDICES into `mols`, so the caller can keep record numbers and
    desalting flags aligned with them. Order is preserved, both of the groups and within
    each group. A record RDKit cannot key at all becomes its own group rather than being
    dropped.

    PharmacoNet reads every record of a file as a conformer of the FIRST one, so a
    catalogue shipped as a single multi-molecule SDF used to collapse onto its first
    entry — silently when the entries happened to share a heavy atom count, with an
    AssertionError otherwise.
    """
    groups: list[list[int]] = []
    index: dict = {}
    for i, mol in enumerate(mols):
        key = _record_key(mol)
        if key is None:
            groups.append([i])
            continue
        pos = index.get(key)
        if pos is None:
            index[key] = len(groups)
            groups.append([i])
        else:
            groups[pos].append(i)
    return groups


def _consistent_subgroups(mols: list) -> list[list[int]]:
    """Split a group whose records still disagree on the atom signature.

    Belt and braces: after canonical renumbering they should all agree, and if a record
    fails to renumber it must not end up sharing a file with the others (that is exactly
    the silent-coordinate-corruption case). Returns index lists; order is preserved.
    """
    subgroups: list[list[int]] = []
    seen: dict[tuple, int] = {}
    for i, mol in enumerate(mols):
        sig = _atom_signature(mol)
        pos = seen.get(sig)
        if pos is None:
            seen[sig] = len(subgroups)
            subgroups.append([i])
        else:
            subgroups[pos].append(i)
    return subgroups


# --------------------------------------------------------------------------- #
# desalting
# --------------------------------------------------------------------------- #

# Organic counterions that are frequently LARGER than the drug they accompany. The
# "largest organic fragment" rule cannot tell them from the drug: pyrantel pamoate and
# olanzapine pamoate were reduced to pamoic acid, theophylline lysine to lysine, and the
# counterion was then scored and ranked under the drug's name. RDKit's own salt list
# (`FragmentRemover`) knows none of these. Matching is on element + connectivity only
# (see `_topology_query`), so charge state, protonation and aromaticity flags do not
# matter; a pattern must cover the WHOLE fragment, so pamoic acid does not match a
# molecule that merely contains a naphthol.
_ORGANIC_COUNTERION_SMILES = {
    # acids
    "pamoate (embonate)": "OC(=O)c1cc2ccccc2c(Cc2c(O)c(C(O)=O)cc3ccccc23)c1O",
    "xinafoate": "OC(=O)c1ccc2ccccc2c1O",
    "napsylate": "OS(=O)(=O)c1ccc2ccccc2c1",
    "camsylate": "CC1(C)C2CCC1(CS(O)(=O)=O)C(=O)C2",
    "tosylate": "Cc1ccc(cc1)S(O)(=O)=O",
    "besylate": "OS(=O)(=O)c1ccccc1",
    "mesylate": "CS(O)(=O)=O",
    "esylate": "CCS(O)(=O)=O",
    "edisylate": "OS(=O)(=O)CCS(O)(=O)=O",
    "isethionate": "OCCS(O)(=O)=O",
    "trifluoroacetate": "OC(=O)C(F)(F)F",
    "acetate": "CC(O)=O",
    "lactate": "CC(O)C(O)=O",
    "glycolate": "OCC(O)=O",
    "oxalate": "OC(=O)C(O)=O",
    "malonate": "OC(=O)CC(O)=O",
    "succinate": "OC(=O)CCC(O)=O",
    "fumarate / maleate": "OC(=O)C=CC(O)=O",
    "malate": "OC(=O)CC(O)C(O)=O",
    "tartrate": "OC(=O)C(O)C(O)C(O)=O",
    "citrate": "OC(=O)CC(O)(CC(O)=O)C(O)=O",
    "gluconate": "OCC(O)C(O)C(O)C(O)C(O)=O",
    "benzoate": "OC(=O)c1ccccc1",
    "salicylate": "OC(=O)c1ccccc1O",
    "hippurate": "OC(=O)CNC(=O)c1ccccc1",
    "palmitate": "CCCCCCCCCCCCCCCC(O)=O",
    "stearate": "CCCCCCCCCCCCCCCCCC(O)=O",
    "oleate": "CCCCCCCCC=CCCCCCCCC(O)=O",
    # bases
    "lysine": "NCCCCC(N)C(O)=O",
    "arginine": "NC(=N)NCCCC(N)C(O)=O",
    "meglumine": "CNCC(O)C(O)C(O)C(O)CO",
    "tromethamine": "NC(CO)(CO)CO",
    "ethanolamine": "NCCO",
    "diethanolamine": "OCCNCCO",
    "triethanolamine": "OCCN(CCO)CCO",
    "ethylenediamine": "NCCN",
    "piperazine": "C1CNCCN1",
    "benzathine": "C(NCc1ccccc1)CNCc1ccccc1",
    "choline": "C[N+](C)(C)CCO",
    "procaine": "CCN(CC)CCOC(=O)c1ccc(N)cc1",
}

_COUNTERION_QUERIES = None
_DEFAULT_FRAGMENT_REMOVER = None
_LARGEST_FRAGMENT_CHOOSER = None


def _topology_query(smiles: str) -> Chem.Mol:
    """Query matching a fragment by element and connectivity only.

    Charges are dropped and every bond is made generic, so the same query matches the
    neutral acid, the carboxylate, the ammonium, and a fragment whose aromaticity was
    never perceived because sanitization failed.
    """
    mol = Chem.MolFromSmiles(smiles)
    for atom in mol.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    smarts = Chem.MolToSmarts(mol)
    # Replace bond symbols outside brackets with the any-bond `~`.
    smarts = re.sub(r"\[[^\]]*\]|([-=#:/\\])", lambda m: "~" if m.group(1) else m.group(0), smarts)
    return Chem.MolFromSmarts(smarts)


def _counterion_queries() -> list[tuple[str, Chem.Mol, int]]:
    """(name, query, heavy atoms) for every entry of `_ORGANIC_COUNTERION_SMILES`."""
    global _COUNTERION_QUERIES
    if _COUNTERION_QUERIES is None:
        _COUNTERION_QUERIES = []
        for name, smi in _ORGANIC_COUNTERION_SMILES.items():
            q = _topology_query(smi)
            _COUNTERION_QUERIES.append((name, q, q.GetNumAtoms()))
    return _COUNTERION_QUERIES


def _default_fragment_remover():
    """RDKit's own salt/solvent list, used to recognise fragments it already knows."""
    global _DEFAULT_FRAGMENT_REMOVER
    if _DEFAULT_FRAGMENT_REMOVER is None:
        # Positional on purpose: the keyword is `fragmentFilename`, and a misspelt
        # keyword raised inside a try/except, which silently disabled this branch.
        _DEFAULT_FRAGMENT_REMOVER = rdMolStandardize.FragmentRemover("", False, False)
    return _DEFAULT_FRAGMENT_REMOVER


def _counterion_rank(frag: Chem.Mol) -> int:
    """How much a fragment looks like a counterion: 0 = not at all (the drug), 1 = one
    of the organic counterions in `_ORGANIC_COUNTERION_SMILES`, 2 = a salt or solvent
    in RDKit's own list, 3 = inorganic (chloride, sulfate, sodium, water).

    The rank orders fragments when EVERY fragment is on some list: lysine
    hydrochloride keeps lysine (1 < 3), salicylic acid in DMSO keeps the acid (1 < 2).
    """
    n_heavy = frag.GetNumHeavyAtoms()
    if n_heavy == 0 or not any(a.GetAtomicNum() == 6 for a in frag.GetAtoms()):
        return 3
    for _name, query, n_query in _counterion_queries():
        if n_query == n_heavy and frag.HasSubstructMatch(query):
            return 1
    remover = _default_fragment_remover()  # outside the try: a bad signature must be loud
    try:
        if remover.remove(frag).GetNumAtoms() == 0:
            return 2
    except Exception:
        pass
    return 0


def _largest_fragment_chooser():
    """LargestFragmentChooser, built once (construction is not free).

    `preferOrganic` keeps the organic partner even when the counterion has more heavy
    atoms — without it a methylamine sulfate would be reduced to the sulfate. It does
    nothing when BOTH partners are organic, which is why the known counterions are
    removed by rank first (`_drop_known_counterions`). `countHeavyAtomsOnly` makes
    the remaining size comparison independent of whether the record carries explicit
    hydrogens.
    """
    global _LARGEST_FRAGMENT_CHOOSER
    if _LARGEST_FRAGMENT_CHOOSER is None:
        params = rdMolStandardize.CleanupParameters()
        params.preferOrganic = True
        params.largestFragmentChooserCountHeavyAtomsOnly = True
        _LARGEST_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser(params)
    return _LARGEST_FRAGMENT_CHOOSER


def _drop_known_counterions(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Remove every fragment that looks more like a counterion than the best one does,
    keeping conformers and properties.

    Fragments are ranked by `_counterion_rank`; only those with the lowest rank survive.
    Normally that is the one unlisted fragment, the drug. When every fragment is on a
    list (lysine hydrochloride, sodium salicylate, salicylic acid in DMSO) the least
    counterion-like one survives, so a catalogue of small molecules that happen to be
    on the lists is still prepared. Ties go to the size rule in `strip_salts`.
    """
    frag_atoms = Chem.GetMolFrags(mol)
    if len(frag_atoms) < 2:
        return mol, False
    frag_mols = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    ranks = [_counterion_rank(f) for f in frag_mols]
    best = min(ranks)
    drop = [i for i, r in enumerate(ranks) if r > best]
    if not drop:
        return mol, False
    rw = Chem.RWMol(mol)
    for idx in sorted((a for i in drop for a in frag_atoms[i]), reverse=True):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    # RemoveAtom resets the ring info. Without this MMFF raised "RingInfo not
    # initialized" on the stripped molecule and the embedding fell back to UFF in
    # silence. Sanitizing is a no-op on input that was already sanitized; on input
    # that was not, fall back to the cheapest ring perception.
    try:
        Chem.SanitizeMol(out)
    except Exception:
        out.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(out)
    return out, True


_UNCHARGER = None


def _uncharger():
    global _UNCHARGER
    if _UNCHARGER is None:
        _UNCHARGER = rdMolStandardize.Uncharger()
    return _UNCHARGER


def neutralize_charges(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Bring a salt written in ionic notation back to the neutral form (F5-15).

    The upstream perception (`ligand_utils.py`) assigns Cation and Anion nodes by
    topology, never by formal charge: every sp3 amine is a Cation and every carboxyl
    carbon an Anion, whatever the file says. So the charge in the record adds nothing,
    but it does change the hydrogens, and hydrogens are what the HBond-donor pass reads:
    a `[NH+]` carries a donor the free base does not, a `C(=O)[O-]` lacks the donor the
    acid has. Measured: diphenhydramine 0 vs 1 donors, ibuprofen 1 vs 0, for the same
    molecule drawn two ways. Neutralising makes every record obey the convention the
    perception was written for, which is the one the rest of the catalogue already uses.

    RDKit's `Uncharger` does the chemistry: protonated amines lose their proton, anions
    gain one, quaternary ammoniums and charge-separated nitro groups are left alone. It
    cannot remove a hydrogen that is an explicit ATOM, which is how 3D supplier files
    arrive, so the decision is taken on a hydrogen-free copy and the hydrogens are put
    back with coordinates only when something actually changed. A record with no charge
    to remove is returned untouched, object and all, so parity on neutral molecules holds.

    Returns (mol, changed).
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return mol, False
    if not any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
        return mol, False
    try:
        has_explicit_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
        heavy = Chem.RemoveHs(mol) if has_explicit_h else mol
        neutral = _uncharger().uncharge(heavy)
        if neutral.GetNumAtoms() == heavy.GetNumAtoms() and all(
            a.GetFormalCharge() == b.GetFormalCharge() for a, b in zip(neutral.GetAtoms(), heavy.GetAtoms())
        ):
            return mol, False  # nothing the Uncharger touches (quaternary, nitro, ...)
        if has_explicit_h:
            neutral = Chem.AddHs(neutral, addCoords=True)
        return neutral, True
    except Exception:
        return mol, False


# NOTE(plugin, 2 Dec 2026): which charge state a prepared record is written in.
#   "ph"       the ionisation state at PREPARATION_PH (default 7.4), decided by
#              `ionization.py` -- the same code the "ph" perception reads, so what is
#              written is what is scored (ibuprofen as a carboxylate without its acidic H,
#              lidocaine as an ammonium with its N-H). Chosen by the user on 2 Dec 2026.
#   "neutral"  every record neutralised (`neutralize_charges`), the convention until then.
CHARGE_MODEL = "ph"
CHARGE_MODELS = ("ph", "neutral")
PREPARATION_PH = None  # None -> ionization.DEFAULT_PH


def charge_model_label() -> str:
    """One line for logs and manifests: how prepared records are charged."""
    from . import ionization

    if CHARGE_MODEL == "neutral":
        return "neutral (ionisable groups neutralised)"
    ph = ionization.DEFAULT_PH if PREPARATION_PH is None else PREPARATION_PH
    return f"ionised at pH {ph:g} (ionisation {ionization.IONIZATION_VERSION})"


def set_charge_state(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Put a record in the charge state CHARGE_MODEL asks for. Returns (mol, changed)."""
    if CHARGE_MODEL == "neutral":
        return neutralize_charges(mol)
    if CHARGE_MODEL != "ph":
        raise ValueError(f"unknown CHARGE_MODEL {CHARGE_MODEL!r} (one of {CHARGE_MODELS})")
    return ionize_charges(mol, PREPARATION_PH)


def ionize_charges(mol: Chem.Mol, ph: float | None = None) -> tuple[Chem.Mol, bool]:
    """Put a record in its ionisation state at `ph` (default `ionization.DEFAULT_PH`).

    The state is decided by `ionization.ionize_obmol` on an OpenBabel copy of the
    heavy-atom graph -- the same code the "ph" perception runs, so the file and the
    scorer agree -- and then applied to this record as proton moves only: an atom whose
    charge goes up by one gains one H, down by one loses one. Heavy atoms keep their
    coordinates and order; a hydrogen that leaves is the highest-numbered one on its atom;
    a hydrogen that arrives is placed by RDKit (`AddHs(addCoords=True)`) and appended
    after the others, so every record of a molecule ends up in the same atom order.
    A record without explicit hydrogens (a SMILES before embedding) just gets the new
    charges and H counts.

    The result does not depend on how the record was drawn: ionisable charges are removed
    first (`ionization.neutralize_obmol`). A record already in its state is returned
    untouched, object and all. If OpenBabel reads the record differently from RDKit, or
    the state cannot be reached by moving protons, the record is returned untouched too:
    preparation never gets worse.

    Returns (mol, changed).
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return mol, False
    try:
        from openbabel import openbabel as ob

        from . import ionization

        ph = ionization.DEFAULT_PH if ph is None else float(ph)
        work = Chem.Mol(mol)
        for atom in work.GetAtoms():
            atom.SetIntProp("_ion_idx", atom.GetIdx())
        # every ordinary H goes, including one that fixes C=N stereo (e-Drug3D draws
        # metformin's =N-H that way): the decision is taken on the heavy-atom graph
        params = Chem.RemoveHsParameters()
        params.removeDefiningBondStereo = True
        params.removeWithWedgedBond = True
        params.removeIsotopes = False
        heavy = Chem.RemoveHs(work, params)
        orig_idx = [a.GetIntProp("_ion_idx") for a in heavy.GetAtoms()]
        start = [(a.GetFormalCharge(), a.GetTotalNumHs()) for a in heavy.GetAtoms()]

        obmol = ob.OBMol()
        conv = ob.OBConversion()
        conv.SetInFormat("mol")
        if not conv.ReadString(obmol, Chem.MolToMolBlock(heavy)) or obmol.NumAtoms() != heavy.GetNumAtoms():
            return mol, False
        ob_start = [
            (obmol.GetAtom(i + 1).GetFormalCharge(), obmol.GetAtom(i + 1).GetImplicitHCount())
            for i in range(obmol.NumAtoms())
        ]
        if any(a.GetAtomicNum() == 1 for a in heavy.GetAtoms()):
            # isotopic hydrogens (CD3) stay explicit on both sides: compare heavy atoms only
            keep = [i for i, a in enumerate(heavy.GetAtoms()) if a.GetAtomicNum() != 1]
        else:
            keep = range(len(start))
        if any(start[i] != ob_start[i] for i in keep):
            return mol, False  # the two toolkits disagree on the input: do not guess
        ionization.ionize_obmol(obmol, ph)
        target = [
            (obmol.GetAtom(i + 1).GetFormalCharge(), obmol.GetAtom(i + 1).GetImplicitHCount())
            for i in range(obmol.NumAtoms())
        ]
        changes = []
        for k in keep:
            (q0, h0), (q1, h1) = start[k], target[k]
            if (q0, h0) == (q1, h1):
                continue
            if q1 - q0 != h1 - h0:
                return mol, False  # not a proton move (bond orders changed?): refuse
            changes.append((orig_idx[k], q1, h1))
        if not changes:
            return mol, False

        has_explicit_h = any(a.GetAtomicNum() == 1 and a.GetIsotope() == 0 for a in mol.GetAtoms())
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            atom.SetIntProp("_ion_idx", atom.GetIdx())
        drop: list[int] = []
        grow: list[int] = []
        for i, q1, h1 in changes:
            atom = rw.GetAtomWithIdx(i)
            h_atoms = sorted(
                n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1 and n.GetIsotope() == 0
            )
            kept = min(len(h_atoms), h1)
            drop += h_atoms[kept:]
            atom.SetFormalCharge(q1)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(h1 - kept)
            if has_explicit_h and h1 > kept:
                grow.append(i)
            for bond in atom.GetBonds():  # an =NH2+ has no C=N stereo left to keep
                if bond.GetBondType() == Chem.BondType.DOUBLE:
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
        for j in sorted(drop, reverse=True):
            rw.RemoveAtom(j)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        if grow:
            where = {a.GetIntProp("_ion_idx"): a.GetIdx() for a in out.GetAtoms()}
            out = Chem.AddHs(out, addCoords=True, onlyOnAtoms=tuple(where[i] for i in grow))
        for atom in out.GetAtoms():
            if atom.HasProp("_ion_idx"):
                atom.ClearProp("_ion_idx")
        for prop in mol.GetPropNames(includePrivate=True, includeComputed=False):
            if not out.HasProp(prop):
                try:
                    out.SetProp(prop, mol.GetProp(prop))
                except Exception:
                    pass
        # The state written must be a fixed point: read back and ionised again, it has to
        # stay as it is. A record that does not converge (a malformed group the rules do
        # not recognise) is left as it came.
        check = Chem.RemoveHs(out, params)
        obcheck = ob.OBMol()
        if not conv.ReadString(obcheck, Chem.MolToMolBlock(check)):
            return mol, False
        ionization.ionize_obmol(obcheck, ph)
        if any(
            (a.GetFormalCharge(), a.GetTotalNumHs())
            != (obcheck.GetAtom(i + 1).GetFormalCharge(), obcheck.GetAtom(i + 1).GetImplicitHCount())
            for i, a in enumerate(check.GetAtoms())
            if a.GetAtomicNum() != 1
        ):
            return mol, False
        return out, True
    except Exception:
        return mol, False


def _choose_parent(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """The fragment-selection half of `strip_salts`: (parent, stripped)."""
    try:
        mol, dropped = _drop_known_counterions(mol)
        if len(Chem.GetMolFrags(mol)) < 2:
            return mol, dropped
    except Exception:
        dropped = False

    try:
        parent = _largest_fragment_chooser().choose(mol)
    except Exception:
        # Unsanitizable input (common in supplier files): fall back to a plain
        # largest-fragment pick, which does not require sanitization. Same preference
        # for an organic fragment as the chooser, otherwise a sulfate beats methylamine.
        try:
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
            parent = max(
                frags,
                key=lambda f: (
                    any(a.GetAtomicNum() == 6 for a in f.GetAtoms()),
                    f.GetNumHeavyAtoms(),
                    f.GetNumAtoms(),
                ),
            )
        except Exception:
            return mol, dropped
    if parent is None or parent.GetNumAtoms() == 0:
        return mol, dropped
    return parent, True


def strip_salts(mol: Chem.Mol) -> tuple[Chem.Mol, bool]:
    """Drop counterions and solvent, keep the drug, and set its charge state (CHARGE_MODEL).

    PharmacoNet scores every fragment in the record indiscriminately, so a counterion
    contributes its OWN pharmacophore features: a mesylate adds an Anion node (weight 8),
    a citrate three of them. Measured on the same active, the score went 23.2 (free base)
    -> 79.2 (mesylate) -> 143.8 (citrate). Ranking a catalogue therefore partly ranks the
    salt forms, not the molecules.

    Three steps. Fragments are ranked (`_counterion_rank`: unlisted drug, then the organic
    counterions in `_ORGANIC_COUNTERION_SMILES`, then RDKit's salt list, then inorganic)
    and only the lowest rank survives. If more than one fragment is left, the largest
    (preferably organic) one wins. Size alone was the original rule, and it kept the
    pamoate of pyrantel pamoate and the lysine of theophylline lysine, because both are
    bigger than the drug. Finally the survivor is put in its charge state
    (`set_charge_state`: ionised at pH 7.4 since 2 Dec 2026, neutralised before), so a
    hydrochloride drawn as `[NH+]...[Cl-]` and one drawn as `N...Cl` give the same
    molecule; this step also runs on single-fragment records.

    Conformers of the surviving fragment are preserved, so this is safe on ready-made 3D
    files: they keep the supplier's coordinates and are never re-embedded.

    Returns:
        (mol, stripped) — `stripped` is True when a fragment was actually removed;
        a change of charge state alone does not set it. On any failure the molecule is returned
        untouched, so preparation never gets worse.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return mol, False
    try:
        multi = len(Chem.GetMolFrags(mol)) >= 2
    except Exception:
        return mol, False
    parent, stripped = _choose_parent(mol) if multi else (mol, False)
    parent, _ = set_charge_state(parent)
    return parent, stripped


# --------------------------------------------------------------------------- #
# 2D detection
# --------------------------------------------------------------------------- #

def mol_is_probably_2d(mol: Chem.Mol, z_threshold: float = 1e-3) -> bool:
    """True if the molecule carries no usable 3D coordinates.

    The signal is the dimensionality field of the molblock, which RDKit exposes as
    `Conformer.Is3D()` and which survives the SDF roundtrip. RDKit already cross-checks
    the field against the coordinates ("molecule is tagged as 2D, but at least one Z
    coordinate is not zero. Marking the mol as 3D"), so it is right in both directions.

    The previous test — `max|z| < 1e-3` — misread any genuinely 3D but PLANAR molecule
    whose plane happens to lie on xy as 2D and re-embedded it: an SDF writes coordinates
    to four decimals, so a flat naphthalene aligned to xy arrives with every z at exactly
    0.0000 and is indistinguishable from a depiction by coordinates alone. The header is
    the only thing that can tell them apart.

    `z_threshold` is unused and kept only for callers.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return False
    if mol.GetNumConformers() == 0:
        return True
    try:
        return not mol.GetConformer().Is3D()
    except Exception:
        return True


def _spans_three_dimensions(coords, tol: float = 0.1) -> bool:
    """True if these coordinates are not confined to a plane (or to a point).

    Measures the RMS spread along the SMALLEST principal axis, which unlike a test on z
    does not depend on how the structure is oriented: a 2D depiction that has been
    rotated is still caught. Molecules with fewer than four atoms are always planar, so
    they are reported as flat.
    """
    if len(coords) < 4:
        return False
    P = np.asarray(coords, dtype=float)
    P = P - P.mean(axis=0)
    try:
        smallest = float(np.linalg.svd(P, compute_uv=False)[2])
    except Exception:
        return True
    return smallest / (len(coords) ** 0.5) > tol


def pbmol_is_probably_2d(pbmol, z_threshold: float = 1e-3) -> bool:
    """True if an OpenBabel molecule carries no usable 3D coordinates.

    MOL2 always has three coordinate columns, so `OBMol.GetDimension()` reports 3 even
    for a file whose coordinates are all zero — the dimensionality field cannot be
    trusted here the way the molblock header can (see `mol_is_probably_2d`). The geometry
    itself is the only evidence available, so a structure confined to a plane counts as
    2D. A genuinely planar molecule supplied as MOL2 is therefore regenerated; for a flat
    rigid molecule that produces essentially the same geometry, which is why this trade
    is acceptable here and not for SDF.
    """
    try:
        dim = pbmol.OBMol.GetDimension()
    except Exception:
        dim = 0
    if dim < 3:
        return True
    return not _spans_three_dimensions([atom.coords for atom in pbmol.atoms])


# --------------------------------------------------------------------------- #
# stereochemistry
# --------------------------------------------------------------------------- #

# A molecule with this many unspecified stereo elements would explode into more isomers
# than anyone wants to screen (2^n). Over the cap the molecule is prepared as before — one
# mixed ensemble — and the caller is told, instead of silently producing 4096 rows.
MAX_STEREO_ISOMERS = 16


def unassigned_stereo_count(mol: Chem.Mol) -> int:
    """How many stereo elements are stereogenic but left unspecified."""
    try:
        return sum(
            1
            for element in Chem.FindPotentialStereo(Chem.Mol(mol))
            if element.specified == Chem.StereoSpecified.Unspecified
        )
    except Exception:
        return 0


def _stereo_descriptor(mol: Chem.Mol) -> str:
    """Short CIP-style label for one isomer, e.g. `11S` or `3R,5S` or `2-3E`.

    Atom and bond numbers are 1-based and refer to the prepared file, so two isomers of the
    same molecule are told apart by something checkable rather than by an ordinal.
    """
    try:
        m = Chem.Mol(mol)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        parts = []
        for atom in m.GetAtoms():
            if atom.HasProp("_CIPCode"):
                parts.append(f"{atom.GetIdx() + 1}{atom.GetProp('_CIPCode')}")
        for bond in m.GetBonds():
            stereo = bond.GetStereo()
            if stereo == Chem.BondStereo.STEREOE:
                parts.append(f"{bond.GetBeginAtomIdx() + 1}-{bond.GetEndAtomIdx() + 1}E")
            elif stereo == Chem.BondStereo.STEREOZ:
                parts.append(f"{bond.GetBeginAtomIdx() + 1}-{bond.GetEndAtomIdx() + 1}Z")
        label = ",".join(parts)
        return label if len(label) <= 24 else ""
    except Exception:
        return ""


def enumerate_stereoisomers(mol: Chem.Mol, max_isomers: int = MAX_STEREO_ISOMERS):
    """(isomers, note) — one entry per stereoisomer of the UNSPECIFIED centres.

    ETKDG only constrains the stereocentres that are already assigned: on an ambiguous one
    it picks freely, and picks differently for each conformer. The ensemble written for a
    molecule with an unspecified centre is therefore a MIXTURE of different molecules, and
    the score is the average over that mixture — verified: ibuprofen with no stereo gives
    5 R + 5 S out of 10 conformers, threonine gives three diastereomers with multiplicities
    5/4/1, a 2D SDF with the wedges cleared gives 4 R + 3 S.

    Enumerating makes each isomer its own molecule with its own ensemble, its own row and
    its own score, which is what the input actually leaves open. It does NOT touch defined
    stereochemistry: molecules with everything specified come back unchanged, as a
    single-element list.

    Isomers are ordered by canonical isomeric SMILES, so two identical runs produce the
    same files in the same order.
    """
    # NOTE(plugin, 2 Dec 2026): enumerated on the NEUTRAL form, then put back in the charge
    # state. To RDKit a protonated amine with three different substituents ([NH+]) is a
    # stereocentre; it is not one in practice (it inverts through its free base), and
    # enumerating it would turn every such ionised molecule into two identical rows.
    charged = any(a.GetFormalCharge() != 0 for a in mol.GetAtoms())
    if charged:
        try:
            base, _ = neutralize_charges(mol)
        except Exception:
            base = mol
        if base is not mol:
            isomers, note = enumerate_stereoisomers(base, max_isomers)
            if len(isomers) == 1 and isomers[0] is base:
                return [mol], note
            return [set_charge_state(iso)[0] for iso in isomers], note
    n_unassigned = unassigned_stereo_count(mol)
    if n_unassigned == 0:
        return [mol], None
    expected = 2 ** n_unassigned
    if expected > max_isomers:
        return [mol], (
            f"{n_unassigned} unspecified stereo element(s) would give {expected} isomers, "
            f"over the cap of {max_isomers}: prepared as one mixed ensemble instead"
        )
    try:
        options = StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=max_isomers)
        isomers = list(EnumerateStereoisomers(Chem.Mol(mol), options=options))
    except Exception as e:
        return [mol], f"stereo enumeration failed ({e}): prepared as one mixed ensemble"
    if len(isomers) < 2:
        return [mol], None
    try:
        isomers.sort(key=lambda m: Chem.MolToSmiles(m, isomericSmiles=True))
    except Exception:
        pass
    return isomers, None


# --------------------------------------------------------------------------- #
# conformer generation
# --------------------------------------------------------------------------- #

def generate_3d_conformers(
    mol: Chem.Mol,
    num_conformers: int = 10,
    random_seed: int = 0xF00D,
    prune_rms: float = 0.5,
    desalt: bool = True,
    num_threads: int = 0,
    keep_explicit_hs: bool = False,
) -> tuple[Chem.Mol, list[int]]:
    """
    Generate up to `num_conformers` 3D conformers for a molecule.

    PharmacoNet averages the per-conformer best score over every conformer in the file
    (`GraphMatcher._run_average`), so the conformer count is the denominator of the score,
    not a free parameter. Returns (mol_with_confs, conf_ids).
    Counterions are removed and the charge state set (see `strip_salts`); the tautomer is
    left alone.

    `num_threads=0` uses every core. Embedding and minimisation were left single-threaded,
    which cost about 4x on a real library (measured 3.47 s -> 0.88 s on 20 molecules at 10
    conformers). With a fixed `random_seed` the result is bit-identical either way —
    verified to 0.00e+00 on the coordinates — so this changes the time, not the score.

    `keep_explicit_hs` returns the molecule with the hydrogens still on. The scorer drops
    them anyway, so it makes no difference to the score; it exists for `top_up_ensemble`,
    which has to hand back conformers whose atom order matches records that already carry
    explicit hydrogens.
    """
    mol = Chem.Mol(mol)
    # Counterions must go BEFORE embedding: ETKDG places disconnected fragments
    # arbitrarily, and they would carry their own pharmacophore features into the score.
    if desalt:
        mol, _ = strip_salts(mol)

    # RDKit embedding generally needs hydrogens for reasonable geometry.
    mol_h = Chem.AddHs(mol, addCoords=True)

    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.numThreads = num_threads
    if prune_rms and prune_rms > 0:
        params.pruneRmsThresh = prune_rms  # drop near-duplicate conformers

    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(num_conformers)), params=params))
    if not cids:
        # Fallback for hard cases (bridged/strained rings) that ETKDG can't seed.
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(num_conformers)), params=params))
    if not cids:
        raise ValueError("RDKit failed to embed 3D conformers")

    # Geometry optimization only (all conformers); not protonation/standardization.
    # ignoreInterfragInteractions=False (RDKit defaults to True): should more than one
    # fragment still be present here — strip_salts() bailed out, or the entry is a genuine
    # multi-component one — the default leaves the fragments interpenetrating (measured
    # 0.16-0.86 A between them), which inflates the score. No effect on the normal
    # single-fragment case.
    try:
        AllChem.MMFFOptimizeMoleculeConfs(
            mol_h, maxIters=200, numThreads=num_threads, ignoreInterfragInteractions=False
        )
    except Exception:
        try:
            AllChem.UFFOptimizeMoleculeConfs(
                mol_h, maxIters=200, numThreads=num_threads, ignoreInterfragInteractions=False
            )
        except Exception:
            pass

    # Remove explicit Hs again because PMNet removes hydrogens internally anyway — unless
    # the caller needs the atom order to keep matching a record that has them.
    mol_3d = mol_h if keep_explicit_hs else Chem.RemoveHs(mol_h)
    return mol_3d, cids


# --------------------------------------------------------------------------- #
# walking the library
# --------------------------------------------------------------------------- #

# .mol is a single-record MDL file; SDMolSupplier reads it like a one-entry SDF.
MDL_EXTENSIONS = (".sdf", ".mol")
MOL2_EXTENSIONS = (".mol2",)
STRUCTURE_EXTENSIONS = MDL_EXTENSIONS + MOL2_EXTENSIONS
# `.smiles`, `.ism` and `.can` are the other unambiguous SMILES extensions. `.txt` and
# `.csv` are deliberately NOT here: a library folder often holds metadata under those
# names, and swallowing them would turn documentation into failure rows.
SMILES_EXTENSIONS = (".smi", ".smiles", ".ism", ".can")
LIBRARY_EXTENSIONS = STRUCTURE_EXTENSIONS + SMILES_EXTENSIONS


def iter_library_files(path):
    """Yield molecule files for a single FILE or a DIRECTORY, recursively.

    Two things this gets right that the original did not:

    - **Recursive.** `glob` only looked at the top level, while `run_screening` uses
      `rglob`. A library organised in sub-folders was accepted by the GUI (because one
      file happened to sit in the root) and then quietly screened minus everything below.
    - **Case-insensitive.** `pathlib.glob` is case-SENSITIVE even on macOS, so `LIG.SDF`
      was invisible here while the Qt file dialog happily offered it.

    Files are yielded grouped by extension and sorted, so the order in which name
    collisions get resolved is deterministic.
    """
    p = Path(path)
    if p.is_file():
        if p.suffix.lower() in LIBRARY_EXTENSIONS:
            yield p
    elif p.is_dir():
        entries = [f for f in p.rglob("*") if f.is_file()]
        for ext in LIBRARY_EXTENSIONS:
            yield from sorted(f for f in entries if f.suffix.lower() == ext)


# --------------------------------------------------------------------------- #
# repairing records RDKit refuses
# --------------------------------------------------------------------------- #

# An atom carrying ONE bond more than its neutral valence is not a broken molecule: it is
# an ion whose charge the `M  CHG` block never declared. Deliberately narrow — exactly one
# bond too many — so it cannot touch a nitro group written as N(=O)=O (valence 5, which
# RDKit fixes by itself) or a sulfone (valence 6, which RDKit accepts).
_ION_CHARGE = {7: +1, 8: +1, 15: +1, 16: +1, 5: -1}  # N,O,P,S -> cation ; B -> anion
_NEUTRAL_VALENCE = {7: 3, 8: 2, 15: 3, 16: 2, 5: 3}


def _explicit_valence(atom) -> float:
    """Sum of bond orders, counting an aromatic bond as 1 (nothing is perceived yet)."""
    total = 0.0
    for bond in atom.GetBonds():
        if bond.GetBondType() == Chem.BondType.AROMATIC:
            total += 1.0
        else:
            total += bond.GetBondTypeAsDouble()
    return total


def _fix_undeclared_ions(rwmol) -> list[str]:
    """Give the charge back to atoms that are ions without saying so. Returns notes."""
    notes = []
    for atom in rwmol.GetAtoms():
        z = atom.GetAtomicNum()
        if z not in _ION_CHARGE or atom.GetFormalCharge() != 0:
            continue
        if _explicit_valence(atom) == _NEUTRAL_VALENCE[z] + 1:
            atom.SetFormalCharge(_ION_CHARGE[z])
            atom.SetNoImplicit(True)
            notes.append(f"charge {_ION_CHARGE[z]:+d} inferred on {atom.GetSymbol()}"
                         f"{atom.GetIdx() + 1}")
    return notes


def _aromatic_nh_candidates(mol) -> list[int]:
    """Aromatic nitrogens that could be the missing -NH- of an unkekulizable ring."""
    out = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 0:
            continue
        aromatic_bonds = [b for b in atom.GetBonds() if b.GetBondType() == Chem.BondType.AROMATIC]
        # Two aromatic bonds and no hydrogen: the pyrrole-type nitrogen of an azole
        # written with type-4 bonds, whose H the file never spelled out.
        if len(aromatic_bonds) == 2 and atom.GetDegree() == 2 and atom.GetNumExplicitHs() == 0:
            out.append(atom.GetIdx())
    return out


def repair_record(mol: Chem.Mol) -> tuple[Chem.Mol | None, list[str]]:
    """Try to make a record RDKit refused usable again. Returns (mol|None, notes).

    RDKit parses these files fine and then rejects them at SANITIZATION, which is a
    judgement about chemistry, not about the file. Measured on the two forms that actually
    occur in supplier catalogues:

      - `Explicit valence for atom N, 4, is greater than permitted` — a quaternary
        ammonium whose `M  CHG` block is missing. Also boron: B with four bonds is a
        borate.
      - `Can't kekulize mol` — an azole drawn with type-4 (aromatic) bonds whose N-H was
        never written.

    Skipping sanitization instead of repairing does NOT work: the molecule comes back as
    an object, but `MolToSmiles` and `EmbedMultipleConfs` sanitize internally and fail
    again, so it can be neither grouped nor given conformers. Repairing restores full
    fidelity — verified that the two ion cases come back as `C[N+](C)(C)C` and
    `O[B-](O)(O)O` and embed normally, and that 8 healthy records pass through byte for
    byte unchanged.

    A genuinely impossible record (pentavalent carbon) is refused, which is correct.
    """
    if mol is None:
        return None, []

    def attempt(builder) -> tuple[Chem.Mol | None, list[str]]:
        work = Chem.RWMol(mol)
        try:
            Chem.FastFindRings(work)  # ring membership without sanitizing
        except Exception:
            pass
        notes = _fix_undeclared_ions(work)
        extra = builder(work)
        if extra is None:
            return None, notes
        notes.extend(extra)
        out = work.GetMol()
        try:
            Chem.SanitizeMol(out)
        except Exception:
            return None, notes
        return out, notes

    # First try the ion charges alone: they are safe and independent.
    fixed, notes = attempt(lambda _work: [])
    if fixed is not None:
        return fixed, notes

    # Then the missing aromatic N-H. Which nitrogen gets it matters — in imidazole only
    # ONE of the two may — so each candidate is tried in turn instead of all at once.
    for index in _aromatic_nh_candidates(mol):
        def add_hydrogen(work, index=index):
            atom = work.GetAtomWithIdx(index)
            atom.SetNumExplicitHs(1)
            atom.SetNoImplicit(True)
            return [f"H added on aromatic N{index + 1}"]

        fixed, notes = attempt(add_hydrogen)
        if fixed is not None:
            return fixed, notes

    return None, []


# The highest explicit valence each main-group element can reach under ANY reasonable
# charge: C 4, N 4 (ammonium), O 3 (oxonium), S 6 (sulfate), P 5 (phosphate), B 4
# (borate), Cl/Br/I 7 (perchlorate and friends). Elements not listed — transition metals
# above all — get no judgement, because their valence genuinely varies.
_MAX_VALENCE = {1: 1, 5: 4, 6: 4, 7: 4, 8: 3, 9: 1, 14: 4, 15: 5, 16: 6, 17: 7, 35: 7, 53: 7}


def _implausible_atoms(raw: Chem.Mol) -> list[str]:
    """Atoms whose valence no charge could explain. Empty means «this could be a molecule».

    This is the «does it make sense?» test, and it runs only AFTER the repair failed. It
    is what separates a quaternary ammonium missing its charge — a real molecule, badly
    written — from a carbon with eight bonds, which is not a molecule at all.
    """
    problems = []
    for atom in raw.GetAtoms():
        limit = _MAX_VALENCE.get(atom.GetAtomicNum())
        if limit is None:
            continue
        valence = _explicit_valence(atom)
        if valence > limit:
            problems.append(f"{atom.GetSymbol()}{atom.GetIdx() + 1} has valence "
                            f"{valence:g} (max {limit})")
    return problems


# --------------------------------------------------------------------------- #
# cutting a file into records, without trusting the parser's own segmentation
# --------------------------------------------------------------------------- #

# The counts line of a V2000/V3000 molblock: atom and bond counts in the first six
# columns, the version stamp at the end. It is the one line of a record that cannot be
# mistaken for anything else, so it is what reveals a second molecule hidden inside one
# `$$$$` record.
_COUNTS_LINE = re.compile(r"^[ \d]{6}.{0,33}V[23]000\s*$")


def _looks_like_molblock(text: str) -> bool:
    """Whether a run of raw text can be a molblock at all.

    A molblock announces itself: a counts line (`  5  4  0 … V2000`) on its fourth line,
    or failing that the version token or `M  END` somewhere inside. Anything without one
    of those is not a damaged molecule, it is not a molecule.
    """
    lines = text.splitlines()
    if any(_COUNTS_LINE.match(line) for line in lines):
        return True
    return "V2000" in text or "V3000" in text or "M  END" in text


def _mdl_chunks(text: str) -> list[str]:
    """The `$$$$`-delimited records of an SDF as raw text, terminator excluded.

    The terminator rule is RDKit's own — a line that STARTS with `$$$$` — so that this
    segmentation and the supplier's can be compared record by record. A blank record
    (two consecutive terminators) is kept as an empty string, because RDKit's reader sees
    its terminator too and the alignment counts terminators.

    The text after the LAST terminator is a record only when it looks like a molblock.
    An SDF may legitimately end without a final `$$$$`, and RDKit reads that last record,
    so it has to be kept — but a footer line, a `# comment` or the Ctrl-Z (0x1A) that DOS
    writers put at the end of a file is not a molecule. RDKit absorbs that text into the
    previous item and reads nothing extra (measured); taking it for a record turned a
    perfectly good one-molecule file into «2 molecules, 1 of them a malformed record».
    """
    chunks, current = [], []
    for line in text.splitlines():
        if line.startswith("$$$$"):
            chunks.append("\n".join(current))
            current = []
        else:
            current.append(line)
    trailing = "\n".join(current)
    if trailing.strip() and (not chunks or _looks_like_molblock(trailing)):
        # `not chunks`: a file with no terminator at all is one record, whatever it holds —
        # dropping it there would lose the only molecule instead of a footer.
        chunks.append(trailing)
    return chunks


def _split_embedded_molblocks(chunk: str) -> list[str]:
    """One raw record, cut again wherever a SECOND molblock starts inside it.

    A `$$$$` missing between two molecules (two files concatenated, a writer that lost a
    separator) or a missing `M  END` puts two molecules in one record. RDKit reads the
    first and quietly ignores what follows as stray data lines, or rejects the whole
    record — either way the second molecule is never seen. Each further counts line marks
    a molecule, and its molblock starts three lines earlier (title, program line, comment).
    """
    if chunk.count("V2000") + chunk.count("V3000") <= 1:
        return [chunk]       # the common case, settled without a regex per line
    lines = chunk.split("\n")
    starts = [i for i, line in enumerate(lines) if _COUNTS_LINE.match(line)]
    if len(starts) <= 1:
        return [chunk]
    cuts = [0]
    for k in starts[1:]:
        cuts.append(max(k - 3, cuts[-1] + 1))
    cuts.append(len(lines))
    return ["\n".join(lines[a:b]) for a, b in zip(cuts, cuts[1:])]


def _parse_mdl_block_isolated(block: str):
    """Parse ONE raw record on its own, with RDKit's own handling of the SD data fields.

    Only for records the file supplier mis-segmented: it costs ~1.3 ms against ~0.03 ms
    per record for the file supplier, so the aligned records keep the fast path. The blank
    line before the terminator is part of the format — without it RDKit folds `$$$$` into
    the value of the last tag — and adding one to a record that already ends blank is
    harmless.
    """
    supplier = Chem.SDMolSupplier()
    try:
        supplier.SetData(block.rstrip("\n") + "\n\n$$$$\n", removeHs=False)
        for mol in supplier:
            return mol
    except Exception:
        return None
    return None


def _block_looks_3d(block: str) -> bool:
    """Whether a raw MDL record carries usable 3D coordinates.

    The dimensionality field of the header line is the primary signal, exactly as in
    `mol_is_probably_2d`. Writers that leave it blank fall back to the geometry itself.
    """
    lines = block.splitlines()
    if len(lines) > 1:
        header = lines[1]
        if "3D" in header:
            return True
        if "2D" in header:
            return False
    coords = []
    for line in lines[4:]:
        try:
            coords.append((float(line[0:10]), float(line[10:20]), float(line[20:30])))
        except (ValueError, IndexError):
            break
    return bool(coords) and _spans_three_dimensions(coords)


def _openbabel_can_read(block: str) -> int:
    """Heavy-atom count OpenBabel gets out of a raw record, or 0 if it cannot read it.

    OpenBabel is more permissive than RDKit, but permissiveness is not free: on a record
    with an unknown element it silently drops the atom, and on one missing `M  END` it
    loses the hydrogens. So it is used only to answer «is there a molecule in here at
    all», never to derive a topology.
    """
    try:
        from openbabel import pybel

        pbmol = pybel.readstring("sdf", block + "\n$$$$\n")
        pbmol.removeh()
        return len(pbmol.atoms)
    except Exception:
        return 0


def _read_mdl_records(file_path: Path):
    """(mols, bad, repaired, notes) for an .sdf/.mol file.

    `bad` holds one dict per record that could not be turned into an RDKit molecule:
    `record`, `reason`, `block` (raw text), `is_3d`, `openbabel_atoms`. The caller decides
    what to do with each — repair already happened here, so what is left is either
    copyable or reportable. `notes` are `(record, text)` pairs about records that had to
    be recovered from a damaged file.

    Unreadable records used to be dropped by a bare list comprehension: a 50-molecule SDF
    with 10 unsanitizable entries prepared 40 molecules, reported no failure, and passed
    the internal consistency check — because the check counted the survivors. Each one is
    now a molecule that has to be accounted for.

    **Segmentation.** The file supplier is fast, but on a damaged record its error
    recovery reads past that record's own `$$$$` and skips to the NEXT one, so the record
    after a broken one — a missing `M  END`, a `$$$$` right after the title, a data field
    without its blank line, an empty record — was swallowed without a trace; CR-only line
    endings collapsed a whole file into one record; and a `$$$$` or `M  END` missing
    between two molecules hid the second inside the first. So the file is ALSO cut into
    records here, on the same terminator rule, and the supplier's own record text
    (`GetItemText`) says how many raw records each of its items actually covered. An item
    that covers exactly one raw record is taken as it is; everything else — swallowed
    records, records the supplier never reached, molblocks hidden inside a record — is
    parsed on its own, so every molblock in the file ends up as either a molecule or a
    `bad` entry. The alignment itself is skipped when it cannot be needed: with exactly
    one non-None item per raw record and no record cut in two, the supplier can only have
    read one record per item, because it reads past a terminator only on its error path.
    Measured on one-record catalogue files: 2.1 ms per file either way for a clean file,
    +0.8 ms for a file that needs the alignment, 1.3 ms per record parsed in isolation.
    """
    text = file_path.read_text(encoding="utf-8", errors="replace")
    chunks = _mdl_chunks(text)
    blocks: list[str] = []            # every molblock of the file, in order
    records_of_chunk: list[list[int]] = []
    chunk_of: list[int] = []
    for ci, chunk in enumerate(chunks):
        pieces = [] if not chunk.strip() else _split_embedded_molblocks(chunk)
        records_of_chunk.append(list(range(len(blocks), len(blocks) + len(pieces))))
        blocks.extend(pieces)
        chunk_of.extend([ci] * len(pieces))

    unseen = object()
    parsed: list = [unseen] * len(blocks)
    recovered: set[int] = set()        # records the supplier had swallowed or skipped
    items: list = []
    supplier = None
    try:
        supplier = Chem.SDMolSupplier(str(file_path), removeHs=False)
        for mol in supplier:
            items.append(mol)
    except Exception:
        pass                           # whatever it did not reach is parsed below

    if len(items) == len(chunks) == len(blocks) and all(m is not None for m in items):
        parsed = list(items)           # a clean file: one item per record, nothing to align
        items = []
    cursor = 0                         # first chunk not yet covered by a supplier item
    for i, mol in enumerate(items):
        if cursor >= len(chunks):
            break                      # an item with no raw record of its own (trailing blank lines)
        item_text = None
        try:
            item_text = supplier.GetItemText(i)
        except Exception:
            pass
        span = 1
        if item_text is not None:
            span = max(1, item_text.count("\n$$$$") + item_text.startswith("$$$$"))
        first, last = cursor, min(cursor + span, len(chunks))
        cursor = last
        if span == 1 and item_text is not None and len(records_of_chunk[first]) == 1:
            parsed[records_of_chunk[first][0]] = mol
            continue
        for ci in range(first, last):
            for r in records_of_chunk[ci]:
                parsed[r] = _parse_mdl_block_isolated(blocks[r])
                if ci > first or len(records_of_chunk[ci]) > 1:
                    recovered.add(r)
    for r, block in enumerate(blocks):
        if parsed[r] is unseen:
            parsed[r] = _parse_mdl_block_isolated(block)
            recovered.add(r)

    mols, bad, repaired, notes = [], [], [], []
    for r, block in enumerate(blocks):
        number = r + 1
        if r in recovered:
            if len(records_of_chunk[chunk_of[r]]) > 1:
                notes.append((number, f"no `$$$$` separator before this molecule: split out of "
                                      f"record {chunk_of[r] + 1} of the file"))
            else:
                notes.append((number, "recovered: the reader had skipped this record after a "
                                      "damaged one"))
        mol = parsed[r]
        if mol is not None:
            mol.SetProp(REC_TAG, str(number))
            mols.append(mol)
            continue
        try:
            raw = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False) if block else None
            fixed, fix_notes = repair_record(raw)
            if fixed is not None:
                fixed.SetProp(REC_TAG, str(number))
                mols.append(fixed)
                repaired.append((number, "; ".join(fix_notes) or "repaired"))
                continue
            if raw is None:
                reason = "malformed SDF record (RDKit could not even parse the molblock)"
                implausible = []
            else:
                reason = _sanitization_reason(raw)
                implausible = _implausible_atoms(raw)
                if implausible:
                    reason = f"{reason} — {'; '.join(implausible)}"
            entry = {
                "record": number,
                "reason": reason,
                "block": block,
                "parsed": raw is not None,
                "implausible": implausible,
                "is_3d": _block_looks_3d(block) if block else False,
                "openbabel_atoms": _openbabel_can_read(block) if block else 0,
            }
        except Exception as e:
            # One record that makes the examination itself blow up must not take the
            # whole file down with it: it is reported on its own, like any other.
            entry = {
                "record": number,
                "reason": f"record could not be examined: {e}",
                "block": block, "parsed": False, "implausible": [],
                "is_3d": False, "openbabel_atoms": 0,
            }
        bad.append(entry)
    return mols, bad, repaired, notes


def _sanitization_reason(raw: Chem.Mol) -> str:
    """The real reason RDKit refuses a record, instead of a generic «could not sanitize»."""
    try:
        Chem.SanitizeMol(Chem.Mol(raw))
        return "record rejected by RDKit for an unknown reason"
    except Exception as e:
        return str(e).splitlines()[0].strip() or type(e).__name__


_MOL2_HEADER = "@<TRIPOS>MOLECULE"
_MOL2_ATOMS = "@<TRIPOS>ATOM"


def _mol2_records(text: str) -> list[tuple[str, str]]:
    """The records of a MOL2 as `(kind, raw text)`, one per molecule the file holds.

    `kind` is "record" for a `@<TRIPOS>MOLECULE` block, or "headless" for an
    `@<TRIPOS>ATOM` section with no molecule header before it — OpenBabel ignores those
    lines, but they are a molecule all the same, so it is counted and reported.
    """
    sections: list[tuple[bool, list[str]]] = []   # (has a header, lines)
    has_header, lines = False, []
    for line in text.splitlines():
        if line.startswith(_MOL2_HEADER):
            sections.append((has_header, lines))
            has_header, lines = True, [line]
        else:
            lines.append(line)
    sections.append((has_header, lines))

    records: list[tuple[str, str]] = []
    for has_header, lines in sections:
        body = "\n".join(lines)
        atom_sections = sum(1 for line in lines if line.startswith(_MOL2_ATOMS))
        if has_header:
            records.append(("record", body))
            atom_sections -= 1
        records.extend(("headless", body) for _ in range(max(atom_sections, 0)))
    return records


def _mol2_declared_atoms(chunk: str):
    """The atom count the record's own counts line declares, or None if unreadable."""
    lines = chunk.splitlines()
    try:
        return int(lines[2].split()[0])
    except (IndexError, ValueError):
        return None


def _parse_mol2_chunk(chunk: str):
    """(pbmol, reason): OpenBabel's reading of ONE MOL2 record, or why it is unusable.

    OpenBabel's file reader drops a record it cannot parse — and, measured on a record
    that declares more atoms than it has, the record after it too — without any signal
    to the caller. Reading each record from its own text turns that into a per-record
    answer. A record that comes back with fewer atoms than it declares was truncated or
    garbled and is refused: a partial molecule scored as if whole is worse than an error.
    """
    from openbabel import pybel

    try:
        pb = pybel.readstring("mol2", chunk + "\n")
    except Exception:
        return None, "OpenBabel could not parse the MOL2 record"
    n_atoms = pb.OBMol.NumAtoms()
    if n_atoms == 0:
        return None, "the MOL2 record has no atoms"
    declared = _mol2_declared_atoms(chunk)
    if declared is not None and n_atoms < declared:
        return None, (f"the record declares {declared} atoms but only {n_atoms} could be read "
                      f"(truncated or malformed)")
    return pb, ""


def _read_mol2_records(file_path: Path):
    """(mols, bad, notes) for a .mol2 file.

    OpenBabel reads MOL2 robustly and RDKit's MOL2 writer does not, so every record is
    bridged through an MDL molblock. A record RDKit cannot take is reported on its own
    instead of killing the whole file, which used to happen: one bad entry made a
    multi-molecule MOL2 fall back to a byte copy, and the copy then tripped the
    single-molecule assertion inside the scorer.

    The file is cut into records HERE, one per `@<TRIPOS>MOLECULE`, and each is read on
    its own (see `_parse_mol2_chunk`): OpenBabel's file reader dropped damaged records
    silently, a record without its header was folded into the previous one, and a title
    with a byte that is not UTF-8 raised out of the whole file. Every record now ends up
    in `mols` or in `bad`.
    """
    text = file_path.read_text(encoding="utf-8", errors="replace")
    mols, bad, notes = [], [], []
    for i, (kind, chunk) in enumerate(_mol2_records(text)):
        number = i + 1
        if kind == "headless":
            bad.append({
                "record": number,
                "reason": f"{_MOL2_ATOMS} section without a {_MOL2_HEADER} header before it",
                "block": None, "pbmol": None, "parsed": False, "implausible": [],
                "is_3d": False, "openbabel_atoms": 0,
            })
            continue
        try:
            pb, reason = _parse_mol2_chunk(chunk)
        except Exception as e:
            pb, reason = None, f"record could not be examined: {e}"
        if pb is None:
            bad.append({
                "record": number, "reason": reason,
                "block": None, "pbmol": None, "parsed": False, "implausible": [],
                "is_3d": False, "openbabel_atoms": 0,
            })
            continue
        rd = None
        try:
            rd = Chem.MolFromMolBlock(pb.write("mol"), removeHs=False)
        except Exception:
            rd = None
        if rd is None:
            bad.append({
                "record": number,
                "reason": "RDKit could not read the MOL2 record",
                "block": None,
                "pbmol": pb,
                "parsed": True,      # OpenBabel ha letto il record: la struttura c'e'
                "implausible": [],
                "is_3d": not pbmol_is_probably_2d(pb),
                "openbabel_atoms": len(pb.atoms),
            })
            continue
        try:
            has_title = bool(rd.GetProp("_Name").strip())
        except KeyError:
            has_title = False
        title = (pb.title or "").strip()
        if not has_title and title:
            rd.SetProp("_Name", title)
        rd.SetProp(REC_TAG, str(number))
        # The molblock OpenBabel hands over always declares 3D, even for a MOL2 whose
        # coordinates are all zero, so RDKit's own dimensionality check has nothing to
        # work with. Carry the MOL2 verdict onto the record instead, and every downstream
        # decision can go through `mol_is_probably_2d` like an SDF record.
        if pbmol_is_probably_2d(pb):
            try:
                rd.GetConformer().Set3D(False)
            except Exception:
                pass
        mols.append(rd)
    return mols, bad, notes


# --------------------------------------------------------------------------- #
# library size, for the dialog
# --------------------------------------------------------------------------- #

_SCAN_CACHE: dict = {}

# Records to parse before falling back to a cheap estimate. This runs on the GUI thread
# the moment a folder is picked, and RDKit costs ~0.26 ms per record: exact counts stay
# exact for any ordinary library, and a 500k-molecule catalogue no longer freezes the
# window for half a minute before the user has committed to anything.
_SCAN_RECORD_BUDGET = 25_000


class LibraryScan(tuple):
    """(total, needs_3d, exact) — `exact` is False when the record budget ran out."""

    __slots__ = ()

    def __new__(cls, total: int, needs_3d: int, exact: bool):
        return super().__new__(cls, (total, needs_3d, exact))

    total = property(lambda self: self[0])
    needs_3d = property(lambda self: self[1])
    exact = property(lambda self: self[2])


def _library_signature(path):
    """Cheap fingerprint of a library, so the dialog parses it once and not per label."""
    try:
        return tuple(sorted((str(f), f.stat().st_size, int(f.stat().st_mtime)) for f in iter_library_files(path)))
    except OSError:
        return None


def _quick_record_count(file_path: Path) -> int:
    """Records in a file, counted by scanning for the record separator.

    Byte-level and therefore orders of magnitude cheaper than parsing. It counts RECORDS,
    not distinct molecules, so it is an upper bound — which is the right side to err on
    for a "did I pick the right folder?" number.
    """
    suffix = file_path.suffix.lower()
    if suffix in SMILES_EXTENSIONS:
        entries, error = _read_smiles_records(file_path)
        return max(1, len(entries)) if error is not None else len(entries)
    marker = b"$$$$" if suffix in MDL_EXTENSIONS else b"@<TRIPOS>MOLECULE"
    try:
        with open(file_path, "rb") as f:
            return max(1, sum(1 for line in f if line.startswith(marker)))
    except OSError:
        return 1


def scan_library(path) -> LibraryScan:
    """(total molecules, molecules needing 3D generation, exact).

    Both counts are what `prepare_database_3d` will actually do, so the dialog cannot
    announce "all molecules are already 3D" and then convert some anyway, nor report
    "1 molecule" for a catalogue shipped as one multi-molecule SDF. That means opening
    the structure files; the result is cached against file sizes and mtimes because the
    dialog asks for both numbers, and it degrades to `_quick_record_count` past
    `_SCAN_RECORD_BUDGET` records.
    """
    signature = _library_signature(path)
    key = (str(path), signature)
    if signature is not None and key in _SCAN_CACHE:
        return _SCAN_CACHE[key]

    total = needs_3d = parsed = 0
    exact = True
    for f in iter_library_files(path):
        suffix = f.suffix.lower()
        if parsed >= _SCAN_RECORD_BUDGET:
            exact = False
            n = _quick_record_count(f)
            total += n
            if suffix in SMILES_EXTENSIONS:
                needs_3d += n
            continue
        try:
            if suffix in SMILES_EXTENSIONS:
                entries, error = _read_smiles_records(f)
                n = len(entries)
                if error is not None:
                    n += 1   # the unreadable remainder: one molecule to report
                total += n
                needs_3d += n
                parsed += n
                continue
            if suffix in MDL_EXTENSIONS:
                mols, bad, _repaired, _notes = _read_mdl_records(f)
            else:
                mols, bad, _notes = _read_mol2_records(f)
            parsed += len(mols) + len(bad)
            total += len(bad)
            if not mols:
                total += 0 if bad else 1  # unreadable file: still one molecule to report
                continue
            for group in group_conformers(mols):
                total += 1
                if any(mol_is_probably_2d(mols[i]) for i in group):
                    needs_3d += 1
        except Exception:
            # The reader gave up on the file: the preparation reports one row per
            # record in that case, so count the same way.
            total += _quick_record_count(f)
    result = LibraryScan(total, needs_3d, exact)
    if signature is not None:
        _SCAN_CACHE.clear()  # one library at a time is enough
        _SCAN_CACHE[key] = result
    return result


def seed_library_scan(path, total: int, needs_3d: int, exact: bool = True) -> None:
    """Pre-fill the scan cache for `path` with counts known in advance.

    A ready-made catalogue ships a manifest with its molecule count, so the GUI should not
    have to open thousands of files to learn a number it was already told — on a large
    catalogue that parse happens on the GUI thread and freezes the window. The entry is
    keyed on the same size+mtime signature as a real scan, so it goes stale the moment a
    file in the folder changes, exactly like a scanned result would.
    """
    signature = _library_signature(path)
    if signature is None:
        return
    _SCAN_CACHE.clear()
    _SCAN_CACHE[(str(path), signature)] = LibraryScan(int(total), int(needs_3d), bool(exact))


def count_library_molecules(path) -> int:
    """Number of molecules in the library, counting every record of a multi-molecule file."""
    return scan_library(path).total


def count_2d_molecules(path) -> int:
    """Number of molecules that will get a fresh 3D ensemble in "convert 2D only" mode."""
    return scan_library(path).needs_3d


def library_counts_are_exact(path) -> bool:
    """False when the library was too large to count exactly (see `_SCAN_RECORD_BUDGET`)."""
    return scan_library(path).exact


# --------------------------------------------------------------------------- #
# preparation
# --------------------------------------------------------------------------- #

class PreparationResult(tuple):
    """(total, converted, failed, desalted) — plus `cancelled`.

    Still a plain 4-tuple, so `total, converted, failed, desalted = prepare_database_3d(...)`
    keeps working; `.cancelled` tells the caller the run stopped on request and the
    prepared library is therefore only a prefix of the input.
    """

    # No __slots__: a tuple subclass cannot have non-empty slots, so `cancelled` lives in
    # the instance dict.

    def __new__(cls, total: int, converted: int, failed: list, desalted: int, cancelled: bool = False,
                stereo_expanded: int = 0, notes: list | None = None,
                repaired: int = 0, copied_unparsed: int = 0, topped_up: int = 0,
                truncated: int = 0, top_up_failed: int = 0):
        obj = super().__new__(cls, (total, converted, failed, desalted))
        obj.cancelled = cancelled
        # Records RDKit refused: how many were repaired, and how many were kept as they
        # are because repairing was impossible but the molecule was usable anyway.
        obj.repaired = repaired
        obj.copied_unparsed = copied_unparsed
        # Supplier ensembles and their conformer count, which is the DENOMINATOR of the
        # score. The three outcomes are counted apart on purpose: lumping them together is
        # how a top-up that never once succeeded got reported as «N ensembles brought to
        # 10 conformers». `top_up_failed` means those molecules are ranked on a different
        # denominator than the rest — a warning, not a statistic.
        obj.topped_up = topped_up
        obj.truncated = truncated
        obj.top_up_failed = top_up_failed
        # Molecules that were split into their stereoisomers, and the warnings that did not
        # stop anything (e.g. a molecule with too many unspecified centres to enumerate).
        obj.stereo_expanded = stereo_expanded
        obj.notes = notes or []
        return obj

    total = property(lambda self: self[0])
    converted = property(lambda self: self[1])
    failed = property(lambda self: self[2])
    desalted = property(lambda self: self[3])


def _count_terminators(path: Path) -> int:
    """Complete records in a written SDF, counted byte by byte on the `$$$$` lines."""
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"$$$$"):
                n += 1
    return n


def _write_text_checked(out_path: Path, text: str) -> None:
    """Write a text file through a temporary name, and keep it only if all of it arrived.

    Same reason as `_write_records`: a record copied verbatim used to be written straight
    to its final name, so a write that failed halfway left a truncated molecule in the
    prepared library (F5-4).
    """
    data = text.encode("utf-8")
    tmp_path = out_path.with_name(out_path.name + ".part")
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        size = tmp_path.stat().st_size
        if size != len(data):
            raise OSError(f"wrote {size} of {len(data)} bytes (disk full?)")
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_records(out_path: Path, records: list) -> None:
    """Write one SDF, or leave nothing behind.

    The writer is built on a temporary name and moved into place only once every record
    has gone through, so a failure halfway cannot leave a truncated file in the prepared
    library — `find_molecule_files` would pick it up and score it.

    The temporary name is not enough on its own. RDKit writes through a C++ stream that
    reports nothing when the write fails: past a size limit (EFBIG) or on a full disk
    (ENOSPC), `close()` returns normally and leaves a file with fewer records than it was
    handed. Measured with `RLIMIT_FSIZE`: 6 conformers in, no exception, 1 complete record
    on disk, and the scorer reads 2 molecules of which one is broken — so the molecule was
    ranked on a mean over 1 conformer instead of 6, silently (F5-4). Counting the
    terminators of the finished file is what proves every record reached the disk.
    """
    tmp_path = out_path.with_name(out_path.name + ".part")
    try:
        writer = Chem.SDWriter(str(tmp_path))
        try:
            for mol, conf_id in records:
                if conf_id is None:
                    writer.write(mol)
                else:
                    writer.write(mol, confId=conf_id)
        finally:
            writer.close()
        got = _count_terminators(tmp_path)
        if got != len(records):
            raise OSError(f"wrote {got} of {len(records)} record(s) (disk full?)")
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _record_of(mol: Chem.Mol) -> int:
    """The 1-based position of a record in its source file, 0 if it was never stamped."""
    try:
        return int(mol.GetProp(REC_TAG))
    except Exception:
        return 0


def _title_of(mol: Chem.Mol) -> str:
    try:
        return (mol.GetProp("_Name") or "").strip()
    except Exception:
        return ""


def _molecule_label(file_path: Path, name: str, record: int | None, n_molecules: int) -> tuple[str, str]:
    """(display name, source) for one molecule extracted from a structure file.

    The source has to be unique even when two different molecules of the same file carry
    the same title — a catalogue where everything is called "Compound" produced two rows
    the results table could not tell apart. The record number is what disambiguates them,
    exactly as `#n` does for a SMILES file.
    """
    if n_molecules == 1:
        return (name or file_path.stem), str(file_path)
    tail = f"#{record}" if record else ""
    display = name or f"{file_path.stem} {tail}".strip()
    return display, f"{file_path} {tail}".strip()


def _sdf_identity_tags(name: str, source: str) -> str:
    """The two identity tags as raw SDF text, for a record written without RDKit."""
    out = ""
    if name:
        out += f">  <{NAME_TAG}>\n{name}\n\n"
    if source:
        out += f">  <{SOURCE_TAG}>\n{source}\n\n"
    return out


def _copy_unparsed_record(entry: dict, file_path: Path, names: _NameAllocator,
                          regenerate_all: bool) -> str | None:
    """Emit a record RDKit could not understand, if doing so makes sense. Returns a note.

    «Makes sense» means: there is a molecule in there (OpenBabel finds atoms), it already
    carries 3D coordinates, and nothing has to be regenerated from its topology. In that
    case none of the three things RDKit is needed for — canonical key, desalting,
    embedding — actually apply, and the scorer reads with OpenBabel anyway: refusing the
    record would lose a molecule for no benefit. Upstream would have scored it.

    Returns None when the record cannot be emitted, so the caller reports the real reason.
    """
    if regenerate_all:
        return None      # a fresh ensemble is required and that needs a topology
    if not entry.get("parsed", False):
        return None      # the molblock itself is broken: nothing here can be trusted
    if entry.get("implausible"):
        return None      # not a molecule (e.g. a carbon with eight bonds)
    if not entry.get("is_3d"):
        return None      # 2D: the conformers have to be generated, same problem
    if entry.get("openbabel_atoms", 0) <= 0:
        return None      # there is no molecule in there

    record = entry["record"]
    source = f"{file_path} #{record}"
    block = entry.get("block")
    if block is not None:
        title = (block.splitlines() or [""])[0].strip()
        name = title or f"{file_path.stem} #{record}"
        out_path = names.allocate(_safe_filename(name), ".sdf")
        text = block.rstrip("\n") + "\n" + _sdf_identity_tags(name, source) + "$$$$\n"
        _write_text_checked(out_path, text)
    else:
        pbmol = entry.get("pbmol")
        if pbmol is None:
            return None
        name = (pbmol.title or "").strip() or f"{file_path.stem} #{record}"
        out_path = names.allocate(_safe_filename(name), ".sdf")
        # MOL2 already reaches us through OpenBabel, so writing it back out with OpenBabel
        # adds no new trust assumption — unlike doing the same for an MDL record.
        body = pbmol.write("sdf").split("$$$$")[0].rstrip("\n")
        _write_text_checked(out_path,
                            body + "\n" + _sdf_identity_tags(name, source) + "$$$$\n")

    return (f"{source}: kept unparsed ({entry['reason']}); already 3D, so nothing had to "
            f"be regenerated — not desalted")


# The three ways an ensemble can end up at a different size than it started, plus the one
# way it can end up unchanged. `top_up_ensemble` used to signal these through the PRESENCE
# of a note, and the caller counted a note as a success — so a failed top-up was reported
# as «brought to N conformers» while the file kept its original record count. Measured on
# a 50-compound catalogue with explicit hydrogens: topped_up=50, files with 1 record each.
TOP_UP_UNCHANGED = "unchanged"
TOP_UP_COMPLETED = "completed"
TOP_UP_TRUNCATED = "truncated"
TOP_UP_FAILED = "failed"


def top_up_ensemble(records: list, num_conformers: int, random_seed: int = 0xF00D):
    """Bring a supplier ensemble to exactly `num_conformers` records.

    Returns (records, note, outcome), where `outcome` is one of `TOP_UP_UNCHANGED`,
    `TOP_UP_COMPLETED`, `TOP_UP_TRUNCATED`, `TOP_UP_FAILED`. The outcome is returned
    explicitly and not inferred from the note: a note is emitted on success too, so a
    caller that reads «there is a note» as «it worked» counts every failure as a success.

    The score is a MEAN over the conformers in the file, so the conformer count is the
    denominator, not a free parameter. Left alone, the same ranking mixes molecules scored
    on a single supplier conformer with molecules scored on the average of ten — measured
    on a mixed library: 1 record for a rigid 2D molecule, 8 for a flexible one, 1 for a
    ready-made 3D file, all three in the same column. And the mean of a wide distribution
    is far below its maximum (naproxen 79.7 against 90.5), so a rigid molecule effectively
    gets its BEST score while a flexible one gets its average.

    Topping up fixes the denominator without throwing the supplier's geometry away: the
    deposited conformers are kept and come FIRST, and the missing ones are generated from
    the same molecule. An ensemble longer than N is truncated, which is what upstream's own
    `num_conformers` argument does.

    The extra conformers are embedded from `records[0]`, so they share its atom order —
    which the scorer requires, since it takes the topology from the first record and the
    coordinates from all of them. The signature is checked anyway: if it does not match,
    the ensemble is returned untouched rather than silently corrupted.

    **Hydrogens.** `_read_mdl_records` reads with `removeHs=False`, so a supplier record
    keeps whatever hydrogens the file declares, while `generate_3d_conformers` used to end
    on `Chem.RemoveHs`. Comparing the two atom signatures therefore compared 17 atoms
    against 8 for a molecule with explicit Hs, and the top-up never once succeeded:
    1000/1000 files of `examples/library.tar` have explicit hydrogens, so the feature was
    inert on the whole example library. The generated conformers now keep their hydrogens
    when the records have them, which makes the signatures line up directly; if they still
    do not — a record with only SOME of its hydrogens explicit, for instance — the whole
    ensemble is put on its heavy atoms instead, which is what the scorer looks at anyway.
    """
    have = len(records)
    if not records or have == num_conformers:
        return records, None, TOP_UP_UNCHANGED
    if have > num_conformers:
        return records[:num_conformers], (
            f"ensemble truncated from {have} to {num_conformers} conformers, so the mean "
            f"has the same denominator as every other molecule"
        ), TOP_UP_TRUNCATED

    wanted = num_conformers - have
    # Keep the generated hydrogens iff the supplier's records carry them, so that the two
    # atom orders can match as they are, with the deposited records left untouched.
    has_explicit_hs = any(atom.GetAtomicNum() == 1 for atom in records[0].GetAtoms())
    try:
        extra_mol, extra_cids = generate_3d_conformers(
            records[0], num_conformers=wanted, random_seed=random_seed, prune_rms=0.0,
            desalt=False,   # the records reaching here are already desalted
            keep_explicit_hs=has_explicit_hs,
        )
    except Exception as e:
        return records, f"could not top the ensemble up to {num_conformers} conformers: {e}", TOP_UP_FAILED

    note_suffix = ""
    if _atom_signature(extra_mol) == _atom_signature(records[0]):
        base, source_mol = list(records), extra_mol
    else:
        # The hydrogens are the only part that may legitimately differ (see the docstring).
        # Uniform the ensemble on the heavy atoms — every record of the file has to share
        # ONE atom order, so the supplier's records are stripped too, not just the new
        # ones. Heavy-atom coordinates are untouched by `RemoveHs`.
        bare_extra = _drop_hydrogens(extra_mol)
        bare_records = [_drop_hydrogens(m) for m in records]
        if (bare_extra is None or any(m is None for m in bare_records)
                or _heavy_signature(bare_extra) != _heavy_signature(bare_records[0])):
            # Must never happen (the embedding starts from this very molecule), but the
            # whole point of a consistent atom order is that it is checked and not assumed.
            return records, ("could not top the ensemble up: the generated conformers have "
                             "a different atom order"), TOP_UP_FAILED
        base, source_mol = bare_records, bare_extra
        note_suffix = ("; the hydrogens were dropped so that every record shares one atom "
                       "order — the scorer removes them anyway")

    topped = list(base)
    for cid in extra_cids[:wanted]:
        one = Chem.Mol(source_mol)
        one.RemoveAllConformers()
        one.AddConformer(source_mol.GetConformer(cid), assignId=True)
        topped.append(one)
    if len(topped) != num_conformers:
        # Embedding returned fewer conformers than asked for: the denominator is still
        # wrong, and saying so is the point of this function.
        return records, (f"could not top the ensemble up to {num_conformers} conformers: "
                         f"RDKit returned {len(extra_cids)} of the {wanted} missing "
                         f"conformers"), TOP_UP_FAILED
    return topped, (f"ensemble topped up from {have} to {len(topped)} conformers "
                    f"(the supplier's come first){note_suffix}"), TOP_UP_COMPLETED


def _emit_generated(
    src_mol,
    mol_name: str,
    source: str,
    stem: str,
    names: _NameAllocator,
    *,
    num_conformers: int,
    prune: float,
    desalt: bool,
    enumerate_stereo: bool,
    max_stereo_isomers: int,
):
    """Generate and write ONE input molecule, expanded over its unspecified stereoisomers.

    Returns (n_molecules, n_written, failures, notes). `n_molecules` is how many rows this
    input molecule becomes, so the caller can keep `total` and the
    «written == molecules - failed» invariant aligned.
    """
    if enumerate_stereo:
        isomers, note = enumerate_stereoisomers(src_mol, max_stereo_isomers)
    else:
        isomers, note = [src_mol], None
    notes = [f"{source}: {note}"] if note else []

    failures: list = []
    written = 0
    multiple = len(isomers) > 1
    for i, isomer in enumerate(isomers, start=1):
        iso_smiles = ""
        if multiple:
            label = _stereo_descriptor(isomer) or f"stereoisomer {i} of {len(isomers)}"
            try:
                iso_smiles = Chem.MolToSmiles(isomer, isomericSmiles=True)
            except Exception:
                iso_smiles = ""
            iso_name = f"{mol_name} ({label})"
            iso_source = f"{source} stereo={iso_smiles}" if iso_smiles else f"{source} [{label}]"
            iso_stem = _safe_filename(f"{stem}_{label}")
        else:
            iso_name, iso_source, iso_stem = mol_name, source, stem
        try:
            mol3d, cids = generate_3d_conformers(
                isomer, num_conformers=num_conformers, prune_rms=prune, desalt=desalt
            )
        except Exception as e:
            print(f"[3D PREP] embed failed for {iso_stem}: {e}")
            failures.append((iso_source, f"3D embedding failed: {e}"))
            continue
        stamp_identity(mol3d, iso_name, iso_source)
        if iso_smiles:
            try:
                mol3d.SetProp(STEREO_TAG, iso_smiles)
            except Exception:
                pass
        try:
            _write_records(names.allocate(iso_stem, ".sdf"), [(mol3d, cid) for cid in cids])
        except Exception as e:
            failures.append((iso_source, f"could not write the prepared file: {e}"))
            continue
        written += 1
    return len(isomers), written, failures, notes


def prepare_database_3d(
    input_dir: str,
    output_dir: str,
    num_conformers: int = 10,
    regenerate_all: bool = False,
    desalt: bool = True,
    uniform_conformers: bool = True,
    enumerate_stereo: bool = True,
    max_stereo_isomers: int = MAX_STEREO_ISOMERS,
    progress_cb=None,
    should_cancel=None,
) -> PreparationResult:
    """
    Prepare a 3D molecule library in `output_dir`. `input_dir` may be a DIRECTORY
    (searched RECURSIVELY for .sdf/.mol/.mol2/.smi/.smiles/.ism/.can) or a SINGLE
    molecule file.

    A structure file may hold one molecule, several conformers of one molecule, or
    several different molecules; all three are handled, and each SMILES line is one
    molecule. Behaviour:
      - regenerate_all=False (keep existing 3D): molecules that already have 3D
        coordinates keep them; only the 2D ones get a fresh `num_conformers` ensemble.
      - regenerate_all=True (uniform ensemble): EVERY molecule is regenerated to a
        fresh `num_conformers` ensemble from its topology (so all molecules share the
        same conformer count, which matters for the conformer-averaged score).

    `desalt=True` strips counterions and solvent from every molecule, in BOTH modes —
    including the files that are otherwise copied unchanged, because that is exactly
    where catalogue salts arrive. See `strip_salts`. Pass desalt=False to reproduce
    the previous (salt-sensitive) behaviour.

    `enumerate_stereo=True` splits a molecule whose stereochemistry the input leaves
    unspecified into ONE MOLECULE PER STEREOISOMER, each with its own ensemble, name and
    row. Without it ETKDG picks a centre freely and differently for every conformer, so the
    file holds a mixture of different molecules and the score is the average over that
    mixture. Molecules with more than `max_stereo_isomers` possibilities are left as one
    mixed ensemble and reported in `notes`. Defined stereochemistry is never touched.

    `progress_cb(done, total)` is called after every molecule, so the caller can show a
    real bar instead of a spinner; `total` comes from `scan_library`, which the dialog has
    normally already paid for. `should_cancel()` is polled between molecules: preparing a
    large library takes minutes (measured 26 s per 2000 molecules) and used to be an
    uninterruptible freeze.

    Returns:
        PreparationResult(total_molecules, converted, failed_list, desalted_count) with
        `cancelled`, `stereo_expanded` and `notes`. `failed_list` is a list of
        (identifier, reason) for molecules that could not be prepared, so the caller can
        surface them in the results. `total_molecules` counts PREPARED molecules, so a
        stereo expansion makes it larger than the input line count — which is right,
        because each isomer gets its own row. On cancellation the prepared library holds
        only the molecules done so far, so the caller must NOT screen it as if it were the
        whole input.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = _NameAllocator(output_dir)

    total = 0
    converted = 0
    desalted = 0
    written = 0  # files actually emitted — cross-checked against total-failed at the end
    failed = []  # list of (identifier, reason)
    notes = []   # warnings that did not stop a molecule from being prepared
    stereo_expanded = 0
    topped_up = 0         # supplier ensembles brought to exactly num_conformers
    truncated = 0         # ... and those cut down to it
    top_up_failed = 0     # ... and those that could NOT be, so they keep another denominator
    repaired = 0          # records RDKit refused and that were repaired
    copied_unparsed = 0   # records kept as they are because RDKit could not take them
    cancelled = False

    # The bar needs a denominator before the first molecule is read. `scan_library` is
    # cached against file sizes and mtimes, so when the dialog has already asked for the
    # molecule count this costs nothing.
    expected_total = 0
    if progress_cb is not None:
        try:
            expected_total = scan_library(input_dir).total
        except Exception:
            expected_total = 0
        progress_cb(0, expected_total)

    def report():
        if progress_cb is not None:
            denominator = max(expected_total, total)
            progress_cb(min(total, denominator), denominator)

    def stop_requested() -> bool:
        try:
            return should_cancel is not None and bool(should_cancel())
        except Exception:
            return False

    # Pruning is OFF in both modes. It used to be 0.5 A in keep mode, which returned a
    # number of conformers that depended on how flexible the molecule was — 1 for
    # naphthalene, 2 for aspirin, 8 for diphenhydramine, all asking for 10 — and that
    # number is the denominator of the score, not a diversity knob.
    prune = 0.0

    lib_files = list(iter_library_files(input_dir))
    structure_files = [f for f in lib_files if f.suffix.lower() in STRUCTURE_EXTENSIONS]
    smiles_files = [f for f in lib_files if f.suffix.lower() in SMILES_EXTENSIONS]

    for file_path in structure_files:
        if stop_requested():
            cancelled = True
            break
        suffix = file_path.suffix.lower()

        # Book-keeping for the catch-all below. A file-level exception used to become ONE
        # failure row for the whole file, so the other molecules of a 50-record file
        # vanished behind it. Now everything of the file that was neither written nor
        # listed when the exception hit gets a row of its own.
        mols = bad = None          # None until the file has been read
        molecules = None           # None until the records have been grouped
        bad_done = mol_done = 0    # how far the two loops below got
        in_flight = None           # counted in `total`, neither written nor failed yet

        try:
            # --- Read every record of the file ------------------------------------- #
            if suffix in MDL_EXTENSIONS:
                mols, bad, repaired_here, read_notes = _read_mdl_records(file_path)
                for record, what in repaired_here:
                    repaired += 1
                    notes.append(f"{file_path} #{record}: repaired ({what})")
            else:
                repaired_here = []
                mols, bad, read_notes = _read_mol2_records(file_path)
            notes.extend(f"{file_path} #{record}: {what}" for record, what in read_notes)

            # A record RDKit could not be made to understand is not automatically lost:
            # if there is a molecule in there and it is already 3D, none of the three
            # things RDKit is needed for applies, so it is copied through (B12).
            for entry in bad:
                bad_done += 1
                in_flight = f"{file_path} #{entry['record']}"
                total += 1
                try:
                    note = _copy_unparsed_record(entry, file_path, names, regenerate_all)
                except Exception as e:
                    # Writing it out is the only step that can fail here, and it concerns
                    # this record alone: the rest of the file still has to be prepared.
                    failed.append((in_flight, f"could not write the prepared file: {e}"))
                    in_flight = None
                    report()
                    continue
                if note is not None:
                    written += 1
                    copied_unparsed += 1
                    notes.append(note)
                else:
                    failed.append((in_flight, entry["reason"]))
                in_flight = None
                report()

            if not mols:
                if not bad:
                    total += 1
                    failed.append((str(file_path), "no readable molecule"))
                continue

            # --- Desalt BEFORE grouping -------------------------------------------- #
            # Otherwise a free base and its own hydrochloride are two different
            # constitutions, so they became two rows of the ranking for one compound
            # (measured 10.21 and 17.81 for the same molecule).
            records = []  # (record_number, mol, was_stripped)
            for mol in mols:
                number = _record_of(mol)
                if desalt:
                    stripped_mol, was = strip_salts(mol)
                else:
                    stripped_mol, was = mol, False
                records.append((number, stripped_mol, was))

            # --- One file may hold several DIFFERENT molecules --------------------- #
            index_groups = group_conformers([r[1] for r in records])

            # A group of several records is an ensemble, and an ensemble is only valid if
            # every record shares one atom order (see `_canonical_atom_order`).
            molecules = []  # (record_number, [mols], stripped_any)
            for group in index_groups:
                if len(group) == 1:
                    number, mol, was = records[group[0]]
                    molecules.append((number, [mol], was))
                    continue
                aligned = [_canonical_atom_order(records[i][1]) for i in group]
                stripped_any = any(records[i][2] for i in group)
                for sub in _consistent_subgroups(aligned):
                    # The record number comes from the first record of each SUBgroup, so
                    # a group that had to be split still yields distinguishable identities.
                    molecules.append((records[group[sub[0]]][0], [aligned[i] for i in sub], stripped_any))

            if len(molecules) > 1:
                print(f"[3D PREP] {file_path.name}: {len(molecules)} distinct molecules -> split into separate files")

            # Fast path: a single already-3D molecule with a single record and nothing to
            # strip is copied byte for byte, exactly as before (keeps the supplier's file,
            # its tags and its atom order untouched). Only for extensions the scorer can
            # actually read: a copied `.mol` would be invisible to `find_molecule_files`
            # and rejected by `Ligand.load_from_file`, so it is rewritten as SDF instead.
            if (
                suffix in (".sdf", ".mol2")
                and len(molecules) == 1
                and len(molecules[0][1]) == 1
                and not regenerate_all
                and not molecules[0][2]
                and not repaired_here      # la riparazione vive solo in memoria: copiare
                                           # il file originale la butterebbe via
                and not bad                # the copy would carry the rejected records
                and not read_notes         # along, and a damaged file's layout with them
                and not (uniform_conformers and num_conformers != 1)
                and not mol_is_probably_2d(molecules[0][1][0])
            ):
                mol_done = len(molecules)
                in_flight = str(file_path)
                total += 1
                shutil.copy2(file_path, names.allocate(file_path.stem, suffix))
                written += 1
                in_flight = None
                continue

            for number, group, stripped_any in molecules:
                if stop_requested():
                    cancelled = True
                    break
                mol_done += 1
                total += 1
                mol_name, source = _molecule_label(file_path, _title_of(group[0]), number, len(molecules))
                in_flight = source
                stem = _safe_filename(mol_name)

                if not (regenerate_all or any(mol_is_probably_2d(m) for m in group)):
                    # Already 3D: the supplier's coordinates are kept as they are, and
                    # come first. Only the ensemble SIZE is made uniform, because it is
                    # the denominator of the score (see `top_up_ensemble`).
                    ensemble = group
                    if uniform_conformers:
                        ensemble, note, outcome = top_up_ensemble(group, num_conformers)
                        if note:
                            notes.append(f"{source}: {note}")
                        # On the OUTCOME, never on the presence of a note: `top_up_ensemble`
                        # emits one when it succeeds, when it truncates AND when it fails.
                        if outcome == TOP_UP_COMPLETED:
                            topped_up += 1
                        elif outcome == TOP_UP_TRUNCATED:
                            truncated += 1
                        elif outcome == TOP_UP_FAILED:
                            top_up_failed += 1
                    try:
                        _write_records(names.allocate(stem, ".sdf"),
                                       [(stamp_identity(m, mol_name, source), None)
                                        for m in ensemble])
                    except Exception as e:
                        failed.append((source, f"could not write the prepared file: {e}"))
                        in_flight = None
                        continue
                    written += 1
                    desalted += int(stripped_any)
                    in_flight = None
                    report()
                    continue

                # (Re)generate a uniform ensemble from the molecule's topology, one per
                # stereoisomer left unspecified by the input. Generate FIRST: if embedding
                # fails, no output file is created.
                n_mols, n_written, failures, new_notes = _emit_generated(
                    group[0], mol_name, source, stem, names,
                    num_conformers=num_conformers, prune=prune, desalt=desalt,
                    enumerate_stereo=enumerate_stereo, max_stereo_isomers=max_stereo_isomers,
                )
                total += n_mols - 1  # this molecule was already counted once above
                written += n_written
                converted += n_written
                stereo_expanded += int(n_mols > 1)
                failed.extend(failures)
                notes.extend(new_notes)
                desalted += int(stripped_any)
                in_flight = None
                report()

            if cancelled:
                break

        except Exception as e:
            reason = (str(e).splitlines() or [""])[0].strip() or type(e).__name__
            print(f"[3D PREP] Failed: {file_path} — {reason}")
            # Every molecule of the file that is not yet written or listed becomes a
            # failure row: the one in flight, the records still waiting, and — if even the
            # reader gave up — one row per record the file appears to hold.
            if in_flight is not None:
                failed.append((in_flight, reason))
            if bad is None:
                n = _quick_record_count(file_path)
                leftovers = [str(file_path)] if n <= 1 else [f"{file_path} #{k}" for k in range(1, n + 1)]
            else:
                leftovers = [f"{file_path} #{entry['record']}" for entry in bad[bad_done:]]
                if molecules is None:
                    leftovers += [f"{file_path} #{_record_of(m)}" for m in mols]
                else:
                    leftovers += [
                        _molecule_label(file_path, _title_of(group[0]), number, len(molecules))[1]
                        for number, group, _ in molecules[mol_done:]
                    ]
            for label in leftovers:
                total += 1
                failed.append((label, reason))

    # SMILES files: every data line is a molecule (no coordinates), so each one always
    # gets a fresh 3D conformer ensemble, written to its own SDF.
    for smi_path in smiles_files:
        if cancelled:
            break
        smi_entries, smi_read_error = _read_smiles_records(smi_path)
        if smi_read_error is not None:
            # The file is cut short, so the lines beyond this point are unknown: one row
            # for the file itself, which is the only honest count available (F5-11).
            total += 1
            failed.append((str(smi_path), f"SMILES file could not be read: {smi_read_error}"))
        for i, (smiles, name) in enumerate(smi_entries):
            if stop_requested():
                cancelled = True
                break
            total += 1
            # The stem is sanitised and de-duplicated, so it is NOT the identity: keep the
            # name as written and the exact source line, both stamped into the file.
            mol_name = name or f"{smi_path.stem} #{i + 1}"
            source = f"{smi_path} #{i + 1} ({smiles})"
            stem = _safe_filename(name) if name else f"{smi_path.stem}_{i + 1}"
            try:
                rdmol = Chem.MolFromSmiles(smiles)
                if rdmol is None:
                    raise ValueError("invalid SMILES")
                if desalt:
                    rdmol, was_stripped = strip_salts(rdmol)
                    desalted += int(was_stripped)
            except Exception as e:
                print(f"[3D PREP] SMILES failed in {smi_path.name} (#{i + 1}): {e}")
                failed.append((source, f"SMILES 3D generation failed: {e}"))
                report()
                continue
            try:
                n_mols, n_written, failures, new_notes = _emit_generated(
                    rdmol, mol_name, source, stem, names,
                    num_conformers=num_conformers, prune=prune, desalt=desalt,
                    enumerate_stereo=enumerate_stereo, max_stereo_isomers=max_stereo_isomers,
                )
            except Exception as e:
                failed.append((source, f"3D generation failed: {e}"))
                report()
                continue
            total += n_mols - 1  # this line was already counted once above
            written += n_written
            converted += n_written
            stereo_expanded += int(n_mols > 1)
            failed.extend(failures)
            notes.extend(new_notes)
            report()

    # Every molecule must end up either written to disk or listed in `failed`. Anything
    # else means one was overwritten or dropped along the way — which is precisely how
    # molecules used to disappear without a trace (a .mol2 clobbering a same-named .sdf,
    # a multi-molecule file collapsing onto its first entry). Reporting the mismatch as a
    # failure row puts it in the results CSV instead of leaving the run looking complete.
    if cancelled:
        print(f"[3D PREP] cancelled by the user after {written} prepared molecule(s)")
        return PreparationResult(total, converted, failed, desalted, cancelled=True,
                                 stereo_expanded=stereo_expanded, notes=notes,
                                 repaired=repaired, copied_unparsed=copied_unparsed,
                                 topped_up=topped_up, truncated=truncated,
                                 top_up_failed=top_up_failed)

    expected = total - len(failed)
    if written != expected:
        failed.append(
            (
                str(input_dir),
                f"internal check: expected {expected} prepared molecule(s) but wrote {written} "
                f"file(s) — {abs(expected - written)} unaccounted for",
            )
        )
        print(f"[3D PREP] WARNING: expected {expected} prepared molecules, wrote {written}")

    if stereo_expanded:
        print(f"[3D PREP] {stereo_expanded} molecule(s) expanded into their stereoisomers")
    for note in notes:
        print(f"[3D PREP] note: {note}")
    if repaired:
        print(f"[3D PREP] {repaired} record(s) repaired that RDKit had refused")
    if copied_unparsed:
        print(f"[3D PREP] {copied_unparsed} record(s) kept unparsed (already 3D)")
    if topped_up:
        print(f"[3D PREP] {topped_up} supplier ensemble(s) brought to {num_conformers} conformers")
    if truncated:
        print(f"[3D PREP] {truncated} supplier ensemble(s) truncated to {num_conformers} conformers")
    if top_up_failed:
        # Not a footnote: the score is the MEAN over the records of the file, so these
        # molecules are ranked on a denominator the others do not share.
        print(f"[3D PREP] WARNING: {top_up_failed} supplier ensemble(s) could NOT be brought "
              f"to {num_conformers} conformers and keep their own conformer count — the "
              f"score is a mean over the conformers in the file, so they are ranked on a "
              f"different denominator (see the notes above)")
    return PreparationResult(total, converted, failed, desalted, cancelled=False,
                             stereo_expanded=stereo_expanded, notes=notes,
                             repaired=repaired, copied_unparsed=copied_unparsed,
                             topped_up=topped_up, truncated=truncated,
                             top_up_failed=top_up_failed)

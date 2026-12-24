"""Residue attribution for pharmacophore features. [PLUGIN]

A model node knows where its protein-side anchor is (`hotspot_position`) but not
which residue put it there: the engine drops the residue before the model is
built (token_inference -> HotspotInfo -> ModelNode). This module recovers it from
the receptor PDB every model carries (`PharmacophoreModel.pdbblock`), and it does
so EXACTLY, not by proximity, by rebuilding the anchors the engine used:

    atom types    Hydrophobic, HBond_pdon, HBond_ldon, XBond  -> one heavy atom
    ring types    PiStacking_P, PiStacking_T, PiCation_pring  -> ring centroid
    cation types  SaltBridge_lneg, PiCation_lring            -> side-chain N centroid
    anion type    SaltBridge_pneg                             -> side-chain O centroid

(see src/pmnet/data/objects/objects.py: `__find_rings`, `__find_charged_atoms`, and
token_inference.get_token_informations for which coordinate each token carries).
A node whose anchor cannot be rebuilt (a truncated side chain, an alternate
conformation, a hand-edited file) falls back to the residue of the nearest heavy
atom and is marked `exact=False`.

Nothing is serialised: the attribution is recomputed when a model is loaded, so
it works for every JSON ever written and leaves the model format untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

# Atom names of the rings the engine perceives, in cyclic order: one definition,
# shared with the ligand tagging (src/pmnet/utils/protein_rings.py).
from src.pmnet.utils.protein_rings import RING_ATOMS  # noqa: E402

# Side-chain nitrogens (atomic number 7, OBResidue SIDECHAIN property) and oxygens
# (atomic number 8) the engine averages into one charged-group centre.
CATION_ATOMS: dict[str, tuple[str, ...]] = {
    "ARG": ("NE", "NH1", "NH2"),
    "HIS": ("ND1", "NE2"),
    "LYS": ("NZ",),
}
ANION_ATOMS: dict[str, tuple[str, ...]] = {
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
}

ATOM_TYPES = frozenset(("Hydrophobic", "HBond_pdon", "HBond_ldon", "XBond"))
RING_TYPES = frozenset(("PiStacking_P", "PiStacking_T", "PiCation_pring"))
CATION_TYPES = frozenset(("SaltBridge_lneg", "PiCation_lring"))
ANION_TYPES = frozenset(("SaltBridge_pneg",))

# Coordinates travel PDB (3 decimals) -> OpenBabel double -> float32 token array ->
# JSON, so an exact anchor lands within ~1e-5 A of the rebuilt one. 0.01 A keeps
# every real anchor and rejects everything else: the closest two distinct anchors
# can come is a bonded pair, > 1.2 A.
DEFAULT_TOL = 0.01


@dataclass(frozen=True)
class ResidueRef:
    """The residue a feature belongs to, and the atoms that define its anchor."""

    chain: str
    resn: str
    resi: int
    icode: str
    segi: str
    # ((atom name, (x, y, z)), ...): the one atom, the ring atoms in cyclic order,
    # or the charged-group atoms. For a fallback, the nearest heavy atom.
    anchor: tuple[tuple[str, tuple[float, float, float]], ...]
    exact: bool
    method: str      # "atom" | "ring" | "cation" | "anion" | "nearest"
    distance: float  # |hotspot_position - rebuilt anchor|, A

    @property
    def key(self) -> tuple[str, str, int, str]:
        """Sort/group key: chain, segment, number, insertion code."""
        return (self.chain, self.segi, self.resi, self.icode)

    def label(self, show_chain: bool = True) -> str:
        """`TYR 334`, `TYR 334 (A)`, `TYR 334A (A)`.

        The segment is named only when it says something the chain does not:
        PyMOL writes segi = chain on export, and repeating it is noise.
        """
        text = f"{self.resn} {self.resi}{self.icode}"
        if show_chain and (self.chain or self.segi):
            where = self.chain or "?"
            if self.segi and self.segi != self.chain:
                where += f", segi {self.segi}"
            text += f" ({where})"
        return text

    @property
    def anchor_coords(self) -> np.ndarray:
        return np.array([xyz for _name, xyz in self.anchor], dtype=float).reshape(-1, 3)


# --------------------------------------------------------------------------- #
# PDB parsing
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class _Atom:
    name: str
    altloc: str
    resn: str
    chain: str
    resi: int
    icode: str
    segi: str
    xyz: tuple[float, float, float]

    @property
    def residue_key(self):
        return (self.chain, self.segi, self.resi, self.icode)


def _element(line: str, name: str) -> str:
    elem = line[76:78].strip().upper() if len(line) >= 78 else ""
    if elem:
        return elem
    # No element column: the first letter of the name, skipping the leading digit
    # of names such as 1HB.
    stripped = name.lstrip("0123456789")
    return stripped[:1].upper()


def parse_heavy_atoms(pdbblock: str) -> list[_Atom]:
    """ATOM/HETATM records of a PDB block, hydrogens excluded, file order kept."""
    atoms: list[_Atom] = []
    for line in pdbblock.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        name = line[12:16].strip()
        if _element(line, name) in ("H", "D"):
            continue
        try:
            resi = int(line[22:26])
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        atoms.append(_Atom(
            name=name,
            altloc=line[16].strip(),
            resn=line[17:20].strip(),
            chain=line[21].strip(),
            resi=resi,
            icode=line[26].strip(),
            segi=line[72:76].strip() if len(line) >= 76 else "",
            xyz=xyz,
        ))
    return atoms


def _residues(atoms: Iterable[_Atom]) -> dict[tuple, list[_Atom]]:
    """Atoms grouped by residue, in file order."""
    groups: dict[tuple, list[_Atom]] = {}
    for atom in atoms:
        groups.setdefault(atom.residue_key, []).append(atom)
    return groups


def _first_by_name(residue_atoms: list[_Atom]) -> dict[str, _Atom]:
    """name -> atom; with alternate locations the first one in the file wins."""
    by_name: dict[str, _Atom] = {}
    for atom in residue_atoms:
        by_name.setdefault(atom.name, atom)
    return by_name


# --------------------------------------------------------------------------- #
# Anchor candidates, rebuilt the way the engine builds its tokens
# --------------------------------------------------------------------------- #

def _ref(atom: _Atom, anchor_atoms: list[_Atom], exact: bool, method: str, distance: float) -> ResidueRef:
    return ResidueRef(
        chain=atom.chain, resn=atom.resn, resi=atom.resi, icode=atom.icode, segi=atom.segi,
        anchor=tuple((a.name, a.xyz) for a in anchor_atoms),
        exact=exact, method=method, distance=float(distance),
    )


class _Candidates:
    """Anchor positions of one kind (ring / cation / anion), with their atoms."""

    def __init__(self):
        self.positions: list[tuple[float, float, float]] = []
        self.atoms: list[list[_Atom]] = []

    def add(self, atoms: list[_Atom]):
        coords = np.array([a.xyz for a in atoms], dtype=float)
        self.positions.append(tuple(coords.mean(axis=0).tolist()))
        self.atoms.append(atoms)

    def nearest(self, pos) -> tuple[int, float]:
        if not self.positions:
            return -1, float("inf")
        d = np.linalg.norm(np.asarray(self.positions, dtype=float) - np.asarray(pos, dtype=float), axis=1)
        i = int(d.argmin())
        return i, float(d[i])


def _build_candidates(atoms: list[_Atom]):
    """Ring, cation and anion anchors of every residue that can have one."""
    rings, cations, anions = _Candidates(), _Candidates(), _Candidates()
    for residue_atoms in _residues(atoms).values():
        resn = residue_atoms[0].resn
        by_name = _first_by_name(residue_atoms)
        for ring in RING_ATOMS.get(resn, ()):
            members = [by_name[n] for n in ring if n in by_name]
            if len(members) == len(ring):  # a ring with a missing atom is not perceived
                rings.add(members)
        names = CATION_ATOMS.get(resn)
        if names:
            members = [by_name[n] for n in names if n in by_name]
            if members:  # the engine averages whatever side-chain N atoms exist
                cations.add(members)
        names = ANION_ATOMS.get(resn)
        if names:
            members = [by_name[n] for n in names if n in by_name]
            if members:
                anions.add(members)
    return rings, cations, anions


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def _node_fields(node: Any) -> tuple[int, str, tuple[float, float, float]]:
    """(index, interaction_type, hotspot_position) from a ModelNode or a state dict."""
    if isinstance(node, dict):
        return int(node["index"]), str(node["interaction_type"]), tuple(node["hotspot_position"])
    return int(node.index), str(node.interaction_type), tuple(node.hotspot_position)


def annotate_residues(model: Any, pdbblock: str | None = None, tol: float = DEFAULT_TOL) -> dict[int, ResidueRef]:
    """node.index -> ResidueRef for every node of `model`.

    `model` is a PharmacophoreModel (nodes + pdbblock) or a state dict as saved in
    the JSON; `pdbblock` overrides the one the model carries. A node whose anchor
    is not found within `tol` gets the residue of the nearest heavy atom with
    `exact=False`; a model with no atoms at all gets an empty dict.
    """
    if isinstance(model, dict):
        nodes = model["nodes"]
        block = pdbblock if pdbblock is not None else model.get("pdbblock", "")
    else:
        nodes = model.nodes
        block = pdbblock if pdbblock is not None else getattr(model, "pdbblock", "")
    atoms = parse_heavy_atoms(block or "")
    if not atoms:
        return {}

    atom_xyz = np.array([a.xyz for a in atoms], dtype=float)
    rings, cations, anions = _build_candidates(atoms)

    out: dict[int, ResidueRef] = {}
    for node in nodes:
        index, itype, pos = _node_fields(node)
        pos_arr = np.asarray(pos, dtype=float)

        if itype in ATOM_TYPES:
            d = np.linalg.norm(atom_xyz - pos_arr, axis=1)
            i = int(d.argmin())
            if d[i] <= tol:
                out[index] = _ref(atoms[i], [atoms[i]], True, "atom", d[i])
                continue
        else:
            if itype in RING_TYPES:
                cands, method = rings, "ring"
            elif itype in CATION_TYPES:
                cands, method = cations, "cation"
            elif itype in ANION_TYPES:
                cands, method = anions, "anion"
            else:
                cands, method = None, ""
            if cands is not None:
                i, dist = cands.nearest(pos_arr)
                if i >= 0 and dist <= tol:
                    members = cands.atoms[i]
                    out[index] = _ref(members[0], members, True, method, dist)
                    continue

        # Fallback: the residue of the nearest heavy atom.
        d = np.linalg.norm(atom_xyz - pos_arr, axis=1)
        i = int(d.argmin())
        out[index] = _ref(atoms[i], [atoms[i]], False, "nearest", d[i])
    return out


def group_by_residue(refs: dict[int, ResidueRef]) -> dict[tuple, list[int]]:
    """residue key -> node indices, residues in chain/number order, nodes in index order."""
    groups: dict[tuple, list[int]] = {}
    for index in sorted(refs):
        groups.setdefault(refs[index].key, []).append(index)
    return dict(sorted(groups.items()))


def needs_chain(refs: Iterable[ResidueRef]) -> bool:
    """True when the residues span more than one chain (or segment), so labels must say which."""
    return len({(r.chain, r.segi) for r in refs}) > 1

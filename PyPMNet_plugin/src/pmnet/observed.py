"""Polar interactions the reference ligand actually makes in the crystal. [PLUGIN, 2 Dec 2026]

PharmacoNet keeps a protein hotspot only when the network scores it in the top 30 % (salt
bridges, cation-pi) or top 15 % (H-bonds) of its training distribution. On real holo
structures that loses interactions that are plainly there: in 1EQG the bidentate salt
bridge between the ibuprofen carboxylate and Arg120 (N-O 2.83 and 2.91 A) scores at the
43rd percentile, the Arg120 and Tyr355 H-bonds at the 64th and 44th, and no sphere is
drawn for any of them. Over the five holo models of 2 Dec 2026 only 2 of 4 crystal salt
bridges and 7 of 19 crystal H-bonds had a node.

This module finds, for a protein-ligand complex, which protein TOKENS (the network's own
interaction sites, `token_inference.get_token_informations`) the ligand engages, with
PLIP's geometric criteria (Salentin et al. 2015), the labeller PharmacoNet was trained on:

  salt bridge   charge centres within 5.5 A (protein centre = token position, ligand
                centre = the Cation/Anion node centre of `ligand_utils`)
  cation-pi     ring centroid to charge centre within 6.0 A, and the charge projected on
                the ring plane within 2.0 A of the centroid
  H-bond        donor-acceptor heavy atoms within 3.5 A (PLIP's 4.1 A needs explicit H
                and a D-H...A angle; without hydrogens the conventional 3.5 A is used),
                and no heavy neighbour of either atom on the wrong side (X-D...A and
                Y-A...D both >= 90 degrees)

The ligand is typed with the current PERCEPTION_MODE (pH 7.4 by default): the ibuprofen
carboxylate is an anion and an acceptor, not a donor.

Pure geometry (numpy + OpenBabel); `module.PharmacoNet._observed_polar_maps` turns the
contacts into hotspots.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from openbabel import pybel
from openbabel.pybel import ob

from .data import constant as C
from .scoring.ligand_utils import get_pharmacophore_nodes
from .utils import protein_rings as PR

SALTBRIDGE_MAX_DIST = 5.5
PICATION_MAX_DIST = 6.0
PICATION_MAX_OFFSET = 2.0
HBOND_MAX_DIST = 3.5
HBOND_MIN_ANGLE = 90.0
BOND_MAX_DIST = 1.95  # heavy-atom covalent neighbours in the PDB

OBSERVED_TYPES = (
    "SaltBridge_lneg",
    "SaltBridge_pneg",
    "PiCation_lring",
    "PiCation_pring",
    "HBond_pdon",
    "HBond_ldon",
)

_WORDS = {
    "SaltBridge_lneg": "salt bridge",
    "SaltBridge_pneg": "salt bridge",
    "PiCation_lring": "cation-pi (ligand ring)",
    "PiCation_pring": "cation-pi (protein ring)",
    "HBond_pdon": "H-bond, protein donor",
    "HBond_ldon": "H-bond, ligand donor",
}


@dataclass
class ObservedContact:
    token_index: int  # row in the parser's token arrays
    interaction_type: str  # one of OBSERVED_TYPES
    ligand_point: tuple[float, float, float]  # where the ligand feature is (the node goes here)
    distance: float  # the distance the criterion was met with (A)
    residue: str  # e.g. "ARG120A"
    note: str  # one line for the GUI: "salt bridge ARG120A 3.9 A"
    ligand_atom: int | None = None  # H-bonds: the ligand heavy atom (0-based)


class _Protein:
    """ATOM records of the receptor: coordinates, names, residues, covalent neighbours."""

    def __init__(self, pdb_path):
        xyz, names, residues, elements = [], [], [], []
        with open(pdb_path) as f:
            for line in f:
                if not line.startswith("ATOM"):
                    continue
                element = (line[76:78].strip() or line[12:14].strip().lstrip("0123456789")[:1]).upper()
                if element in ("H", "D"):
                    continue
                try:
                    xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                except ValueError:
                    continue
                names.append(line[12:16].strip())
                residues.append(f"{line[17:20].strip()}{line[22:26].strip()}{line[21].strip()}")
                elements.append(element)
        self.xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        self.names = names
        self.residues = residues
        self.elements = elements

    def atom_at(self, pos, tol=0.05):
        if self.xyz.shape[0] == 0:
            return None
        d = np.linalg.norm(self.xyz - np.asarray(pos, dtype=np.float64), axis=1)
        i = int(np.argmin(d))
        return i if d[i] <= tol else None

    def residue_near(self, pos, cutoff=2.0) -> str:
        if self.xyz.shape[0] == 0:
            return "?"
        d = np.linalg.norm(self.xyz - np.asarray(pos, dtype=np.float64), axis=1)
        i = int(np.argmin(d))
        return self.residues[i] if d[i] <= cutoff else "?"

    def neighbours(self, i):
        d = np.linalg.norm(self.xyz - self.xyz[i], axis=1)
        return [j for j in np.flatnonzero(d <= BOND_MAX_DIST) if j != i]


def _angle(a, b, c) -> float:
    """Angle a-b-c in degrees."""
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def _offset(point, centroid, normal) -> float:
    """Distance from the ring centroid to the projection of `point` on the ring plane."""
    v = np.asarray(point, dtype=np.float64) - np.asarray(centroid, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / (np.linalg.norm(n) or 1.0)
    return float(np.linalg.norm(v - np.dot(v, n) * n))


class _Ligand:
    """Reference-ligand features in the current perception mode, heavy atoms only."""

    def __init__(self, ligand_path):
        ext = os.path.splitext(str(ligand_path))[1].lower()
        pbmol = next(pybel.readfile(ext[1:], str(ligand_path)))
        pbmol.removeh()
        self.obmol = pbmol.OBMol
        self.xyz = np.array([a.coords for a in pbmol.atoms], dtype=np.float64).reshape(-1, 3)
        nodes = get_pharmacophore_nodes(pbmol)
        self.cations = [np.asarray(n.get_center(self.xyz)) for n in nodes["Cation"]]
        self.anions = [np.asarray(n.get_center(self.xyz)) for n in nodes["Anion"]]
        self.donors = [int(n.atom_indices) for n in nodes["HBond_donor"] if isinstance(n.atom_indices, int)]
        self.acceptors = [int(n.atom_indices) for n in nodes["HBond_acceptor"] if isinstance(n.atom_indices, int)]
        self.rings = []
        for n in nodes["Aromatic"]:
            coords = self.xyz[list(n.atom_indices)]
            centroid, normal = PR.ring_plane(coords)
            self.rings.append((np.asarray(centroid), np.asarray(normal)))

    def neighbours(self, i):
        atom = self.obmol.GetAtom(i + 1)
        return [n.GetIdx() - 1 for n in ob.OBAtomAtomIter(atom) if n.GetAtomicNum() != 1]


def _hbond_ok(protein, p_atom, ligand, l_atom) -> float | None:
    """Heavy-atom H-bond test between protein atom index p_atom and ligand atom l_atom;
    returns the distance or None."""
    p, l = protein.xyz[p_atom], ligand.xyz[l_atom]
    d = float(np.linalg.norm(p - l))
    if d > HBOND_MAX_DIST:
        return None
    if any(_angle(protein.xyz[x], p, l) < HBOND_MIN_ANGLE for x in protein.neighbours(p_atom)):
        return None
    if any(_angle(ligand.xyz[y], l, p) < HBOND_MIN_ANGLE for y in ligand.neighbours(l_atom)):
        return None
    return d


def observed_polar_contacts(token_positions, token_classes, protein_pdb_path, ref_ligand_path):
    """The tokens of OBSERVED_TYPES that the reference ligand engages in the complex.

    token_positions: (N, 3) A, token_classes: (N,) ints (`constant.INTERACTION_LIST`
    indices), as the parser returns them. One contact per token (the closest ligand
    feature); a token the ligand does not engage is absent.
    """
    token_positions = np.asarray(token_positions, dtype=np.float64).reshape(-1, 3)
    token_classes = np.asarray(token_classes).reshape(-1)
    protein = _Protein(protein_pdb_path)
    ligand = _Ligand(ref_ligand_path)
    rings_p = None
    contacts: list[ObservedContact] = []
    for i, (pos, cls) in enumerate(zip(token_positions, token_classes)):
        typ = C.INTERACTION_LIST[int(cls)]
        if typ not in OBSERVED_TYPES:
            continue
        best = None  # (distance, ligand point)
        if typ in ("SaltBridge_lneg", "SaltBridge_pneg"):
            centres = ligand.anions if typ == "SaltBridge_lneg" else ligand.cations
            for c in centres:
                d = float(np.linalg.norm(c - pos))
                if d <= SALTBRIDGE_MAX_DIST and (best is None or d < best[0]):
                    best = (d, c)
        elif typ == "PiCation_lring":
            for centroid, normal in ligand.rings:
                d = float(np.linalg.norm(centroid - pos))
                if d <= PICATION_MAX_DIST and _offset(pos, centroid, normal) <= PICATION_MAX_OFFSET:
                    if best is None or d < best[0]:
                        best = (d, centroid)
        elif typ == "PiCation_pring":
            if rings_p is None:
                with open(protein_pdb_path) as f:
                    rings_p = PR.protein_rings(f.read())
            normal = PR.ring_normal_at(pos, rings_p)
            if normal is not None:
                for c in ligand.cations:
                    d = float(np.linalg.norm(c - pos))
                    if d <= PICATION_MAX_DIST and _offset(c, pos, normal) <= PICATION_MAX_OFFSET:
                        if best is None or d < best[0]:
                            best = (d, c)
        else:  # H-bonds: the token is a protein atom
            p_atom = protein.atom_at(pos)
            if p_atom is None:
                continue
            partners = ligand.acceptors if typ == "HBond_pdon" else ligand.donors
            for l_atom in partners:
                d = _hbond_ok(protein, p_atom, ligand, l_atom)
                if d is not None and (best is None or d < best[0]):
                    best = (d, ligand.xyz[l_atom], l_atom)
        if best is None:
            continue
        d, point = best[0], best[1]
        l_atom = best[2] if len(best) > 2 else None
        p_atom = protein.atom_at(pos)
        residue = protein.residues[p_atom] if p_atom is not None else protein.residue_near(pos)
        where = f" {protein.names[p_atom]}" if p_atom is not None else ""
        contacts.append(
            ObservedContact(
                token_index=i,
                interaction_type=typ,
                ligand_point=tuple(float(x) for x in point),
                distance=round(d, 2),
                residue=residue,
                note=f"{_WORDS[typ]} {residue}{where} {d:.1f} A",
                ligand_atom=l_atom,
            )
        )
    return _one_direction(contacts, ligand, token_positions)


def _one_direction(contacts, ligand, token_positions):
    """One H-bond per protein-ligand atom pair. Without hydrogens a hydroxyl or an N-H on
    both sides passes the test in both directions (Thr315 OG1 and the imatinib N-H in 1IEP);
    the ligand-donor direction is kept when the ligand atom carries an H, the protein-donor
    one otherwise."""
    pairs = {}
    for c in contacts:
        if c.ligand_atom is None:
            continue
        key = (tuple(np.round(token_positions[c.token_index], 3)), c.ligand_atom)
        pairs.setdefault(key, []).append(c)
    drop = set()
    for group in pairs.values():
        kinds = {c.interaction_type for c in group}
        if kinds == {"HBond_pdon", "HBond_ldon"}:
            keep = "HBond_ldon" if group[0].ligand_atom in ligand.donors else "HBond_pdon"
            drop.update(id(c) for c in group if c.interaction_type != keep)
    return [c for c in contacts if id(c) not in drop]

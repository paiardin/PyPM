"""Aromatic ring geometry of a protein, from its PDB text. [PLUGIN]

Shared by the ligand tagging (`PharmacophoreModel.tag_nodes_by_ligand`, which needs
the normal of the protein ring behind a stacking hotspot) and by the plugin's
residue attribution (`residues.py`, which needs the same ring definitions). Only
the four residues the engine perceives rings in (objects.Protein.__find_rings)
are listed; a ring with a missing atom is not perceived upstream and is skipped
here too.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Atom names of each ring, in cyclic order (so three alternate atoms span the plane,
# as atom_classes.BaseRing assumes). TRP: benzene ring first, pyrrole second.
RING_ATOMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TYR": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "HIS": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "TRP": (("CD2", "CE3", "CZ3", "CH2", "CZ2", "CE2"), ("CG", "CD1", "NE1", "CE2", "CD2")),
}


def ring_plane(coords: NDArray) -> tuple[NDArray, NDArray]:
    """(centroid, unit normal) of a set of ring atoms, by a least-squares plane fit.

    The normal's sign is arbitrary; callers compare normals through `ring_angle`,
    which ignores it.
    """
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    centroid = coords.mean(axis=0)
    _u, _s, vt = np.linalg.svd(coords - centroid)
    normal = vt[-1]
    return centroid, normal / np.linalg.norm(normal)


def ring_angle(normal_a: NDArray, normal_b: NDArray) -> float:
    """Angle between two ring planes in degrees, in [0, 90]: 0 = parallel, 90 = perpendicular."""
    cosine = abs(float(np.dot(normal_a, normal_b)))
    return float(np.degrees(np.arccos(min(1.0, max(-1.0, cosine)))))


def protein_rings(pdbblock: str) -> list[tuple[NDArray, NDArray, NDArray]]:
    """Every complete aromatic ring of the PDB text: (centroid, unit normal, atom coords (K, 3)).

    ATOM/HETATM records; with alternate locations the first one in the file wins.
    """
    residues: dict[tuple, tuple[str, dict[str, tuple[float, float, float]]]] = {}
    for line in pdbblock.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")) or len(line) < 54:
            continue
        resn = line[17:20].strip()
        if resn not in RING_ATOMS:
            continue
        name = line[12:16].strip()
        key = (line[21], line[22:27], line[72:76] if len(line) >= 76 else "")
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        residues.setdefault(key, (resn, {}))[1].setdefault(name, xyz)
    rings = []
    for resn, atoms in residues.values():
        for names in RING_ATOMS[resn]:
            if all(n in atoms for n in names):
                coords = np.array([atoms[n] for n in names], dtype=float)
                centroid, normal = ring_plane(coords)
                rings.append((centroid, normal, coords))
    return rings


def ring_normal_at(position, rings, tol: float = 0.01) -> NDArray | None:
    """The normal of the ring whose centroid is `position` (within `tol` Å), else None."""
    pos = np.asarray(position, dtype=float)
    for centroid, normal, _coords in rings:
        if np.abs(centroid - pos).max() <= tol:
            return normal
    return None

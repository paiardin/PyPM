from __future__ import annotations

from openbabel import pybel
from openbabel.pybel import ob

from .atom_classes import (
    HBondAcceptor_P,
    HBondDonor_P,
    HydrophobicAtom_P,
    NegCharged_P,
    PosCharged_P,
    Ring_P,
    XBondAcceptor_P,
)

pybel.ob.obErrorLog.StopLogging()

# NOTE(plugin): which rings of a tryptophan may carry aromatic hotspots.
#
# Upstream turns every 5- or 6-membered SSSR ring of PHE/TYR/HIS/TRP into three
# tokens (PiStacking_P, PiStacking_T, PiCation_pring), so the indole of a TRP
# yields two aromatic sites: the benzene ring and the pyrrole ring. The request
# of 28 Oct 2026 is that stacking features of a tryptophan come from its
# six-membered ring only.
#
#   "six"     hotspots on the pyrrole ring of a TRP are dropped (new default)
#   "legacy"  upstream bit-for-bit: both indole rings keep their hotspots
#
# The drop happens AFTER the density maps are generated (module.run), not at the
# token level, and that is deliberate. Measured on 1eve/E20 (28 Oct 2026): the
# mask head mixes the hotspots of one segmentation batch (a map changes by up to
# 0.44 when its batch-mates change), and `create_density_maps` batches four
# hotspots at a time even on CPU, so removing the pyrrole TOKENS re-batches every
# later hotspot and moves the other nodes by 0.1-0.66 A. Dropping the finished
# hotspots instead leaves every retained node identical to the "legacy" model.
# The voxel image is untouched in both modes as well (pointcloud.py flags every
# ring atom in the "Ring" channel the network was trained on).
TRP_RING_MODE = "six"

# Atom names of the five-membered ring of tryptophan, as in the PDB.
TRP_PYRROLE_ATOMS = ("CG", "CD1", "NE1", "CE2", "CD2")
# Coordinates travel PDB (3 decimals) -> OpenBabel double -> float32 token array,
# so a pyrrole hotspot lands within ~1e-5 A of the centroid rebuilt from the file.
TRP_PYRROLE_TOL = 0.01
_RING_NCI_TYPES = ("PiStacking_P", "PiStacking_T", "PiCation_pring")


def _is_trp_pyrrole(ring: Ring_P) -> bool:
    """True for the five-membered ring of a tryptophan (the only 5-ring TRP has)."""
    return len(ring.obatoms) == 5 and ring.obresidue_name == "TRP"


def trp_pyrrole_centers(protein_pdb_path) -> list[tuple[float, float, float]]:
    """[PLUGIN] Centroid of the pyrrole ring of every complete TRP in a PDB file.

    A plain text parse of the ATOM records (first alternate location of each
    atom name wins), so it costs nothing next to the inference and does not
    depend on OpenBabel's ring perception. A TRP missing one of the five atoms
    has no perceived ring upstream either, and is skipped.
    """
    residues: dict[tuple, dict[str, tuple[float, float, float]]] = {}
    with open(protein_pdb_path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")) or len(line) < 54:
                continue
            if line[17:20].strip() != "TRP":
                continue
            name = line[12:16].strip()
            if name not in TRP_PYRROLE_ATOMS:
                continue
            key = (line[21], line[22:27], line[72:76] if len(line) >= 76 else "")
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            residues.setdefault(key, {}).setdefault(name, xyz)
    centers = []
    for atoms in residues.values():
        if len(atoms) == len(TRP_PYRROLE_ATOMS):
            xs, ys, zs = zip(*atoms.values())
            centers.append((sum(xs) / 5.0, sum(ys) / 5.0, sum(zs) / 5.0))
    return centers


def is_trp_pyrrole_hotspot(nci_type: str, position, centers, tol: float = TRP_PYRROLE_TOL) -> bool:
    """True when a ring-type hotspot sits on one of `centers` (see trp_pyrrole_centers)."""
    if nci_type not in _RING_NCI_TYPES:
        return False
    x, y, z = (float(c) for c in position)
    for cx, cy, cz in centers:
        if abs(x - cx) <= tol and abs(y - cy) <= tol and abs(z - cz) <= tol:
            return True
    return False


def drop_trp_pyrrole_hotspots(hotspot_infos: list, protein_pdb_path) -> list:
    """[PLUGIN] The hotspot list without the TRP pyrrole sites, per TRP_RING_MODE.

    "legacy" returns the list unchanged; "six" removes every ring-type hotspot
    whose position is a pyrrole centroid of `protein_pdb_path`. Order and the
    other entries are untouched, so the retained hotspots are bit-identical to
    the legacy ones. Any other mode is refused, not interpreted.
    """
    if TRP_RING_MODE == "legacy":
        return list(hotspot_infos)
    if TRP_RING_MODE != "six":
        raise ValueError(f"TRP_RING_MODE must be 'six' or 'legacy', not {TRP_RING_MODE!r}")
    centers = trp_pyrrole_centers(protein_pdb_path)
    if not centers:
        return list(hotspot_infos)
    return [h for h in hotspot_infos if not is_trp_pyrrole_hotspot(h.nci_type, h.position, centers)]


class Protein:
    def __init__(
        self,
        pbmol: pybel.Molecule,
        addh: bool = True,
    ):
        """
        pbmol: Pybel Mol
        addh: if True, call OBMol.AddPolarHydrogens()
        setup: if True, find interactable parts
        ligand: if ligand is not None, extract pocket
        """

        self.addh: bool = addh

        self.pbmol = pbmol.clone
        self.pbmol.removeh()
        self.obmol = self.pbmol.OBMol
        self.obatoms: list[ob.OBAtom] = list(ob.OBMolAtomIter(self.obmol))
        self.num_heavyatoms = len(self.obatoms)

        self.pbmol_hyd: pybel.Molecule
        if addh:
            self.pbmol_hyd = self.pbmol.clone
            self.pbmol_hyd.OBMol.AddPolarHydrogens()
        else:
            self.pbmol_hyd = pbmol
        self.obmol_hyd = self.pbmol_hyd.OBMol
        self.obatoms_hyd: list[ob.OBAtom] = list(ob.OBMolAtomIter(self.obmol_hyd))[: self.num_heavyatoms]
        self.obatoms_hyd_nonwater: list[ob.OBAtom] = [
            obatom
            for obatom in self.obatoms_hyd
            if obatom.GetResidue().GetName() != "HOH" and obatom.GetAtomicNum() in [6, 7, 8, 16]
        ]
        self.obresidues_hyd: list[ob.OBResidue] = list(ob.OBResidueIter(self.obmol_hyd))

        self.hydrophobic_atoms_all: list[HydrophobicAtom_P]
        self.rings_all: list[Ring_P]
        self.pos_charged_atoms_all: list[PosCharged_P]
        self.neg_charged_atoms_all: list[NegCharged_P]
        self.hbond_donors_all: list[HBondDonor_P]
        self.hbond_acceptors_all: list[HBondAcceptor_P]
        self.xbond_acceptors_all: list[XBondAcceptor_P]

        self.hydrophobic_atoms_all = self.__find_hydrophobic_atoms()
        self.rings_all = self.__find_rings()
        self.pos_charged_atoms_all, self.neg_charged_atoms_all = self.__find_charged_atoms()
        self.hbond_donors_all = self.__find_hbond_donors()
        self.hbond_acceptors_all = self.__find_hbond_acceptors()
        self.xbond_acceptors_all = self.__find_xbond_acceptors()

    @classmethod
    def from_pdbfile(cls, path, addh=True, **kwargs):
        pbmol = next(pybel.readfile("pdb", path))
        return cls(pbmol, addh, **kwargs)

    # Search Interactable Part
    def __find_hydrophobic_atoms(self) -> list[HydrophobicAtom_P]:
        hydrophobics = [
            HydrophobicAtom_P(obatom)
            for obatom in self.obatoms_hyd_nonwater
            if obatom.GetAtomicNum() == 6 and all(neigh.GetAtomicNum() in (1, 6) for neigh in ob.OBAtomAtomIter(obatom))
        ]
        return hydrophobics

    def __find_hbond_acceptors(self) -> list[HBondAcceptor_P]:
        acceptors = [HBondAcceptor_P(obatom) for obatom in self.obatoms_hyd_nonwater if obatom.IsHbondAcceptor()]
        return acceptors

    def __find_hbond_donors(self) -> list[HBondDonor_P]:
        donors = [HBondDonor_P(obatom) for obatom in self.obatoms_hyd_nonwater if obatom.IsHbondDonor()]
        return donors

    def __find_rings(self) -> list[Ring_P]:
        rings = []
        ring_candidates = self.pbmol_hyd.sssr
        for ring in ring_candidates:
            if not 4 < len(ring._path) <= 6:
                continue
            obatoms = [self.obatoms_hyd[idx - 1] for idx in sorted(ring._path)]
            residue = obatoms[0].GetResidue()
            if residue.GetName() not in ["TYR", "TRP", "HIS", "PHE"]:
                continue
            rings.append(Ring_P(obatoms))
        return rings


    def __find_charged_atoms(self) -> tuple[list[PosCharged_P], list[NegCharged_P]]:
        pos_charged = []
        neg_charged = []

        for obresidue in self.obresidues_hyd:
            obresname = obresidue.GetName()
            if obresname in ("ARG", "HIS", "LYS"):
                obatoms = [
                    obatom
                    for obatom in ob.OBResidueAtomIter(obresidue)
                    if obatom.GetAtomicNum() == 7 and obresidue.GetAtomProperty(obatom, ob.SIDECHAIN)
                ]
                if len(obatoms) > 0:
                    pos_charged.append(PosCharged_P(obatoms))

            elif obresname in ("GLU", "ASP"):
                obatoms = [
                    obatom
                    for obatom in ob.OBResidueAtomIter(obresidue)
                    if obatom.GetAtomicNum() == 8 and obresidue.GetAtomProperty(obatom, ob.SIDECHAIN)
                ]
                if len(obatoms) > 0:
                    neg_charged.append(NegCharged_P(obatoms))

        return pos_charged, neg_charged

    def __find_xbond_acceptors(self) -> list[XBondAcceptor_P]:
        """Look for halogen bond acceptors (Y-{O|N|S}, with Y=N,C)"""
        acceptors = []
        for obatom in self.obatoms_hyd_nonwater:
            if obatom.GetAtomicNum() not in [8, 7, 16]:
                continue
            neighbors = [neigh for neigh in ob.OBAtomAtomIter(obatom) if neigh.GetAtomicNum() in [6, 7, 16]]
            if len(neighbors) == 1:
                O, Y = obatom, neighbors[0]
                acceptors.append(XBondAcceptor_P(O, Y))
        return acceptors

import numpy as np
from numpy.typing import NDArray
from openbabel import pybel
from openbabel.pybel import ob

from . import ionization

# --------------------------------------------------------------------------- #
# NOTE(plugin): how an aromatic carbon carrying an NH2 is typed
# --------------------------------------------------------------------------- #
#
# This is a deliberate departure from upstream PharmacoNet, whose predicates are PLIP's.
# `is_guanidine_C` asks only for a carbon with three nitrogen neighbours, one of them
# terminal. Every aromatic carbon that sits between two ring nitrogens and carries an NH2
# satisfies that, so 2-aminopyrimidine, melamine (three times), lamotrigine, guanine and
# every guanosine nucleotide (acyclovir, GMP, GDP, GTP) receive the weight-8 Cation that
# arginine or metformin deserve and they do not: the amine lone pair is part of the
# aromatic sextet and the conjugate acids have pKa 3-5 (2-aminopyrimidine 3.5, melamine
# 5.0, guanine 3.3), so at pH 7 these molecules are neutral. The false Cation also absorbs
# the HBond nodes on its nitrogens (`LigandNode.add_neighbors`) and, with tier-0 priority,
# can take one of the 20 cluster slots. Measured on 6oim_GDP (5 conformers, best
# conformer, legacy -> corrected): melamine 436 -> 78, 2-aminopyrimidine 78 -> 26,
# acyclovir 207 -> 85, GMP 627 -> 387, GDP 1138 -> 777; arginine, metformin and
# 2-aminoimidazole unchanged. See ANALISI_pipeline_screening.md A18 and
# PROJECT_REVIEW_2026-10-10.md F4-1.
#
# Two modes, so the change is measurable instead of just asserted:
#
#   "legacy"     upstream behaviour, bit-for-bit. Kept for parity checks;
#                `tests/score_baseline.py --mode legacy` forces it.
#   "corrected"  an aromatic central carbon counts as a Cation only in the
#                2-aminoimidazole pattern (five-membered aromatic ring with exactly two
#                ring nitrogens), whose conjugate acid is protonated at pH 7 (pKa 8.5;
#                2-aminobenzimidazole 7.5). Six-membered amino-azines, amino-triazoles
#                (pKa ~4) and amino-tetrazoles (acidic, pKa ~6) are rejected.
#                Non-aromatic guanidines (arginine, metformin, creatinine) are untouched,
#                as is every other predicate in this file.
#   "refined"    "corrected" plus the six-membered amino-azines that ARE basic at pH 7:
#                a ring with at most two ring nitrogens carrying at least two exocyclic
#                NH2 groups (2,4-diaminopyrimidine pKa 7.4, trimethoprim 7.1,
#                2,4,6-triaminopyrimidine 6.7, 2,4-diaminoquinazolines, and the
#                2,4-diaminopteridine of methotrexate, which is protonated when bound to
#                DHFR). Mono-amino azines (2-aminopyrimidine 3.5), guanine (3.3) and
#                triazines (melamine 5.0, three ring N) stay rejected. Added 22 Oct 2026
#                after the DEKOIS 2.0 benchmark showed "corrected" collapsing DHFR, PNP and
#                A2A, whose actives are protonated amino-azines
#                (SCIENTIFIC_VALIDATION_2026-10-21.md).
#
# Default: "legacy" since 3 Nov 2026. The chemistry above is right and the benchmark still
# says no: on DEKOIS 2.0 (81 targets) "corrected" lowers AUROC on 50 targets and raises it
# on 31 (paired mean -0.008, p = 0.005), and on DUD-E it takes A2A from AUROC 0.72 to 0.61
# and EF1% from 14.7 to 0.2. The network was trained on PLIP labels, and PLIP types a
# bound guanine as a cation making a salt bridge; the hotspots it predicts therefore ask
# for a cation wherever the training set had such ligands, and the only ligand predicate
# consistent with them is the one PLIP uses. A better ligand predicate breaks the pairing.
# "corrected" and "refined" stay as documented options for parity and research runs
# (`tests/score_baseline.py --perception`, `tests/parity/`); the fix that would let the
# chemistry win is on the model side (retraining with a corrected labeler) and is out of
# the plugin's scope. See SCIENTIFIC_VALIDATION_2026-10-21.md §1b and §2, and the ledger
# block of 3 Nov 2026.
#
#   "ph"         [2 Dec 2026, DEFAULT] charges as they are at PERCEPTION_PH (7.4): the
#                molecule is put in its ionisation state (`ionization.py`: OpenBabel's pH
#                model plus a table of corrections, the SAME code the preparation uses to
#                write the libraries) and Cation/Anion nodes are read from the resulting
#                formal charges, H-bond donors/acceptors from its hydrogens. So a primary or
#                secondary ammonium is a Cation (upstream only typed tertiary amines: the
#                PLIP predicate is applied after removeh), and so are amidinium (benzamidine,
#                pentamidine) and 4-aminopyridinium; tetrazolides, acylsulfonamides,
#                sulfonylureas, glitazones, sulfa drugs and 4-hydroxycoumarins are Anions; a
#                carboxylate has no donor and an ammonium N-H is one. Aromatic amino-azines
#                (guanine, 2-aminopyrimidine) are neutral, as in "corrected": the DEKOIS
#                caveat above applies to that part. Chosen as the default by the user on
#                2 Dec 2026 together with pH-dependent library preparation.
#
# The three topological modes are evaluated on the NEUTRAL form of the molecule
# (`ionization.neutralize_obmol` on a copy): until 2 Dec 2026 every prepared library and
# catalogue was neutralised (prepare_ligands.neutralize_charges), so this keeps an old
# screening reproducible on the ionised catalogues and libraries prepared since.
PERCEPTION_MODE = "ph"
PERCEPTION_MODES = ("ph", "legacy", "corrected", "refined")
PERCEPTION_PH = ionization.DEFAULT_PH


class PharmacophoreNode:
    def __init__(
        self,
        atom_indices: int | tuple[int, ...],
        center_indices: None | int | tuple[int, ...] = None,
    ):
        if center_indices is None:
            center_indices = atom_indices
        self.atom_indices: int | tuple[int, ...] = atom_indices
        self.center_indices: int | tuple[int, ...] = center_indices

    def get_center(self, atom_positions: NDArray) -> NDArray:
        if isinstance(self.center_indices, int):
            return atom_positions[self.center_indices]
        else:
            return np.mean(atom_positions[self.center_indices, :], axis=0)


def get_pharmacophore_nodes(
    pbmol: pybel.Molecule,
) -> dict[str, list[PharmacophoreNode]]:
    """Pharmacophore nodes of a ligand, by PERCEPTION_MODE. [PLUGIN dispatch]

    The molecule passed in is never modified. Atom indices refer to its own atoms.
    """
    if PERCEPTION_MODE not in PERCEPTION_MODES:
        raise ValueError(f"unknown PERCEPTION_MODE {PERCEPTION_MODE!r} (one of {PERCEPTION_MODES})")
    work, index_map = _heavy_copy(pbmol)
    if PERCEPTION_MODE == "ph":
        ionization.ionize_obmol(work.OBMol, PERCEPTION_PH)
        nodes = _get_pharmacophore_nodes_ph(work)
    else:
        ionization.neutralize_obmol(work.OBMol)
        nodes = _get_pharmacophore_nodes_topological(work)
    if index_map is not None:
        nodes = {typ: [_remap(node, index_map) for node in node_list] for typ, node_list in nodes.items()}
    return nodes


def _heavy_copy(pbmol: pybel.Molecule) -> tuple[pybel.Molecule, list[int] | None]:
    """A heavy-atom copy and, when the input still had ordinary hydrogens, the map from
    the copy's atom indices to the input's (None: same indices)."""
    work = pybel.Molecule(ob.OBMol(pbmol.OBMol))
    atoms = list(ob.OBMolAtomIter(pbmol.OBMol))
    if not any(a.GetAtomicNum() == 1 and a.GetIsotope() == 0 for a in atoms):
        return work, None
    index_map = [i for i, a in enumerate(atoms) if not (a.GetAtomicNum() == 1 and a.GetIsotope() == 0)]
    work.OBMol.DeleteHydrogens()
    if work.OBMol.NumAtoms() != len(index_map):  # isotopic H kept by one and not the other
        raise ValueError("could not build a heavy-atom copy of the ligand")
    return work, index_map


def _remap(node: "PharmacophoreNode", index_map: list[int]) -> "PharmacophoreNode":
    def m(v):
        return index_map[v] if isinstance(v, int) else tuple(index_map[i] for i in v)

    return PharmacophoreNode(m(node.atom_indices), m(node.center_indices))


def _get_pharmacophore_nodes_ph(pbmol: pybel.Molecule) -> dict[str, list[PharmacophoreNode]]:
    """PERCEPTION_MODE "ph": `pbmol` is a heavy-atom copy already in its ionisation state.

    Hydrophobic, aromatic, H-bond and halogen nodes use upstream's predicates, now on the
    ionised molecule; Cation/Anion nodes come from the formal charges (`_charged_nodes_ph`).
    """
    nodes = _get_pharmacophore_nodes_topological(pbmol, charges=False)
    cations, anions = _charged_nodes_ph(pbmol.OBMol)
    nodes["Cation"] = cations
    nodes["Anion"] = anions
    # OpenBabel's IsHbondAcceptor() is true for any N with a free valence, including an
    # N+-H (ammonium, amidinium, pyridinium) on a heavy-atom molecule: harmless while every
    # library was neutral, wrong once it is ionised. A cation's nitrogens are donors only.
    cationic = {
        i
        for node in cations
        for i in ((node.atom_indices,) if isinstance(node.atom_indices, int) else node.atom_indices)
    }
    obmol = pbmol.OBMol
    nodes["HBond_acceptor"] = [
        node
        for node in nodes["HBond_acceptor"]
        if node.atom_indices not in cationic and obmol.GetAtom(node.atom_indices + 1).GetFormalCharge() <= 0
    ]
    return nodes


def _bond_order(a: ob.OBAtom, b: ob.OBAtom) -> int:
    bond = a.GetBond(b)
    return 0 if bond is None else bond.GetBondOrder()


def _n_nitrogens(atom: ob.OBAtom) -> int:
    return sum(1 for n in ob.OBAtomAtomIter(atom) if n.GetAtomicNum() == 7)


def _charged_nodes_ph(obmol: ob.OBMol) -> tuple[list[PharmacophoreNode], list[PharmacophoreNode]]:
    """Cation and Anion nodes from the formal charges of an ionised heavy-atom molecule.

    One node per charged GROUP, with upstream's geometry where upstream has the group:
      amidinium/guanidinium   carbon + its nitrogens, centred on the carbon (a biguanide's
                              single charge: both carbons, centred between them);
      2-aminoimidazolium      the ring carbon carrying three nitrogens, as above;
      ammonium, pyridinium,
      sulfonium, ...          the charged atom itself;
      carboxylate             carbon + oxygens, centred between the two oxygens;
      phosphate/phosphonate,
      sulfonate/sulfate       P or S + its neighbours, centred on P or S;
      tetrazolide             its four nitrogens, centred between them;
      N-, O- (acylsulfonamide, sulfonylurea, glitazone, sulfa drug, enolate,
      phenolate)              the charged atom itself.
    Charge-separated groups (nitro, N-oxide, azide) are not ions and give no node.
    """
    atoms = [obmol.GetAtom(i + 1) for i in range(obmol.NumAtoms())]
    cations: list[PharmacophoreNode] = []
    anions: list[PharmacophoreNode] = []
    used: set[int] = set()

    def nbrs(a):
        return list(ob.OBAtomAtomIter(a))

    for idx, atom in enumerate(atoms):
        q = atom.GetFormalCharge()
        if q == 0 or idx in used or ionization.in_charge_separated_pair(atom):
            continue
        if q > 0:
            carbon = ionization.amidinium_carbon(atom)
            if carbon is None and atom.IsAromatic() and atom.GetAtomicNum() == 7:
                carbon = next(
                    (n for n in nbrs(atom) if n.GetAtomicNum() == 6 and _n_nitrogens(n) >= 3), None
                )
            if carbon is None:
                cations.append(PharmacophoreNode(idx))
                used.add(idx)
                continue
            centres = [carbon]
            for n in nbrs(carbon):  # biguanide: a second amidine carbon on a shared nitrogen
                if n.GetAtomicNum() != 7:
                    continue
                for c2 in nbrs(n):
                    if (
                        c2.GetIdx() != carbon.GetIdx()
                        and c2.GetAtomicNum() == 6
                        and not c2.IsAromatic()
                        and _n_nitrogens(c2) >= 2
                        and any(_bond_order(c2, x) == 2 and x.GetAtomicNum() == 7 for x in nbrs(c2))
                        and c2 not in centres
                    ):
                        centres.append(c2)
            members = set()
            for c in centres:
                members.add(c.GetIdx() - 1)
                members.update(x.GetIdx() - 1 for x in nbrs(c) if x.GetAtomicNum() == 7)
            centre_idx = tuple(c.GetIdx() - 1 for c in centres)
            cations.append(
                PharmacophoreNode(tuple(sorted(members)), centre_idx[0] if len(centre_idx) == 1 else centre_idx)
            )
            used.update(members)
            continue

        # anions
        neighbours = nbrs(atom)
        if atom.GetAtomicNum() == 8 and len(neighbours) == 1 and neighbours[0].GetAtomicNum() in (6, 15, 16):
            centre = neighbours[0]
            terminal_o = [x for x in nbrs(centre) if x.GetAtomicNum() == 8 and x.GetHvyDegree() == 1]
            if centre.GetAtomicNum() == 6 and len(terminal_o) >= 2:
                oxygens = tuple(o.GetIdx() - 1 for o in terminal_o)
                members = (centre.GetIdx() - 1,) + oxygens
                anions.append(PharmacophoreNode(members, oxygens))
            elif centre.GetAtomicNum() in (15, 16):
                members = (centre.GetIdx() - 1,) + tuple(x.GetIdx() - 1 for x in nbrs(centre))
                anions.append(PharmacophoreNode(members, centre.GetIdx() - 1))
            else:
                members = (idx,)
                anions.append(PharmacophoreNode(idx))
            used.update(members)
            continue
        if atom.GetAtomicNum() == 7 and atom.IsAromatic():
            ring = next(
                (
                    r
                    for r in obmol.GetSSSR()
                    if r.Size() == 5
                    and r.IsMember(atom)
                    and sum(1 for i in r._path if obmol.GetAtom(i).GetAtomicNum() == 7) == 4
                ),
                None,
            )
            if ring is not None:
                # the four nitrogens only: the five ring atoms are the Aromatic node's key,
                # and `LigandGraph` merges nodes that share their atom tuple
                ring_n = tuple(sorted(i - 1 for i in ring._path if obmol.GetAtom(i).GetAtomicNum() == 7))
                anions.append(PharmacophoreNode(ring_n, ring_n))
                used.update(ring_n)
                continue
        anions.append(PharmacophoreNode(idx))
        used.add(idx)
    return cations, anions


def _get_pharmacophore_nodes_topological(
    pbmol: pybel.Molecule, charges: bool = True
) -> dict[str, list[PharmacophoreNode]]:
    """Upstream's perception (with the A18 switch on guanidine carbons). [PLUGIN: renamed]

    `charges=False` skips the Cation/Anion predicates (the "ph" mode supplies its own).
    """
    obmol = pbmol.OBMol
    obatoms: list[ob.OBAtom] = list(ob.OBMolAtomIter(obmol))
    pbmol_hyd = pbmol.clone
    pbmol_hyd.OBMol.AddPolarHydrogens()
    obmol_hyd = pbmol_hyd.OBMol
    num_heavy_atoms = len(obatoms)
    obatoms_hyd: list[ob.OBAtom] = list(ob.OBMolAtomIter(obmol_hyd))[:num_heavy_atoms]

    hydrophobics = [
        PharmacophoreNode(idx)
        for idx, obatom in enumerate(obatoms)
        if obatom.GetAtomicNum() == 6 and all(neigh.GetAtomicNum() in (1, 6) for neigh in ob.OBAtomAtomIter(obatom))
    ]
    hbond_acceptors = [
        PharmacophoreNode(idx)
        for idx, obatom in enumerate(obatoms)
        if obatom.GetAtomicNum() not in [9, 17, 35, 53] and obatom.IsHbondAcceptor()
    ]
    hbond_donors = [PharmacophoreNode(idx) for idx, obatom in enumerate(obatoms_hyd) if obatom.IsHbondDonor()]
    rings = [
        PharmacophoreNode(tuple(sorted(idx - 1 for idx in ring._path)))  # start from 1 -> minus
        for ring in pbmol.sssr
        if ring.IsAromatic()
    ]
    rings.sort(key=lambda ring: ring.atom_indices)

    pos_charged = [
        PharmacophoreNode(idx)
        for idx, obatom in enumerate(obatoms)
        if charges and (is_quartamine_N(obatom) or is_tertamine_N(obatom) or is_sulfonium_S(obatom))
    ]
    neg_charged = []

    for idx, obatom in enumerate(obatoms):
        if not charges:
            break
        if is_guanidine_C(obatom):
            nitrogens = tuple(neigh.GetIdx() - 1 for neigh in ob.OBAtomAtomIter(obatom) if neigh.GetAtomicNum() == 7)
            pos_charged.append(PharmacophoreNode((idx,) + nitrogens, idx))

        elif is_phosphate_P(obatom) or is_sulfate_S(obatom):
            neighbors = tuple(neigh.GetIdx() - 1 for neigh in ob.OBAtomAtomIter(obatom))
            neg_charged.append(PharmacophoreNode((idx,) + neighbors, idx))

        elif is_sulfonicacid_S(obatom):
            oxygens = tuple(neigh.GetIdx() - 1 for neigh in ob.OBAtomAtomIter(obatom) if neigh.GetAtomicNum() == 8)
            neg_charged.append(PharmacophoreNode((idx,) + oxygens, idx))

        elif is_carboxylate_C(obatom):
            oxygens = tuple(neigh.GetIdx() - 1 for neigh in ob.OBAtomAtomIter(obatom) if neigh.GetAtomicNum() == 8)
            neg_charged.append(PharmacophoreNode((idx,) + oxygens, oxygens))

    xbond_donors = [PharmacophoreNode(idx) for idx, obatom in enumerate(obatoms) if is_halocarbon_X(obatom)]

    return {
        "Hydrophobic": hydrophobics,
        "Aromatic": rings,
        "Cation": pos_charged,
        "Anion": neg_charged,
        "HBond_donor": hbond_donors,
        "HBond_acceptor": hbond_acceptors,
        "Halogen": xbond_donors,
    }


""" FUNCTIONAL GROUP """


def is_quartamine_N(obatom: ob.OBAtom):
    # It's a nitrogen, so could be a protonated amine or quaternary ammonium
    if obatom.GetAtomicNum() != 7:  # Nitrogen
        return False
    if obatom.GetExplicitDegree() != 4:
        return False
    for neigh in ob.OBAtomAtomIter(obatom):
        if neigh.GetAtomicNum() == 1:  # It's a quat. ammonium (N with 4 residues != H)
            return False
    return True


def is_tertamine_N(obatom: ob.OBAtom):  # Nitrogen
    return obatom.GetAtomicNum() == 7 and obatom.GetHyb() == 3 and obatom.GetHvyDegree() == 3


def is_sulfonium_S(obatom: ob.OBAtom):
    if obatom.GetAtomicNum() != 16:  # Sulfur
        return False
    if obatom.GetExplicitDegree() != 3:
        return False
    for neigh in ob.OBAtomAtomIter(obatom):
        if neigh.GetAtomicNum() == 1:  # It's a sulfonium (S with 3 residues != H)
            return False
    return True


def is_guanidine_C(obatom: ob.OBAtom):
    if obatom.GetAtomicNum() != 6:  # It's a carbon atom
        return False
    numNs = 0
    numN_with_only_C = 0
    for neigh in ob.OBAtomAtomIter(obatom):
        if neigh.GetAtomicNum() == 7:
            numNs += 1
            if neigh.GetHvyDegree() == 1:
                numN_with_only_C += 1
        else:
            return False
    if not (numNs == 3 and numN_with_only_C > 0):
        return False
    # NOTE(plugin): upstream stops here. See PERCEPTION_MODE at the top of the file.
    if PERCEPTION_MODE == "legacy" or not obatom.IsAromatic():
        return True
    if is_aminoimidazole_C(obatom):
        return True
    return PERCEPTION_MODE == "refined" and is_diamino_azine_C(obatom)


def is_diamino_azine_C(obatom: ob.OBAtom) -> bool:
    """The six-membered amino-azine carbon that is still basic: a diamino-azine.

    True when the carbon sits in a six-membered aromatic ring with at most two ring
    nitrogens and that ring carries at least two exocyclic primary amines (NH2 on ring
    carbons). Covers 2,4-diaminopyrimidines, 2,4-diaminoquinazolines and the
    2,4-diaminopteridines (conjugate acids with pKa 6.7-7.4, protonated in the DHFR site).
    Mono-amino azines, guanine and triazines are False. Only consulted in the "refined"
    PERCEPTION_MODE.
    """
    obmol = obatom.GetParent()
    for ring in obmol.GetSSSR():
        if ring.Size() != 6 or not ring.IsMember(obatom) or not ring.IsAromatic():
            continue
        members = set(ring._path)
        ring_nitrogens = sum(1 for idx in members if obmol.GetAtom(idx).GetAtomicNum() == 7)
        if ring_nitrogens > 2:
            continue
        exocyclic_nh2 = 0
        for idx in members:
            atom = obmol.GetAtom(idx)
            if atom.GetAtomicNum() != 6:
                continue
            for neigh in ob.OBAtomAtomIter(atom):
                if neigh.GetAtomicNum() == 7 and neigh.GetIdx() not in members and neigh.GetHvyDegree() == 1:
                    exocyclic_nh2 += 1
        if exocyclic_nh2 >= 2:
            return True
    return False


def is_aminoimidazole_C(obatom: ob.OBAtom) -> bool:
    """The aromatic guanidine-like carbon that is still basic: the 2-aminoimidazole pattern.

    True when the carbon is a member of a five-membered aromatic ring with exactly two
    ring nitrogens (imidazole, benzimidazole). A six-membered azine, a triazole or a
    tetrazole ring makes it False. Only consulted in the "corrected" PERCEPTION_MODE.
    """
    obmol = obatom.GetParent()
    for ring in obmol.GetSSSR():
        if ring.Size() != 5 or not ring.IsMember(obatom) or not ring.IsAromatic():
            continue
        ring_nitrogens = sum(1 for idx in ring._path if obmol.GetAtom(idx).GetAtomicNum() == 7)
        if ring_nitrogens == 2:
            return True
    return False


def is_sulfonicacid_S(obatom: ob.OBAtom):
    if obatom.GetAtomicNum() != 16:  # Sulfur
        return False
    numOs = 0
    for neigh in ob.OBAtomAtomIter(obatom):
        if neigh.GetAtomicNum() == 8:
            numOs += 1
    return numOs == 3


def is_sulfate_S(obatom: ob.OBAtom):
    if obatom.GetAtomicNum() != 16:  # Sulfur
        return False
    numOs = 0
    for neigh in ob.OBAtomAtomIter(obatom):
        if neigh.GetAtomicNum() == 8:
            numOs += 1
    return numOs == 4


def is_phosphate_P(obatom: ob.OBAtom):
    if obatom.GetAtomicNum() != 15:  # Phosphor
        return False
    for neigh in ob.OBAtomAtomIter(obatom):
        if neigh.GetAtomicNum() != 8:  # It's a phosphate, only O
            return False
    return True


def is_carboxylate_C(obatom: ob.OBAtom):
    if obatom.GetAtomicNum() != 6:  # It's a carbon atom
        return False
    numOs = numCs = 0
    for neigh in ob.OBAtomAtomIter(obatom):
        neigh_z = neigh.GetAtomicNum()
        if neigh_z == 8:
            numOs += 1
        elif neigh_z == 6:
            numCs += 1
    return numOs == 2 and numCs == 1


def is_halocarbon_X(obatom: ob.OBAtom) -> bool:
    if obatom.GetAtomicNum() not in [9, 17, 35, 53]:  # Halogen atoms
        return False
    for neigh in ob.OBAtomAtomIter(obatom):
        if neigh.GetAtomicNum() == 6:
            return True
    return False

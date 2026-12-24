"""pH-dependent ionisation of ligands. [PLUGIN, 2 Dec 2026]

One ionisation state per molecule at a given pH (default 7.4), shared by the two places
that need it so that they can never disagree:

  * preparation (`prepare_ligands.ionize_charges`): the SDF written for a library or a
    catalogue carries the charges and the hydrogens of this state (ibuprofen as a
    carboxylate without the acidic H, lidocaine as an ammonium with its N-H);
  * perception (`ligand_utils`, PERCEPTION_MODE "ph"): Cation/Anion and H-bond
    donor/acceptor typing read the same state, recomputed from the heavy-atom graph, so a
    library prepared by an older plugin (neutral) or by another tool is typed the same way.

How the state is decided
------------------------
1. Any ionisable charge already in the record is removed (`neutralize_obmol`), so the
   result does not depend on how the record was drawn. Charge-separated groups (nitro,
   N-oxide, azide) and permanent cations (quaternary N, N-alkylpyridinium, sulfonium)
   are left alone.
2. OpenBabel's pH model (`OBMol.CorrectForPH`, data file phmodel.txt): carboxylic,
   sulfonic, sulfinic and phosphoric/phosphonic acids, vinylogous acids, aliphatic amines,
   amidines and guanidines, each with a pKa compared with the pH.
3. A short table of corrections (`RULES`) where that model is wrong for drug-like
   molecules: measured on a panel of drugs on 2 Dec 2026 (imatinib and cetirizine came
   out 2+, metformin 2+, losartan's tetrazole with an N-H AND an N-, cimetidine's
   cyanoguanidine protonated, acylsulfonamides, sulfonylureas, sulfa drugs,
   glitazones and warfarin neutral, chloroquine's ring nitrogen neutral).

Every rule carries a representative pKa and fires only on the right side of the pH: a
base is protonated (or kept protonated) when pKa > pH, an acid deprotonated when pKa < pH.
So the same code gives the state at another pH (`ionize_obmol(mol, ph=5.5)`).

Known limits, by design (one state per molecule, rules not a pKa predictor): groups
within ~0.5 pKa units of the pH are given their majority state only (N-alkylmorpholines,
pKa ~7.4, are protonated; trimethoprim, pKa 7.1, is neutral; imidazoles, pKa ~7.0, are
neutral); no tautomer enumeration; no microenvironment shift.
"""
from __future__ import annotations

from openbabel import openbabel as ob

DEFAULT_PH = 7.4

# Bump when a rule changes: it is written into the prepared catalogues' manifests and
# into the prepared-library cache key, so an older preparation is never reused silently.
IONIZATION_VERSION = "ph-1 (2 Dec 2026)"

# pKa values used by the corrections (representative literature values).
PKA_VICINAL_DIAMINE_2ND = 6.0  # 2nd protonation of N-C-C-N: piperazine 5.6, 1,4-dialkylpiperazines ~4, ethylenediamine 6.9
PKA_BIGUANIDE_2ND = 3.0  # metformin 2.8, proguanil ~2.3
PKA_DEACTIVATED_AMIDINE = 7.0  # cyano-/sulfonyl-/nitro-guanidines < 1, amidoximes ~5, 2-guanidinothiazoles 6.8-7.1
PKA_POLYFLUORO_AMINE = 6.5  # 2,2,2-trifluoroethylamine 5.7, 2,2-difluoroethylamine 7.3
PKA_AMINONITRILE = 5.3  # aminoacetonitrile 5.3
PKA_AMINAL = 6.0  # N-C-N amines: methenamine 4.9
PKA_BIS_CARBONYL_AMINE = 5.5  # two beta amide/ester/ketone C=O: enalapril 5.5, dexrazoxane 2.1 (one: lidocaine 7.9)
PKA_TETRAZOLE = 4.9  # 5-substituted 1H-tetrazoles 4.5-4.9
PKA_ACYLSULFONAMIDE = 5.0  # N-acylsulfonamides 4-5, sulfonylureas 5-6 (tolbutamide 5.3), saccharin 1.6
PKA_HETEROARYL_SULFONAMIDE = 6.5  # sulfadiazine 6.5, sulfamethoxazole 5.7, sulfathiazole 7.1
PKA_ACIDIC_IMIDE_5RING = 6.4  # thiazolidine-2,4-dione 6.5 (pioglitazone 6.4), 1,2,4-oxadiazol-5-one 6.1
PKA_HYDROXY_PYRANONE = 5.0  # 4-hydroxycoumarins (warfarin 5.0, acenocoumarol 4.7)
PKA_NITROPHENOL = 7.1  # 4-nitrophenol 7.15, 2-nitrophenol 7.2, nitrocatechols ~4.5
PKA_4_AMINOPYRIDINE = 9.0  # 4-aminopyridine 9.2, DMAP 9.6, 4-aminoquinolines 8-9 (chloroquine ring N 8.1)
PKA_2_AMINOIMIDAZOLE = 8.0  # 2-aminoimidazole 8.5, 2-aminobenzimidazole 7.5

_PERCEPTION_FLAGS = (
    ob.OB_HYBRID_MOL,
    ob.OB_AROMATIC_MOL,
    ob.OB_ATOMTYPES_MOL,
    ob.OB_PCHARGE_MOL,
    ob.OB_TCHARGE_MOL,
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def _atoms(obmol):
    return [obmol.GetAtom(i + 1) for i in range(obmol.NumAtoms())]


def _nbrs(atom):
    return list(ob.OBAtomAtomIter(atom))


def _set(atom, charge, hcount):
    atom.SetFormalCharge(int(charge))
    atom.SetImplicitHCount(max(0, int(hcount)))


def _protonate(atom):
    _set(atom, atom.GetFormalCharge() + 1, atom.GetImplicitHCount() + 1)


def _deprotonate(atom):
    _set(atom, atom.GetFormalCharge() - 1, atom.GetImplicitHCount() - 1)


def _reset_perception(obmol):
    for flag in _PERCEPTION_FLAGS:
        obmol.UnsetFlag(flag)


def in_charge_separated_pair(atom) -> bool:
    """Nitro, N-oxide, azide, ylide: a charge whose partner of opposite sign is bonded to it."""
    q = atom.GetFormalCharge()
    return q != 0 and any(n.GetFormalCharge() * q < 0 for n in _nbrs(atom))


def _bond_order(a, b) -> int:
    bond = a.GetBond(b)
    return 0 if bond is None else bond.GetBondOrder()


def _matches(obmol, smarts):
    """0-based atom index tuples of the unique matches of `smarts`."""
    pat = ob.OBSmartsPattern()
    if not pat.Init(smarts):
        raise ValueError(f"bad SMARTS {smarts!r}")
    if not pat.Match(obmol):
        return []
    return [tuple(i - 1 for i in m) for m in pat.GetUMapList()]


def _ring_members(ring):
    return list(ring._path)


def is_protonated_amine(atom) -> bool:
    """sp3 ammonium carrying at least one H (not quaternary, not amidinium, not aromatic)."""
    if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 1 or atom.IsAromatic():
        return False
    if atom.GetImplicitHCount() < 1 or in_charge_separated_pair(atom):
        return False
    return all(_bond_order(atom, n) == 1 for n in _nbrs(atom))


def amidinium_carbon(atom):
    """For an =N+ of an amidinium/guanidinium: the carbon it is double-bonded to, when
    that carbon carries at least one other nitrogen; else None."""
    if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 1 or atom.IsAromatic():
        return None
    for c in _nbrs(atom):
        if c.GetAtomicNum() == 6 and _bond_order(atom, c) == 2:
            if sum(1 for n in _nbrs(c) if n.GetAtomicNum() == 7) >= 2:
                return c
    return None


# --------------------------------------------------------------------------- #
# step 1: remove the record's own ionisable charges
# --------------------------------------------------------------------------- #

def neutralize_obmol(obmol) -> int:
    """Remove ionisable charges in place (heavy-atom molecule, implicit hydrogens).

    N+/P+/S+ carrying H lose one H; O-/S-/N- gain one. Charge-separated pairs and
    permanent cations (no H to lose) are untouched. Returns the number of atoms changed.
    """
    changed = 0
    for atom in _atoms(obmol):
        q = atom.GetFormalCharge()
        if q == 0 or in_charge_separated_pair(atom):
            continue
        z, h = atom.GetAtomicNum(), atom.GetImplicitHCount()
        if q == 1 and z in (7, 15, 16) and h > 0:
            _deprotonate(atom)
            changed += 1
        elif q == -1 and z in (7, 8, 16):
            _protonate(atom)
            changed += 1
    if changed:
        _reset_perception(obmol)
    return changed


# --------------------------------------------------------------------------- #
# step 3: corrections to OpenBabel's pH model
# --------------------------------------------------------------------------- #

def _amine_basicity(atom) -> float:
    """Relative basicity of a protonated amine, only to choose WHICH nitrogen of a
    vicinal pair keeps the proton: alpha-benzylic, alpha-to-carbonyl and beta-heteroatom
    substituents lower it."""
    score = 0.0
    for alpha in _nbrs(atom):
        if alpha.GetAtomicNum() != 6:
            continue
        for beta in _nbrs(alpha):
            if beta.GetIdx() == atom.GetIdx():
                continue
            if beta.IsAromatic():
                score -= 1.0
            elif beta.GetAtomicNum() == 6 and any(
                _bond_order(beta, x) >= 2 and x.GetAtomicNum() in (7, 8, 16) for x in _nbrs(beta)
            ):
                score -= 1.5
            elif beta.GetAtomicNum() in (8, 16) or (beta.GetAtomicNum() == 7 and not is_protonated_amine(beta)):
                score -= 0.7
    return score


def _carbon_path_distance(a, b, max_bonds=3):
    """Bonds between two atoms along a path whose inner atoms are all carbon (or None)."""
    seen = {a.GetIdx(): 0}
    queue = [a]
    while queue:
        cur = queue.pop(0)
        d = seen[cur.GetIdx()]
        if d >= max_bonds:
            continue
        for n in _nbrs(cur):
            if n.GetIdx() == b.GetIdx():
                return d + 1
            if n.GetAtomicNum() != 6 or n.GetIdx() in seen:
                continue
            seen[n.GetIdx()] = d + 1
            queue.append(n)
    return None


def _rule_vicinal_polyamine(obmol, ph):
    """Two ammonium centres 2-3 bonds apart through carbon (piperazines, ethylenediamines,
    aminals): the second protonation has pKa ~4-7, so one proton per pair at pH 7.4. The
    most basic nitrogen keeps it (`_amine_basicity`, ties to the lower index); a chain
    keeps every other nitrogen (diethylenetriamine 2+). 1,3- and longer spacings (spermine
    4+) are left to the pH model."""
    if ph <= PKA_VICINAL_DIAMINE_2ND:
        return []
    amines = [a for a in _atoms(obmol) if is_protonated_amine(a)]
    if len(amines) < 2:
        return []
    order = sorted(amines, key=lambda a: (-_amine_basicity(a), a.GetIdx()))
    kept = []
    notes = []
    for a in order:
        if any((_carbon_path_distance(a, k) or 99) <= 3 for k in kept):
            _deprotonate(a)
            notes.append(f"vicinal polyamine: N{a.GetIdx() - 1} neutral")
        else:
            kept.append(a)
    return notes


def _rule_biguanide(obmol, ph):
    """Biguanides (metformin, proguanil): the pH model protonates both amidine halves; the
    second pKa is ~3, so one positive charge, kept on the lower-index half."""
    if ph <= PKA_BIGUANIDE_2ND:
        return []
    centres = []
    for a in _atoms(obmol):
        c = amidinium_carbon(a)
        if c is not None:
            centres.append((c, a))
    notes = []
    dropped = set()
    for i, (c1, n1) in enumerate(centres):
        for c2, n2 in centres[i + 1:]:
            if c1.GetIdx() in dropped or c2.GetIdx() in dropped:
                continue
            shared = {x.GetIdx() for x in _nbrs(c1) if x.GetAtomicNum() == 7} & {
                x.GetIdx() for x in _nbrs(c2) if x.GetAtomicNum() == 7
            }
            if shared:
                _keep, drop = sorted([(c1, n1), (c2, n2)], key=lambda t: t[0].GetIdx())
                _deprotonate(drop[1])
                dropped.add(drop[0].GetIdx())
                notes.append(f"biguanide: N{drop[1].GetIdx() - 1} neutral")
    return notes


def _is_withdrawing_on_nitrogen(n, centre) -> bool:
    """A substituent on an amidine/guanidine nitrogen that kills its basicity."""
    for x in _nbrs(n):
        if x.GetIdx() == centre.GetIdx():
            continue
        z = x.GetAtomicNum()
        if z == 8:  # amidoxime, N-alkoxy
            return True
        if z == 6 and any(_bond_order(x, y) == 3 and y.GetAtomicNum() == 7 for y in _nbrs(x)):
            return True  # cyano (cimetidine)
        if z == 16 and sum(1 for y in _nbrs(x) if y.GetAtomicNum() == 8) >= 2:
            return True  # sulfonyl (famotidine's sulfamoyl amidine)
        if z == 7 and any(y.GetAtomicNum() == 8 for y in _nbrs(x)):
            return True  # nitro / nitroso (nitroguanidines)
        if x.IsAromatic() and z == 6 and any(
            y.IsAromatic() and y.GetAtomicNum() == 7 for y in _nbrs(x) if y.GetIdx() != n.GetIdx()
        ):
            return True  # 2-guanidinothiazole/-pyrimidine (famotidine, pKa ~7)
    return False


def _rule_deactivated_amidine(obmol, ph):
    """Amidines/guanidines whose nitrogen carries a cyano, sulfonyl, nitro, oxygen or an
    azine-type heteroaryl are weak bases (pKa < 7): the pH model protonates them anyway."""
    if ph <= PKA_DEACTIVATED_AMIDINE:
        return []
    notes = []
    for a in _atoms(obmol):
        c = amidinium_carbon(a)
        if c is None:
            continue
        nitrogens = [n for n in _nbrs(c) if n.GetAtomicNum() == 7]
        if any(_is_withdrawing_on_nitrogen(n, c) for n in nitrogens):
            _deprotonate(a)
            notes.append(f"deactivated amidine/guanidine: N{a.GetIdx() - 1} neutral")
    return notes


def _rule_weak_amines(obmol, ph):
    """Ammoniums made weak by fluorines (CF3CH2NH2 5.7), an alpha-nitrile (5.3), a second
    nitrogen on the same carbon (aminals: methenamine 4.9) or two beta-carbonyls
    (dexrazoxane 2.1). One beta-carbonyl is not enough (lidocaine 7.9 stays protonated)."""
    notes = []
    for a in _atoms(obmol):
        if not is_protonated_amine(a):
            continue
        f_alpha = f_beta = 0
        nitrile = aminal = False
        carbonyl_alphas = 0
        for alpha in _nbrs(a):
            if alpha.GetAtomicNum() != 6:
                continue
            alpha_carbonyl = False
            for beta in _nbrs(alpha):
                if beta.GetIdx() == a.GetIdx():
                    continue
                if beta.GetAtomicNum() == 9:
                    f_alpha += 1
                elif beta.GetAtomicNum() == 7 and _bond_order(alpha, beta) == 1:
                    aminal = True  # N-C-N (methenamine 4.9)
                elif beta.GetAtomicNum() == 6:
                    f_beta += sum(1 for g in _nbrs(beta) if g.GetAtomicNum() == 9)
                    if any(g.GetAtomicNum() == 7 and _bond_order(beta, g) == 3 for g in _nbrs(beta)):
                        nitrile = True  # N-C-C#N
                    if any(g.GetAtomicNum() == 8 and _bond_order(beta, g) == 2 for g in _nbrs(beta)) and not any(
                        g.GetAtomicNum() == 8 and _bond_order(beta, g) == 1
                        and (g.GetImplicitHCount() > 0 or g.GetFormalCharge() < 0)
                        for g in _nbrs(beta)
                    ):
                        # amide, ester or ketone; NOT a carboxylic acid/carboxylate, whose
                        # charge stabilises the ammonium (enalaprilat 7.6 vs enalapril 5.5)
                        alpha_carbonyl = True
            carbonyl_alphas += int(alpha_carbonyl)
        if (f_alpha >= 1 or f_beta >= 2) and ph > PKA_POLYFLUORO_AMINE:
            _deprotonate(a)
            notes.append(f"fluorinated amine: N{a.GetIdx() - 1} neutral")
        elif nitrile and ph > PKA_AMINONITRILE:
            _deprotonate(a)
            notes.append(f"alpha-aminonitrile: N{a.GetIdx() - 1} neutral")
        elif aminal and ph > PKA_AMINAL:
            _deprotonate(a)
            notes.append(f"aminal: N{a.GetIdx() - 1} neutral")
        elif carbonyl_alphas >= 2 and ph > PKA_BIS_CARBONYL_AMINE:
            _deprotonate(a)
            notes.append(f"amine between two carbonyls: N{a.GetIdx() - 1} neutral")
    return notes


def _rule_tetrazole(obmol, ph):
    """5-substituted 1H/2H-tetrazoles (pKa ~4.9). The pH model puts the minus on another
    ring nitrogen and leaves the N-H, which is not a molecule; here the N-H nitrogen is the
    one that loses the proton. N-substituted tetrazoles (no N-H) are not acids."""
    notes = []
    for ring in obmol.GetSSSR():
        if ring.Size() != 5:
            continue
        members = [obmol.GetAtom(i) for i in _ring_members(ring)]
        ns = [m for m in members if m.GetAtomicNum() == 7]
        if len(ns) != 4 or sum(1 for m in members if m.GetAtomicNum() == 6) != 1:
            continue
        # a ring drawn with a C#N+ (seen in the PharmacoNet example library) is no
        # tetrazole acid, and deprotonating it would not converge. (Aromaticity is no
        # test here: the pH model's misplaced charge has already broken it.)
        ring_ids = {m.GetIdx() for m in members}
        if any(m.GetFormalCharge() > 0 for m in members) or any(
            _bond_order(a, b) == 3 for a in members for b in _nbrs(a) if b.GetIdx() in ring_ids
        ):
            continue
        nh = [n for n in ns if n.GetFormalCharge() == 0 and n.GetImplicitHCount() >= 1]
        minus = [n for n in ns if n.GetFormalCharge() == -1 and not in_charge_separated_pair(n)]
        if ph > PKA_TETRAZOLE:
            if nh:
                # the pH model's misplaced charge goes, the N-H nitrogen gives its proton
                for n in minus:
                    _set(n, 0, 0)
                target = nh[0]
                _set(target, -1, target.GetImplicitHCount() - 1)
                notes.append(f"tetrazole: N{target.GetIdx() - 1} anion")
        else:
            for n in minus:  # below the pKa: the neutral 1H tautomer
                _set(n, 0, 1)
                notes.append(f"tetrazole: N{n.GetIdx() - 1} neutral")
    return notes


def _deprotonate_matches(obmol, smarts, label):
    notes = []
    for m in _matches(obmol, smarts):
        a = obmol.GetAtom(m[0] + 1)
        if a.GetFormalCharge() == 0 and a.GetImplicitHCount() >= 1:
            _deprotonate(a)
            notes.append(f"{label}: {ob.GetSymbol(a.GetAtomicNum())}{m[0]} anion")
    return notes


def _rule_nh_acids(obmol, ph):
    notes = []
    if ph > PKA_ACYLSULFONAMIDE:
        # N-acylsulfonamides, sulfonylureas, sulfonylcarbamates, saccharin, sulfonimides
        notes += _deprotonate_matches(
            obmol, "[#7;H1;$([#7](S(=O)=O)[#6]=O),$([#7](S(=O)=O)S(=O)=O)]", "acylsulfonamide"
        )
    if ph > PKA_HETEROARYL_SULFONAMIDE:
        for m in _matches(obmol, "[#7;H1;!$([#7][#6]=O)](S(=O)(=O)[#6])a"):
            n = obmol.GetAtom(m[0] + 1)
            if n.GetFormalCharge() != 0:
                continue
            aryl = [x for x in _nbrs(n) if x.IsAromatic()]
            if not aryl:
                continue
            c = aryl[0]
            ring = next((r for r in obmol.GetSSSR() if r.IsMember(c) and r.IsAromatic()), None)
            if ring is None:
                continue
            hetero = sum(1 for i in _ring_members(ring) if obmol.GetAtom(i).GetAtomicNum() != 6)
            alpha_n = any(x.IsAromatic() and x.GetAtomicNum() == 7 and ring.IsMember(x) for x in _nbrs(c))
            if hetero >= 2 and alpha_n:
                _deprotonate(n)
                notes.append(f"N-heteroaryl sulfonamide: N{m[0]} anion")
    if ph > PKA_ACIDIC_IMIDE_5RING:
        # thiazolidine-2,4-dione (glitazones), 1,2,4-oxadiazol-5(4H)-one (azilsartan)
        notes += _deprotonate_matches(obmol, "[#7;H1;R]1~[#6](=O)~[#16]~[#6]~[#6]~1=O", "thiazolidinedione")
        notes += _deprotonate_matches(obmol, "[#7;H1;R]1~[#6](=O)~[#8]~[#7]~[#6]~1", "oxadiazolone")
    return notes


def _rule_oh_acids(obmol, ph):
    notes = []
    if ph > PKA_HYDROXY_PYRANONE:
        # 4-hydroxy-2-pyranones / -2-pyridones in a 6-ring (warfarin, acenocoumarol)
        # (the C(OH)=C bond must be double or aromatic: a saturated lactone with a
        # 4-OH, as in lovastatin or gluconolactone, is an ordinary alcohol)
        notes += _deprotonate_matches(
            obmol, "[#8;H1;X2]-[#6]1=,:[#6]~[#6](=O)~[#8,#7]~[#6]~[#6]~1", "4-hydroxy-2-pyranone"
        )
        # the same anion drawn as the 2-hydroxy-4-pyranone tautomer (e-Drug3D's warfarin)
        notes += _deprotonate_matches(
            obmol, "[#8;H1;X2]-[#6]1=,:[#6]~[#6](=O)~[#6]~[#6]~[#8,#7]~1", "4-hydroxy-2-pyranone"
        )
    if ph > PKA_NITROPHENOL:
        seen_rings = set()
        for pattern in ("[#8;H1;X2]-c1ccc(cc1)-[N+](=O)[O-]", "[#8;H1;X2]-c:c-[N+](=O)[O-]"):
            for m in _matches(obmol, pattern):
                o = obmol.GetAtom(m[0] + 1)
                c = obmol.GetAtom(m[1] + 1)
                key = next((tuple(_ring_members(r)) for r in obmol.GetSSSR() if r.IsMember(c)), None)
                if key in seen_rings or o.GetFormalCharge() != 0:
                    continue
                seen_rings.add(key)
                _deprotonate(o)
                notes.append(f"nitrophenol: O{m[0]} anion")
    return notes


_AMINO_SUBSTITUENT = (
    "[#7;X3;+0;!$([#7]-[#6,#16]=[#8,#16,#7]);!$([#7]-S(=O)=O);!$([#7](-a)-a);!$([#7]-[#7,#8]);"
    "!$([#7]-[#6]=[#6]-[#6]=[#8])]"  # amide, sulfonamide, diarylamine, hydrazine, vinylogous amide
)


def _rule_aromatic_bases(obmol, ph):
    """Ring nitrogens made basic by an amino group in conjugation: 4-aminopyridines,
    4-aminoquinolines (chloroquine, amodiaquine), 9-aminoacridines (pKa 8-9.7), and
    non-fused 2-aminoimidazoles (8.5). The pH model leaves them neutral."""
    notes = []
    if ph < PKA_4_AMINOPYRIDINE:
        for m in _matches(obmol, f"[n;X2;+0;r6]1:c:c:c(-{_AMINO_SUBSTITUENT}):c:c:1"):
            n = obmol.GetAtom(m[0] + 1)
            if n.GetFormalCharge() == 0:
                _protonate(n)
                notes.append(f"4-aminopyridine-type: N{m[0]} cation")
    if ph < PKA_2_AMINOIMIDAZOLE:
        # non-fused rings only: 2-aminobenzimidazole (7.5) is at the pH, and an imidazole
        # fused to an electron-poor ring (the xanthine of linagliptin, pKa ~2) is no base
        for m in _matches(obmol, f"[n;X2;+0;r5]1:c(-{_AMINO_SUBSTITUENT}):[n;X3]:[c;R1]:[c;R1]:1"):
            n = obmol.GetAtom(m[0] + 1)
            if n.GetFormalCharge() == 0:
                _protonate(n)
                notes.append(f"2-aminoimidazole-type: N{m[0]} cation")
    return notes


# Order matters: the tetrazole fix first (it repairs the pH model's own output), the
# over-protonation corrections next, the missing ionisations last.
RULES = (
    _rule_tetrazole,
    _rule_vicinal_polyamine,
    _rule_biguanide,
    _rule_deactivated_amidine,
    _rule_weak_amines,
    _rule_nh_acids,
    _rule_oh_acids,
    _rule_aromatic_bases,
)


# --------------------------------------------------------------------------- #
# public entry points
# --------------------------------------------------------------------------- #

def ionize_obmol(obmol, ph: float = DEFAULT_PH) -> list[str]:
    """Put a HEAVY-ATOM OBMol (implicit hydrogens) in its ionisation state at `ph`, in place.

    Atom order and count are unchanged; only formal charges and implicit H counts move.
    Returns the corrections applied on top of OpenBabel's pH model (for logs and tests).
    Raises ValueError if the molecule still has explicit hydrogens.
    """
    # Isotope-labelled hydrogens (a CD3 group) survive removeh() and are harmless here;
    # an ordinary explicit H is not: the implicit counts below would be wrong.
    if any(a.GetAtomicNum() == 1 and a.GetIsotope() == 0 for a in _atoms(obmol)):
        raise ValueError("ionize_obmol needs a heavy-atom molecule (removeh/DeleteHydrogens first)")
    neutralize_obmol(obmol)
    _reset_perception(obmol)
    # The pH model runs on a COPY, and only what it does as proton moves is carried back:
    # one proton gained or lost on an atom whose bonds it did not touch. Its SMARTS
    # transforms also fire where there is no proton to move -- the vinylogous-acid rule on
    # an enol ETHER (griseofulvin), the nitro rule on the ester oxygen of a nitrate
    # (nitroglycerin, isosorbide nitrates), the tetrazole rule next to an N-H that keeps
    # its H, the azide rule rewriting the bonds of an N-N-N chain -- and none of that may
    # reach the molecule.
    work = ob.OBMol(obmol)
    work.SetAutomaticFormalCharge(True)
    work.UnsetFlag(ob.OB_PH_CORRECTED_MOL)
    _reset_perception(work)
    work.CorrectForPH(float(ph))
    notes = []
    for a, b in zip(_atoms(obmol), _atoms(work)):
        q0, h0 = a.GetFormalCharge(), a.GetImplicitHCount()
        q1, h1 = b.GetFormalCharge(), b.GetImplicitHCount()
        if (q0, h0) == (q1, h1):
            continue
        same_bonds = sorted(bd.GetBondOrder() for bd in ob.OBAtomBondIter(a)) == sorted(
            bd.GetBondOrder() for bd in ob.OBAtomBondIter(b)
        )
        if q1 - q0 == h1 - h0 and same_bonds:
            _set(a, q1, h1)
        else:
            notes.append(f"pH model change not applied on {ob.GetSymbol(a.GetAtomicNum())}{a.GetIdx() - 1}")
    _reset_perception(obmol)
    for rule in RULES:
        notes += rule(obmol, float(ph))
        _reset_perception(obmol)
    return notes


def ionization_state(obmol, ph: float = DEFAULT_PH):
    """((charge, implicit H) per atom, notes) of a heavy-atom molecule at `ph`, on a copy."""
    work = ob.OBMol(obmol)
    notes = ionize_obmol(work, ph)
    return [(a.GetFormalCharge(), a.GetImplicitHCount()) for a in _atoms(work)], notes

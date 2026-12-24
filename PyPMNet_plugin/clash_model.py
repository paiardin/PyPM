"""Continuous, pair-specific clash model for PyPMNet poses. [PLUGIN, 2 Dec 2026]

Replaces, by default, the bump count of `pose.py` (user decision of 2 Dec 2026; the count
stays selectable as the "legacy" rule, and old screenings reopen with it). The
graph-matching score still never places the ligand: a pose is the superposition of the
matched feature centres, as before. What changes is how a pose is judged:

    E = sum_ij  w_j * max(0, d0_ij - d_ij)^2                      [A^2], heavy atoms
    d0_ij = s * (R_i + R_j)                       (Bondi van der Waals radii)
    d0_ij = min(s * (R_i + R_j), d_hb)            if i and j are both N/O (H-bond, salt bridge)
    key   = score * 0.5 ** (E / E_half)           (continuous form of score * 0.5**bumps)

The key chooses the pose among every (pairing, conformer) the scorer visited and, with the
penalty on, ranks the molecule (`adj_score` = pose_score * factor).

Why (study of 2 Dec 2026, proposta_modello_clash_PyPMNet_2026-12-02.md): the count is a
step function of its threshold. Moving 2.5 A by +/-10 % moved half of the chosen poses of
the e-Drug3D library on the 1EQG model by more than 2 A, and imatinib on 1IEP from 2.48 to
12.90 A between 2.20 and 2.25 A. In 89 crystal complexes (5 user holo structures + 84 of the
Astex Diverse Set) no non-polar contact is shorter than 2.74 A, while 1.9 % of the N/O-N/O
contacts are shorter than 2.5 A: one cut-off for every pair is too lenient for C...C and too
strict for H-bonds. With E_half moved by +/-10-20 % only 2.6-5.4 % of the poses move.

Parameters (ClashParams):
- s = 0.85: physical, kept fixed. Only 1 of 12 068 non-polar crystal contacts falls inside
  0.85 x the van der Waals sum. s is as stiff as the old threshold, so it is not a user knob.
- d_hb = 2.6 A: physical; the lower tail of crystal N/O-N/O contacts.
- E_half = 1.0 A^2: calibrated (native-pose recovery on 1EQG, 6OIM, 2AIQ; geometric centre
  0.94 A^2 of the window, rounded). 1 A^2 = one C...C contact 1 A too short, or four contacts
  0.5 A too short; an overlap of 0.3 A costs 6 % of the score.
- flex: "rigid" (default) or "sidechain": side-chain atoms weigh less the further they are
  from CA (gamma 0.6, delta 0.4, epsilon/zeta/eta 0.25) times the occupancy, a tolerance for
  induced fit (an option, off by default: not validated on cross-docking yet).
- rot_scan (on by default, user decision): a candidate matched on only 1-2 feature pairs has
  no defined orientation (the plain superposition only translates it, so it kept the
  orientation of the SDF file). Its orientation is chosen to minimise E: 2 pairs -> the
  ligand vector is aligned on the model vector and the spin about it is scanned
  (`scan_2pair` steps); 1 pair -> quasi-uniform rotations about the matched centre
  (`scan_1pair`, identity first).
- relax_top_k / relax_trust: optional rigid-body relaxation of the top-K candidates
  (steepest descent on E + 100 * max(0, frmsd - frmsd0 - trust)^2), so the matched features
  may drift by at most `relax_trust` A of feature RMSD.
- covalent (option, off by default): for each free cysteine SG (not in a disulfide) the
  closest ligand C/N may sit at bond distance: that pair's contact distance is
  `covalent_distance` (1.9 A) instead of ~2.98 A, so a warhead's C-S bond (~1.8 A) costs
  <= 0.01 A^2. Without it the C-S bond of sotorasib on 6OIM alone costs 1.37 A^2 (factor
  0.39). On the KRAS G12C cross-docking set it brought no gain, hence off by default.

Protein side = ATOM records, heavy atoms, as `pose.protein_heavy_coords`. Waters, ions,
metals and cofactors (HETATM) are ignored, as in the plugin. Ported from the validated
prototype of the study (same pose choice as its evaluation engine on all 2124 molecules of
the 1EQG library); the covalent option, the report format and the no-search path are new.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

import pose as _pose

# Bondi (1964) van der Waals radii by atomic number; B (Mantina 2009) and Si/Se for completeness.
BONDI = {6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98,
         34: 1.90, 5: 1.92, 14: 2.10}
DEFAULT_RADIUS = 1.80
ELEMENT_Z = {"C": 6, "N": 7, "O": 8, "S": 16, "SE": 34, "P": 15, "F": 9, "CL": 17, "BR": 35, "I": 53}
POLAR_Z = (7, 8)
FLEX_MODES = ("rigid", "sidechain", "sidechain_b")
HBOND_DISTANCE = 2.6
RADIUS_SCALE = 0.85
E_HALF = 1.0
COVALENT_DISTANCE = 1.9
COVALENT_Z = (6, 7)               # ligand C/N bonded to a Cys SG
KMAX = 24                       # protein neighbours examined per ligand atom (saturation is checked)


class ClashParams(NamedTuple):
    """Everything that defines the clash model; defaults = the plugin default (2 Dec 2026)."""
    radius_scale: float = RADIUS_SCALE        # s
    hbond_distance: float = HBOND_DISTANCE    # d_hb (A)
    e_half: float = E_HALF                    # A^2 of overlap energy that halves the key
    flex: str = "rigid"                       # 'rigid' | 'sidechain' | 'sidechain_b'
    w_gamma: float = 0.6
    w_delta: float = 0.4
    w_eps: float = 0.25
    rot_scan: bool = True
    scan_1pair: int = 64
    scan_2pair: int = 12
    relax_top_k: int = 0
    relax_trust: float = 1.0
    covalent: bool = False                    # option: closest ligand C/N to each free Cys SG may bond
    covalent_distance: float = COVALENT_DISTANCE   # contact distance of that pair (A)


def params_from_penalty(penalty) -> ClashParams:
    """The ClashParams of a `pose.BumpPenalty` (fields missing on old objects -> defaults)."""
    d = ClashParams()
    g = lambda name, default: getattr(penalty, name, default)
    return ClashParams(
        radius_scale=float(g("radius_scale", d.radius_scale)),
        hbond_distance=float(g("hbond_distance", d.hbond_distance)),
        e_half=float(g("e_half", d.e_half)),
        flex=str(g("flex", d.flex)),
        rot_scan=bool(g("rot_scan", d.rot_scan)),
        relax_top_k=int(g("relax_top_k", d.relax_top_k)),
        relax_trust=float(g("relax_trust", d.relax_trust)),
        covalent=bool(g("covalent", d.covalent)),
        covalent_distance=float(g("covalent_distance", d.covalent_distance)),
    )


# --------------------------------------------------------------------------- #
# typing
# --------------------------------------------------------------------------- #

def _flex_level(resname: str, name: str) -> str:
    """'bb' (backbone + CB + Pro ring) or the remoteness letter of a side-chain atom."""
    if name in ("N", "CA", "C", "O", "OXT", "CB") or resname == "PRO":
        return "bb"
    core = name.lstrip("0123456789")
    if len(core) >= 2 and core[1] in "GDEZH":
        return core[1]
    return "bb"   # unknown naming: treat as rigid


class ProteinClashTable:
    """Protein heavy atoms (ATOM records) with radii, polarity, flexibility weights, KD-tree."""

    def __init__(self, pdbblock: str, hotspots: np.ndarray | None = None):
        rows = []
        for line in (pdbblock or "").splitlines():
            if not line.startswith("ATOM"):
                continue
            el = line[76:78].strip().upper()
            name = line[12:16].strip().upper()
            if el:
                if el in ("H", "D"):
                    continue
            else:
                bare = name.lstrip("0123456789")
                if bare.startswith(("H", "D")):
                    continue
                el = bare[:1]
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 1.0
            try:
                b = float(line[60:66])
            except ValueError:
                b = float("nan")
            rows.append((xyz, el, name, line[17:20].strip().upper(), occ, b, (line[21], line[22:27])))
        n = len(rows)
        self.coords = np.array([r[0] for r in rows], dtype=np.float32).reshape(-1, 3)
        z = np.array([ELEMENT_Z.get(r[1], 6) for r in rows], dtype=int)
        self.radius = np.array([BONDI.get(int(k), DEFAULT_RADIUS) for k in z], dtype=float)
        self.polar = np.isin(z, POLAR_Z)
        # Free cysteine SG only (covalent option): an SG with the SG of another residue within
        # 2.5 A is in a disulfide and cannot bond the ligand.
        self.cys_sg = np.array([(r[3] == "CYS" and r[2] == "SG") for r in rows], dtype=bool)
        sg = np.flatnonzero(self.cys_sg)
        self.n_cystine_sg = 0
        if len(sg) > 1:
            res = [rows[i][6] for i in sg]
            X = self.coords[sg].astype(float)
            dd = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
            other = np.array([[res[a] != res[b] for b in range(len(sg))] for a in range(len(sg))])
            bonded = ((dd < 2.5) & other).any(1)
            self.cys_sg[sg[bonded]] = False
            self.n_cystine_sg = int(bonded.sum())
        self.level = np.array([_flex_level(r[3], r[2]) for r in rows])
        self.occupancy = np.clip(np.nan_to_num(np.array([r[4] for r in rows], dtype=float), nan=1.0), 0.0, 1.0)
        self.occupancy[self.occupancy <= 0] = 1.0
        self.bfactor = np.array([r[5] for r in rows], dtype=float)
        self.tree = cKDTree(self.coords) if n else None
        # B-factor reference: median over protein atoms within 8 A of the model hotspots.
        self.b_ref = float("nan")
        if n and hotspots is not None and len(hotspots):
            near = self.tree.query_ball_point(np.asarray(hotspots, float), 8.0)
            idx = sorted({i for lst in near for i in lst})
            if idx:
                self.b_ref = float(np.nanmedian(self.bfactor[idx]))
        if not np.isfinite(self.b_ref) and n:
            self.b_ref = float(np.nanmedian(self.bfactor))
        self._weights: dict = {}

    def weights(self, flex: str = "sidechain", w_gamma: float = 0.6, w_delta: float = 0.4,
                w_eps: float = 0.25) -> np.ndarray:
        key = (flex, w_gamma, w_delta, w_eps)
        w = self._weights.get(key)
        if w is not None:
            return w
        if flex == "rigid":
            w = np.ones(self.coords.shape[0])
        else:
            table = {"bb": 1.0, "G": w_gamma, "D": w_delta, "E": w_eps, "Z": w_eps, "H": w_eps}
            w = np.array([table[lv] for lv in self.level], dtype=float) * self.occupancy
            if flex == "sidechain_b":
                b = np.nan_to_num(self.bfactor, nan=self.b_ref)
                w = w * np.clip(1.5 - 0.5 * b / max(self.b_ref, 1e-6), 0.5, 1.0)
            elif flex != "sidechain":
                raise ValueError(f"unknown flex mode {flex!r} (one of {FLEX_MODES})")
        self._weights[key] = w
        return w


_CACHE_ATTR = "_pypmnet_clash_table"


def protein_table(model) -> ProteinClashTable:
    """Built once per process and cached on the model, like pose.protein_index."""
    table = getattr(model, _CACHE_ATTR, None)
    if table is None:
        hot = None
        try:
            hot = np.array([np.asarray(n.center, float) for n in model.nodes]).reshape(-1, 3)
        except Exception:
            pass
        table = ProteinClashTable(getattr(model, "pdbblock", None), hot)
        try:
            setattr(model, _CACHE_ATTR, table)
        except Exception:
            pass
    return table


def ligand_types(ligand) -> tuple[np.ndarray, np.ndarray]:
    """(radius, polar) per ligand heavy atom, in `ligand.atom_positions` order."""
    z = np.array([a.GetAtomicNum() for a in ligand.obatoms], dtype=int)
    return np.array([BONDI.get(int(k), DEFAULT_RADIUS) for k in z], dtype=float), np.isin(z, POLAR_Z)


def ligand_covalent_mask(ligand) -> np.ndarray:
    """Ligand heavy atoms that may be the warhead atom bonded to a Cys SG (C, N)."""
    return np.isin(np.array([a.GetAtomicNum() for a in ligand.obatoms], dtype=int), COVALENT_Z)


# --------------------------------------------------------------------------- #
# energy
# --------------------------------------------------------------------------- #

def max_contact_distance(params_list, lig_r, prot: ProteinClashTable) -> float:
    rmax = float(lig_r.max()) + float(prot.radius.max()) if prot.radius.size else 0.0
    out = 0.0
    for p in params_list:
        out = max(out, p.radius_scale * rmax)
    return out + 1e-6


def contacts(points: np.ndarray, prot: ProteinClashTable, rcut: float, kmax: int = KMAX):
    """Sparse contacts within rcut: (point index, protein index, distance), plus nearest distance.

    Two stages: a bounded nearest-atom query finds the points with anything within rcut, and only
    those get the k-neighbour query (most posed atoms of a candidate touch nothing)."""
    m = points.shape[0]
    if m == 0 or prot.tree is None:
        e = np.zeros(0, dtype=np.intp)
        return e, e, np.zeros(0), np.full(m, np.inf)
    d1, _ = prot.tree.query(points, k=1, distance_upper_bound=rcut)
    near_idx = np.nonzero(np.isfinite(d1))[0]
    if near_idx.size == 0:
        e = np.zeros(0, dtype=np.intp)
        return e, e, np.zeros(0), d1
    # adaptive neighbour count: 8 first, larger only for the (rare) saturated points -> same contacts
    sub = points[near_idx]
    d, j = prot.tree.query(sub, k=8, distance_upper_bound=rcut)
    ok = np.isfinite(d)
    r, kk = np.nonzero(ok)
    P_idx, J_idx, D_val = [near_idx[r]], [j[r, kk]], [d[r, kk]]
    sat = np.nonzero(ok[:, -1])[0]
    k = 8
    while sat.size:
        k = 24 if k == 8 else (64 if k == 24 else 4 * k)
        # drop the saturated points' partial lists and redo them with more neighbours
        keep = ~np.isin(P_idx[0], near_idx[sat]) if len(P_idx) == 1 else None
        if keep is not None:
            P_idx[0], J_idx[0], D_val[0] = P_idx[0][keep], J_idx[0][keep], D_val[0][keep]
        d2, j2 = prot.tree.query(sub[sat], k=k, distance_upper_bound=rcut)
        ok2 = np.isfinite(d2)
        r2, k2 = np.nonzero(ok2)
        still = ok2[:, -1]
        done = ~still[r2]
        P_idx.append(near_idx[sat][r2[done]]); J_idx.append(j2[r2, k2][done]); D_val.append(d2[r2, k2][done])
        sat = sat[still]
    return np.concatenate(P_idx), np.concatenate(J_idx), np.concatenate(D_val), d1


def pair_d0(lig_r_pt, lig_pol_pt, prot: ProteinClashTable, jv, p: ClashParams) -> np.ndarray:
    d0 = p.radius_scale * (lig_r_pt + prot.radius[jv])
    pol = lig_pol_pt & prot.polar[jv]
    d0[pol] = np.minimum(d0[pol], p.hbond_distance)
    return d0


def covalent_adjust(d0, pose_idx, jv, dv, lig_atom, lig_cn, prot, p):
    """Covalent option: for each (pose, free Cys SG) the CLOSEST ligand C/N gets d0 = covalent_distance.

    One bond per cysteine; every other pair keeps its normal contact distance. Lowering d0 can only
    lower E, and with fewer atoms the closest atom can only be closer, so a partial-atom E stays a
    lower bound of the full E (the prescreen of the pose search remains exact)."""
    if not p.covalent or lig_cn is None or not prot.cys_sg.any():
        return d0
    m = prot.cys_sg[jv] & lig_cn[lig_atom]
    if not np.any(m):
        return d0
    idx = np.nonzero(m)[0]
    key = pose_idx[idx].astype(np.int64) * (prot.coords.shape[0] + 1) + jv[idx]
    o = np.lexsort((dv[idx], key))
    first = np.ones(o.size, bool)
    first[1:] = key[o][1:] != key[o][:-1]
    sel = idx[o[first]]
    d0 = d0.copy()
    d0[sel] = np.minimum(d0[sel], p.covalent_distance)
    return d0


def energy_of_points(posed: np.ndarray, lig_r, lig_pol, prot: ProteinClashTable, p: ClashParams,
                     rcut: float | None = None, lig_cn=None):
    """E per pose for posed coordinates (P, N, 3); also max overlap and overlapping atoms."""
    P, N, _ = posed.shape
    if rcut is None:
        rcut = max_contact_distance([p], lig_r, prot)
    pt, jv, dv, nearest = contacts(posed.reshape(-1, 3), prot, rcut)
    a = pt % N
    d0 = pair_d0(lig_r[a], lig_pol[a], prot, jv, p)
    d0 = covalent_adjust(d0, pt // N, jv, dv, a, lig_cn, prot, p)
    ov = np.maximum(0.0, d0 - dv)
    w = prot.weights(p.flex, p.w_gamma, p.w_delta, p.w_eps)[jv]
    E = np.bincount(pt // N, weights=w * ov * ov, minlength=P)
    return E, ov, pt, nearest


def clash_factor(E, e_half: float):
    return np.power(0.5, np.asarray(E, dtype=float) / float(e_half))


# --------------------------------------------------------------------------- #
# orientation scan for 1-2 pair candidates
# --------------------------------------------------------------------------- #

def _quat_to_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_ROT_CACHE: dict = {}


def rotation_set(n: int) -> np.ndarray:
    """Identity + n-1 quasi-uniform rotations (super-Fibonacci spiral, Alexa 2022). (n, 3, 3)."""
    out = _ROT_CACHE.get(n)
    if out is not None:
        return out
    rots = [np.eye(3)]
    phi, psi = math.sqrt(2.0), 1.533751168755204288118041
    m = max(n - 1, 0)
    for i in range(m):
        s = i + 0.5
        r, R = math.sqrt(s / m), math.sqrt(1.0 - s / m)
        a, b = 2 * math.pi * s / phi, 2 * math.pi * s / psi
        q = np.array([r * math.sin(a), r * math.cos(a), R * math.sin(b), R * math.cos(b)])
        rots.append(_quat_to_rot(q / np.linalg.norm(q)))
    out = _ROT_CACHE[n] = np.stack(rots)
    return out


def _axis_rot(u, ang):
    u = u / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _align_vectors(a, b):
    """Rotation taking direction a onto direction b (Rodrigues; antiparallel handled)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1 + 1e-9:
        perp = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0, 1.0, 0])
        return _axis_rot(perp, math.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def scan_poses(lig_pts: np.ndarray, mod_pts: np.ndarray, p: ClashParams):
    """Alternative (R, t, feature rmsd) for a 1-2 pair candidate. Returns lists (M,3,3), (M,3), (M,)."""
    k = lig_pts.shape[0]
    if k == 2:
        vl, vm = lig_pts[1] - lig_pts[0], mod_pts[1] - mod_pts[0]
        if np.linalg.norm(vl) > 1e-3 and np.linalg.norm(vm) > 1e-3:
            A = _align_vectors(vl, vm)
            cl, cm = lig_pts.mean(0), mod_pts.mean(0)
            Rs = np.stack([_axis_rot(vm, 2 * math.pi * i / p.scan_2pair) @ A for i in range(p.scan_2pair)])
            ts = cm[None, :] - np.einsum("mij,j->mi", Rs, cl)
            rm = abs(np.linalg.norm(vl) - np.linalg.norm(vm)) / 2.0
            return Rs, ts, np.full(p.scan_2pair, rm)
    # one pair (or a degenerate two-pair): rotations about the matched centre(s)
    cl, cm = lig_pts.mean(0), mod_pts.mean(0)
    Q = rotation_set(p.scan_1pair)
    ts = cm[None, :] - np.einsum("mij,j->mi", Q, cl)
    aligned = np.einsum("mij,kj->mki", Q, lig_pts) + ts[:, None, :]
    rm = np.sqrt(np.mean(np.sum((aligned - mod_pts[None]) ** 2, axis=2), axis=1))
    return Q, ts, rm


# --------------------------------------------------------------------------- #
# rigid-body relaxation
# --------------------------------------------------------------------------- #

def energy_grad(x, lig_r, lig_pol, prot, p, rcut, w, lig_cn=None):
    """E and dE/dx (N,3) for one posed ligand."""
    pt, jv, dv, _ = contacts(x, prot, rcut)
    d0 = pair_d0(lig_r[pt], lig_pol[pt], prot, jv, p)
    d0 = covalent_adjust(d0, np.zeros_like(pt), jv, dv, pt, lig_cn, prot, p)
    ov = d0 - dv
    keep = ov > 0
    if not np.any(keep):
        return 0.0, np.zeros_like(x)
    pt, jv, dv, ov = pt[keep], jv[keep], dv[keep], ov[keep]
    ww = w[jv]
    E = float(np.sum(ww * ov * ov))
    vec = (x[pt] - prot.coords[jv].astype(float)) / np.maximum(dv, 1e-6)[:, None]
    g = np.zeros_like(x)
    np.add.at(g, pt, (-2.0 * ww * ov)[:, None] * vec)
    return E, g


def relax_pose(x0, fl0, fm, lig_r, lig_pol, prot, p, rcut, max_iter=40, lig_cn=None, max_shift=None):
    """Steepest descent over rigid-body moves within the feature-RMSD trust region.
    Returns (E, R, t) of the move x = R x0 + t (R about the origin).

    max_shift (A, optional; 3 Dec 2026): a hard cap on how far any atom may move from x0 --
    a trial step that would take an atom further is halved like a step that does not lower
    the objective. None (the default, and the ranking's relaxation) leaves the descent exactly
    as measured in the study."""
    w = prot.weights(p.flex, p.w_gamma, p.w_delta, p.w_eps)
    lam = 100.0
    frmsd0 = float(np.sqrt(np.mean(np.sum((fl0 - fm) ** 2, axis=1))))
    limit = frmsd0 + p.relax_trust

    def total(x, fl):
        E, g = energy_grad(x, lig_r, lig_pol, prot, p, rcut, w, lig_cn)
        diff = fl - fm
        r = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
        ex = r - limit
        if ex > 0:
            pen = lam * ex * ex
            gp = (2 * lam * ex) * diff / (diff.shape[0] * max(r, 1e-9))
        else:
            pen, gp = 0.0, np.zeros_like(fl)
        return E + pen, E, g, gp

    R = np.eye(3)
    t = np.zeros(3)
    x, fl = x0.copy(), fl0.copy()
    f, E, g, gp = total(x, fl)
    E_start = E
    step = 0.25
    for _ in range(max_iter):
        if E < 1e-4:
            break
        c = x.mean(0)
        F = -(g.sum(0) + gp.sum(0))
        T = -(np.cross(x - c, g).sum(0) + np.cross(fl - c, gp).sum(0))
        inertia = max(float(np.mean(np.sum((x - c) ** 2, axis=1))), 1.0)
        gnorm = math.sqrt(float(F @ F) + float(T @ T) / inertia)
        if gnorm < 1e-6:
            break
        accepted = False
        a = step
        for _h in range(8):
            dt = a * F / gnorm
            th = a * (T / inertia) / gnorm
            ang = float(np.linalg.norm(th))
            dR = _axis_rot(th, ang) if ang > 1e-9 else np.eye(3)
            xn = (x - c) @ dR.T + c + dt
            fn_ = (fl - c) @ dR.T + c + dt
            if max_shift is not None and float(np.max(np.linalg.norm(xn - x0, axis=1))) > max_shift:
                a *= 0.5
                continue
            f2, E2, g2, gp2 = total(xn, fn_)
            if f2 < f - 1e-6:
                R = dR @ R
                t = dR @ (t - c) + c + dt
                x, fl, f, E, g, gp = xn, fn_, f2, E2, g2, gp2
                accepted = True
                step = min(a * 1.5, 0.5)
                break
            a *= 0.5
        if not accepted:
            break
    if E > E_start:   # never worse than the start (cannot happen, kept as a guard)
        return E_start, np.eye(3), np.zeros(3)
    return E, R, t


# --------------------------------------------------------------------------- #
# pose choice (production-style, one setting) -- what would replace pose_choice_report
# --------------------------------------------------------------------------- #

POSE_SEARCH_CHUNKS = (64, 128, 256, 512)
PRESCREEN = 4


def pose_choice_report_overlap(model, ligand, candidates, params: ClashParams = ClashParams()):
    """Pose of the best `score * 0.5**(E/E_half)` candidate. Returns (ClashReport, (pairs, conf)).

    Same structure as pose.pose_choice_report: candidates in decreasing score, in blocks; the
    key never exceeds the score, so the search stops once the best key beats every remaining
    score. Ties keep tree order (lowest candidate index)."""
    cands = [(pairs, c, float(s)) for pairs, c, s in candidates if pairs and s > 0]
    if not cands:
        return None, None
    prot = protein_table(model)
    lig_r, lig_pol = ligand_types(ligand)
    lig_cn = ligand_covalent_mask(ligand) if params.covalent else None
    rcut = max_contact_distance([params], lig_r, prot)
    n = len(cands)
    scores = np.array([s for _p, _c, s in cands])
    confs = np.array([c for _p, c, _s in cands], dtype=np.intp)
    # centre tables (as pose.pose_choice_report)
    lig_index, mod_index, lig_c, mod_c, leaf_rows = {}, {}, [], [], {}
    rows_of = [None] * n
    for i, (pairs, _c, _s) in enumerate(cands):
        rows = leaf_rows.get(id(pairs))
        if rows is None:
            li, mi = [], []
            for lc, mc in pairs:
                a = lig_index.get(id(lc))
                if a is None:
                    a = lig_index[id(lc)] = len(lig_c)
                    lig_c.append(np.asarray(lc.center, dtype=float))
                b = mod_index.get(id(mc))
                if b is None:
                    b = mod_index[id(mc)] = len(mod_c)
                    mod_c.append(np.asarray(mc.center, dtype=float))
                li.append(a)
                mi.append(b)
            rows = leaf_rows[id(pairs)] = (np.array(li, dtype=np.intp), np.array(mi, dtype=np.intp))
        rows_of[i] = rows
    LC, MC = np.stack(lig_c), np.stack(mod_c)
    n_pairs = np.fromiter((r[0].shape[0] for r in rows_of), dtype=np.intp, count=n)
    X = np.asarray(ligand.atom_positions, dtype=float)
    N = X.shape[0]
    order = np.argsort(-scores, kind="stable")
    K = max(int(params.relax_top_k), 0)
    top: list = []     # (key, idx, R, t, E, rmsd, refined)
    best = None

    def bound():
        if K:
            return top[-1][0] if len(top) >= K else 0.0
        return best[0] if best is not None else 0.0

    start, block = 0, 0
    while start < n:
        size = POSE_SEARCH_CHUNKS[min(block, len(POSE_SEARCH_CHUNKS) - 1)]
        block += 1
        sel = order[start:start + size]
        start += size
        if scores[sel[0]] < bound():
            break
        c = sel.size
        R = np.empty((c, 3, 3)); t = np.empty((c, 3)); rm = np.empty(c)
        sp = n_pairs[sel]
        for k in np.unique(sp):
            where = np.nonzero(sp == k)[0]
            idx = sel[where]
            src = LC[np.stack([rows_of[i][0] for i in idx]), confs[idx][:, None], :]
            tgt = MC[np.stack([rows_of[i][1] for i in idx])]
            R[where], t[where], rm[where] = _pose.superpose_points_batched(src, tgt)
        owner = np.arange(c)
        refined = np.array(["none"] * c, dtype=object)
        if params.rot_scan:
            extraR, extrat, extrarm, extraown = [], [], [], []
            for w_ in np.nonzero(sp <= 2)[0]:
                i = sel[w_]
                lp = LC[rows_of[i][0], confs[i], :]
                mp = MC[rows_of[i][1]]
                Rs, ts, rms = scan_poses(lp, mp, params)
                extraR.append(Rs); extrat.append(ts); extrarm.append(rms); extraown.append(np.full(len(Rs), w_))
            if extraR:
                scan_mask = sp <= 2
                keep = np.nonzero(~scan_mask)[0]
                R = np.concatenate([R[keep]] + extraR); t = np.concatenate([t[keep]] + extrat)
                rm = np.concatenate([rm[keep]] + extrarm); owner = np.concatenate([keep] + extraown)
        coords = X[:, confs[sel[owner]], :].transpose(1, 0, 2)
        posed = np.matmul(coords, R.transpose(0, 2, 1)) + t[:, None, :]
        b_now = bound()
        n_first = N // PRESCREEN
        if b_now > 0 and n_first >= 1:
            # E of a quarter of the atoms is a lower bound of E, so its key an upper bound of the
            # key: a copy whose partial key is already below the bound cannot win (exact pruning).
            E1, _o, _p, _n = energy_of_points(posed[:, :n_first, :], lig_r[:n_first], lig_pol[:n_first], prot, params, rcut,
                                              None if lig_cn is None else lig_cn[:n_first])
            alive = scores[sel[owner]] * clash_factor(E1, params.e_half) >= b_now
            E = np.full(owner.size, np.inf)
            if np.any(alive):
                E[alive], _o, _p, _n = energy_of_points(posed[alive], lig_r, lig_pol, prot, params, rcut, lig_cn)
        else:
            E, _ov, _pt, _near = energy_of_points(posed, lig_r, lig_pol, prot, params, rcut, lig_cn)
        # best copy per candidate (scan): lowest E, first copy on ties
        Ec = np.full(c, np.inf); pick = np.full(c, -1)
        o = np.lexsort((np.arange(owner.size), E, owner))
        first = np.ones(o.size, bool); first[1:] = owner[o][1:] != owner[o][:-1]
        Ec[owner[o][first]] = E[o][first]; pick[owner[o][first]] = o[first]
        keys = scores[sel] * clash_factor(Ec, params.e_half)
        if K:
            for w_ in np.lexsort((sel, -keys)):          # key desc, then candidate index
                key = float(keys[w_])
                if key <= 0:
                    break
                i = int(sel[w_]); q = int(pick[w_])
                if len(top) < K or key > top[-1][0] or (key == top[-1][0] and i < top[-1][1]):
                    top.append((key, i, R[q].copy(), t[q].copy(), float(Ec[w_]), float(rm[q]),
                                "scan" if (params.rot_scan and sp[w_] <= 2) else "none"))
                    top.sort(key=lambda e: (-e[0], e[1]))
                    del top[K:]
                else:
                    break
        else:
            top_key = float(keys.max())
            if top_key > 0:
                ties = np.nonzero(keys == top_key)[0]
                w2 = int(ties[np.argmin(sel[ties])])        # lowest candidate index among equal keys
                i2, q2 = int(sel[w2]), int(pick[w2])
                if best is None or top_key > best[0] or (top_key == best[0] and i2 < best[1]):
                    best = (top_key, i2, R[q2].copy(), t[q2].copy(), float(Ec[w2]), float(rm[q2]),
                            "scan" if (params.rot_scan and sp[w2] <= 2) else "none")
    if K:
        if not top:
            return None, None
        out = []
        for key, i, Rb, tb, Eb, rmb, ref in top:
            x0 = X[:, confs[i], :] @ Rb.T + tb
            fl0 = LC[rows_of[i][0], confs[i], :] @ Rb.T + tb
            fm = MC[rows_of[i][1]]
            E2, dR, dt = relax_pose(x0, fl0, fm, lig_r, lig_pol, prot, params, rcut, lig_cn=lig_cn)
            R2, t2 = dR @ Rb, dR @ tb + dt
            fl2 = LC[rows_of[i][0], confs[i], :] @ R2.T + t2
            rm2 = float(np.sqrt(np.mean(np.sum((fl2 - fm) ** 2, axis=1))))
            out.append((scores[i] * float(clash_factor(E2, params.e_half)), i, R2, t2, E2, rm2,
                        "relax" if E2 < Eb - 1e-9 else ref))
        out.sort(key=lambda e: (-e[0], e[1]))
        best = out[0]
    if best is None:
        return None, None
    key, i, Rb, tb, Eb, rmb, ref = best
    report = _clash_report(prot, ligand, lig_r, lig_pol, lig_cn, rcut, params, int(confs[i]), Rb, tb,
                           float(rmb), int(n_pairs[i]), float(scores[i]), ref)
    return report, (cands[i][0], int(confs[i]))


def _clash_report(prot, ligand, lig_r, lig_pol, lig_cn, rcut, params, conformer_id, R, t,
                  feature_rmsd, n_pairs, score, refined):
    """`pose.BumpReport` of one pose: the clash energy and factor, plus the legacy columns
    (`bumps` = heavy atoms within pose.BUMP_DISTANCE, `min_dist`) so the CSV keeps them."""
    X = np.asarray(ligand.atom_positions[:, conformer_id, :], dtype=float)
    N = X.shape[0]
    x = X @ np.asarray(R, float).T + np.asarray(t, float)
    E1, ov, pt, _nearest = energy_of_points(x[None], lig_r, lig_pol, prot, params, rcut, lig_cn)
    over_atoms = int(np.unique(pt[ov > 0] % N).size) if ov.size else 0
    near = prot.tree.query(x)[0] if prot.tree is not None else np.full(N, np.inf)
    E = float(E1[0])
    return _pose.BumpReport(
        int(np.count_nonzero(near < _pose.BUMP_DISTANCE)), int(N),
        float(near.min()) if N else float("inf"), float(feature_rmsd), int(conformer_id),
        int(n_pairs), float(_pose.BUMP_DISTANCE), float(score),
        energy=E, factor=float(clash_factor(E, params.e_half)), overlap_atoms=over_atoms,
        max_overlap=float(ov.max()) if ov.size else 0.0,
        R=np.asarray(R, float), t=np.asarray(t, float), refined=str(refined))


# --------------------------------------------------------------------------- #
# display refinement: the pose DRAWN on a double click (never the ranking)
# --------------------------------------------------------------------------- #

DISPLAY_MAX_SHIFT = 1.0   # A: no atom of the drawn pose moves further from the ranked pose (3 Dec 2026)


def refine_display_pose(model, ligand, report, chosen, params: ClashParams = ClashParams(),
                        scan: bool = True, relax: bool = True, max_shift: float | None = None):
    """Better-looking pose for the chosen candidate. Returns (R, t, E, how), or None.

    Ported from the study prototype (proto/clash_model.py, 2 Dec 2026): the same scan and
    relaxation steps, with the plugin's names for the covalent helpers and, since 3 Dec 2026,
    the optional `max_shift` cap (the double click uses DISPLAY_MAX_SHIFT, `display_pose_report`).
    scan:  if the pose rests on 1-2 feature pairs, its orientation is not defined by the match;
           take the scanned orientation of lowest E (2 pairs: vectors aligned, spin scanned).
           With the orientation search in the ranking (`rot_scan`) the chosen pose already IS
           that orientation, so this step leaves it where it is.
    relax: rigid-body descent on E within the feature-RMSD trust region (`relax_trust`).
    max_shift: optional hard cap (A) on any atom's move during the relaxation (`relax_pose`).
    The ranking key stays the one of the chosen candidate (report.energy)."""
    if report is None or chosen is None:
        return None
    pairs, conf = chosen
    prot = protein_table(model)
    lig_r, lig_pol = ligand_types(ligand)
    lig_cn = ligand_covalent_mask(ligand) if params.covalent else None
    rcut = max_contact_distance([params], lig_r, prot)
    X = np.asarray(ligand.atom_positions[:, conf, :], dtype=float)
    lp = np.array([np.asarray(lc.center[conf], float) for lc, _mc in pairs]).reshape(-1, 3)
    mp = np.array([np.asarray(mc.center, float) for _lc, mc in pairs]).reshape(-1, 3)
    R, t, E, how = np.asarray(report.R, float), np.asarray(report.t, float), float(report.energy), "none"
    if scan and len(pairs) <= 2:
        Rs, ts, _rm = scan_poses(lp, mp, params)
        posed = np.einsum("mij,nj->mni", Rs, X) + ts[:, None, :]
        Es, _o, _p, _n = energy_of_points(posed, lig_r, lig_pol, prot, params, rcut, lig_cn)
        q = int(np.argmin(Es))
        if Es[q] < E - 1e-9 or len(pairs) == 2:
            R, t, E, how = Rs[q], ts[q], float(Es[q]), "scan"
    if relax:
        x0 = X @ R.T + t
        E2, dR, dt = relax_pose(x0, lp @ R.T + t, mp, lig_r, lig_pol, prot, params, rcut, lig_cn=lig_cn,
                                max_shift=max_shift)
        if E2 < E - 1e-9:
            R, t, E, how = dR @ R, dR @ t + dt, E2, (how + "+relax" if how != "none" else "relax")
    return R, t, E, how


def display_pose_report(model, ligand, report, chosen, params: ClashParams = ClashParams()):
    """The pose to DRAW for a double click (results window, "Refine displayed pose").

    The rigid relaxation of `refine_display_pose` applied to the chosen candidate, with no
    atom moving more than DISPLAY_MAX_SHIFT from the ranked pose and no new orientation (with
    the default orientation search the chosen pose already is the best orientation; without
    it the drawn pose keeps the ranked one). Returned as a `pose.BumpReport` of its own --
    clash energy and factor, bumps, min_dist and feature RMSD of the drawn pose -- plus how
    far its heavy atoms moved. The ranking, the pose choice and the CSV never see it.
    Returns (BumpReport, info) with info = {"how", "atom_rmsd", "max_shift"} (A), or (None, None)."""
    out = refine_display_pose(model, ligand, report, chosen, params, scan=False, relax=True,
                              max_shift=DISPLAY_MAX_SHIFT)
    if out is None:
        return None, None
    R, t, _E, how = out
    pairs, conf = chosen
    prot = protein_table(model)
    lig_r, lig_pol = ligand_types(ligand)
    lig_cn = ligand_covalent_mask(ligand) if params.covalent else None
    rcut = max_contact_distance([params], lig_r, prot)
    lp = np.array([np.asarray(lc.center[conf], float) for lc, _mc in pairs]).reshape(-1, 3)
    mp = np.array([np.asarray(mc.center, float) for _lc, mc in pairs]).reshape(-1, 3)
    frmsd = float(np.sqrt(np.mean(np.sum((lp @ R.T + t - mp) ** 2, axis=1))))
    X = np.asarray(ligand.atom_positions[:, conf, :], dtype=float)
    d = np.linalg.norm((X @ R.T + t) - (X @ np.asarray(report.R, float).T + np.asarray(report.t, float)), axis=1)
    rep = _clash_report(prot, ligand, lig_r, lig_pol, lig_cn, rcut, params, int(conf), R, t, frmsd,
                        len(pairs), float(report.score), how)
    return rep, {"how": how, "atom_rmsd": float(np.sqrt(np.mean(d ** 2))) if d.size else 0.0,
                 "max_shift": float(d.max()) if d.size else 0.0}


def clash_report_for_match(model, ligand, match, params: ClashParams = ClashParams()):
    """The clash report of the best-match pose (no pose search; command line only).

    `match` is `(pairs, conformer_id)` as `GraphMatcher.run_detail_match` returns it, or None.
    The pose is the plain superposition of `pose.bump_report`; no scan, no relaxation.
    """
    if match is None:
        return None
    pairs, conformer_id = match
    if not pairs:
        return None
    ligand_points, model_points = _pose.match_points(pairs, conformer_id)
    R, t, rmsd = _pose.superpose_points(ligand_points, model_points)
    prot = protein_table(model)
    lig_r, lig_pol = ligand_types(ligand)
    lig_cn = ligand_covalent_mask(ligand) if params.covalent else None
    rcut = max_contact_distance([params], lig_r, prot)
    return _clash_report(prot, ligand, lig_r, lig_pol, lig_cn, rcut, params, int(conformer_id), R, t,
                         float(rmsd), len(pairs), float("nan"), "none")

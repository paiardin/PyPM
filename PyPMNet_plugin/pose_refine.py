"""Flexible refinement of the pose shown for a screened molecule. [PLUGIN]

The ranking of the library never uses this module. It works on one molecule at a time, when its
pose is drawn or exported:

1. `candidate_poses`: the assignments of the graph matching (every ligand conformer, every
   feature pairing) are placed in the site exactly as in the ranking (`clash_model`), ordered by
   the ranking key score x 0.5 ** (E / E_half), and thinned so that no two kept poses are within
   1 A RMSD of each other. The pharmacophore therefore decides where the molecule may sit.
2. `refine_poses`: each kept pose is relaxed over its rigid-body position and its rotatable
   bonds (BFGS, analytic gradient) on a contact energy, plus the internal overlap of the ligand
   and a restraint on how far each torsion moves from the library conformer.
3. The refined pose of lowest energy is the one drawn.

Contact energy: the five intermolecular terms of Trott and Olson (2010) with their published
weights, on heavy atoms, protein ATOM records only (waters, ions and cofactors are ignored, as in
the rest of the plugin). It is used here to compare poses of the SAME molecule, not to compare
molecules. Settings chosen on complexes of the Astex Diverse Set that are not in the validation
panel of the paper.

numpy only; the arithmetic is batched over the poses.
"""
from __future__ import annotations

import numpy as np

# settings (development set: Astex Diverse Set, see the paper)
N_CANDIDATES = 150        # distinct starting poses
MAX_RANKED = 20000        # assignments posed before thinning
DISTINCT_RMSD = 1.0       # A
TORSION_K = 0.5           # kcal/mol per rad^2 from the library conformer
INTERNAL_K = 1.0          # kcal/mol per A^2 of internal overlap
MAX_ITER = 60

W_GAUSS1, W_GAUSS2, W_REPULSION, W_HYDROPHOBIC, W_HBOND = -0.035579, -0.005156, 0.840245, -0.035069, -0.587439
CUTOFF = 8.0
XS_RADIUS = {6: 1.9, 7: 1.8, 8: 1.7, 16: 2.0, 15: 2.1, 9: 1.5, 17: 1.8, 35: 2.0, 53: 2.2}
_ACCEPTOR = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2"), "ASN": ("OD1",), "GLN": ("OE1",), "SER": ("OG",),
             "THR": ("OG1",), "TYR": ("OH",), "HIS": ("ND1", "NE2")}
_DONOR = {"ARG": ("NE", "NH1", "NH2"), "LYS": ("NZ",), "ASN": ("ND2",), "GLN": ("NE2",), "SER": ("OG",),
          "THR": ("OG1",), "TYR": ("OH",), "TRP": ("NE1",), "HIS": ("ND1", "NE2"), "CYS": ("SG",)}
# side-chain carbons bonded to N or O: not hydrophobic
_POLAR_C = {"SER": ("CB",), "THR": ("CB",), "ASN": ("CG",), "GLN": ("CD",), "ASP": ("CG",), "GLU": ("CD",),
            "ARG": ("CD", "CZ"), "LYS": ("CE",), "TYR": ("CZ",), "HIS": ("CG", "CD2", "CE1"),
            "TRP": ("CD1", "CE2"), "PRO": ("CD",)}
_CACHE_ATTR = "_pypm_contact_types"


# --------------------------------------------------------------------------- typing
class ProteinContacts:
    """Heavy atoms of the ATOM records with radius, hydrophobic, donor and acceptor flags."""

    def __init__(self, pdbblock):
        xyz, rad, hyd, don, acc = [], [], [], [], []
        for line in (pdbblock or "").splitlines():
            if not line.startswith("ATOM"):
                continue
            el, name, res = line[76:78].strip().upper(), line[12:16].strip().upper(), line[17:20].strip().upper()
            if not el:
                el = name.lstrip("0123456789")[:1]
            if el in ("H", "D"):
                continue
            try:
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                continue
            z = {"C": 6, "N": 7, "O": 8, "S": 16, "P": 15}.get(el, 6)
            rad.append(XS_RADIUS[z])
            don.append(name in _DONOR.get(res, ()) or (name == "N" and res != "PRO"))
            acc.append(name in ("O", "OXT") or name in _ACCEPTOR.get(res, ()))
            hyd.append(el == "C" and name not in ("C", "CA") and name not in _POLAR_C.get(res, ()))
        self.xyz = np.array(xyz, float).reshape(-1, 3)
        self.rad, self.hyd = np.array(rad, float), np.array(hyd, bool)
        self.don, self.acc = np.array(don, bool), np.array(acc, bool)


def protein_contacts(model):
    t = getattr(model, _CACHE_ATTR, None)
    if t is None:
        t = ProteinContacts(getattr(model, "pdbblock", None))
        try:
            setattr(model, _CACHE_ATTR, t)
        except Exception:
            pass
    return t


class LigandTopology:
    """Contact types, rotatable bonds and non-bonded pairs of one ligand (heavy atoms)."""

    def __init__(self, ligand):
        from openbabel import openbabel as ob
        import clash_model as cm

        mol, atoms = ligand.obmol, list(ligand.obatoms)
        n = self.n = len(atoms)
        rad, hyd, don, acc = [], [], [], []
        for a in atoms:
            z = a.GetAtomicNum()
            hetero = any(b.GetAtomicNum() not in (1, 6) for b in ob.OBAtomAtomIter(a))
            rad.append(XS_RADIUS.get(z, 1.9))
            hyd.append((z == 6 and not hetero) or z in (9, 17, 35, 53))
            don.append(z in (7, 8) and (a.GetImplicitHCount() + a.ExplicitHydrogenCount()) > 0)
            acc.append(z in (7, 8) and bool(a.IsHbondAcceptor()))
        self.rad, self.hyd = np.array(rad, float), np.array(hyd, bool)
        self.don, self.acc = np.array(don, bool), np.array(acc, bool)
        adj = [[] for _ in range(n)]
        rot = []
        for b in ob.OBMolBondIter(mol):
            i, j = b.GetBeginAtomIdx() - 1, b.GetEndAtomIdx() - 1
            adj[i].append(j)
            adj[j].append(i)
            if not b.IsInRing() and b.GetBondOrder() == 1 and not b.IsAmide():
                rot.append((i, j))

        def side(i, j):
            seen, stack = {i, j}, [j]
            while stack:
                for k in adj[stack.pop()]:
                    if k not in seen:
                        seen.add(k)
                        stack.append(k)
            seen.discard(i)
            return seen

        self.torsions = []
        for i, j in rot:
            if len(adj[i]) < 2 or len(adj[j]) < 2:
                continue
            s = side(i, j)
            if len(s) > n / 2:
                i, j = j, i
                s = side(i, j)
            self.torsions.append((i, j, np.array(sorted(s - {j}), dtype=np.intp)))
        self.torsions.sort(key=lambda t: -(len(t[2]) + 1))
        # pairs at least four bonds apart
        far = np.ones((n, n), bool)
        for a in range(n):
            front, seen = {a}, {a}
            for _ in range(3):
                front = {w for u in front for w in adj[u]} - seen
                seen |= front
            far[a, list(seen)] = False
        i, j = np.nonzero(np.triu(far, 1))
        lr, pol = cm.ligand_types(ligand)
        d0 = cm.RADIUS_SCALE * (lr[i] + lr[j])
        both = pol[i] & pol[j]
        self.pair_i, self.pair_j = i, j
        self.pair_d0 = np.where(both, np.minimum(d0, cm.HBOND_DISTANCE), d0)


# --------------------------------------------------------------------------- energy
def _rotate(x, origin, axis, angle):
    """x (M, K, 3) about per-pose axes (M, 3) through per-pose origins (M, 3)."""
    p = x - origin[:, None]
    c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    u = axis[:, None]
    return origin[:, None] + p * c + np.cross(np.broadcast_to(u, p.shape), p) * s + u * (p * u).sum(-1, keepdims=True) * (1 - c)


def _move(top, x, v):
    """Apply (M, 6 + T) steps: torsions about the current bonds, then rotation about the centroid, then shift."""
    x = x.copy()
    for k, (i, j, idx) in enumerate(top.torsions):
        if idx.size == 0:
            continue
        u = x[:, j] - x[:, i]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        x[:, idx] = _rotate(x[:, idx], x[:, j], u, v[:, 6 + k])
    w = v[:, 3:6]
    th = np.linalg.norm(w, axis=1)
    axis = np.where(th[:, None] > 1e-12, w / np.maximum(th, 1e-12)[:, None], np.array([1.0, 0, 0]))
    return _rotate(x, x.mean(1), axis, th) + v[:, None, :3]


class _Field:
    """Contact energy of M poses of one ligand; neighbour list with a skin, rebuilt when a pose drifts."""
    SKIN = 1.5

    def __init__(self, prot, top):
        self.prot, self.top = prot, top

    def lists(self, x):
        from scipy.spatial import cKDTree
        if not hasattr(self.prot, "tree"):
            self.prot.tree = cKDTree(self.prot.xyz)
        m, n, _ = x.shape
        nb = self.prot.tree.query_ball_point(x.reshape(-1, 3), CUTOFF + self.SKIN)
        cnt = np.fromiter((len(q) for q in nb), dtype=np.intp, count=m * n)
        self.a = np.concatenate([np.asarray(q, dtype=np.intp) for q in nb]) if cnt.sum() else np.zeros(0, np.intp)
        self.i = np.repeat(np.arange(m * n), cnt)
        li = self.i % n
        p, t = self.prot, self.top
        self.sum_r = t.rad[li] + p.rad[self.a]
        self.hyd = t.hyd[li] & p.hyd[self.a]
        self.hb = (t.don[li] & p.acc[self.a]) | (t.acc[li] & p.don[self.a])
        self.pose = self.i // n
        self.pa = p.xyz[self.a]
        self.ref = x.copy()

    def subset(self, keep):
        """Keep the pair lists of the listed poses, renumbered in that order."""
        n = self.top.n
        new = np.full(self.ref.shape[0], -1)
        new[keep] = np.arange(len(keep))
        s = new[self.pose] >= 0
        out = _Field(self.prot, self.top)
        out.pose = new[self.pose[s]]
        out.i = out.pose * n + self.i[s] % n
        for k in ("a", "sum_r", "hyd", "hb", "pa"):
            setattr(out, k, getattr(self, k)[s])
        out.ref = self.ref[keep]
        return out

    def __call__(self, x, grad=True):
        m, n, _ = x.shape
        if np.sqrt(((x - self.ref) ** 2).sum(-1).max()) > self.SKIN:
            self.lists(x)
        dv = x.reshape(-1, 3)[self.i] - self.pa
        d2 = np.einsum("ij,ij->i", dv, dv)
        q = np.flatnonzero(d2 <= CUTOFF * CUTOFF)
        dv, d = dv[q], np.sqrt(d2[q]) + 1e-9
        s = d - self.sum_r[q]
        g1 = W_GAUSS1 * np.exp(-4.0 * s * s)
        g2 = W_GAUSS2 * np.exp(-((s - 3.0) ** 2) / 4.0)
        neg = np.minimum(s, 0.0)
        e = g1 + g2 + W_REPULSION * neg * neg
        f = -8.0 * s * g1 - (s - 3.0) / 2.0 * g2 + 2.0 * W_REPULSION * neg
        hy = self.hyd[q]
        e += hy * W_HYDROPHOBIC * np.clip(1.5 - s, 0.0, 1.0)
        f -= (hy & (s > 0.5) & (s < 1.5)) * W_HYDROPHOBIC
        hb = self.hb[q]
        e += hb * W_HBOND * np.clip(-s / 0.7, 0.0, 1.0)
        f -= (hb & (s > -0.7) & (s < 0.0)) * (W_HBOND / 0.7)
        E = np.bincount(self.pose[q], weights=e, minlength=m)
        if not grad:
            return E, None
        fv = (f / d)[:, None] * dv
        g = np.stack([np.bincount(self.i[q], weights=fv[:, k], minlength=m * n) for k in range(3)], 1)
        return E, g.reshape(m, n, 3)


def _internal(top, x, grad=True):
    v = x[:, top.pair_i] - x[:, top.pair_j]
    d = np.sqrt((v * v).sum(-1)) + 1e-9
    o = np.maximum(top.pair_d0 - d, 0.0)
    E = (o * o).sum(1)
    if not grad:
        return E, None
    g = np.zeros_like(x)
    m, k = np.nonzero(o > 0)
    if m.size:
        f = (-2.0 * o[m, k] / d[m, k])[:, None] * v[m, k]
        np.add.at(g, (m, top.pair_i[k]), f)
        np.add.at(g, (m, top.pair_j[k]), -f)
    return E, g


def _total(top, field, x, tau, torsion_k, internal_k, grad=True):
    C, g = field(x, grad)
    I, gi = _internal(top, x, grad)
    G = C + internal_k * I + torsion_k * (tau * tau).sum(1)
    if not grad:
        return G, None
    g = g + internal_k * gi
    r = x - x.mean(1, keepdims=True)
    out = np.empty((x.shape[0], 6 + len(top.torsions)))
    out[:, :3] = g.sum(1)
    out[:, 3:6] = np.cross(r, g).sum(1)
    for k, (i, j, idx) in enumerate(top.torsions):
        u = x[:, j] - x[:, i]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        T = np.cross(x[:, idx] - x[:, j][:, None], g[:, idx]).sum(1) if idx.size else 0.0
        out[:, 6 + k] = (T * u).sum(1) if idx.size else 0.0
    out[:, 6:] += 2.0 * torsion_k * tau
    return G, out


def refine_poses(model, ligand, poses, max_iter=MAX_ITER, torsion_k=TORSION_K, internal_k=INTERNAL_K, top=None):
    """(M, N, 3) poses -> refined coordinates, total energy, contact energy, internal overlap, torsions (M, T)."""
    prot = protein_contacts(model)
    top = top or LigandTopology(ligand)
    x = np.array(poses, dtype=float)
    m, D = x.shape[0], 6 + len(top.torsions)
    tau = np.zeros((m, D - 6))
    if prot.xyz.shape[0] == 0 or m == 0:
        return x, np.zeros(m), np.zeros(m), np.zeros(m), tau
    field = _Field(prot, top)
    field.lists(x)
    f, g = _total(top, field, x, tau, torsion_k, internal_k)
    H = np.broadcast_to(np.eye(D), (m, D, D)).copy()
    live = np.arange(m)
    sub = field
    for _ in range(max_iter):
        if live.size == 0:
            break
        gl = g[live]
        d = -np.einsum("mij,mj->mi", H[live], gl)
        gd = (d * gl).sum(1)
        bad = gd >= 0
        if bad.any():
            H[live[bad]] = np.eye(D)
            d[bad] = -gl[bad]
            gd = (d * gl).sum(1)
        big = np.abs(d).max(1)
        step = np.where(big > 0.3, 0.3 / np.maximum(big, 1e-12), 1.0)
        xn, tn, fn = x[live].copy(), tau[live].copy(), f[live].copy()
        todo = big > 1e-9
        done = np.zeros(live.size, bool)
        for _l in range(12):
            w = np.flatnonzero(todo)
            if w.size == 0:
                break
            v = step[w, None] * d[w]
            xt = _move(top, x[live[w]], v)
            tt = tau[live[w]] + v[:, 6:]
            ft, _g = _total(top, sub.subset(w) if w.size < live.size else sub, xt, tt, torsion_k, internal_k, grad=False)
            ok = ft <= f[live[w]] + 1e-4 * step[w] * gd[w]
            a = w[ok]
            xn[a], tn[a], fn[a] = xt[ok], tt[ok], ft[ok]
            done[a] = True
            todo[a] = False
            step[w[~ok]] *= 0.5
        a = np.flatnonzero(done)
        if a.size == 0:
            break
        if a.size < live.size:
            sub = sub.subset(a)
            live, d, xn, tn, fn, step = live[a], d[a], xn[a], tn[a], fn[a], step[a]
        _f, gn = _total(top, sub, xn, tn, torsion_k, internal_k)
        s = step[:, None] * d
        y = gn - g[live]
        sy = (s * y).sum(1)
        drop = f[live] - fn
        x[live], tau[live], f[live], g[live] = xn, tn, fn, gn
        u = np.flatnonzero(sy > 1e-10)
        if u.size:
            h, su, yu, r = H[live[u]], s[u], y[u], 1.0 / sy[u]
            Hy = np.einsum("mij,mj->mi", h, yu)
            yHy = (yu * Hy).sum(1)
            h += ((1.0 + yHy * r) * r)[:, None, None] * su[:, :, None] * su[:, None, :]
            h -= r[:, None, None] * (Hy[:, :, None] * su[:, None, :] + su[:, :, None] * Hy[:, None, :])
            H[live[u]] = h
        keep = np.flatnonzero(drop >= 1e-4)
        if keep.size < live.size:
            sub = sub.subset(keep) if keep.size else sub
            live = live[keep]
    field.lists(x)
    C, _g = field(x, False)
    I, _g = _internal(top, x, False)
    return x, C + internal_k * I + torsion_k * (tau * tau).sum(1), C, I, tau


# --------------------------------------------------------------------------- candidate poses
N_BEST = 10            # poses relaxed again, to convergence
FIRST_ITER = 20        # iterations for every candidate
DEGENERATE_GAP = 0.1   # A^2; matched centres nearly on a line leave the spin about it undefined
_BLOCK = 2048


def _spins(axes, count):
    """Rotations by 0, 1/count, 2/count ... of a turn about each axis (B, 3) -> (B, count, 3, 3)."""
    u = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    K = np.zeros((len(u), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -u[:, 2], u[:, 1], u[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -u[:, 0], -u[:, 1], u[:, 0]
    a = 2 * np.pi * np.arange(count) / count
    return (np.eye(3) + np.sin(a)[None, :, None, None] * K[:, None]
            + (1 - np.cos(a))[None, :, None, None] * np.matmul(K, K)[:, None])


def _place(src, tgt, params):
    """Moves laying ligand centres (B, K, 3) on model centres: rotations, shifts and the owner of each.

    One orientation per assignment where the centres define it; a scan of the spin about the axis when they
    lie on a line (two centres, or more of them nearly collinear), 64 orientations when they coincide."""
    import clash_model as cm

    B, K, _ = src.shape
    cs, ct = src.mean(1), tgt.mean(1)
    base = np.broadcast_to(np.eye(3), (B, 3, 3)).copy()
    axis = np.zeros((B, 3))
    kind = np.zeros(B, int)                          # 0 defined, 1 any orientation, 2 spin about `axis`
    if K == 1:
        kind[:] = 1
    elif K == 2:
        vl, vm = src[:, 1] - src[:, 0], tgt[:, 1] - tgt[:, 0]
        ok = (np.linalg.norm(vl, axis=1) > 1e-3) & (np.linalg.norm(vm, axis=1) > 1e-3)
        kind[:] = np.where(ok, 2, 1)
        for q in np.flatnonzero(ok):
            base[q] = cm._align_vectors(vl[q], vm[q])
        axis = vm
    else:
        H = np.matmul((src - cs[:, None]).transpose(0, 2, 1), tgt - ct[:, None])
        U, S, Vt = np.linalg.svd(H)
        R = np.matmul(Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))
        sign = np.where(np.linalg.det(R) < 0, -1.0, 1.0)
        Vt = Vt * np.stack([np.ones(B), np.ones(B), sign], 1)[:, :, None]
        base = np.matmul(Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))
        loose = 2.0 * (S[:, 1] + sign * S[:, 2]) < DEGENERATE_GAP
        if loose.any():
            i, j = np.triu_indices(K, 1)
            v = tgt[:, j] - tgt[:, i]
            d2 = (v * v).sum(-1)
            k = d2.argmax(1)
            axis = v[np.arange(B), k]
            kind[loose] = np.where(d2[np.arange(B), k][loose] > 1e-6, 2, 1)
    Rs, own = [], []
    q = np.flatnonzero(kind == 0)
    if q.size:
        Rs.append(base[q])
        own.append(q)
    q = np.flatnonzero(kind == 2)
    if q.size:
        n = params.scan_2pair
        Rs.append(np.matmul(_spins(axis[q], n), base[q][:, None]).reshape(-1, 3, 3))
        own.append(np.repeat(q, n))
    q = np.flatnonzero(kind == 1)
    if q.size:
        Q = cm.rotation_set(params.scan_1pair)
        Rs.append(np.tile(Q, (q.size, 1, 1)))
        own.append(np.repeat(q, len(Q)))
    Rs, own = np.concatenate(Rs), np.concatenate(own)
    return Rs, ct[own] - np.einsum("mij,mj->mi", Rs, cs[own]), own


def candidate_poses(model, ligand, candidates, params, n_keep=N_CANDIDATES, max_ranked=MAX_RANKED, distinct=DISTINCT_RMSD):
    """The `max_ranked` assignments of highest ranking key, thinned to `n_keep` poses more than `distinct` A apart.

    `candidates` is the list of `GraphMatcher.run_detail_candidates`: (pairs, conformer, score).
    Returns (poses (M, N, 3), keys (M,), indices into `candidates` (M,))."""
    import clash_model as cm

    cands = [(p, c, float(s), k) for k, (p, c, s) in enumerate(candidates) if p and s > 0]
    n = int(ligand.atom_positions.shape[0])
    if not cands:
        return np.zeros((0, n, 3)), np.zeros(0), np.zeros(0, np.intp)
    prot = cm.protein_table(model)
    lig_r, lig_pol = cm.ligand_types(ligand)
    rcut = cm.max_contact_distance([params], lig_r, prot)
    X = np.asarray(ligand.atom_positions, dtype=float)
    centre = {}

    def c_of(obj):
        a = centre.get(id(obj))
        if a is None:
            a = centre[id(obj)] = np.asarray(obj.center, dtype=float)
        return a

    score = np.array([c[2] for c in cands])
    order = np.argsort(-score, kind="stable")
    keys, idx, poses = np.zeros(0), np.zeros(0, np.intp), np.zeros((0, n, 3))
    for start in range(0, order.size, _BLOCK):
        sel = order[start:start + _BLOCK]
        if keys.size >= max_ranked and score[sel[0]] <= keys[-1]:
            break                                   # the key never exceeds the score
        moved, owner = [], []
        size = np.array([len(cands[q][0]) for q in sel])
        conf = np.array([cands[q][1] for q in sel], np.intp)
        for k in np.unique(size):
            w = np.flatnonzero(size == k)
            src = np.array([[c_of(lc)[cands[q][1]] for lc, _m in cands[q][0]] for q in sel[w]])
            tgt = np.array([[c_of(mc) for _l, mc in cands[q][0]] for q in sel[w]])
            Rs, ts, own = _place(src, tgt, params)
            moved.append(np.matmul(X[:, conf[w[own]]].transpose(1, 0, 2), Rs.transpose(0, 2, 1)) + ts[:, None])
            owner.append(w[own])
        moved, owner = np.concatenate(moved), np.concatenate(owner)
        floor = keys[-1] if keys.size >= max_ranked else 0.0
        E = np.full(len(moved), np.inf)
        part = max(n // 4, 1)                       # the overlap of some atoms is a lower bound of the total
        for a in range(0, len(moved), 1024):
            m = moved[a:a + 1024]
            alive = np.ones(len(m), bool)
            if floor > 0 and n > part:
                e1 = cm.energy_of_points(m[:, :part], lig_r[:part], lig_pol[:part], prot, params, rcut)[0]
                alive = score[sel[owner[a:a + 1024]]] * cm.clash_factor(e1, params.e_half) >= floor
            if alive.any():
                E[a:a + 1024][alive] = cm.energy_of_points(m[alive], lig_r, lig_pol, prot, params, rcut)[0]
        o = np.lexsort((np.arange(owner.size), E, owner))
        first = np.ones(o.size, bool)
        first[1:] = owner[o][1:] != owner[o][:-1]
        o = o[first]                                # best orientation of each assignment
        k = score[sel[owner[o]]] * cm.clash_factor(E[o], params.e_half)
        keys = np.concatenate([keys, k])
        idx = np.concatenate([idx, np.array([cands[q][3] for q in sel[owner[o]]], np.intp)])
        poses = np.concatenate([poses, moved[o]])
        r = np.argsort(-keys, kind="stable")[:max_ranked]
        keys, idx, poses = keys[r], idx[r], poses[r]
    alive = np.flatnonzero(keys > 0)
    kept = []
    while alive.size and len(kept) < n_keep:
        a = alive[0]
        kept.append(a)
        far = ((poses[alive] - poses[a]) ** 2).sum(-1).mean(1) > distinct ** 2
        far[0] = False
        alive = alive[far]
    return poses[kept], keys[kept], idx[kept]


def best_refined_pose(model, ligand, candidates, params):
    """The pose to draw: dict with `coords` (N, 3), `energy`, `contact`, `strain`, `candidate`, `rmsd_moved`; None without a match."""
    X, _keys, idx = candidate_poses(model, ligand, candidates, params)
    if X.shape[0] == 0 or protein_contacts(model).xyz.shape[0] == 0:
        return None
    top = LigandTopology(ligand)
    Y, G, *_rest = refine_poses(model, ligand, X, max_iter=FIRST_ITER, top=top)
    o = np.argsort(G, kind="stable")[:N_BEST]
    Z, G2, C2, I2, _tau = refine_poses(model, ligand, Y[o], max_iter=MAX_ITER, top=top)
    b = int(np.argmin(G2))
    k = int(idx[o[b]])
    return {"coords": Z[b], "energy": float(G2[b]), "contact": float(C2[b]), "strain": float(G2[b] - C2[b]),
            "candidate": k, "n_candidates": int(X.shape[0]),
            "rmsd_moved": float(np.sqrt(((Z[b] - X[o[b]]) ** 2).sum(1).mean()))}


def feature_points(ligand, pairs, coords):
    """Centres of the matched ligand features in the refined pose (mean over the nodes, as `LigandNodeCluster.center`)."""
    out = []
    for lc, _mc in pairs:
        pts = []
        for node in lc.nodes:
            c = node.center_indices
            pts.append(coords[c] if isinstance(c, (int, np.integer)) else coords[list(c)].mean(0))
        out.append(np.mean(pts, axis=0))
    return np.array(out)


def full_atom_coords(ligand_path, conformer_id, coords):
    """Coordinates of every atom of the SDF record (hydrogens too), in file order, for a refined heavy-atom pose.

    Heavy atoms take `coords`; each hydrogen follows the rigid frame of its parent atom and the parent's
    neighbours. None when the file is not an SDF whose heavy atoms match the pose."""
    import itertools as it

    from rdkit import Chem

    if not str(ligand_path).lower().endswith(".sdf"):
        return None
    mol = next(it.islice(Chem.SDMolSupplier(str(ligand_path), removeHs=False, sanitize=False), int(conformer_id), None), None)
    if mol is None:
        return None
    x = mol.GetConformer().GetPositions()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if len(heavy) != len(coords):
        return None
    new = x.copy()
    new[heavy] = coords
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 1 or a.GetDegree() == 0:
            continue
        p = a.GetNeighbors()[0]
        near = [b for b in p.GetNeighbors() if b.GetAtomicNum() > 1]
        frame = [p.GetIdx()] + [b.GetIdx() for b in near]
        if len(near) == 1:
            frame += [b.GetIdx() for b in near[0].GetNeighbors() if b.GetAtomicNum() > 1 and b.GetIdx() != p.GetIdx()]
        s, t = x[frame], new[frame]
        U, _S, Vt = np.linalg.svd((s - s.mean(0)).T @ (t - t.mean(0)))
        d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        new[a.GetIdx()] = R @ (x[a.GetIdx()] - x[p.GetIdx()]) + new[p.GetIdx()]
    return new

#!/usr/bin/env python3
"""500 ETKDGv3 conformers per molecule -> MMFF94s (distance-dependent dielectric 4r)
minimisation -> 100 diverse, low-energy conformers.

Selection (coarse-to-fine sphere exclusion): thresholds t decrease geometrically from the
largest pairwise RMSD in 10 % steps; at each level the conformers inside the energy window
are walked in order of increasing energy and one is accepted when its heavy-atom RMSD
(optimal superposition, graph symmetry taken into account) to every conformer accepted so
far is >= t. The walk stops at 100. Every distinct region is represented by its
lowest-energy conformer before a finer split is made; exact duplicates are used only when
fewer than 100 distinct conformers exist (rigid molecules).
Energy window: 10 kcal/mol above the minimum, widened when needed so that it reaches at
least 5 kcal/mol beyond the 100th-lowest conformer.

usage: python confgen100.py SRC_MOLECULES_DIR OUT_DIR [--workers 22] [--only NAME.sdf ...]
Restartable: molecules whose output already exists are skipped.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time, glob, argparse, shutil, traceback
import multiprocessing as mp
import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from rdkit.ForceField import rdForceField  # noqa: F401  registers the force-field classes
RDLogger.DisableLog("rdApp.*")

N_GEN = 500
N_KEEP = 100
SEED = 0xF00D
BATCH = 50                  # embedding batches (seed SEED + batch index)
BATCH_LARGE = 10            # batch size for large molecules (finer deadline control)
LARGE_HEAVY = 70            # heavy atoms from which a molecule counts as large
E_WINDOW = 10.0             # kcal/mol
E_MARGIN = 5.0              # kcal/mol beyond the N_KEEP-th lowest conformer
MAX_PERM = 64               # symmetry permutations used in the RMSD
MAX_ENUM = 4096
DIEL = 4.0
MMFF_VARIANT = "MMFF94s"
MAX_ITERS = 1000
OPT_ROUNDS = 4
MOL_DEADLINE = 3600.0       # s: stop embedding/minimising a molecule after this
HARD_TIMEOUT = 4500.0       # s: kill the worker (last resort, e.g. ETKDG never returns)
# --rescue (for molecules on which ETKDG never returns, e-Drug3D: ivermectin, rifampin):
# at most RESCUE_MAX_ITERS attempts per conformer, RESCUE_THREADS embedding threads, and
# after a batch that comes back EMPTY the final chirality check is switched off; the
# template-stereo filter below still discards any conformer with the wrong stereo.
RESCUE = False
RESCUE_MAX_ITERS = 50
RESCUE_THREADS = 10
DROP_TAGS = {"_pypmnet_record", "PYPMNET_SOURCE"}


# ----------------------------------------------------------------------------- chemistry
def stereo_smiles(mol, conf_id=-1):
    m = Chem.Mol(mol, False, conf_id) if conf_id >= 0 else Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(m)
    return Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=True)


def ff_factory(mol_h, log):
    """MMFF94s with a distance-dependent dielectric (eps = 4r); UFF (vacuum) when MMFF has
    no parameters; None when neither applies."""
    props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol_h, mmffVariant=MMFF_VARIANT)
    if props is not None:
        props.SetMMFFDielectricModel(True)
        props.SetMMFFDielectricConstant(DIEL)
        log["forcefield"] = f"{MMFF_VARIANT} eps={DIEL:g}r"
        return lambda cid: rdForceFieldHelpers.MMFFGetMoleculeForceField(
            mol_h, props, confId=cid, ignoreInterfragInteractions=False)
    if rdForceFieldHelpers.UFFHasAllMoleculeParams(mol_h):
        log["forcefield"] = "UFF (no MMFF parameters)"
        return lambda cid: rdForceFieldHelpers.UFFGetMoleculeForceField(
            mol_h, confId=cid, ignoreInterfragInteractions=False)
    log["forcefield"] = "none (no MMFF/UFF parameters): ETKDG geometries, no energies"
    return None


def generate(mol_h, log, t_start, large):
    """Embed N_GEN conformers in seeded batches (seed SEED + batch index) and minimise each
    batch right away, so a molecule that runs into the deadline still ends with every
    conformer it has, all minimised. Returns {conformer id: energy}."""
    ffm = ff_factory(mol_h, log)
    batch = BATCH_LARGE if large else BATCH
    deadline = t_start + MOL_DEADLINE
    energies = {}
    not_conv = 0
    b = 0
    zero_batches = 0
    rand = large
    enforce = True
    t_emb = t_min = 0.0
    while mol_h.GetNumConformers() < N_GEN and b < 4 * (N_GEN // batch) + 8:
        if time.perf_counter() > deadline:
            log["deadline_hit"] = True
            break
        p = rdDistGeom.ETKDGv3()
        p.randomSeed = SEED + b
        p.numThreads = RESCUE_THREADS if RESCUE else 1
        p.clearConfs = False
        p.useRandomCoords = rand
        if RESCUE:
            p.maxIterations = RESCUE_MAX_ITERS
            p.enforceChirality = enforce
        want = min(batch, N_GEN - mol_h.GetNumConformers())
        t0 = time.perf_counter()
        ids = list(rdDistGeom.EmbedMultipleConfs(mol_h, numConfs=want, params=p))
        t_emb += time.perf_counter() - t0
        b += 1
        if len(ids) < want and not rand:
            rand = True                      # random-coordinate starts for the rest
            log["embed_random_coords_from_batch"] = b
        if RESCUE and not ids and enforce:
            enforce = False
            log["embed_enforceChirality_off_from_batch"] = b
        zero_batches = zero_batches + 1 if not ids else 0
        if zero_batches >= 3:
            break
        t0 = time.perf_counter()
        for cid in ids:
            if time.perf_counter() > deadline:
                mol_h.RemoveConformer(cid)   # never minimised: dropped
                log["dropped_unminimised"] = log.get("dropped_unminimised", 0) + 1
                continue
            if ffm is None:
                energies[cid] = 0.0
                continue
            try:
                ff = ffm(cid)
                rc = 1
                for _ in range(OPT_ROUNDS):
                    rc = ff.Minimize(maxIts=MAX_ITERS)
                    if rc == 0:
                        break
                not_conv += int(rc != 0)
                energies[cid] = float(ff.CalcEnergy())
            except Exception:
                mol_h.RemoveConformer(cid)
                log["minimise_errors"] = log.get("minimise_errors", 0) + 1
        t_min += time.perf_counter() - t0
    log["embed_batches"] = b
    log["embed_s"] = round(t_emb, 1)
    log["minimise_s"] = round(t_min, 1)
    log["not_converged"] = not_conv
    return energies


def heavy_graph(mol_h, atoms):
    """Element-only heavy-atom graph for symmetry matching; terminal conjugated groups
    (carboxyl/nitro O, amidine/guanidine N, ...) are symmetrised by making their bonds
    single. Ring/aromatic bond types are kept, so a phenyl never maps onto a cyclohexyl."""
    pos = {a: k for k, a in enumerate(atoms)}
    heavy_deg = {a.GetIdx(): sum(1 for x in a.GetNeighbors() if x.GetAtomicNum() > 1)
                 for a in mol_h.GetAtoms()}
    sym = set()
    for at in mol_h.GetAtoms():
        if at.GetAtomicNum() <= 1:
            continue
        groups = {}
        for b in at.GetBonds():
            nb = b.GetOtherAtom(at)
            if nb.GetAtomicNum() > 1 and heavy_deg[nb.GetIdx()] == 1 and \
                    b.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
                groups.setdefault(nb.GetAtomicNum(), []).append(b.GetIdx())
        for bl in groups.values():
            if len(bl) > 1:
                sym.update(bl)
    rw = Chem.RWMol()
    for a in atoms:
        x = Chem.Atom(mol_h.GetAtomWithIdx(a).GetAtomicNum())
        x.SetNoImplicit(True)
        rw.AddAtom(x)
    for b in mol_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in pos and j in pos:
            bt = Chem.BondType.SINGLE if b.GetIdx() in sym else b.GetBondType()
            if bt == Chem.BondType.AROMATIC:
                bt = Chem.BondType.AROMATIC
            rw.AddBond(pos[i], pos[j], bt)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m


def symmetry_perms(mol_h, log):
    heavy = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    g = heavy_graph(mol_h, heavy)
    matches = g.GetSubstructMatches(g, uniquify=False, useChirality=False, maxMatches=MAX_ENUM)
    atoms = heavy
    if len(matches) > MAX_PERM:
        # drop the terminal atoms of symmetric groups (CF3 F, tBu/iPr CH3, SO2/CO2/NO2 O ...)
        heavy_deg = {a.GetIdx(): sum(1 for x in a.GetNeighbors() if x.GetAtomicNum() > 1)
                     for a in mol_h.GetAtoms()}
        drop = set()
        for at in mol_h.GetAtoms():
            if at.GetAtomicNum() <= 1:
                continue
            groups = {}
            for nb in at.GetNeighbors():
                if nb.GetAtomicNum() > 1 and heavy_deg[nb.GetIdx()] == 1:
                    groups.setdefault(nb.GetAtomicNum(), []).append(nb.GetIdx())
            for idxs in groups.values():
                if len(idxs) > 1:
                    drop.update(idxs)
        if drop and len(heavy) - len(drop) >= 3:
            atoms = [a for a in heavy if a not in drop]
            g = heavy_graph(mol_h, atoms)
            matches = g.GetSubstructMatches(g, uniquify=False, useChirality=False, maxMatches=MAX_ENUM)
            log["rmsd_dropped_terminal_atoms"] = len(drop)
    log["symmetry_perms_found"] = len(matches) if len(matches) < MAX_ENUM else f">={MAX_ENUM}"
    if not matches:
        matches = [tuple(range(len(atoms)))]
    if len(matches) > MAX_PERM:
        log["symmetry_perms_truncated_to"] = MAX_PERM
        ident = tuple(range(len(atoms)))
        matches = [ident] + [m for m in matches if m != ident][:MAX_PERM - 1]
    return atoms, [np.array(m, dtype=np.intp) for m in matches]


def rmsd_matrix(X, perms):
    """All-pairs RMSD after optimal superposition, minimised over the symmetry perms.
    X: (n, m, 3)."""
    n, m, _ = X.shape
    Xc = X - X.mean(axis=1, keepdims=True)
    G = np.einsum("iak,iak->i", Xc, Xc)
    A = Xc.transpose(0, 2, 1).reshape(n * 3, m)
    best = np.full((n, n), np.inf)
    for p in perms:
        B = Xc[:, p, :].transpose(0, 2, 1).reshape(n * 3, m)
        H = (A @ B.T).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
        s = np.linalg.svd(H, compute_uv=False)
        d = np.where(np.linalg.det(H) < 0, -1.0, 1.0)
        r2 = (G[:, None] + G[None, :] - 2.0 * (s[..., 0] + s[..., 1] + d * s[..., 2])) / m
        np.minimum(best, r2, out=best)
    best = np.sqrt(np.clip(best, 0.0, None))
    best = np.minimum(best, best.T)
    np.fill_diagonal(best, 0.0)
    return best


def greedy(R, t, kmax=None):
    """R is ordered by increasing energy. Accept i if R[i, accepted] >= t for all accepted."""
    n = R.shape[0]
    mind = np.full(n, np.inf)
    sel = []
    for i in range(n):
        if mind[i] >= t:
            sel.append(i)
            if kmax is not None and len(sel) >= kmax:
                break
            np.minimum(mind, R[i], out=mind)
    return sel


def select(E, R, n_keep, log):
    """E: energies (n,), R: RMSD matrix (n, n). Returns indices into E, energy-ordered."""
    order = np.argsort(E, kind="stable")
    dE = E[order] - E[order[0]]
    n = len(order)
    if n <= n_keep:
        log["window_kcal"] = None
        log["eligible"] = n
        log["t_final"] = 0.0
        return list(order)
    W = max(E_WINDOW, float(dE[n_keep - 1]) + E_MARGIN)
    el = order[dE <= W + 1e-9]
    log["window_kcal"] = round(W, 3)
    log["eligible"] = int(len(el))
    Rel = R[np.ix_(el, el)]
    sel, t_final = nested_select(Rel, n_keep)
    log["t_final"] = round(float(t_final), 4)
    log["distinct_0.25A_in_window"] = len(greedy(Rel, 0.25))
    return [int(el[i]) for i in sorted(sel)]      # el is energy-ordered -> energy order


def nested_select(Rel, n_keep, ratio=0.9, t_floor=1e-3):
    """Coarse-to-fine sphere exclusion on an energy-ordered RMSD matrix.
    Levels t = t_max, 0.9 t_max, ... down to 1e-3 A, then 0. At each level the conformers
    are walked by increasing energy and one is accepted when it is >= t from every
    conformer accepted so far; the procedure stops at n_keep. Every distinct region is
    thus represented by its lowest-energy conformer before any finer split is made, and
    exact duplicates (t = 0) are only used when fewer than n_keep distinct conformers
    exist. Returns (indices, level at which the last conformer was accepted)."""
    n = Rel.shape[0]
    if n <= n_keep:
        return list(range(n)), 0.0
    levels = []
    t = float(Rel.max())
    while t > t_floor:
        levels.append(t)
        t *= ratio
    levels += [t_floor, 0.0]
    taken = np.zeros(n, dtype=bool)
    mind = np.full(n, np.inf)
    sel = []
    for t in levels:
        for i in range(n):
            if not taken[i] and mind[i] >= t:
                taken[i] = True
                sel.append(i)
                if len(sel) == n_keep:
                    return sel, t
                np.minimum(mind, Rel[i], out=mind)
    return sel, 0.0


# ----------------------------------------------------------------------------- one molecule
def process_one(src, out_dir, rep_dir):
    name = os.path.basename(src)
    log = {"file": name, "status": "ok"}
    if RESCUE:
        log["rescue_mode"] = True
    t0 = time.perf_counter()
    sup = Chem.SDMolSupplier(src, removeHs=False, sanitize=True)
    tmpl = next(iter(sup), None)
    if tmpl is None:
        raise ValueError("first record could not be read")
    log["records_in_c50"] = len(sup)
    title = tmpl.GetProp("_Name") if tmpl.HasProp("_Name") else os.path.splitext(name)[0]
    tags = {k: tmpl.GetProp(k) for k in tmpl.GetPropNames() if k not in DROP_TAGS}
    has_h = any(a.GetAtomicNum() == 1 for a in tmpl.GetAtoms())
    Chem.AssignStereochemistryFrom3D(tmpl)
    ref_smi = stereo_smiles(tmpl)
    mol_h = Chem.AddHs(Chem.Mol(tmpl), addCoords=True)
    log["added_h"] = mol_h.GetNumAtoms() - tmpl.GetNumAtoms()
    mol_h.RemoveAllConformers()
    n_heavy = tmpl.GetNumHeavyAtoms()
    ri = mol_h.GetRingInfo()
    macro = any(len(r) >= 12 for r in ri.AtomRings())
    log["heavy_atoms"] = n_heavy
    log["macrocycle"] = macro
    energies = generate(mol_h, log, t0, large=(n_heavy >= LARGE_HEAVY or macro))
    confs = list(mol_h.GetConformers())
    log["generated"] = len(confs)
    if not confs:
        raise ValueError("ETKDG produced no conformer")
    E = np.array([energies[c.GetId()] for c in confs], dtype=float)
    # stereo check (ETKDG enforces the template's tags; MMFF cannot invert a centre, but check)
    good = [k for k, c in enumerate(confs) if stereo_smiles(mol_h, c.GetId()) == ref_smi]
    log["stereo_mismatch"] = len(confs) - len(good)
    if not good:
        raise ValueError("no conformer kept the template stereochemistry")
    t1 = time.perf_counter()
    atoms, perms = symmetry_perms(mol_h, log)
    X = np.array([confs[k].GetPositions()[atoms] for k in good])
    Eg = E[good]
    # RMSD only over the conformers that can be eligible (window rule computed up front)
    order = np.argsort(Eg, kind="stable")
    dE = Eg[order] - Eg[order[0]]
    if len(order) > N_KEEP:
        W = max(E_WINDOW, float(dE[N_KEEP - 1]) + E_MARGIN)
        pool = np.sort(order[dE <= W + 1e-9])
    else:
        pool = np.arange(len(good))
    R = rmsd_matrix(X[pool], perms)
    sel_local = select(Eg[pool], R, N_KEEP, log)
    sel = [good[int(pool[i])] for i in sel_local]
    log["rmsd_select_s"] = round(time.perf_counter() - t1, 2)
    # statistics of the chosen set
    Rs = R[np.ix_(sel_local, sel_local)]
    if len(sel_local) > 1:
        tri = Rs[np.triu_indices(len(sel_local), 1)]
        log["sel_min_rmsd"] = round(float(tri.min()), 4)
        log["sel_median_rmsd"] = round(float(np.median(tri)), 4)
        # reference: the 100 lowest-energy conformers of the same pool
        low = list(np.argsort(Eg[pool], kind="stable")[:len(sel_local)])
        tl = R[np.ix_(low, low)][np.triu_indices(len(low), 1)]
        log["lowestE_min_rmsd"] = round(float(tl.min()), 4)
        log["lowestE_median_rmsd"] = round(float(np.median(tl)), 4)
    emin = float(E[good].min())
    log["E_min"] = round(emin, 4)
    log["sel_max_dE"] = round(float(E[sel].max() - emin), 4)
    log["sel_median_dE"] = round(float(np.median(E[sel] - emin)), 4)
    log["selected"] = len(sel)
    # write: the template's hydrogen state, its title and tags, energy order
    out_mol = Chem.Mol(mol_h) if has_h else Chem.RemoveHs(mol_h, sanitize=False)
    if has_h and log["added_h"]:
        log["note_h"] = "template lacked some explicit H; output carries all H"
    tmp = os.path.join(out_dir, name + ".part")
    w = Chem.SDWriter(tmp)
    for rank, k in enumerate(sel, start=1):
        cid = confs[k].GetId()
        m = Chem.Mol(out_mol, False, cid)
        m.SetProp("_Name", title)
        for kk, vv in tags.items():
            m.SetProp(kk, vv)
        m.SetProp("conformer_rank", str(rank))
        m.SetProp("E_MMFF94s_eps4r_kcal_mol", f"{E[k]:.4f}")
        m.SetProp("dE_kcal_mol", f"{E[k] - emin:.4f}")
        w.write(m)
    w.close()
    os.replace(tmp, os.path.join(out_dir, name))
    log["total_s"] = round(time.perf_counter() - t0, 2)
    with open(os.path.join(rep_dir, name + ".json"), "w") as fh:
        json.dump(log, fh)


def worker_entry(src, out_dir, rep_dir):
    try:
        process_one(src, out_dir, rep_dir)
    except Exception as e:
        with open(os.path.join(rep_dir, os.path.basename(src) + ".err.json"), "w") as fh:
            json.dump({"file": os.path.basename(src), "status": "error", "error": repr(e),
                       "trace": traceback.format_exc()[-2000:]}, fh)
        sys.exit(3)


def fallback_copy(src, out_dir, rep_dir, reason):
    name = os.path.basename(src)
    shutil.copy(src, os.path.join(out_dir, name))
    with open(os.path.join(rep_dir, name + ".json"), "w") as fh:
        json.dump({"file": name, "status": "fallback_copy_c50", "reason": reason}, fh)


# ----------------------------------------------------------------------------- manager
def heavy_count(path):
    try:
        with open(path) as fh:
            fh.readline(); fh.readline(); fh.readline()
            n = int(fh.readline()[:3])
            heavy = 0
            for _ in range(n):
                if fh.readline()[31:34].strip() != "H":
                    heavy += 1
            return heavy
    except Exception:
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--timeout", type=float, default=HARD_TIMEOUT)
    ap.add_argument("--rescue", action="store_true",
                    help="capped ETKDG attempts, threaded embedding, chirality-check fallback")
    a = ap.parse_args(argv)
    global RESCUE
    RESCUE = a.rescue
    out_dir = os.path.abspath(a.out)
    rep_dir = out_dir + "_report"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, "*.part")):
        os.remove(f)
    files = sorted(glob.glob(os.path.join(a.src, "*.sdf")))
    if a.only:
        files = [f for f in files if os.path.basename(f) in set(a.only)]
    done = {os.path.basename(f) for f in glob.glob(os.path.join(out_dir, "*.sdf"))}
    todo = [f for f in files if os.path.basename(f) not in done]
    todo.sort(key=heavy_count, reverse=True)       # longest jobs first
    print(f"rdkit {rdBase.rdkitVersion}; {len(done)} done, {len(todo)} to go, "
          f"{a.workers} workers", flush=True)
    ctx = mp.get_context("fork")
    running = {}
    t0 = time.time()
    finished = 0
    last_print = 0
    while todo or running:
        while todo and len(running) < a.workers:
            f = todo.pop(0)
            p = ctx.Process(target=worker_entry, args=(f, out_dir, rep_dir), daemon=False)
            p.start()
            running[p.pid] = (p, f, time.time())
        time.sleep(0.2)
        for pid in list(running):
            p, f, ts = running[pid]
            name = os.path.basename(f)
            if not p.is_alive():
                p.join()
                del running[pid]
                finished += 1
                if p.exitcode != 0 or not os.path.exists(os.path.join(out_dir, name)):
                    fallback_copy(f, out_dir, rep_dir, f"worker exit code {p.exitcode}")
                    print(f"[{time.time()-t0:7.0f} s] FAILED {name} (exit {p.exitcode}) -> c50 copy", flush=True)
            elif time.time() - ts > a.timeout:
                p.kill(); p.join()
                del running[pid]
                finished += 1
                part = os.path.join(out_dir, name + ".part")
                if os.path.exists(part):
                    os.remove(part)
                fallback_copy(f, out_dir, rep_dir, f"timeout after {a.timeout:.0f} s")
                print(f"[{time.time()-t0:7.0f} s] TIMEOUT {name} -> c50 copy", flush=True)
        if finished // 100 > last_print:
            last_print = finished // 100
            print(f"[{time.time()-t0:7.0f} s] {finished} finished, {len(todo)} queued, "
                  f"{len(running)} running", flush=True)
    print(f"DONE in {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

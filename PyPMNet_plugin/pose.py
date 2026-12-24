"""Pose and bump check for screened molecules. [PLUGIN]

NOTE(plugin, 2 Dec 2026): the plugin's default clash model is now `clash_model.py`, a
continuous van der Waals overlap energy E with key score * 0.5**(E/E_half), chosen by
`BumpPenalty.model = "overlap"` (study and decisions of 2 Dec 2026, see that module). The
count below stays as the legacy rule (`model = "count"`): screenings run before then reopen
with it, the command line keeps it by default, and the `bumps`/`min_dist` columns keep
meaning "heavy atoms within BUMP_DISTANCE" under either model.

The graph-matching score never places the ligand in the pocket: it compares the distances
between the ligand's OWN feature clusters with the distances between the model's hotspot
clusters (`src/pmnet/scoring/match_utils.py`), so a molecule whose features fit but whose
scaffold runs through the protein scores exactly as well as one that fits. Measured on the
GDP-site model of 6OIM: the top-ranked hit, ganciclovir, has 8 of its 18 heavy atoms closer
than 2.5 Å to the protein once posed; the native ligand of the same structure has 1, the
carbon covalently bonded to Cys12.

This module closes that gap AFTER the score and without touching it:

1. the best leaf of the ONE tree run the scorer already does gives the ligand->model cluster
   pairing and the winning conformer (`GraphMatcher.run_detail_match`);
2. the matched ligand feature centres are superposed on the model cluster centres (Kabsch,
   or a plain translation with fewer than three pairs) — the same pose the results window
   draws on double click, so the numbers and the picture agree;
3. every ligand heavy atom closer than `BUMP_DISTANCE` to a protein heavy atom is a bump.
   The closest distance is reported too: one bump at 2.4 Å and one at 1.0 Å both count as
   one, and they do not mean the same thing.

Pose search (`BumpPenalty.pose_search`, off by default). The score compares the distances
between the ligand's features with the distances between the model's hotspots, so a
molecule placed head-to-tail scores the same as one placed the right way round: the
best-scoring pairing is routinely the backwards one. Measured on the native ligands of
1eve, 6oim and 1ol5 (validation/pose_choice_2026-11-02.txt): the best-match pose sits
3.7 to 9.9 Å from the crystal pose, while the pairing that reproduces the crystal (0.1 to
0.5 Å) is in the same tree, ranked in the hundreds or thousands by score because it
matches fewer hotspots. With the search on, EVERY (pairing, conformer) the scorer visits
is posed and bump-checked, and the pose kept is the one with the highest
`score x 0.5 ** bumps` (`pose_choice_report`): 1.9 to 4.8 Å from the crystal on the same
three complexes. A lexicographic rule (fewest bumps, then score) was tried and rejected —
it ignores the score and picked an 8 Å pose on 6oim. The raw `score` column is untouched;
`bumps`, `min_dist` and the new `pose_score` column (that pose's own score) describe the
chosen pose, and with the penalty on `adj_score` is that pose's score times the factor
(`ranking_score`). Cost: 0.1-0.6 s per molecule on those ligands when every candidate was
posed one at a time in Python (2 Nov 2026); since 11 Nov 2026 the candidates are posed in
blocks and most are discarded on a score bound before their atoms are even counted, which
is 7-55 ms per molecule for the same answer (see `pose_choice_report`).

Protein side: the ATOM records of the model's stored PDB block, heavy atoms only. HETATM
records are deliberately left out — the block is the receptor file as it was given, which
may still contain the native ligand (the 6OIM file keeps MOV), waters and ions. The native
ligand would bump against every candidate, waters are displaced on binding, and the user's
own calibration in PyMOL (`polymer and not hydro`) is what the 2.5 Å threshold was set
against. Metals are therefore not exclusion volume either; a documented limitation.

The pose is approximate: it rests on a handful of feature centres, each tolerated by the
scorer to within one or two standard deviations, so the scaffold can be off by about an
ångström. The threshold is set below true contact distance (hydrogen bonds sit at 2.8-3.2 Å)
to flag overlaps, not loose fits. Read the count together with the feature RMSD.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

try:  # scipy ships with PyMOL's bundle; the brute-force fallback keeps the check working
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover - only without scipy
    cKDTree = None

# Ligand heavy atom closer than this to a protein heavy atom = bump. Calibrated on 6OIM:
# the covalently bound native ligand gives exactly one (the C-S bond, ~1.8 Å), nothing else.
BUMP_DISTANCE: float = 2.5

# Attribute name of the per-process cache on the PharmacophoreModel instance. It is set
# on the object, not written by `__getstate__`, so it is never pickled: each screening
# worker parses the block once, on its first molecule.
_CACHE_ATTR = "_pypmnet_protein_tree"


class BumpReport(NamedTuple):
    """What the bump check says about one molecule's pose (best match, or the searched one)."""

    bumps: int             # ligand heavy atoms closer than `threshold` to the protein
    n_atoms: int           # ligand heavy atoms in total (the denominator of the fraction)
    min_distance: float    # closest ligand-protein heavy-atom distance in the pose (Å)
    feature_rmsd: float    # RMSD of the matched feature centres after superposition (Å)
    conformer_id: int      # the conformer the pose belongs to
    n_pairs: int           # matched feature clusters the superposition rests on
    threshold: float       # the cutoff the count was taken at
    # Raw match score of the pairing the pose was built from. NaN for the best-match pose
    # (its score is the ranked `score`, so the column would only repeat it); set by the
    # pose search, where the chosen pairing is in general NOT the best-scoring one.
    score: float = float("nan")
    # NOTE(plugin, 2 Dec 2026): the continuous clash model (clash_model.py) fills these; the
    # legacy count leaves them at their defaults. `energy` is E (A^2), `factor` is
    # 0.5 ** (E / E_half), `R`/`t` the exact move of the chosen pose (the orientation scan
    # and the relaxation change it, so the double click must not recompute it from the pairs).
    energy: float = float("nan")
    factor: float = float("nan")
    overlap_atoms: int = 0
    max_overlap: float = float("nan")
    R: object = None
    t: object = None
    refined: str = ""


# --------------------------------------------------------------------------- #
# protein side
# --------------------------------------------------------------------------- #

def _is_hydrogen(line: str) -> bool:
    """Element column first (cols 77-78); PDB files without it fall back on the atom name."""
    element = line[76:78].strip().upper()
    if element:
        return element in ("H", "D")
    # Only ATOM records reach here, so a name starting with H or D (after a leading digit,
    # as in "1HB") is a hydrogen; there is no mercury in a polypeptide chain.
    name = line[12:16].strip().upper().lstrip("0123456789")
    return name.startswith(("H", "D"))


def protein_heavy_coords(pdbblock: str | None) -> NDArray[np.float32]:
    """(N, 3) heavy-atom coordinates of the ATOM records in a PDB block.

    Tolerates the blank lines the model writer leaves between records (`"\\n".join(
    f.readlines())` keeps each line's own newline). Returns an empty (0, 3) array for a
    model without a block, so callers always get something they can index.
    """
    coords: list[tuple[float, float, float]] = []
    if pdbblock:
        for line in pdbblock.splitlines():
            if not line.startswith("ATOM"):
                continue
            if _is_hydrogen(line):
                continue
            try:
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                continue  # a malformed record is not exclusion volume
    return np.asarray(coords, dtype=np.float32).reshape(-1, 3)


class _ProteinIndex:
    """Nearest-protein-atom lookup, KD-tree when scipy is there, brute force otherwise."""

    def __init__(self, coords: NDArray[np.float32]):
        self.coords = coords
        self.tree = cKDTree(coords) if (cKDTree is not None and coords.shape[0] > 0) else None

    def nearest(self, points: NDArray[np.float32]) -> NDArray[np.float64]:
        """Distance from each point to its nearest protein heavy atom; inf without protein."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if self.coords.shape[0] == 0 or points.shape[0] == 0:
            return np.full((points.shape[0],), np.inf)
        if self.tree is not None:
            d, _ = self.tree.query(points)
            return np.asarray(d, dtype=np.float64)
        out = np.empty((points.shape[0],))
        prot = self.coords.astype(np.float64)
        for i in range(0, points.shape[0], 64):  # chunked: ligand × protein fits in memory
            block = points[i:i + 64]
            d2 = ((block[:, None, :] - prot[None, :, :]) ** 2).sum(-1)
            out[i:i + 64] = np.sqrt(d2.min(1))
        return out


def protein_index(model) -> _ProteinIndex:
    """The model's protein lookup, built once per process and cached on the instance."""
    index = getattr(model, _CACHE_ATTR, None)
    if index is None:
        index = _ProteinIndex(protein_heavy_coords(getattr(model, "pdbblock", None)))
        try:
            setattr(model, _CACHE_ATTR, index)
        except Exception:
            pass  # a read-only stand-in in a test: fine, just no cache
    return index


# --------------------------------------------------------------------------- #
# pose
# --------------------------------------------------------------------------- #

def rigid_transform_3d(source_points, target_points):
    """Kabsch: the rotation R and translation t with target ≈ R @ source + t."""
    source_points = np.asarray(source_points, dtype=float)
    target_points = np.asarray(target_points, dtype=float)

    centroid_source = source_points.mean(axis=0)
    centroid_target = target_points.mean(axis=0)

    source_centered = source_points - centroid_source
    target_centered = target_points - centroid_target

    H = source_centered.T @ target_centered
    U, S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_target - R @ centroid_source
    return R, t


def superpose_points(source_points, target_points):
    """(R, t, rmsd) placing `source_points` on `target_points`.

    With fewer than three pairs a rotation is under-determined, so only the centroids are
    matched. `rmsd` is over the pairs themselves after the move: the pose-quality number
    the results window prints as "feature RMSD".
    """
    source_points = np.asarray(source_points, dtype=float).reshape(-1, 3)
    target_points = np.asarray(target_points, dtype=float).reshape(-1, 3)
    if source_points.shape[0] >= 3:
        R, t = rigid_transform_3d(source_points, target_points)
    else:
        R = np.eye(3)
        t = target_points.mean(axis=0) - source_points.mean(axis=0)
    aligned = (R @ source_points.T).T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target_points) ** 2, axis=1))))
    return R, t, rmsd


def match_points(pairs, conformer_id: int):
    """Ligand-side and model-side feature centres of a cluster pairing, as two (K, 3) arrays.

    `pairs` is the `[(LigandNodeCluster, ModelNodeCluster), ...]` list a GraphMatcher match
    returns; the ligand centre is per conformer, the model centre is fixed.
    """
    ligand = np.array([np.asarray(lc.center[conformer_id], dtype=float) for lc, _mc in pairs])
    model = np.array([np.asarray(mc.center, dtype=float) for _lc, mc in pairs])
    return ligand.reshape(-1, 3), model.reshape(-1, 3)


def count_bumps(ligand_coords, index: _ProteinIndex, threshold: float = BUMP_DISTANCE):
    """(bumps, closest distance) of posed ligand heavy atoms against the protein index."""
    d = index.nearest(ligand_coords)
    if d.shape[0] == 0:
        return 0, float("inf")
    return int(np.count_nonzero(d < threshold)), float(d.min())


def bumps_for_pose(model, ligand, conformer_id: int, R, t, threshold: float = BUMP_DISTANCE):
    """Bump count and closest distance for one conformer moved by (R, t).

    `ligand.atom_positions` is (N_atoms, N_conformers, 3) and already hydrogen-free: the
    Ligand constructor strips hydrogens before anything else, so this is a heavy-atom check
    by construction, matching `not hydro` on the protein side.
    """
    coords = np.asarray(ligand.atom_positions[:, conformer_id, :], dtype=float)
    posed = coords @ np.asarray(R, dtype=float).T + np.asarray(t, dtype=float)
    return count_bumps(posed, protein_index(model), threshold)


def bump_report(model, ligand, match, threshold: float = BUMP_DISTANCE) -> BumpReport | None:
    """The bump check for the pairing `GraphMatcher.run_detail_match` returned.

    `match` is `(pairs, conformer_id)` or None; None (no positive match, score 0) gives
    None back — there is no pose to check, and an empty cell says so better than a zero.
    """
    if match is None:
        return None
    pairs, conformer_id = match
    if not pairs:
        return None
    ligand_points, model_points = match_points(pairs, conformer_id)
    R, t, rmsd = superpose_points(ligand_points, model_points)
    bumps, min_distance = bumps_for_pose(model, ligand, conformer_id, R, t, threshold)
    return BumpReport(bumps, int(ligand.num_atoms), min_distance, rmsd, int(conformer_id),
                      len(pairs), threshold)


# --------------------------------------------------------------------------- #
# pose search
# --------------------------------------------------------------------------- #

def superpose_points_batched(source, target):
    """`superpose_points` for a stack of point sets: (C, K, 3) each -> R (C, 3, 3), t (C, 3), rmsd (C,).

    Same maths, same answer: every step is the per-matrix BLAS/LAPACK call `rigid_transform_3d`
    makes (`matmul` on stacks, `linalg.svd`/`det` on stacks), so the rotations are bit-identical
    to the scalar path — which matters for the third of the candidates whose matched centres
    are collinear or coincident, where the rotation about the axis is undetermined and any
    change in rounding picks a different one. Fewer than three pairs: translation only.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    count, n_pairs, _ = source.shape
    centroid_source = source.mean(axis=1)
    centroid_target = target.mean(axis=1)
    if n_pairs >= 3:
        source_centered = source - centroid_source[:, None, :]
        target_centered = target - centroid_target[:, None, :]
        H = np.matmul(source_centered.transpose(0, 2, 1), target_centered)
        U, _S, Vt = np.linalg.svd(H)
        R = np.matmul(Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))
        reflected = np.linalg.det(R) < 0
        if np.any(reflected):
            Vt = Vt.copy()
            Vt[reflected, -1, :] *= -1
            R[reflected] = np.matmul(Vt[reflected].transpose(0, 2, 1), U[reflected].transpose(0, 2, 1))
        t = centroid_target - np.matmul(R, centroid_source[:, :, None])[:, :, 0]
    else:
        R = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
        t = centroid_target - centroid_source
    aligned = np.matmul(source, R.transpose(0, 2, 1)) + t[:, None, :]
    rmsd = np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=2), axis=1))
    return R, t, rmsd


def _bumps_within(index: _ProteinIndex, points, threshold: float):
    """Bump count per pose for posed coordinates (C, N, 3): one bounded KD-tree query.

    `distance_upper_bound` lets the tree stop looking past the threshold; the count is the
    same as from the full nearest-atom distance, only the distances beyond the bound are
    not computed (the chosen pose gets its true `min_distance` from `bumps_for_pose`).
    """
    count, n_atoms, _ = points.shape
    if n_atoms == 0 or index.coords.shape[0] == 0:
        return np.zeros(count, dtype=int)
    flat = points.reshape(-1, 3)
    if index.tree is not None:
        d, _ = index.tree.query(flat, distance_upper_bound=threshold)
    else:
        d = index.nearest(flat)
    return np.count_nonzero(d.reshape(count, n_atoms) < threshold, axis=1)


# Pose search batches: the first block is small so the score bound is set early, then the
# blocks grow; a quarter of the atoms is bump-counted first and only the candidates that
# could still win get the rest. Tuning only — the answer does not depend on these.
POSE_SEARCH_CHUNKS = (64, 128, 256, 512)
POSE_SEARCH_PRESCREEN = 4


def pose_choice_key(score: float, bumps: int) -> float:
    """What the pose search maximises: the pairing's score halved once per bump.

    Fixed on purpose, independent of the ranking penalty the user picked: the gentle
    `fraction` factor leaves the backwards pose on top in every validated case, and a
    free allowance would let a one-bump pose beat a clean one. Halving with no allowance
    is the rule that recovered the crystal orientation on 1eve, 6oim and 1ol5.
    """
    return float(score) * 0.5 ** max(0, int(bumps))


def pose_choice_report(model, ligand, candidates, threshold: float = BUMP_DISTANCE):
    """Pose and bump check of the best `score x 0.5**bumps` pairing among `candidates`.

    `candidates` is what `GraphMatcher.run_detail_candidates` returns: every
    `(pairs, conformer_id, score)` the scorer visited, in tree order. Each one is posed and
    counted exactly as `bump_report` does for the best match, and the first to reach the
    highest key wins (strict `>`, so ties keep tree order, like the scorer itself).

    Returns `(BumpReport, (pairs, conformer_id))`, or `(None, None)` when nothing scores
    above zero. Because the best match has the highest score of all, the chosen pose never
    has MORE bumps than the best-match pose: it can only trade score for fewer bumps.

    How it is done fast (11 Nov 2026; the result is the one the plain loop over the
    candidates gave, verified bit for bit on 350 library molecules against two models):
    - the candidates are taken in decreasing score, in blocks; a block is posed with
      `superpose_points_batched` (one SVD call for all its poses of the same pair count)
      and bump-counted with one KD-tree query (`_bumps_within`);
    - `score` is the key a pose would have with no bumps, so once a key has been reached
      every candidate whose score is below it cannot win and the search stops there
      (equal scores are still examined: a tie is broken by tree order);
    - within a block, a quarter of the atoms is counted first; a candidate whose key is
      already below the best on those atoms alone is dropped before the rest is counted.
    Without the bound, i.e. when no pose is clean enough, every candidate is still
    examined, just in blocks instead of one at a time.
    """
    cands = [(pairs, conformer_id, float(score)) for pairs, conformer_id, score in candidates
             if pairs and score > 0]
    if not cands:
        return None, None
    n = len(cands)
    scores = np.array([score for _p, _c, score in cands], dtype=float)
    conformers = np.array([conformer_id for _p, conformer_id, _s in cands], dtype=np.intp)

    # Centre tables, built once: ligand clusters (n_lc, n_conf, 3), model clusters (n_mc, 3),
    # and per LEAF the index rows of its pairs — a leaf's `pairs` list is the same object for
    # all of that leaf's conformers, so the rows are built once per leaf, not per candidate.
    lig_index: dict[int, int] = {}
    mod_index: dict[int, int] = {}
    lig_centres: list = []
    mod_centres: list = []
    leaf_rows: dict[int, tuple] = {}
    rows_of = [None] * n
    for i, (pairs, _c, _s) in enumerate(cands):
        rows = leaf_rows.get(id(pairs))
        if rows is None:
            li, mi = [], []
            for lc, mc in pairs:
                a = lig_index.get(id(lc))
                if a is None:
                    a = lig_index[id(lc)] = len(lig_centres)
                    lig_centres.append(np.asarray(lc.center, dtype=float))
                b = mod_index.get(id(mc))
                if b is None:
                    b = mod_index[id(mc)] = len(mod_centres)
                    mod_centres.append(np.asarray(mc.center, dtype=float))
                li.append(a)
                mi.append(b)
            rows = leaf_rows[id(pairs)] = (np.array(li, dtype=np.intp), np.array(mi, dtype=np.intp))
        rows_of[i] = rows
    LC = np.stack(lig_centres)
    MC = np.stack(mod_centres)
    n_pairs = np.fromiter((r[0].shape[0] for r in rows_of), dtype=np.intp, count=n)
    atom_positions = np.asarray(ligand.atom_positions, dtype=float)   # (N_atoms, N_conf, 3)
    index = protein_index(model)

    order = np.argsort(-scores, kind="stable")   # decreasing score, tree order within ties
    best_key, best_idx = 0.0, -1
    best_R = best_t = None
    best_rmsd, best_bumps = float("nan"), 0
    start, block = 0, 0
    while start < n:
        size = POSE_SEARCH_CHUNKS[min(block, len(POSE_SEARCH_CHUNKS) - 1)]
        block += 1
        sel = order[start:start + size]
        start += size
        if scores[sel[0]] < best_key:
            break   # nothing left can reach the best key, even with no bumps
        count = sel.size
        R = np.empty((count, 3, 3))
        t = np.empty((count, 3))
        rmsd = np.empty(count)
        sel_pairs = n_pairs[sel]
        for k in np.unique(sel_pairs):
            where = np.nonzero(sel_pairs == k)[0]
            idx = sel[where]
            lig_rows = np.stack([rows_of[i][0] for i in idx])
            mod_rows = np.stack([rows_of[i][1] for i in idx])
            source = LC[lig_rows, conformers[idx][:, None], :]     # (c, k, 3)
            target = MC[mod_rows]                                   # (c, k, 3)
            R[where], t[where], rmsd[where] = superpose_points_batched(source, target)
        coords = atom_positions[:, conformers[sel], :].transpose(1, 0, 2)   # (count, N_atoms, 3)
        posed = np.matmul(coords, R.transpose(0, 2, 1)) + t[:, None, :]
        n_atoms = posed.shape[1]
        n_first = n_atoms // POSE_SEARCH_PRESCREEN
        if best_key > 0 and n_first >= 1:
            bumps = _bumps_within(index, posed[:, :n_first, :], threshold)
            alive = scores[sel] * 0.5 ** bumps >= best_key
            if np.any(alive):
                bumps[alive] += _bumps_within(index, posed[alive, n_first:, :], threshold)
            keys = np.where(alive, scores[sel] * 0.5 ** bumps, -1.0)
        else:
            bumps = _bumps_within(index, posed, threshold)
            keys = scores[sel] * 0.5 ** bumps
        top = float(keys.max())
        if top > 0 and top >= best_key:
            first = int(sel[keys == top].min())   # lowest tree index among equal keys
            if top > best_key or first < best_idx:
                best_key, best_idx = top, first
                w = int(np.nonzero(sel == first)[0][0])
                best_R, best_t, best_rmsd, best_bumps = R[w], t[w], float(rmsd[w]), int(bumps[w])
    if best_idx < 0:
        return None, None
    pairs, conformer_id, score = cands[best_idx]
    _bumps, min_distance = bumps_for_pose(model, ligand, conformer_id, best_R, best_t, threshold)
    report = BumpReport(best_bumps, int(ligand.num_atoms), min_distance, best_rmsd,
                        int(conformer_id), int(n_pairs[best_idx]), threshold, score)
    return report, (pairs, int(conformer_id))


# --------------------------------------------------------------------------- #
# optional penalty
# --------------------------------------------------------------------------- #

# Penalty modes. The score has no fixed scale (it grows with the number and quality of
# matched features: ~240 for the top hits of one library, 1122 for ganciclovir on the GDP
# model), so a fixed subtraction per bump is meaningless across models; both modes are
# multiplicative factors in [0, 1] instead.
#   fraction: factor = 1 - (bumps - free) / n_atoms  — "the part of the molecule that does
#             not fit"; size-normalised and gentle (ganciclovir, 8 of 18, one free: 0.61).
#   halving:  factor = 0.5 ** (bumps - free)         — harsh; clashing molecules leave the
#             top of the list rather than slide down it (ganciclovir: 0.008).
PENALTY_MODES = ("fraction", "halving")
# NOTE(plugin, 2 Dec 2026): which clash model judges a pose. "count" = the bump count above
# (legacy, still selectable; old screenings reopen with it). "overlap" = clash_model.py, the
# continuous van der Waals overlap energy, the plugin's default since 2 Dec 2026.
CLASH_MODELS = ("count", "overlap")


class BumpPenalty(NamedTuple):
    """How, if at all, bumps change the RANKING. The raw score is never touched."""

    enabled: bool = False
    mode: str = "fraction"
    threshold: float = BUMP_DISTANCE   # bump distance used for the columns as well
    free_bumps: int = 1                # bumps not penalised (a covalent ligand has one)
    # Pose search (see the module docstring): the pose, and the bump columns, come from
    # the best `score x 0.5**bumps` pairing instead of the best-scoring one. Lives here
    # because it travels everywhere the bump settings do (worker, CSV, results window,
    # log); it does not change the raw score or, with the penalty off, the ranking.
    pose_search: bool = False
    # NOTE(plugin, 2 Dec 2026): the clash model and its parameters (clash_model.ClashParams).
    # With model "overlap" the pose search keys on score * 0.5**(E/E_half) and the penalty
    # factor is the same; `mode`, `threshold` and `free_bumps` then only describe the legacy
    # `bumps` column. Defaults: "count", i.e. a BumpPenalty() still means "nothing applies".
    model: str = "count"
    e_half: float = 1.0
    radius_scale: float = 0.85
    hbond_distance: float = 2.6
    flex: str = "rigid"
    rot_scan: bool = True
    relax_top_k: int = 0
    relax_trust: float = 1.0
    covalent: bool = False
    covalent_distance: float = 1.9


def adjusted_score(score: float, pose: BumpReport | None, penalty: BumpPenalty | None) -> float:
    """`score` scaled by the penalty factor, or `score` itself when nothing applies.

    No penalty object, penalty off, no pose (no match: the score is 0 anyway) or no more
    bumps than the free allowance all leave the number as it is, so a run with the option
    off ranks exactly as before.
    """
    score = float(score)
    if penalty is None or not penalty.enabled or pose is None:
        return score
    if getattr(penalty, "model", "count") == "overlap":
        # Continuous model: the factor of the chosen pose, 0.5 ** (E / E_half). A pose
        # without an energy (a report written by the count) leaves the score as it is.
        energy = float(getattr(pose, "energy", float("nan")))
        if energy != energy:
            return score
        return score * 0.5 ** (max(0.0, energy) / float(penalty.e_half))
    effective = max(0, int(pose.bumps) - max(0, int(penalty.free_bumps)))
    if effective == 0:
        return score
    if penalty.mode == "halving":
        factor = 0.5 ** effective
    elif penalty.mode == "fraction":
        factor = max(0.0, 1.0 - effective / pose.n_atoms) if pose.n_atoms > 0 else 0.0
    else:
        raise ValueError(f"unknown bump penalty mode {penalty.mode!r} (one of {PENALTY_MODES})")
    return score * factor


def ranking_score(best_score: float, pose: BumpReport | None, penalty: BumpPenalty | None) -> float:
    """The number a row is ranked on: `adjusted_score` of the right base score.

    Without the pose search the base is the ranked `score` (the best conformer's). With it,
    the pose the bumps were counted on is in general a different, lower-scoring pairing,
    and penalising the best score by another pose's bumps would mix two matches: the base
    is then that pose's own score (`BumpReport.score`). With the penalty off this returns
    `best_score` either way, so the pose search never changes a raw-score ranking.
    """
    best_score = float(best_score)
    if penalty is None or not penalty.enabled or pose is None:
        return best_score
    base = best_score
    searched = penalty.pose_search or getattr(penalty, "model", "count") == "overlap"
    if searched and pose.score == pose.score:  # not NaN
        base = float(pose.score)
    return adjusted_score(base, pose, penalty)

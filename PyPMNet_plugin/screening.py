import argparse
from pathlib import Path
import multiprocessing
from functools import partial
import csv
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__))) #plugin_test
from src import pmnet
from src.pmnet import PharmacophoreModel
from src.pmnet.scoring.graph_match import kernel_info, engine_info
from ranking import NORM_MODES, NORM_COLUMN, normalized_score, norm_description
from pose import (bump_report, pose_choice_report, adjusted_score, ranking_score, BumpPenalty,
                  BUMP_DISTANCE, PENALTY_MODES, CLASH_MODELS)
import clash_model


class Screening_ArgParser(argparse.ArgumentParser):
    def __init__(self):
        super().__init__("scoring")
        self.formatter_class = argparse.ArgumentDefaultsHelpFormatter
        cfg_args = self.add_argument_group("config")
        cfg_args.add_argument(
            "-p",
            "--pharmacophore_model",
            type=str,
            help="path of pharmacophore model (.pm | .json)",
            required=True,
        )
        cfg_args.add_argument("-d", "--library_dir", type=str, help="molecular library directory path", required=True)
        cfg_args.add_argument("-o", "--out", type=str, help="result file path", required=True)
        cfg_args.add_argument("--cpus", type=int, help="number of cpus", default=1)

        param_args = self.add_argument_group("parameter")
        param_args.add_argument("--hydrophobic", type=float, help="weight for hydrophobic carbon", default=1.0)
        param_args.add_argument("--aromatic", type=float, help="weight for aromatic ring", default=4.0)
        param_args.add_argument("--hba", type=float, help="weight for hbond acceptor", default=4.0)
        param_args.add_argument("--hbd", type=float, help="weight for hbond donor", default=4.0)
        param_args.add_argument("--halogen", type=float, help="weight for halogen atom", default=4.0)
        param_args.add_argument("--anion", type=float, help="weight for anion", default=8.0)
        param_args.add_argument("--cation", type=float, help="weight for cation", default=8.0)

        bump_args = self.add_argument_group("bump check (pose.py)")
        bump_args.add_argument("--bump_distance", type=float, default=BUMP_DISTANCE,
                               help="ligand heavy atom closer than this (A) to a protein heavy atom = bump")
        bump_args.add_argument("--bump_penalty", choices=("off", *PENALTY_MODES), default="off",
                               help="rank on a bump-adjusted score (adds adj_score); the raw score is kept")
        bump_args.add_argument("--free_bumps", type=int, default=1, help="bumps not penalised")
        bump_args.add_argument("--normalize", choices=NORM_MODES, default="none",
                               help="score normalisation for the ranking (ranking.py): none = raw score")
        bump_args.add_argument("--pose_search", action="store_true",
                               help="pose and bump-check EVERY pairing the scorer visits and keep the one "
                                    "with the highest score x 0.5^bumps (adds pose_score); the raw score "
                                    "is kept, the best-match pose is routinely backwards")
        # NOTE(plugin, 2 Dec 2026): the continuous clash model (clash_model.py). The command
        # line keeps the legacy count by default, so existing scripts give the same numbers;
        # the plugin's own default is "overlap".
        bump_args.add_argument("--clash_model", choices=CLASH_MODELS, default="count",
                               help="count = heavy atoms within --bump_distance (legacy); overlap = "
                                    "E = sum w*max(0, s*(Ri+Rj) - d)^2, key score*0.5^(E/E_half) "
                                    "(adds clash_E, clash_factor)")
        bump_args.add_argument("--e_half", type=float, default=clash_model.E_HALF,
                               help="overlap model: clash energy (A^2) that halves the key")
        bump_args.add_argument("--radius_scale", type=float, default=clash_model.RADIUS_SCALE,
                               help="overlap model: s, contact distance = s x van der Waals sum")
        bump_args.add_argument("--hbond_distance", type=float, default=clash_model.HBOND_DISTANCE,
                               help="overlap model: N/O-N/O pairs are clashes only below this (A)")
        bump_args.add_argument("--flex", choices=clash_model.FLEX_MODES, default="rigid",
                               help="overlap model: protein weights (sidechain = induced-fit tolerance)")
        bump_args.add_argument("--no_rot_scan", action="store_true",
                               help="overlap model: keep the file orientation of 1-2-pair poses")
        bump_args.add_argument("--relax_top_k", type=int, default=0,
                               help="overlap model: rigid relaxation of the top-K poses (0 = off)")
        bump_args.add_argument("--relax_trust", type=float, default=1.0,
                               help="overlap model: feature-RMSD drift allowed to the relaxation (A)")
        bump_args.add_argument("--covalent", action="store_true",
                               help="overlap model: the ligand C/N closest to each free Cys SG may bond "
                                    "(contact distance 1.9 A); disulfide cysteines excluded")


def find_molecule_files(library_path: Path) -> list[Path]:
    """Scoreable files under `library_path`, recursively, sorted.

    Matching is case-INSENSITIVE: `Path.rglob("*.sdf")` is case-sensitive even on macOS,
    so a `LIG.SDF` was counted by the GUI and written by the 3D preparation but never
    scored — the run ended with an empty CSV and no error at all. Sorting also makes the
    order of equally-scoring molecules reproducible between two identical runs.
    """
    return sorted(
        p for p in library_path.rglob("*") if p.is_file() and p.suffix.lower() in (".sdf", ".mol2")
    )


def _read_identity_mol2(path, stem):
    """(name, source) for a .mol2 copied through the preparation untouched.

    A MOL2 has no place to stamp a tag, and its first line is `@<TRIPOS>MOLECULE`, not a
    title — reading it like an SDF put the literal string "@<TRIPOS>MOLECULE" in the
    molecule column of the results table. The title is the line right after that record
    marker.
    """
    name = ""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("@<TRIPOS>MOLECULE"):
                    name = (f.readline() or "").strip()
                    break
    except Exception:
        pass
    return (name or stem), str(path)


def read_identity(path):
    """(name, source) stamped into a prepared SDF by the 3D preparation.

    Plain text parsing on purpose: this runs in every worker, and pulling RDKit in just to
    read two tags would add a heavy import to each spawned process. Falls back to the file
    stem for anything the preparation copied through untouched (e.g. a clean 3D .mol2).
    """
    stem = Path(path).stem
    if str(path).lower().endswith(".mol2"):
        return _read_identity_mol2(path, stem)
    name, source = "", ""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            title = f.readline().strip()
            wanted = None
            for line in f:
                line = line.rstrip("\n")
                if wanted is not None:
                    if wanted == "name":
                        name = line.strip()
                    else:
                        source = line.strip()
                    wanted = None
                    if name and source:
                        break
                elif line.startswith(">"):
                    # RDKit writes the header as ">  <TAG>  (1) " — two spaces and a
                    # molecule index — so match on the tag itself, not on an exact prefix.
                    if "<PYPMNET_NAME>" in line:
                        wanted = "name"
                    elif "<PYPMNET_SOURCE>" in line:
                        wanted = "source"
                elif line.startswith("$$$$"):
                    break  # tags live in the first record
            if not name:
                name = title
    except Exception:
        pass
    return (name or stem), (source or str(path))


# The model of the worker this process is, set once by `_load_worker_model`. [PLUGIN]
#
# Until 4 Nov 2026 the model travelled inside the `partial` handed to the pool, so it was
# pickled by the parent and rebuilt by a worker for EVERY molecule: 410 KB a task, of which
# 389 KB the receptor `pdbblock`. The pickle itself is cheap (1.1 ms against 1.0 ms without
# the block); the real cost was that `pose.protein_index` caches the protein KD-tree on the
# model *instance*, and a freshly unpickled instance has no cache, so every molecule parsed
# the 9,600-line block and rebuilt the tree again (~7 ms, on ~10 ms of scoring for a small
# ligand). Loading the model once per worker makes that cache do what it was written for
# and keeps the per-task payload to the file name. Measured on 200 DEKOIS decoys at 8
# workers: 3-6% less wall time without pose search, 1% with, identical results.
_WORKER_MODEL = None


def _load_worker_model(path):
    """Pool initializer: load the model this worker will score against. [PLUGIN]

    The parent has already loaded the same file (it validates it and derives the weights),
    so a failure here can only come from the disk changing under a running screening.
    """
    global _WORKER_MODEL
    _WORKER_MODEL = PharmacophoreModel.load(path)


def _score_in_worker(file, weight, bump_distance=BUMP_DISTANCE, pose_search=False, penalty=None):
    """`func` against the worker's own model (see `_load_worker_model`). [PLUGIN]"""
    return func(file, _WORKER_MODEL, weight, bump_distance, pose_search, penalty)


def func(file, model, weight, bump_distance=BUMP_DISTANCE, pose_search=False, penalty=None):
    """Score one prepared file. Returns (file, detail, pose, error); error is None on success.

    `detail` carries the best conformer's score (the ranking statistic, see
    `run_screening`), the mean over the conformers (what upstream's `run()` returns) and
    the conformer count, all from ONE tree run. `pose` is the bump check (`pose.BumpReport`)
    on the winning pairing of that same run — or, with `pose_search`, on the best
    `score x 0.5^bumps` pairing among all of them (`pose.pose_choice_report`) — or None
    when there was no match or the check itself failed: the score is the deliverable, a
    pose problem must not turn a scored molecule into an error row. `detail` is the same
    either way: the search only reads the pairings the scorer visited.

    Robust per file: a single unreadable/unscoreable molecule must not crash the run.

    With `penalty.model == "overlap"` (clash_model.py, 2 Dec 2026) the pose is judged by the
    continuous overlap energy instead of the count: with the search, the candidate kept has
    the highest score * 0.5**(E/E_half) (orientation scan and relaxation per the penalty);
    without it, the best-match pose gets its energy. `pose` is then a BumpReport whose
    `energy`/`factor` are set and whose `bumps`/`min_distance` keep the legacy meaning.
    """
    overlap = getattr(penalty, "model", "count") == "overlap"
    try:
        if pose_search:
            ligand, detail, match, candidates = model.scoring_file_detail_candidates(file, weight)
        else:
            ligand, detail, match = model.scoring_file_detail_match(file, weight)
            candidates = None
    except Exception as e:
        msg = str(e).strip() or type(e).__name__  # some exceptions (e.g. AssertionError) have no message
        print(f"[SCREENING] scoring failed for {file}: {msg}")
        return str(file), None, None, msg
    pose = None
    try:
        if overlap:
            params = clash_model.params_from_penalty(penalty)
            if pose_search:
                pose, _chosen = clash_model.pose_choice_report_overlap(model, ligand, candidates, params)
            else:
                pose = clash_model.clash_report_for_match(model, ligand, match, params)
        elif pose_search:
            pose, _chosen = pose_choice_report(model, ligand, candidates, bump_distance)
        else:
            pose = bump_report(model, ligand, match, bump_distance)
    except Exception as e:
        print(f"[SCREENING] bump check failed for {file}: {str(e).strip() or type(e).__name__}")
    return str(file), detail, pose, None


def _ranking_key(item, penalty=None, normalize="none"):
    """Sort key for the results: highest score on top, best conformer's score.

    With the bump penalty OFF (the default) the key is the upstream one — best, then the
    mean, then the file path, so two runs over the same library list equal-scoring
    molecules in the same order; the bump count is only reported. With the penalty ON the
    bump-adjusted score leads and the raw numbers break its ties. `adjusted_score` returns
    the raw score untouched when the penalty is off, so the two cases are one key. With a
    score normalisation (ranking.py) the normalised number leads and the rest break ties.
    """
    filename, detail = item[0], item[1]
    pose = item[2] if len(item) > 2 else None
    ranked = ranking_score(detail.best, pose, penalty)
    return (-normalized_score(ranked, detail, normalize), -ranked, -detail.best, -detail.mean,
            str(filename))


def _ingredient_cells(detail):
    """The columns that say what the score rests on, size-wise (ranking.py)."""
    return (int(getattr(detail, "n_heavy", 0)), int(getattr(detail, "n_clusters", 0)),
            round(float(getattr(detail, "coverage", 0.0)), 3))


def _pose_cells(pose, pose_search=False, overlap=False):
    """The bump columns of a result row (plus `pose_score` with the pose search, and
    `clash_E`, `clash_factor` with the overlap model); empty when there was no pose."""
    n = 2 + (1 if pose_search else 0) + (2 if overlap else 0)
    if pose is None:
        return ("",) * n
    cells = (pose.bumps, round(pose.min_distance, 3))
    if pose_search:
        cells += (pose.score if pose.score == pose.score else "",)
    if overlap:
        energy = float(getattr(pose, "energy", float("nan")))
        factor = float(getattr(pose, "factor", float("nan")))
        cells += (round(energy, 4) if energy == energy else "", round(factor, 4) if factor == factor else "")
    return cells


def _is_overlap(penalty) -> bool:
    return getattr(penalty, "model", "count") == "overlap"


def result_columns(penalty=None, normalize="none"):
    """Header of the results CSV. `adj_score` appears, right after `score`, only when the
    penalty is on, `norm_score` after it only with a score normalisation, and `pose_score`
    after `min_dist` only with the pose search: a column that merely repeats `score` would
    be noise, and the results window finds its columns by name, so the schema may vary.
    With a normalisation on, `n_heavy`, `n_clusters` and `coverage` follow `n_conformers`:
    they are what the normalisation rests on, and the bench evaluates every mode from
    them. The plugin's own runs never switch one on (3 Nov 2026: kept for the bench, out
    of the interface until it has been measured), so their CSV is the schema of before."""
    cols = ["molecule", "score"]
    if penalty is not None and penalty.enabled:
        cols.append("adj_score")
    if normalize != "none":
        cols.append(NORM_COLUMN)
    cols += ["source", "mean_score", "n_conformers"]
    if normalize != "none":
        cols += ["n_heavy", "n_clusters", "coverage"]
    cols += ["bumps", "min_dist"]
    if penalty is not None and penalty.pose_search:
        cols.append("pose_score")
    if penalty is not None and _is_overlap(penalty):
        cols += ["clash_E", "clash_factor"]
    return cols + ["file"]


# How long to wait for one result before checking whether the user asked to stop. Short
# enough that Cancel feels immediate, long enough not to spin.
_POLL_SECONDS = 0.25
# No result at all for this long means a worker died (a SIGSEGV never comes back through
# imap) or is wedged: `pool.map` had no such guard and the run hung forever, with an
# indeterminate progress bar and the Run button disabled until PyMOL was restarted.
# Generous on purpose — a single large, flexible ligand can legitimately take a while.
_STALL_SECONDS = 300.0


def run_screening(
    pharmacophore_model_path: str,
    library_dir: str,
    out_csv_path: str,
    cpus: int = 1,
    weights: dict[str, float] = None,
    prep_failures=None,
    progress_cb=None,
    should_cancel=None,
    bump_penalty=None,
    normalize="none",
):
    """Score a prepared library and write `out_csv_path`.

    progress_cb(done, total): called after each molecule, for a real progress bar.
    should_cancel(): polled while waiting; return True to stop early. On cancel the
    molecules scored so far are still written, so a long run interrupted at 90% is not
    thrown away — the caller is told how many completed.
    bump_penalty: a `pose.BumpPenalty`; None means the default (bump columns at 2.5 Å,
    no penalty, ranking on the raw score).
    normalize: one of `ranking.NORM_MODES`; "none" (the default) ranks on the raw
    ranked number, anything else adds `norm_score` and ranks on it.

    Returns (valid, failures, cancelled); `valid` entries are (file, detail, pose).
    """
    # Loaded here only to fail here: an unreadable model must raise in the parent, where
    # the caller sees it, not inside N workers. The workers load the same file themselves
    # (`_load_worker_model`); the object is not sent to them.
    PharmacophoreModel.load(pharmacophore_model_path)
    penalty = bump_penalty if bump_penalty is not None else BumpPenalty()
    if normalize not in NORM_MODES:
        raise ValueError(f"unknown score normalisation {normalize!r} (one of {NORM_MODES})")

    default_weights = {
        "Cation": 8.0,
        "Anion": 8.0,
        "Aromatic": 4.0,
        "HBond_donor": 4.0,
        "HBond_acceptor": 4.0,
        "Halogen": 4.0,
        "Hydrophobic": 1.0,
    }

    if weights is not None:
        default_weights.update(weights)

    library_path = Path(library_dir)
    file_list = find_molecule_files(library_path)
    print(f"Found {len(file_list)} molecules in {library_dir}.")
    # Say which kernel will score them: the numba import falls back in silence, and a
    # run that is 1.8x slower for that reason should not look like a normal run.
    print(f"[SCREENING] {kernel_info()}")
    for line in engine_info():
        print(f"[SCREENING] {line}")
    if normalize != "none":
        print(f"[SCREENING] {norm_description(normalize)}")

    # The model is NOT in the partial: each worker loads it once (`_load_worker_model`).
    scoring_function = partial(_score_in_worker, weight=default_weights,
                               bump_distance=penalty.threshold, pose_search=penalty.pose_search,
                               penalty=penalty)
    raw = []
    cancelled = False
    stalled = None  # set to a message if the pool stops producing results
    total = len(file_list)
    if progress_cb:
        progress_cb(0, total)

    with multiprocessing.Pool(cpus, initializer=_load_worker_model,
                              initargs=(str(pharmacophore_model_path),)) as pool:
        # imap_unordered + a short timeout, rather than pool.map: map() blocks until the
        # very last result, which makes both progress reporting and cancelling impossible
        # and turns a dead worker into a permanent hang. chunksize stays 1 so `done`
        # advances per molecule — the per-molecule scoring cost dwarfs the extra IPC.
        it = pool.imap_unordered(scoring_function, file_list, chunksize=1)
        waited = 0.0
        while len(raw) < total:
            try:
                raw.append(it.next(timeout=_POLL_SECONDS))
                waited = 0.0
                if progress_cb:
                    progress_cb(len(raw), total)
            except multiprocessing.TimeoutError:
                waited += _POLL_SECONDS
                if waited >= _STALL_SECONDS:
                    stalled = (
                        f"no result for {int(waited)}s after {len(raw)}/{total} molecules "
                        "— a worker process died or stopped responding"
                    )
                    print(f"[SCREENING] {stalled}")
                    pool.terminate()
                    break
            except StopIteration:
                break
            if should_cancel is not None and should_cancel():
                cancelled = True
                print(f"[SCREENING] cancelled by the user after {len(raw)}/{total} molecules")
                pool.terminate()
                break

    valid = [(f, s, p) for (f, s, p, err) in raw if err is None]
    failures = [(f, err) for (f, s, p, err) in raw if err is not None]
    if stalled:
        failures.append((library_dir, stalled))
    # Preparation failures (molecules that never reached scoring), passed in by the
    # caller, are shown too so nothing silently disappears.
    if prep_failures:
        failures += [(str(f), f"preparation: {reason}") for (f, reason) in prep_failures]

    valid.sort(key=partial(_ranking_key, penalty=penalty, normalize=normalize))

    # Columns: the molecule NAME first (what the user recognises), then the score, then
    # where it came from in the original library, then the two numbers that say what the
    # score rests on, and last the prepared file. The last column is the row id used for
    # export and points into the temporary library, which is deleted when the results
    # window closes — `source` is what still resolves afterwards.
    #
    # `score` is the BEST conformer's score. That is the statistic the PharmacoNet paper
    # used for its DUD-E / DEKOIS benchmarks ("the top graph matching score among the
    # conformers", arXiv:2310.00681 §3.1 and §3.2); the released code averages instead,
    # and the average is kept in `mean_score` so the two stay inspectable side by side.
    # Ranking on the best conformer also makes the number independent of the ensemble
    # size — a molecule with one supplier conformer and one with ten are compared on the
    # same footing, up to sampling depth — and makes the pose shown on double click (the
    # best conformer) the one the score actually belongs to. `n_conformers` says how
    # deeply each molecule was sampled.
    #
    # `bumps` and `min_dist` are the bump check (pose.py) on that same best-conformer
    # pose: how many ligand heavy atoms sit closer than BUMP_DISTANCE to a protein heavy
    # atom, and the closest such distance. The score cannot see the scaffold, only the
    # features; these two columns say whether the scaffold fits. They do not enter the
    # ranking. Empty when the molecule had no match (score 0) — there is no pose then.
    #
    # With the bump penalty ON, `adj_score` (score × penalty factor, see pose.py) follows
    # `score` and the rows are ranked on it; `score` itself is still the raw number.
    #
    # With the pose search ON (pose.py, `pose_choice_report`) the pose behind `bumps` and
    # `min_dist` is the best `score × 0.5^bumps` pairing of the run instead of the
    # best-scoring one, which is routinely the molecule placed backwards; `pose_score`
    # (after `min_dist`) is that pairing's own score, and `adj_score`, when on, is that
    # score times the factor (`ranking_score`). `score` is still the raw best.
    #
    # With a score normalisation ON (ranking.py; CLI and bench only, never the plugin's
    # own runs) `norm_score` follows `adj_score`/`score` and the rows are ranked on it;
    # `n_heavy`, `n_clusters` and `coverage` are the ingredients it was computed from.
    columns = result_columns(penalty, normalize)
    with open(out_csv_path, "w", newline="") as w:
        writer = csv.writer(w)
        writer.writerow(columns)
        for filename, detail, pose in valid:    # scored molecules, best first
            name, source = read_identity(filename)
            row = [name, detail.best]
            ranked = ranking_score(detail.best, pose, penalty)
            if penalty.enabled:
                row.append(ranked)
            if normalize != "none":
                row.append(normalized_score(ranked, detail, normalize))
            row += [source, detail.mean, detail.num_conformers]
            if normalize != "none":
                row += [*_ingredient_cells(detail)]
            row += [*_pose_cells(pose, penalty.pose_search, _is_overlap(penalty)), filename]
            writer.writerow(row)
        for filename, err in failures:          # errors, listed at the end
            # A preparation failure never produced a file; its identifier IS the source.
            row = [Path(str(filename)).stem, f"ERROR: {err}"]
            if penalty.enabled:
                row.append("")
            if normalize != "none":
                row.append("")
            row += [str(filename)] + [""] * (len(columns) - len(row) - 1)
            writer.writerow(row)

    state = "cancelled" if cancelled else "completed"
    print(f"Screening {state}: {len(valid)} scored, {len(failures)} errors. -> {out_csv_path}")
    return valid, failures, cancelled

if __name__ == "__main__":
    parser = Screening_ArgParser()
    args = parser.parse_args()
    PharmacophoreModel.load(args.pharmacophore_model)  # validate in the parent; workers load it
    weight = dict(
        Cation=args.cation,
        Anion=args.anion,
        Aromatic=args.aromatic,
        HBond_donor=args.hbd,
        HBond_acceptor=args.hba,
        Halogen=args.halogen,
        Hydrophobic=args.hydrophobic,
    )
    library_path = Path(args.library_dir)
    file_list = find_molecule_files(library_path)
    print(f"find {len(file_list)} molecules")
    print("Library path:", library_path)
    print("Files found:")
    for f in file_list:
        print(" -", f)
    penalty = BumpPenalty(enabled=args.bump_penalty != "off",
                          mode=args.bump_penalty if args.bump_penalty != "off" else "fraction",
                          threshold=args.bump_distance, free_bumps=args.free_bumps,
                          pose_search=bool(args.pose_search), model=args.clash_model,
                          e_half=args.e_half, radius_scale=args.radius_scale,
                          hbond_distance=args.hbond_distance, flex=args.flex,
                          rot_scan=not args.no_rot_scan, relax_top_k=args.relax_top_k,
                          relax_trust=args.relax_trust, covalent=bool(args.covalent))
    f = partial(_score_in_worker, weight=weight, bump_distance=penalty.threshold,
                pose_search=penalty.pose_search, penalty=penalty)
    with multiprocessing.Pool(args.cpus, initializer=_load_worker_model,
                              initargs=(args.pharmacophore_model,)) as pool:
        result = pool.map(f, file_list)

    valid = [(fn, d, p) for (fn, d, p, err) in result if err is None]
    failures = [(fn, err) for (fn, d, p, err) in result if err is not None]
    valid.sort(key=partial(_ranking_key, penalty=penalty, normalize=args.normalize))
    print(norm_description(args.normalize))

    with open(args.out, "w", newline="") as w:
        writer = csv.writer(w)
        header = ["path", "score", "adj_score", NORM_COLUMN, "mean_score", "n_conformers",
                  "n_heavy", "n_clusters", "coverage", "bumps", "min_dist"]
        if penalty.pose_search:
            header.append("pose_score")
        if _is_overlap(penalty):
            header += ["clash_E", "clash_factor"]
        writer.writerow(header)
        for fn, d, p in valid:
            ranked = ranking_score(d.best, p, penalty)
            writer.writerow([fn, d.best, ranked, normalized_score(ranked, d, args.normalize), d.mean,
                             d.num_conformers, *_ingredient_cells(d),
                             *_pose_cells(p, penalty.pose_search, _is_overlap(penalty))])
        for fn, err in failures:
            writer.writerow([fn, f"ERROR: {err}"] + [""] * (len(header) - 2))

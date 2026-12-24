"""Summarise the per-molecule reports of confgen100.py into a CSV and print aggregates."""
import json, glob, os, sys
import pandas as pd
import numpy as np

rep_dir = sys.argv[1] if len(sys.argv) > 1 else "c100_raw_report"
out_csv = sys.argv[2] if len(sys.argv) > 2 else "edrug3d_2118_c100_report.csv"
rows, errs = [], {}
for f in sorted(glob.glob(os.path.join(rep_dir, "*.json"))):
    d = json.load(open(f))
    if f.endswith(".err.json"):
        errs[d["file"]] = d.get("error", "")
    else:
        rows.append(d)
df = pd.DataFrame(rows)
df["error"] = df["file"].map(errs).fillna("")
cols = ["file", "status", "reason", "error", "heavy_atoms", "macrocycle", "records_in_c50",
        "generated", "embed_batches", "embed_random_coords_from_batch", "deadline_hit",
        "dropped_unminimised", "minimise_errors", "not_converged", "stereo_mismatch",
        "forcefield", "symmetry_perms_found", "rmsd_dropped_terminal_atoms",
        "symmetry_perms_truncated_to", "E_min", "window_kcal", "eligible",
        "distinct_0.25A_in_window", "t_final", "selected", "sel_min_rmsd", "sel_median_rmsd",
        "lowestE_min_rmsd", "lowestE_median_rmsd", "sel_max_dE", "sel_median_dE",
        "embed_s", "minimise_s", "rmsd_select_s", "total_s"]
for c in cols:
    if c not in df.columns:
        df[c] = np.nan
df = df[cols].sort_values("file")
df.to_csv(out_csv, index=False)

ok = df[df.status == "ok"]
print(f"molecules: {len(df)}; ok: {len(ok)}; fallback (c50 copy): {(df.status != 'ok').sum()}")
print("fallbacks:", df.loc[df.status != "ok", ["file", "reason", "error"]].to_dict("records"))
print(f"selected == 100: {(ok.selected == 100).sum()}; < 100: {(ok.selected < 100).sum()}")
print("fewer than 100:", ok.loc[ok.selected < 100, ["file", "heavy_atoms", "generated", "selected"]]
      .to_dict("records"))
print(f"generated == 500: {(ok.generated == 500).sum()}; deadline hit: {ok.deadline_hit.fillna(False).astype(bool).sum()}")
print("force fields:", ok.forcefield.value_counts().to_dict())
print(f"stereo-mismatched conformers discarded: {int(ok.stereo_mismatch.sum())} in "
      f"{(ok.stereo_mismatch > 0).sum()} molecules")
print(f"not converged after {4}x1000 iterations: {int(ok.not_converged.sum())} conformers in "
      f"{(ok.not_converged > 0).sum()} molecules")
print(f"window widened beyond 10 kcal/mol: {(ok.window_kcal > 10.0 + 1e-6).sum()}")
full = ok[ok.selected == 100]
lt = full["distinct_0.25A_in_window"] < 100
print(f"molecules with < 100 distinct conformers (0.25 A) in the window (duplicates fill): {lt.sum()}")
q = lambda s: np.round(np.nanpercentile(s, [10, 25, 50, 75, 90]), 3).tolist()
print("percentiles 10/25/50/75/90")
print("  t_final (A)            ", q(full.t_final))
print("  min pairwise RMSD sel  ", q(full.sel_min_rmsd))
print("  median pairwise sel    ", q(full.sel_median_rmsd))
print("  median pairwise lowestE", q(full.lowestE_median_rmsd))
print("  max dE sel (kcal/mol)  ", q(full.sel_max_dE))
print("  median dE sel          ", q(full.sel_median_dE))
print("  total s per molecule   ", q(ok.total_s))
print(f"total CPU time: {ok.total_s.sum() / 3600:.1f} h")
print("written", out_csv)

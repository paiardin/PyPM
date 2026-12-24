"""Score normalisation for the RANKING (ledger B5, B6). [PLUGIN]

The graph-matching score is a sum over the matched feature pairs, so it grows with the
number of features a molecule can offer: measured on one model, butane 2.8, octane 9.3,
dodecane 16.7, eicosane 32.0, while benzene scores 20.3 and naphthalene 63.9 — a C20
alkane outranks benzene by 1.6x on the raw number (ledger B6). Upstream copies
`num_atoms` and `num_rotatable_bonds` into the matcher and never uses them, and
truncates the ligand to its first 20 clusters (B5), so two large molecules are judged
on different subsets of their own pharmacophore.

This module turns the ranked number into a size- or coverage-aware one, from the
ingredients the scorer already reports (`ScoreDetail.n_heavy`, `.n_clusters`,
`.coverage`). The raw `score` is never touched: the normalised number is a column of
its own (`norm_score`), written only when a mode is on, and the rows are ranked on it.

Modes, so the choice is measurable instead of asserted (the DUD-E / DEKOIS bench keeps
the ingredients per molecule, so every mode can be evaluated from one scoring run):

  "none"        the raw ranked number (upstream). Default until the bench has spoken.
  "atoms"       divided by the heavy-atom count: a per-atom score, the strongest size
                correction; favours small fragments.
  "sqrt_atoms"  divided by the square root of the heavy-atom count: half way between
                raw and per-atom, the usual compromise for additive scores.
  "clusters"    divided by the number of ligand feature clusters that entered the
                search (at most 20): a per-feature score, independent of inert atoms.
  "coverage"    multiplied by the weighted fraction of the MODEL's clusters that the
                best pairing matched: rewards molecules that satisfy the pharmacophore,
                penalises those that match a corner of it. Independent of ligand size.

The base the mode is applied to is the number the row would otherwise be ranked on
(`pose.ranking_score`: the raw best score, or the bump-adjusted one with the penalty on).
"""

from __future__ import annotations

import math

NORM_MODES = ("none", "atoms", "sqrt_atoms", "clusters", "coverage")

# key -> (label in the dialog's drop-down, one sentence for the grey line under it and the log:
#         what the number is, and what it is for)
NORM_LABELS = {
    "none": ("Raw score",
             "The PharmacoNet score as it is. It adds up every matched feature pair, so larger "
             "molecules tend to score higher."),
    "atoms": ("Score per heavy atom",
              "Score divided by the heavy-atom count: a binding efficiency. Levels the field for "
              "size; favours small fragments."),
    "sqrt_atoms": ("Score per √heavy atoms",
                   "Score divided by the square root of the heavy-atom count: a milder size "
                   "correction, half way between raw and per-atom."),
    "clusters": ("Score per feature cluster",
                 "Score divided by the number of feature clusters searched: a per-feature score, "
                 "blind to atoms that carry no feature."),
    "coverage": ("Score × model coverage",
                 "Score multiplied by the fraction of the model's hotspots matched: rewards "
                 "satisfying the whole pharmacophore, not a corner of it."),
}

NORM_COLUMN = "norm_score"


def normalized_score(base: float, detail, mode: str = "none") -> float:
    """`base` (the number a row would be ranked on) normalised under `mode`.

    `detail` is a `ScoreDetail`; only `n_heavy`, `n_clusters` and `coverage` are read.
    "none" returns `base` unchanged, so callers need no special case.
    """
    base = float(base)
    if mode == "none":
        return base
    if mode == "atoms":
        return base / max(int(getattr(detail, "n_heavy", 0)), 1)
    if mode == "sqrt_atoms":
        return base / math.sqrt(max(int(getattr(detail, "n_heavy", 0)), 1))
    if mode == "clusters":
        return base / max(int(getattr(detail, "n_clusters", 0)), 1)
    if mode == "coverage":
        return base * float(getattr(detail, "coverage", 0.0))
    raise ValueError(f"unknown score normalisation {mode!r} (one of {NORM_MODES})")


def norm_description(mode: str) -> str:
    """One line for the screening log and the CLI."""
    if mode == "none":
        return "Score normalisation: off (ranking on the raw ranked score)"
    label, meaning = NORM_LABELS[mode]
    return f"Score normalisation: {label} ({mode}) -> ranking on `{NORM_COLUMN}`. {meaning}"

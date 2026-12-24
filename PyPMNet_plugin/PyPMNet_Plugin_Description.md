# PyPMNet — PyMOL Plugin for Protein-based Pharmacophore Modeling & Virtual Screening

> Full technical description of the plugin.
> PyPMNet packages **PharmacoNet** (Seo & Kim, *Chemical Science* 2024) as an
> interactive **PyMOL plugin**, so the whole modeling → editing → screening
> workflow runs from inside PyMOL, driven by a Qt GUI, with no command line
> required. This codebase tracks upstream **PharmacoNet 2.2.0** and adds a set of
> plugin-specific features (GUI, one-click dependency installer, non-destructive
> ligand annotation, per-hotspot editing, macOS stability fixes).
>
> In the article the plugin is called **PyPM**. Files named `ANALISI_*.md`, `PROJECT_REVIEW_*.md`,
> `SCIENTIFIC_VALIDATION_*.md` and `PERFORMANCE_*.md`, the `tests/` and `developer/` folders and the
> backups in `~/PyPMNet_backups` are development material that is not distributed.

---

## 1. What the plugin does

PyPMNet turns a protein structure into a **pharmacophore model** and uses that
model to **score / rank a library of small molecules** (virtual screening).

The scientific pipeline (all from PharmacoNet) is:

1. **Pocket voxelization** — a ~32 Å cubic box (resolution 0.5 Å, 64³ grid) is
   centered on a binding site and turned into a 3D image of the protein pocket.
2. **Deep-learning inference** — a 3D CNN performs *image instance segmentation*
   on the voxelized pocket to detect **hotspots**: points where a ligand could
   form a specific non-covalent interaction (H-bond, salt bridge, π-stacking,
   halogen bond, hydrophobic contact, …).
3. **Pharmacophore model construction** — hotspots become **nodes** in a graph;
   each node carries a pharmacophore type, a 3D center, a radius (tolerance
   sphere), a score, and a density map. Nodes are clustered and linked by
   distance-labeled **edges**.
4. **Virtual screening** — each candidate ligand is scored by **coarse-grained
   graph matching** against the model's nodes/edges, producing a single
   scalar score used to rank the library.

The key idea from the paper: modeling is **protein-based** (a bound ligand is
*not* required — it is only used, when present, to locate the box center), it is
**fast and fully automated**, and the scoring function is a parameterized
analytical function designed for ultra-large-scale screening.

---

## 2. How it appears inside PyMOL

Registered from [plugin.py](plugin.py) via `addmenuitemqt`, the plugin adds a
single **PyPMNet** entry to PyMOL's *Plugin* menu. Opening it:

- **Gates on dependencies first** — [dependencies.py](dependencies.py) checks
  that the heavy scientific packages are importable; if any are missing, the
  installer dialog opens before the main GUI is ever imported.
- **Lazy-imports the heavy code** — `torch`, `rdkit`, `omegaconf`, `molvoxel`
  are only imported *after* the dependency check passes, so the plugin still
  registers cleanly on a fresh PyMOL where nothing is installed yet.

The installer/checker can also be reopened later from the plugin window's
**Help** menu.

**Where things are written (3 Nov 2026).** Models and screenings go to a folder
of the user's, by default `~/Documents/PyPMNet`, remembered in QSettings and
changeable from **Settings > Choose Results Folder…** (**Show Results Folder** reveals it).
Until then everything went to `<plugin>/Results`, inside the PyMOL bundle, where
the Finder does not look and a PyMOL update wipes it. Prepared 3D libraries live
apart, in the platform cache folder (`~/Library/Caches/PyPMNet`), and are reused
between runs (see *Prepared-library cache* under §6). The **File** menu has
**Open Model…** / **Open Recent Model** (a saved model) and **Open Screening
Results…** / **Open Recent Screening** (a past screening, see §5.6); the folder and
the cache sit under **Settings** (4 Nov 2026).

---

## 3. Repository layout

```
plugin_test_260525/
├── plugin.py              # PyMOL entry point; env fixes; dependency gate
├── dependencies.py        # One-click installer (pip/conda) into PyMOL's Python
├── gui.py                 # The entire Qt GUI (~2900 lines) — main workflow
├── modeling.py            # Modeling logic + CLI + run_pharmacophore_model()
├── screening.py           # Screening logic + CLI + run_screening()
├── feature_extraction.py  # CLI: dump PharmacoNet features for DL researchers
├── src/pmnet/             # Core PharmacoNet engine (the "science")
│   ├── module.py          # PharmacoNet class: load weights, run inference
│   ├── pharmacophore_model.py  # PharmacophoreModel / ModelNode / edges / clusters
│   ├── network/           # 3D CNN (detector, heads, feature embedding, builder)
│   ├── data/              # Protein parser, voxelization, token inference
│   ├── scoring/           # Ligand prep + graph-matching scoring function
│   ├── utils/             # Density-map graph, Gaussian smoothing, weight download
│   └── weights/model.tar  # Bundled pretrained checkpoint (offline-ready)
├── utils/
│   ├── visualize.py       # Builds PyMOL sessions / color dictionaries
│   └── parse_rcsb_pdb.py  # RCSB download + ligand detection
├── developer/             # Training-side code (proxy models, dataset, trainer)
├── examples/              # 6OIM protein/ligand + a small screening library
├── Results/               # Per-run output folders (models, sessions, VS results)
├── environment.yml, pyproject.toml, README.md, LICENSE
└── PERFORMANCE_modellazione.md   # Deep-dive on the macOS threading bottleneck
```

---

## 4. Dependency management ([dependencies.py](dependencies.py))

The installer is deliberately lightweight — at import time it pulls in **only**
the Python standard library plus PyQt5 (always shipped with PyMOL), so it is safe
to run *before* the heavy packages exist. It installs into **PyMOL's own Python**
(`sys.executable` / `sys.prefix`).

| Package | Installed by plugin? | Channel | Notes |
| --- | --- | --- | --- |
| **PyTorch** (no version cap since 28 Oct 2026) | yes | pip (Win/Linux: CPU-only index, or the cu128 CUDA index when `gpu_detected()`; PyPI on macOS) | CPU build keeps the download small; with an NVIDIA GPU the CUDA build is installed, and a CPU-only torch already on disk gets a one-click **Reinstall PyTorch (GPU)** |
| **RDKit** (`>=2023.3.1`) | yes | pip | ligand 3D prep & scoring |
| **OmegaConf** (`>=2.3.0`) | yes | pip | reads the network config |
| **MolVoxel** (`>=0.1.3,<0.3`) | yes | pip | molecular voxelization |
| **Numba** (`>=0.59`) | optional | pip | speed-only; falls back to NumPy if absent |
| **Open Babel** | on demand | **conda-forge** on a conda PyMOL, else the official wheels on PyPI (`openbabel>=3.2,<4`; `openbabel-wheel` on Python 3.8/3.9) | usually already bundled with PyMOL; conda into `--prefix sys.prefix` with `--override-channels` and libmamba when present |
| **SciPy**, **Biopython** (`>=1.83`), **tqdm** | only if missing (since 23 Dec 2026) | pip | bundled with the Schrödinger PyMOL, not with every open-source build (VinciMol has no tqdm); SciPy is installed with numpy held at the version PyMOL has |
| numpy, PyQt5, pymol | **no** | — | already bundled with PyMOL (never reinstalled) |
| gdown | no | — | only for downloading weights, which ship with the plugin |

Design details worth knowing:

- **No torch version cap** (was `torch<2.6`): the bundled `model.tar` holds an OmegaConf config
  and score distributions next to the tensors, which torch ≥ 2.6's `weights_only=True`
  default rejects; `PharmacoNet.__init__` now passes `weights_only=False` explicitly
  (trusted, bundled file), so newer torch releases, which are what bring kernels for
  newer GPUs, are no longer blocked.
- **CPU-only torch on purpose** — small, no GPU needed. A CUDA build can be
  installed manually for acceleration.
- **Open Babel: conda first on a conda PyMOL, pip elsewhere** (since 29 Oct 2026).
  conda is run as `python -m conda install --prefix sys.prefix --override-channels
  -c conda-forge --solver=libmamba` (the solver flag only when the plugin exists),
  so the package lands in PyMOL's own prefix whatever conda is active in the
  shell, and the user's `~/.condarc` is neither read for channels nor edited.
  Any other PyMOL gets the Open Babel project's own wheels from PyPI
  (`--only-binary=:all:`, so no compile attempt). Once a method has exited 0 no
  other is run on top of it; afterwards the two modules are imported in a
  **fresh process** of PyMOL's interpreter, which is the only check that tells
  "installed" from "installed where PyMOL does not look".
- Every pip command carries `--no-user`: without it pip silently falls back to
  `~/.local` when PyMOL's folder is not writable, and the package leaks into
  every PyMOL with the same Python. A permission error is reported instead.
- The installer runs `pip`/`conda` in a **background `QThread`**, each command
  in its own process group, streaming output live into a log pane (conda's
  carriage-return redraws collapse to one line) with a grey status line naming
  the phase and the elapsed time. Time limits: 5 min (libmamba) or 10 min
  (classic) for conda's "Solving environment" phase, the one that hangs on
  Schrödinger bundles; 20 min per Open Babel attempt, 60 min for the others. A
  **Stop** button sends SIGINT (Ctrl-Break on Windows), waits 30 s for conda to
  roll back, then SIGTERM, and never SIGKILL; Close while running stops first.
  "Show commands" prints the same commands for a terminal, and a writability
  check on the site-packages folder is still shown up front.

---

## 5. The GUI ([gui.py](gui.py))

The GUI is a set of PyQt5 windows styled with a custom dark "Fusion" palette.
The main window is **`PMNetGUI`** (`QMainWindow`), organized into four sections:
*Pharmacophore Model*, *Select Features*, *Library to screen*, *Run Virtual Screening*.

### 5.1 Pharmacophore modeling — `PharmacophoreDialog`

Opened by **Generate Model**. It lets the user pick a receptor object already
loaded in PyMOL and choose how the **box center** is defined:

| Center mode | How the center is computed | Use case |
| --- | --- | --- |
| **From ligand** | unweighted mean of a bound ligand's atoms | holo structures |
| **From PyMOL selection** | geometric centroid of an arbitrary selection (`cmd.get_coords(...).mean`) | any pocket, residue set |
| **Manual coordinates** | user-typed X/Y/Z | known site / apo proteins |

Notable behaviors:

- **Multiple ligand copies** (e.g. homodimers like 1iep, STI bound ~62 Å apart
  in chains A and B) are enumerated as `(chain, resi, segi)` and the user picks
  **one** copy — averaging all copies would place the box between sites, over no
  real pocket.
- **Alternate ligand conformations** (6 Nov 2026; e.g. saquinavir in 3oxc, altlocs
  A/B at occupancy 0.51/0.49): `cmd.save` would export both sets of atoms, i.e. a
  doubled molecule whose mean is the box center and whose perceived bonds cross the
  two conformers. The copy's altlocs are listed with their occupancy (highest first)
  and the user picks **one**; the exported ligand carries that conformer alone, with
  a blank altloc column, and the choice is recorded in the grey status line and in
  `modeling_notes.txt`. Atoms without an altloc are shared and always kept. The
  receptor is exported as PyMOL holds it (both conformers of any disordered
  residue), as the upstream CLI does.
- **Apo-protein modeling** is fully supported through the selection/manual
  modes, since PharmacoNet only needs a center, not a bound ligand.
- **Live box preview** — an optional checkbox draws the chosen center and the
  32 Å box directly in PyMOL as the inputs change.
- **GPU toggle** — a "Use GPU (CUDA)" checkbox is enabled only when a CUDA
  device is actually detected (`_cuda_available()`); otherwise it is disabled and
  labeled "not available" so the user cannot trigger a CPU/GPU mismatch.
- The receptor (and the single chosen ligand copy, if any) are written to a
  unique `Results/<pdb>_<site>[_N]/` folder, then modeling runs in a background
  **`PMNetRunner`** `QThread` with a live **`PMNetProgressWindow`**. On CPU this
  takes on the order of ~2 minutes per pocket (see §9).

### 5.2 Feature selection & editing

After a model loads, `load_vs_objects` builds a scrollable list in the main
window, **organised by residue** (28 Oct 2026): one row per residue that carries
a feature — a tri-state checkbox with the residue name and a count — and, folded
under it, one row per feature, `#<index>  <interaction>` with the same number
PyMOL shows on the sphere. With a reference ligand only the best feature of each
residue starts selected ([features.py](features.py): a feature the ligand actually
makes first, then salt bridge > H-bond acceptor > H-bond donor > parallel stacking
> T-shaped > cation-π > halogen > hydrophobic, then score); without one everything
is selected.
From here the user can:

- **Toggle individual features** on/off (unchecked features are dropped from the
  model used for screening — so the default selection is what gets screened
  until more are ticked), or a whole residue with its row's checkbox.
- **Select All**, **Reset selection** (back to the default pick: one feature per
  residue with a reference ligand, all of them without) and, at the foot of the
  section, **Reset coordinates** (undoes the X/Y/Z and radius edits, with a count
  of the edited features); plus a two-way **live sync** between the checkboxes
  and PyMOL visibility (a `QTimer` polls PyMOL so hiding an object in the
  viewport updates its checkbox, and vice-versa).
- **Show/Hide Ligand** and **Show hydrogens** (the row under Select All, 2 Dec
  2026): the button switches the reference ligand object (`<prefix>Ligand`) on
  and off; its text follows the object's state in PyMOL, also after a click in
  PyMOL's object panel, and it is greyed out for a model built on a centre
  without ligand. The checkbox draws the hydrogens again (off by default,
  remembered between sessions; see §8).
- **Select by interaction type** (above the cluster bar, 2 Dec 2026): one
  tri-state box per pharmacophore type present in the model (Cation⁺, Anion⁻,
  H-bond donor, H-bond acceptor, Aromatic, Halogen, Hydrophobic). Each box has the
  colour of the type's spheres and the count of its features. A click selects
  every feature of that type, a second click deselects them all; a partly filled
  box means only some are selected (§10.12).
- **Move a hotspot** (edit its X/Y/Z) and **change its radius** through spin
  boxes — the change is mirrored on the PyMOL object immediately.
- **Cluster bar** (ligand-based): when a reference ligand was used, features are
  grouped by ligand relationship (see §5.3) and can be selected in bulk.
- **Residue attribution** ([residues.py](residues.py), 28 Oct 2026): every node
  is tied to the residue that put it there, exactly — the module rebuilds the
  engine's own anchors (one atom, a ring centroid, a side-chain N/O centroid)
  from the receptor PDB the model carries and matches them within 0.01 Å. It is
  recomputed on load, so it works for every saved model and changes no file
  format; a node whose anchor cannot be rebuilt falls back to the nearest atom's
  residue and is flagged `exact=False`. Consumed by the residue-grouped feature
  list, the site view and the aromatic matching rule (plan of 28 Oct 2026).

Crucially, these edits are applied **at node granularity directly to the
generated model** (via `build_edited_model_state`), *not* by re-running the
neural network — so deleting/moving one feature never perturbs the others.
Position overrides are the one case that can trigger a slower map-regenerating
path in the engine (see §7.1).

### 5.3 Non-destructive ligand annotation

A plugin-specific addition (`PharmacophoreModel.tag_nodes_by_ligand`, called from
`PharmacoNet.run` only when a reference ligand is supplied). Each node is
**labeled**, never removed, by asking whether **the ball drawn for it in PyMOL
touches the reference ligand** — reach = the node's own `radius` plus a skin
(`ligand_tag_skin`, default 0.5 Å), so the label always agrees with the picture:

- `match` — shown as **matching ligand** — the ball reaches a ligand feature of
  the **same pharmacophore type**: the ligand genuinely satisfies this point.
- `mismatch` — shown as **different group** — the ball reaches the ligand but only
  a group of another type (e.g. a phosphate under a hydrophobic point): the position
  is filled, the interaction is not formed.
- `unoccupied` — shown as **outside** — the ball reaches no ligand atom: an empty
  sub-pocket.

The stored values keep the `match` / `mismatch` / `unoccupied` vocabulary (models
saved before the labels were renamed stay readable); only the GUI wording changed.

Because the reach follows each node's own radius (0.62–1.47 Å across the models
in `Results/`), a tight feature is judged tightly and a wide one loosely; a flat
tolerance could not do both. The skin exists because zero slack is knife-edge at
these radii — it would turn a π-stacking node 0.98 Å from the ring centroid
(ball 0.91 Å) into a `mismatch` over 0.07 Å.

Each node also stores `ligand_distance` (Å to the nearest ligand heavy atom).
The structure-based model is **untouched** by these tags — they are pure metadata
that only exist for ligand-based runs, and are only serialized when present
(keeping apo models byte-compatible with upstream). For what the plugin changes
in the *scoring*, see §10.

**Aromatic nodes** (28 Oct 2026): the ligand feature is the whole ring, so the
ball "reaches" it through any ring atom, not only the centroid; and the two
stacking kinds also require the right orientation between the ligand ring plane
and the protein ring behind the hotspot ([protein_rings.py](src/pmnet/utils/protein_rings.py)):
parallel within 30° for `PiStacking_P`, 50° or more for `PiStacking_T` (PLIP's
thresholds). A T-shaped ring that reaches a parallel-stacking ball is a
"mismatch". The plane angle is kept as `ligand_ring_angle` and shown in the
caption tooltip. *Open Model File* re-tags a saved model with the current rules
when its ligand file is present.

### 5.4 Library to screen & 3D ligand preparation

One drop-down: the installed ready-made catalogues, **Browse a folder…** (searches
sub-folders too, and the extension test is case-insensitive), **Browse a single
molecule file…**, and the last five browsed libraries (kept in `QSettings`). A status
line under it gives the molecule count and how many are already 3D; **Details…**
opens the catalogue dialog or the path of a browsed library. The count
shown on selection is a fast approximation — it does not open the files, so a
multi-molecule file still counts as one; the true number appears in
`screening.log` as *Molecules prepared*. Before scoring, molecules
are prepared into the **prepared-library cache** (4 Nov 2026:
`~/Library/Caches/PyPMNet/prepared_libraries`, never inside `Results/`) by
`prepare_database_3d`:

- `.smi` / 2D inputs are converted to 3D with **RDKit ETKDG**, generating up to
  *N* conformers (user-configurable, default 10, deterministic random seed,
  RMS-pruned — so the actual count can be lower than *N*).
- Existing 3D structures are, by default, **used exactly as supplied** (one
  conformer or a whole ensemble; Screening Settings, "Use existing 3D
  conformers"). Two other modes exist: *Keep existing and generate more*, which
  keeps the supplier's conformers, generates the missing ones up to the target
  count and truncates longer ensembles, and *Generate all conformers from
  scratch*, which discards the supplier's coordinates. The ranked
  `score` is the **best conformer's** score, which is the statistic the
  PharmacoNet paper used for its benchmarks (arXiv:2310.00681 §3.1); the
  released upstream code averages over the conformers in a file instead, and
  that mean is kept in the `mean_score` column. Ranking on the best conformer
  makes the score independent of the ensemble size, up to sampling depth, which
  `n_conformers` reports — which is why a ready-made 3D catalogue needs no
  top-up.
- **Counterions and solvent are stripped** (largest organic fragment) in every
  branch, including files that are otherwise copied unchanged: a mesylate or
  citrate contributes its own Anion features and used to inflate the score up to
  6×.
- **A file holding several different molecules is split**, one prepared file per
  molecule, grouped by canonical constitution so that a genuine conformer
  ensemble stays a single molecule.
- Per-file failures are collected and surfaced in the results, and the number of
  files written is cross-checked against molecules prepared minus failures, so a
  molecule that disappears mid-way is reported rather than silently lost.
- **Damaged files are cut into records by the plugin itself** instead of being
  trusted to the parser. RDKit's SDF reader skips the record after a broken one,
  and OpenBabel's MOL2 reader drops a damaged record and sometimes the next; a
  `$$$$` or `M  END` missing between two molecules, CR-only line endings, a
  headless or empty MOL2 record, a title that is not UTF-8 — each still ends up as
  a prepared molecule or as its own error row, and an exception halfway through a
  file lists every molecule of that file that was still pending.

**Ready-made catalogues** ([catalogs.py](catalogs.py)). The *Library to screen*
drop-down (and the dialog behind *Details…*) lists the catalogues installed in the plugin's `catalogs/`
folder and in a per-user folder (`~/Library/Application Support/PyPMNet/catalogs/`
on macOS). A catalogue is a folder with a `manifest.json` (name, version, license,
source, citation, molecule and conformer counts) and a `molecules/` folder with
one 3D SDF per molecule and the name on the title line. Choosing one sets the same
`selected_db_path` as *Browse a folder…*, after seeding the library scan
with the manifest's counts so nothing is re-parsed on the GUI thread; the
screening log records the catalogue's identity and license. With the default
conformer mode the records are screened exactly as supplied, so a one-conformer
catalogue needs no 3D generation at all. `python catalogs.py build` turns a vendor
SDF (or `.sdf.gz`) into a catalogue: it splits the file one record per molecule,
fills empty title lines from a name tag, normalises line endings and leaves the
coordinates byte for byte; `--per-file` treats each source file as one molecule
with its records as conformers. A catalogue is then *prepared in place*
(`python catalogs.py prepare`, or `build --prepare`): the plugin's own preparation
runs over `molecules/` once (salts stripped, records RDKit refuses repaired, every
record checked to be 3D) and its output becomes the catalogue, with the settings
and counters recorded in the manifest's `prepared` block. On such a catalogue, in
the default conformer mode, the GUI skips the preparation thread altogether
(`catalogs.screens_as_shipped`): the catalogue's folder is screened directly, as a
borrowed prepared library that is never deleted, nothing is written to the
prepared-library cache, and the screening log reports the counters of the
preparation that built it. Topping up or regenerating conformers still prepares.
The bundled catalogues (PharmacoNet's 1000-molecule example library, **e-Drug3D**
at fifty conformers, the NCI Diversity Set VII) are all prepared in
place; `catalogs/README.md` has the commands to rebuild them. Only
redistributable sources may be bundled — see `ANALISI_cataloghi_pronti.md` §3.1.

### 5.5 Weights dialog

Before a run, `WeightsDialog` exposes the **per-type scoring weights**, the
**CPU count** (multiprocessing), the **conformers-per-molecule**, and the
regenerate-all toggle. Defaults match the paper:

```
Cation 8.0   Anion 8.0   Aromatic 4.0
HBond_donor 4.0   HBond_acceptor 4.0   Halogen 4.0   Hydrophobic 1.0
```

### 5.6 Running the screening & viewing results

`run_virtual_screening` creates a `vs_result_N/` folder, writes a detailed
`screening.log` (source model, removed features, edits, weights, prep counts),
prepares the library, applies any GUI edits to the model, and launches
`VirtualScreeningRunner` (`QThread` → `screening.run_screening`). Scoring runs
across a `multiprocessing.Pool`; a single unscoreable molecule cannot crash the
run — it is recorded as an error row instead.

Results open in **`ResultTableWindow`**: a searchable table of
`molecule, score, source, mean_score, n_conformers, bumps, min_dist` (best
conformer first, errors listed at the end; `adj_score` after `score` with the
bump penalty on, `pose_score` after `min_dist` with the pose search on), with:

- **A bump check per molecule** (`pose.py`). The graph-matching score only sees
  the feature clusters: a molecule whose features fit but whose scaffold runs
  through the protein scores as well as one that fits. So the scorer now hands
  back the winning leaf of the tree run it already does
  (`GraphMatcher.run_detail_match`, one run instead of the two that the
  double-click pose used to cost), the matched feature centres are superposed on
  the model cluster centres (Kabsch), and every ligand heavy atom closer than
  2.5 Å to a protein heavy atom (ATOM records of the model's PDB block, so the
  native ligand, waters and ions left in the receptor file do not count) is a
  `bump`; `min_dist` is the closest such distance. Calibration on 6OIM: the
  native, covalently bound ligand gives exactly 1 bump (the C–S bond), the
  top-ranked ganciclovir gives 8 of 18. By default the columns do **not** enter
  the ranking, and the double-click pose prints the same two numbers. The pose
  is approximate (a handful of feature centres, each tolerated by the scorer to
  about one standard deviation), which is why the threshold sits below true
  contact distance and the count is to be read with the feature RMSD.
- **An optional bump penalty** (Screening Settings, "Steric clash handling",
  "Penalize steric clashes in ranking"). On by default since 5 Nov 2026,
  exponential with no free clash (the dialog's proposal; the command line and
  a run without settings still rank on the raw score). When on, an
  `adj_score` column follows `score` and the table is ranked on it; `score`
  itself stays the raw PharmacoNet number. Because the score has no fixed scale
  across models, the penalty is a factor in [0, 1], not a subtraction:
  *Proportional*, score × (1 − bumps / heavy atoms), size-normalised and gentle;
  or *Exponential*, score × 0.5 per bump, harsh (the default). A free allowance
  (default 0; set it to 1 for the covalent bond of a native ligand) is
  subtracted from the count first, and the bump
  distance is adjustable in the same dialog. On its own the penalty re-ranks on
  the best-feature-match pose; it does not search for a less clashing pose, so a
  bump is evidence against a molecule, not proof it cannot fit — unless the pose
  search below is on.
- **An optional pose search** (same group, "Search all matches for the pose").
  On by default since 5 Nov 2026. The score compares distances between features, never
  positions, so the best-scoring match is routinely the molecule placed
  backwards in the pocket: on the native ligands of 1eve, 6oim and 1ol5 the
  best-match pose sits 4–10 Å from the crystal pose, while the pairing that
  reproduces it is in the same tree, hundreds of places down by score because
  it matches fewer hotspots (`validation/pose_choice_2026-11-02.txt`). When on,
  every pairing the scorer visits is posed and bump-checked
  (`GraphMatcher.run_detail_candidates`, `pose.pose_choice_report`) and the
  pose kept is the one with the highest score × 0.5 per bump: 2–5 Å from the
  crystal on the same complexes. A "fewest bumps, then score" rule was tried and
  rejected (it picked an 8 Å pose on 6oim), as was the proportional penalty
  (too gentle to turn the molecule round). The raw `score` is untouched;
  `bumps`, `min_dist`, the double-click pose and the new `pose_score` column
  (that pairing's own score, usually below `score`) describe the chosen pose,
  and with the penalty on `adj_score` is that score times the factor. Costs
  0.1–0.6 s per molecule against milliseconds for the best-match pose, which is
  why it is opt-in.
- **The clash model** (same group, "Clash model", 2 Dec 2026, §10.13). The default
  is *Overlap (van der Waals)*: a pose is judged by its overlap energy
  E = Σ w·max(0, 0.85·(R_i+R_j) − d)² over ligand–protein heavy-atom pairs (Bondi
  radii; N/O–N/O pairs count only below 2.6 Å). The pose search keeps the candidate
  with the highest score × 0.5^(E/E½) (E½ = 1.0 Å², adjustable), and with the
  penalty on `adj_score` = pose_score × 0.5^(E/E½).
  - *Orient 1–2-feature poses* (on): the orientation of a match on one or two
    features is searched.
  - *Side-chain tolerance* is an option, off. *Covalent ligand* (off) sits under the folded
    *Advanced clash options* row, which opens by itself when the option is on (§10.14).
  - The columns `clash_E` and `clash_factor` follow `pose_score`; `bumps` and
    `min_dist` keep their meaning (heavy atoms within 2.5 Å).
  - *Bump count (legacy)* is the rule described above, kept to reproduce earlier
    runs: a log without the "Clash model" line reopens with it.

- **A tick box per row** — this is the selection that the save/export actions
  read. Ticks are keyed on the molecule path, so they survive a search (which
  rebuilds the table) and rows hidden by the filter stay selected.
- **Select All** (tristate: all / none / partial) covers the rows currently
  listed, so with a search active it only touches the visible subset.
- **Select first N** ticks exactly the top N of the list and unticks the rest —
  the usual top-hits triage, since the list is sorted by score. **Clear
  selection** unticks everything. A counter shows `N of M selected`.
- **Save selected / all results as CSV** and **Export selected / all molecules
  (3D)** out of the prepared library (kept in the cache since 4 Nov 2026; a
  reopened screening falls back on each molecule's source record). The
  "selected" actions carry
  the current count in their label and are disabled while nothing is ticked;
  the "all" actions always cover the whole result set, regardless of the search
  filter. Error rows (never prepared) and molecules whose prepared file is gone
  are counted and reported instead of silently dropped, and an export of more
  than 200 files asks for confirmation first.
- **Click-to-align** — double-clicking a row runs `best_alignment`, computes a
  rigid-body transform (`rigid_transform_3d`) that maps the ligand's matched
  pharmacophore centers onto the model nodes, and loads the ligand into PyMOL in
  its best-scoring pose aligned to the pharmacophore, drawn as sticks without
  hydrogens (§8). With the Overlap clash model, **Refine displayed pose** (§10.15; right end of
  the grey line; on by default, remembered) draws the molecule after a flexible refinement: up
  to 150 different poses proposed by the matches are relaxed in the site, rotatable bonds
  included, and the one of lowest contact energy is shown. The ranking and the CSV do not
  change, and unticking the box draws the pose behind the ranking score.
- **Reopening a past screening** (File > Open Screening Results…, or the recent list, 3 Nov
  2026): the window is rebuilt from `vs_output.csv`, with the model the run used
  (the edited copy in its `vs_result_N` folder) and the weights and bump settings
  read back from `screening.log` (`read_screening_log`), so the double-click
  pose matches the table. The prepared 3D library of the run was temporary and
  is gone: for the pose and for Export the window extracts each molecule's
  source record (`source` column, `file #n`) when it is a 3D SDF/MOL2 record or
  a single 3D file, and explains why not otherwise (2D record, SMILES source,
  file gone).

---

## 6. Core engine (`src/pmnet`)

### 6.1 `PharmacoNet` ([src/pmnet/module.py](src/pmnet/module.py))

Loads the checkpoint, builds the 3D CNN, and runs inference:

- **Weights** default to the bundled `src/pmnet/weights/model.tar` (offline
  ready); upstream 2.2.0 instead downloads to `~/.local/share/pmnet/`.
- `run(...)` is the modeling entry point: `get_center` → `parser.parse`
  (voxelize) → hotspot detection → `PharmacophoreModel.create`. It is extended
  (vs upstream) with `skip_indices`, `hotspot_position_overrides`,
  `hotspot_radius_overrides`, and `ligand_tag_skin` for the GUI; with no
  overrides it is identical to upstream.
- **Tryptophan rings** (`objects.TRP_RING_MODE`, 28 Oct 2026): upstream turns both
  indole rings of a TRP into aromatic tokens (π-stacking parallel / T-shaped,
  cation-π). The plugin's default `"six"` drops the hotspots that sit on the
  pyrrole ring **after** the density maps are generated (`run()`, both paths,
  before the GUI's skips); `"legacy"` is upstream bit-for-bit. Tokens, voxel
  image and ring perception are untouched, and because the mask head mixes the
  hotspots of one segmentation batch (four at a time, on CPU too), dropping the
  finished hotspots rather than the tokens is what keeps every retained node
  identical to the `"legacy"` model. `tests/parity/bench_model.py` honours
  `PMNET_TRP_RING_MODE=legacy` for parity runs.
- **Hydrophobic threshold** (`module.HYDROPHOBIC_THRESHOLD`, 28 Oct 2026): upstream
  keeps only the top 15 % of hydrophobic carbons (0.85), which on an aromatic
  pocket such as 1eve yields none. The plugin's default is `0.75`; the extra
  carbons (relative score in [0.75, 0.85), inside the narrow cavity) are
  segmented in a separate pass and appended after upstream's hotspots, so the
  upstream nodes stay bit-identical and keep their indices. `0.85` restores
  upstream exactly (`PMNET_HYDROPHOBIC_THRESHOLD=0.85` in `bench_model.py`).
- **Hotspot detection** thresholds a per-token score against per-type score
  distributions and a learned **cavity mask** (narrow vs wide for long-range
  interactions), then generates a smoothed 3D **density map** per hotspot.
- `feature_extraction` / `run_extraction` return a typed `PMNetAttr`
  (multi-scale features + hotspot infos) for the DL-researcher API.

**10 interaction (NCI) types** are detected and mapped to **7 pharmacophore
types** (see `INTERACTION_TO_PHARMACOPHORE` / `INTERACTION_TO_HOTSPOT`):
`Hydrophobic, PiStacking_P/T, PiCation_lring/pring, HBond_pdon/ldon,
SaltBridge_pneg/lneg, XBond` → `Hydrophobic, Aromatic, Cation, Anion,
HBond_donor, HBond_acceptor, Halogen`.

### 6.2 `PharmacophoreModel` ([src/pmnet/pharmacophore_model.py](src/pmnet/pharmacophore_model.py))

A pickle-/JSON-serializable graph:

- **`ModelNode`** — `type` (pharmacophore), `interaction_type` (NCI),
  `hotspot_position`, `center`, `radius`, `score`, neighbor/overlap links, plus
  the optional `ligand_status` / `ligand_distance` tags.
- **`ModelEdge`** — a pair of nodes with `distance_mean` / `distance_std`.
- **`ModelNodeCluster`** — grouped nodes of a shared type.
- Saved as **`.pm`** (pickle) or **`.json`** (human-readable; used by the GUI so
  edits can be applied by rewriting the state).
- Scoring entry points: `scoring_file`, `scoring_smiles`, `scoring_pbmol`, and
  the visualization-oriented `best_alignment*`.

### 6.3 Scoring (`src/pmnet/scoring`)

Ligands are represented by their own pharmacophore features and scored by a
**`GraphMatcher`** that performs coarse-grained graph matching between the
ligand's features and the model's nodes/edges, weighted per type. A Numba
fast-path (`match_utils_numba`) accelerates the match, falling back to NumPy
when Numba is absent.

---

## 7. Command-line scripts

The plugin's modules double as standalone CLIs (the GUI calls the same code
paths via `run_pharmacophore_model` / `run_screening`):

```bash
# Pharmacophore modeling
python modeling.py --pdb 6oim
python modeling.py --protein prot.pdb --prefix run1 --ref_ligand lig.pdb
python modeling.py --protein prot.pdb --prefix run1 --center 2 -8 -1   # apo

# Virtual screening
python screening.py -p model.pm --library ./library --out result.csv --cpus 2 \
  --hbd 5 --hba 5 --aromatic 8

# Feature extraction (DL researchers)
python feature_extraction.py --protein prot.pdb --ref_ligand lig.pdb --out feats.pt
```

`modeling.py` also supports RCSB download by PDB code, automatic ligand
detection (`utils/parse_rcsb_pdb.py`), multi-site (`--all`), pattern filtering by
ligand id / chain, and interactive ligand selection.

### 7.1 Editing paths in the engine

`run()` has two internal paths: a **fast path** (no position overrides — matches
upstream exactly) and a **map-regenerating path** used only when hotspots have
been moved, which re-derives density maps from the relocated hotspots. Feature
deletion and radius changes are handled without regenerating maps.

---

## 8. Visualization (`utils/visualize.py`)

Builds PyMOL sessions (`.pse`) and defines the color scheme used both in saved
sessions and in the live GUI:

| Pharmacophore type | Color |
| --- | --- |
| Hydrophobic | orange |
| Aromatic | deeppurple |
| Cation | blue |
| Anion | red |
| HBond acceptor | magenta |
| HBond donor | cyan |
| Halogen | yellow |

`visualize_single` / `visualize_multiple` render the receptor plus each node as
a colored sphere at its center with its tolerance radius.

---

**Since 28 Oct 2026** the scene written by `visualize_single` shows only the
**active site**: the protein object is hidden except the residues within
`site_radius` Å (default 5) of the reference ligand — or, without one, of the
pharmacophore spheres — plus every residue that carries a feature
(`apply_site_view`, built on [residues.py](residues.py)); the radius is the
**Site radius** spinbox on the feature section's top row, remembered between
sessions and applied live to the scene. Each pharmacophore
sphere is **labelled with its node index** (`label_features`), the same number
the plugin list and the object name `…_point<index>` use, and the model's groups
are **folded** in the object panel (`close_model_groups`, called again after
every session load by the GUI).

**Since 2 Dec 2026** the plugin draws **no hydrogens** by default (receptor site,
reference ligand and aligned hit alike). The **reference ligand** is drawn as
**dark-grey lines** (`REFERENCE_LIGAND_COLOR = "grey40"`, `style_reference_ligand`)
and the **aligned hit** of the results window as **sticks only**
(`style_aligned_hit`). Until then `show sticks` was added on top of whatever the
user's PyMOL settings had already shown, e.g. lines with `auto_show_lines on`.
The **Show hydrogens** checkbox of the feature section (QSettings key
`show_hydrogens`, default `SHOW_HYDROGENS_DEFAULT = False`) brings back what was
drawn before: the polar hydrogens of the site residues and every hydrogen of the
two ligands. It redraws the site, the reference ligand and the hit on screen, and
every later pose reads it. The GUI applies the ligand style on every model load,
so sessions saved before 2 Dec 2026 are restyled when they are opened through
the plugin.

## 9. Platform notes: macOS threading & performance

This is the single most important operational caveat, documented in depth in
[PERFORMANCE_modellazione.md](PERFORMANCE_modellazione.md).

**The problem.** On macOS the pip `torch` wheel bundles **Intel OpenMP**
(`libiomp5`), while PyMOL.app ships **LLVM OpenMP** (`libomp`) — and the bundle's
numpy is already linked to `libomp`. With both runtimes live in one process,
starting torch's CPU thread pool causes a **SIGSEGV** the moment
"Generate Pharmacophore" runs.

**The fix.** [plugin.py](plugin.py) sets, *before torch is imported*:

```python
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
```

and [module.py](src/pmnet/module.py) additionally calls
`torch.set_num_threads(1)`. Capping to one thread means the worker pool is never
spawned, so the runtimes cannot collide.

**The cost.** Inference (`create_density_maps`, a 3D CNN over a 64³ volume) is
~99.6% of modeling time. Measured on the 6OIM reference case:

| torch threads | inference time | hotspots | speedup |
| ---: | ---: | ---: | ---: |
| 1 (plugin default) | ~127 s | 15 | 1.0× |
| 8 | ~23 s | 15 (identical) | ~5.5× |

The output is **identical** regardless of thread count — threading is purely a
speed/stability trade-off, and 1 thread is chosen for stability. An
out-of-process workaround using PyMOL's bundled Python was **tested and
rejected** (it reproduces the crash 8/8, because the child still loads numpy→
`libomp` plus torch→`libiomp5`). A real fix would need a separate Python with its
own torch — out of scope. Installing Numba does **not** help here (it only
speeds the 0.43 s voxelization step).

`plugin.py` also discovers and sets `BABEL_LIBDIR` on macOS so Open Babel's
format plugins load from inside PyMOL.app (otherwise pybel crashes with
"not enough values to unpack").

---

## 10. Original tool vs. PyMOL plugin — what changed

This tree tracks **PharmacoNet 2.2.0**. The neural network, the hotspot
detection and the pharmacophore model are equivalent to upstream (byte-identical
model given a fixed seed). The **screening score is not bit-for-bit upstream by
default** — three deliberate departures and one option, listed below, and the
rest of this section is what the plugin *adds on top of* that core.

> **Guiding principle of the port:** the neural network, the hotspot detection
> and the ligand graph construction are **untouched**. New capability is layered
> around them, and code paths that diverge are marked `NOTE(plugin)`. The one
> departure on the modeling side, the tryptophan ring rule (§6.1), sits behind a
> switch whose `"legacy"` value is upstream bit-for-bit, like the scoring ones.

**Where the screening score departs from upstream** (all in `src/pmnet/scoring`
and `screening.py`; each can be switched back for a parity check):

1. **Ranking statistic.** The plugin ranks on the **best conformer's** score,
   which is what the PharmacoNet paper reports using ("the top graph matching
   score among the conformers", arXiv:2310.00681 §3.1 and §3.2). The released
   upstream code averages over the conformers in a file; that mean is still
   computed, unchanged, and written to the `mean_score` column. `run()` and
   `scoring_file` are untouched.
2. **Search mode** (`tree.py`, `SEARCH_MODE`, default `"complete"`). Upstream
   stops exploring the "leave this ligand cluster unmatched" branch once a path
   has five matches, with the bound aggregated over all conformers. That made
   one conformer's score depend on which other conformers were in the file
   (measured: 9 of 10 imatinib conformers collapsed to exactly 0 on `6oim_GDP`)
   and truncated the search for large ligands even with one conformer
   (atorvastatin 66.4 → 141.5). `"complete"` always explores the skip branch,
   bounded by `NODE_BUDGET` (200 000 nodes per molecule, after which it degrades
   to `"conformer_aware"` and the molecule is flagged `truncated`).
   **Consequence:** scores for ligands with roughly six or more matchable
   clusters are higher than upstream's; small ligands are bit-identical.
   `SEARCH_MODE = "legacy"` reproduces upstream exactly
   (`tests/score_baseline.py --mode legacy`). The enrichment published for
   PharmacoNet was measured with upstream's bound. The effect of `"complete"` alone
   was not measured; the defaults of the plugin as a whole are compared with the
   settings of PharmacoNet in the article on PyPM (Supplementary Table S5). See `ANALISI_pipeline_screening.md`
   A1a and `PROJECT_REVIEW_2026-10-10.md` F4-2 … F4-5, F4-9.
3. **Ligand perception** (`ligand_utils.py`, `PERCEPTION_MODE`, default
   `"legacy"` since 3 Nov 2026, i.e. **upstream bit-for-bit**; `"corrected"`
   and `"refined"` are options). Upstream's guanidine predicate (PLIP's) accepts any carbon
   with three nitrogen neighbours, one of them terminal, so every aromatic
   carbon between two ring nitrogens that carries an NH2 became a weight-8
   Cation: 2-aminopyrimidine, melamine, lamotrigine, guanine and every
   guanosine nucleotide (measured on `6oim_GDP`, best of 5 conformers: melamine
   436 → 78, acyclovir 207 → 85, GDP itself 1138 → 777). These are neutral at
   pH 7 (conjugate-acid pKa 3–5). `"corrected"` keeps the Cation for acyclic
   and non-aromatic guanidines and for the 2-aminoimidazole pattern (pKa 8.5),
   and rejects aromatic six-membered azines, amino-triazoles and
   amino-tetrazoles; no other predicate changes. **Consequence:** ligands with
   that chemotype score lower than upstream's; everything else is
   bit-identical. **Why the default went back to `"legacy"`:** the DEKOIS 2.0
   and DUD-E benchmark (`SCIENTIFIC_VALIDATION_2026-10-21.md` §1b, §2) showed
   `"corrected"` losing on the targets whose hotspots encode PLIP's cation rule
   (DEKOIS paired AUROC −0.008, 50 targets down; DUD-E A2A AUROC 0.72 → 0.61,
   EF1 % 14.7 → 0.2): the network was trained on PLIP labels, so the only
   ligand predicate consistent with its hotspots is PLIP's. The chemistry can
   only win on the model side (retraining), which is out of scope.
   `tests/score_baseline.py --perception corrected|refined` forces an option;
   `--mode legacy` forces the legacy search together with legacy perception.
   Every run writes the engine it used (`Ligand perception:` and `Tree search:`
   lines in `screening.log` and on the CLI; the *Ranking* row of the Screening
   Settings summary says the same). See `ANALISI_pipeline_screening.md` A18 and
   the 3 Nov 2026 block, and `PROJECT_REVIEW_2026-10-10.md` F4-1.
4. **Ligand preparation** (`prepare_ligands.py`, plugin-only): desalting,
   stereo enumeration, record repair and conformer generation all happen before
   upstream's scorer sees the file. Upstream expects ready 3D input and does
   none of this.
5. **Feature weights** (`graph_match.py`, `WEIGHT_MODE`, default `"legacy"`,
   i.e. upstream; `"linear"` is an option, 3 Nov 2026). Upstream's kernels
   weight every matched pair of features by the *product* of the two weights,
   and the normalisation they spell out cancels, so the score is quadratic in
   the weights: doubling every weight multiplies the score by 4, and with the
   defaults a cation–cation distance counts 64 times a hydrophobic one, not 8.
   `"linear"` hands the kernels the square root of each weight (a pair weighs
   the geometric mean, the score is homogeneous of degree one, the defaults
   read as the paper's 8 / 4 / 1). It changes 180 of the 210 baseline measures
   and the ranking, so it stays an option until the DUD-E / DEKOIS benchmark
   has measured it (`PMNET_WEIGHT_MODE=linear` for `tests/parity/`,
   `tests/score_baseline.py --weight_mode`). Independently of the mode, a
   weight of 0 now switches a type off instead of producing `inf × 0 = NaN`
   (ledger B4); positive weights are bit-identical to upstream. The *Feature
   weights* line of `screening.log` and the tooltip of the weights group say
   which rule is in force. See `ANALISI_pipeline_screening.md` B3, B4 and the
   3 Nov 2026 blocks.
6. **Matching** (`tree.py`, `MATCH_MODE`, default `"legacy"`, i.e. upstream;
   `"injective"` is an option, 3 Nov 2026). Upstream lets two ligand clusters
   be paired with the same model cluster, so one hotspot is counted twice
   whenever a molecule carries two nearby groups of the same type, and the
   pose receives two identical model points. `"injective"` drops a model
   cluster from the candidates of every deeper ligand cluster once a path has
   taken it; the tree is a subset of upstream's, so no score rises and a
   molecule without repeated groups is bit-identical. Measured on the 210
   baseline scores: 117 fall (median −52 %), 14 to zero — naphthalene, DMSO
   and caffeine on models with a single hotspot of the right type, which
   upstream scored by pairing both groups with that one hotspot. Stays an option until the
   benchmark has measured it (`PMNET_MATCH_MODE=injective`,
   `tests/score_baseline.py --match_mode`); the *Matching* line of
   `screening.log` says which rule was used. See `ANALISI_pipeline_screening.md`
   B1 and the 3 Nov 2026 block.
7. **Score normalisation** (`ranking.py`, plugin-only, 3 Nov 2026; off by
   default). The raw score is a sum over matched feature pairs, so it grows
   with the molecule (an alkane C20 outscores benzene) and flattens past the
   20 ligand clusters upstream searches. The scorer now reports, from the same
   tree run, the heavy-atom count, the number of ligand clusters searched, the
   pairs of the best pairing and the weighted fraction of the model's clusters
   it covered (`ScoreDetail.n_heavy`, `.n_clusters`, `.n_matched`,
   `.coverage`). `--normalize` on the CLI (and `run_screening(normalize=)`)
   ranks on `norm_score` = the ranked number divided by the heavy atoms, by
   their square root, by the clusters searched, or multiplied by the model
   coverage, and writes the three ingredients as columns; `score` stays raw.
   **Not in the plugin's interface**: the dialog control was built and taken
   out the same day, until the DUD-E / DEKOIS bench has measured the modes;
   the plugin's own runs write the CSV of before. The bench CSVs
   (`tests/parity/plugin_score.py`) carry the ingredients, so every mode is
   evaluated from one scoring run. See `ANALISI_pipeline_screening.md` B5, B6
   and the 3 Nov 2026 block.

### 10.1 At-a-glance comparison

| Aspect | Original PharmacoNet 2.2.0 | PyPMNet plugin |
| --- | --- | --- |
| **Delivery** | Python package / CLI scripts; separate GUI (OpenPharmaco) | Native **PyMOL plugin**, runs inside PyMOL's process |
| **Install** | Manual `conda create` + `pip install` | **One-click installer** into PyMOL's own Python |
| **Interaction** | CLI flags + `input()` prompts | Full **PyQt5 GUI** wired to the PyMOL viewport |
| **Model weights** | Downloaded to `~/.local/share/pmnet/pmnet.tar` | **Bundled** `src/pmnet/weights/model.tar` (offline) |
| **Box center** | ref-ligand path or `--center` X Y Z | ligand / **PyMOL selection** / manual, with copy picker + live preview |
| **Apo proteins** | via `--center` only | first-class (selection or manual mode in the GUI) |
| **Editing a model** | not available | **skip / move / re-radius** individual hotspots |
| **Ligand context** | none in the model | **non-destructive `match/mismatch/unoccupied` tags** |
| **Ligand prep** | expects 3D `.sdf`/`.mol2` | **RDKit ETKDG** 3D-gen + `.smi` support + conformer control |
| **Libraries** | user-supplied folder | folder, single file, or a **ready-made catalogue** with manifest (bundled or per-user) |
| **Screening robustness** | a bad file can abort the run | per-file isolation; failures reported, run continues |
| **Results** | CSV on disk | **interactive table** + click-to-align pose in PyMOL |
| **macOS** | not specifically handled | **OpenMP + OpenBabel** fixes to avoid a hard crash |

### 10.2 Packaging & installation (new)

- **PyMOL plugin entry point** — [plugin.py](plugin.py) registers the tool with
  `addmenuitemqt` and gates the heavy GUI behind a dependency check, lazy-importing
  `torch`/`rdkit`/etc. only after they exist. The original is invoked as
  `python modeling.py …` / `python screening.py …` from a shell.
- **One-click dependency installer** — [dependencies.py](dependencies.py) is a
  self-contained wizard (stdlib + PyQt5 only) that pip/conda-installs the missing
  packages into PyMOL's interpreter, with a live log, "show commands", and a
  writability check. Upstream expects the user to build a conda env by hand.
- **Bundled offline weights** — `PharmacoNet.__init__` defaults to the
  plugin-shipped `weights/model.tar`; upstream 2.2.0 downloads to
  `~/.local/share/pmnet/`. ([module.py:78](src/pmnet/module.py))
- **Releases** (the `# Version:` header of [__init__.py](__init__.py), a zip with one
  top-level `PyPMNet_plugin/` folder for Plugin Manager > Install New Plugin; the
  engine stays PharmacoNet 2.2.0):
  - 2.2.0, 16 Nov 2026: the plugin as ported, with the Undo-recorder fix.
  - 2.3.0, 2 Dec 2026: pH 7.4 charges and observed polar features (§10.10); display
    defaults, Show/Hide Ligand and Show hydrogens (§10.11). The four bundled catalogues
    are ionized at pH 7.4.
  - 2.4.0, 3 Dec 2026: Select by interaction type (§10.12); the continuous clash model as
    default (§10.13); the refined displayed pose and *Advanced clash options* (§10.14).
    Rebuilt 23 Dec 2026: SciPy, Biopython and tqdm are checked and, where missing,
    installed (§4); before, the plugin stopped with "No module named 'tqdm'" on a PyMOL
    without it. The message shown when the plugin cannot load names a missing module.
    Nothing else changed.
  - 2.5.0, 23 Dec 2026: the displayed pose is now refined flexibly (§10.15, new file
    [pose_refine.py](pose_refine.py)). Models, scores, ranking and CSV are those of 2.4.0.
    `molvoxel` is required at 0.2.0 or later: the 0.1.x releases on PyPI lack a symbol the
    protein parser imports.

### 10.3 Graphical workflow (new)

The entire [gui.py](gui.py) is plugin-only. It replaces upstream's interactive
CLI (`input("ligand number: ")`, manual center prompts) with:

- The **modeling dialog** (receptor picker, three center modes, multi-copy ligand
  disambiguation, live 32 Å box preview, CUDA gating).
- The **feature list** with per-node checkboxes, cluster bar, and **two-way live
  sync** to PyMOL object visibility (`QTimer`).
- The **weights / CPUs / conformers dialog**.
- The **results table** with search, per-row tick boxes (Select All / Select
  first N), selection-driven save & export, and click-to-align.

### 10.4 Model editing at node granularity (new)

`PharmacoNet.run` is extended (`NOTE(plugin)`) with `skip_indices`,
`hotspot_position_overrides`, `hotspot_radius_overrides`
([module.py:119](src/pmnet/module.py)):

- With **no overrides** it takes the *original fast path* — bit-for-bit upstream
  behavior.
- **Deleting features** and **changing radii** are applied to the serialized JSON
  state (`build_edited_model_state` in `gui.py`) **without re-running the
  network**, so untouched nodes keep identical geometry.
- **Moving a hotspot** triggers a refactored path that regenerates only the
  affected density maps; to support it, [parser.py:28](src/pmnet/data/parser.py)
  now exposes `resolution`/`size` so the GUI can map Å → voxel coordinates.

### 10.5 Non-destructive, type-aware ligand annotation (new)

`PharmacophoreModel.tag_nodes_by_ligand`
([pharmacophore_model.py:198](src/pmnet/pharmacophore_model.py)) labels each node
`match` / `mismatch` / `unoccupied` and records `ligand_distance`, **only** when a
reference ligand is supplied. The structure-based model and the score are
untouched — it is pure metadata driving the GUI's cluster bar. To stay
**upstream-compatible**, `ModelNode.get_kwargs` serializes these fields *only when
present*, so apo models keep the exact upstream state format.

### 10.6 Ligand preparation & robust screening (new / hardened)

- **3D generation** — `prepare_ligands.py` converts 2D/`.smi` inputs to 3D with
  RDKit **ETKDG** (configurable conformer count, deterministic seed, RMS pruning),
  into the prepared-library cache, never under `Results/`. Upstream expects
  ready-made 3D `.sdf`/`.mol2`.
- **Prepared-library cache** (4 Nov 2026, `prep_cache.py`) — the prepared
  library is kept and reused when the source library (every molecule file's
  relative path, size and mtime), the three conformer settings and the
  preparation code + RDKit version are all the same; the ETKDG seed is fixed, so
  the reused files are byte-identical to what a new preparation would write and
  no result changes. Screening the same catalogue against another model, or
  again after changing features, weights or penalties, skips the preparation
  (43 min for 10,000 already-3D molecules, 17 h in regeneration mode, measured).
  `screening.log` says `Prepared library: reused from cache (prepared <date>,
  N molecules)`. Capped at 2 GB, least recently used out first; **Settings > Clear
  Prepared Library Cache…** lists and deletes; `PYPMNET_PREP_CACHE=0` disables.
- **Failure isolation** — [screening.py](screening.py) wraps each molecule in
  try/except; an unreadable/unscoreable file becomes an `ERROR:` row instead of
  aborting the whole pool, and preparation failures are surfaced too.

### 10.7 Interactive results & pose visualization (new)

`ResultTableWindow` plus `rigid_transform_3d` / `best_alignment` let the user
double-click a hit and load it into PyMOL in its best-scoring pose, aligned to the
matched pharmacophore nodes — or, with the pose search on, in the least-clashing
pose among all matches (`pose.pose_choice_report`), the same one the `bumps` and
`pose_score` columns describe. There is no equivalent in the CLI tool.

### 10.8 macOS stability fixes (new)

- **Duplicate-OpenMP crash** — pip torch (`libiomp5`) + PyMOL (`libomp`) in one
  process would SIGSEGV. [plugin.py](plugin.py) sets `KMP_DUPLICATE_LIB_OK=TRUE`
  and `OMP_NUM_THREADS=1` before torch loads, and [module.py:36](src/pmnet/module.py)
  adds `torch.set_num_threads(1)`. Cost: ~5.5× slower inference, identical output
  (see §9).
- **OpenBabel discovery** — `plugin.py` finds and sets `BABEL_LIBDIR` inside
  PyMOL.app so pybel's format plugins load.

### 10.9 Compatibility shims kept for the port

These exist purely so the plugin's surrounding code keeps working against the
2.2.0 internals:

- **`src/pmnet/__init__.py`** re-exports `PharmacophoreModel`
  ([__init__.py:1](src/pmnet/__init__.py)); upstream 2.2.0 removed this re-export
  and expects `from pmnet.pharmacophore_model import …`.
- **`torch.load(..., weights_only=False)`** on the bundled `model.tar`
  ([module.py](src/pmnet/module.py)) — torch 2.6 flipped the default, which
  breaks that checkpoint; the explicit argument replaced the former `torch<2.6`
  pin on 28 Oct 2026.
- **`feature_extraction` returns a typed `PMNetAttr`** in 2.2.0 (it was a
  `(features, infos)` tuple in 2.1.2); the CLI unpacks `.multi_scale_features` /
  `.hotspots` accordingly ([feature_extraction.py:66](feature_extraction.py)).
- The known upstream bug `tokens[0, 2] += 5` (which corrupted hotspot 0's box)
  has been removed from `create_density_maps` / `_find_hotspots`
  (see [PERFORMANCE_modellazione.md](PERFORMANCE_modellazione.md) §6).

### 10.10 Electrostatics: pH-dependent charges and observed polar interactions (2 Dec 2026)

Two problems reported by A. Paiardini, two changes, both ON by default.

**1. Charges at pH 7.4, in the files and in the scoring.**
- [src/pmnet/scoring/ionization.py](src/pmnet/scoring/ionization.py) puts a molecule in
  its ionisation state at a pH (default 7.4): OpenBabel's pH model (`CorrectForPH`,
  applied as proton moves only) plus a table of corrections, each with a pKa compared with
  the pH. The table fixes OpenBabel's errors: one proton per piperazine/ethylenediamine,
  biguanides +1, tetrazoles. It also makes cyano/sulfonyl/heteroaryl guanidines,
  amidoximes, aminals and fluorinated amines neutral. It adds the groups OpenBabel misses:
  acylsulfonamides and sulfonylureas, sulfa drugs, glitazones, 4-hydroxycoumarins,
  nitrophenols, 4-aminopyridines/quinolines and 2-aminoimidazoles.
  Tested on a 64-molecule panel and on all of e-Drug3D, and idempotent.
- **Preparation** (`prepare_ligands.CHARGE_MODEL = "ph"`) writes records in that state
  instead of neutralising them. Ibuprofen is a carboxylate without its acidic H, and
  lidocaine an ammonium with its N-H. Heavy atoms keep their coordinates; only the moving
  hydrogens are removed or added. Stereoisomers are enumerated on the neutral form, so a
  chiral `[NH+]` is not split into two rows. `"neutral"` restores the old convention.
  The prepared-library cache key includes `ionization.py`.
- **Perception** (`ligand_utils.PERCEPTION_MODE = "ph"`, new default) recomputes the same
  state from the heavy-atom graph and types Cation/Anion from the formal charges. As a
  result primary and secondary ammoniums, amidinium, tetrazolide and acylsulfonamide are
  charged; carboxylates have no donor, and an N+-H is a donor, not an acceptor. The
  scoring therefore does not depend on how a file is charged; measured, identical scores
  on the neutral and the ionised e-Drug3D. `legacy`/`corrected`/`refined` remain
  selectable and are now typed on the neutral form, which reproduces earlier screenings.
  Caveat: aromatic amino-azines (guanine, 2-aminopyrimidine) are neutral here as in
  `corrected`, which lowered AUROC on DEKOIS 2.0 (see `ligand_utils.py`).
- **Catalogues**: `catalogs.py ionize --catalog <id>` ionises a prepared catalogue in
  place (charges and moving H only, no regrouping; files whose conformers disagree are
  left untouched) and stamps the manifest (`prepared.charge_state`,
  `prepared.ionised_in_place`). The four bundled catalogues were ionised on 2 Dec 2026:
  1254/2124 e-Drug3D molecules, 682/2662 NCI and 716/1016 example molecules changed
  state, no file was left out, and molecule and record counts are unchanged. The neutral
  originals are in `~/PyPMNet_backups/catalogs_neutral_before_ionisation_2026-12-02.tar.gz`.

**2. Observed polar interactions of the reference ligand** (`module.OBSERVED_RESCUE`).
- On holo structures the network drops interactions the crystal shows. The bidentate
  ibuprofen-Arg120 salt bridge of 1EQG scores at the 43rd percentile against a 70th
  threshold. With a reference ligand, the protein tokens it engages are now added even
  below the threshold ([src/pmnet/observed.py](src/pmnet/observed.py)). The criteria are
  PLIP's: salt bridge <= 5.5 A between charge centres; cation-pi <= 6.0 A with offset
  <= 2.0 A; H-bond <= 3.5 A heavy-atom distance with X-D...A and Y-A...D >= 90 degrees.
- They are added in a separate pass appended after the extra hydrophobic hotspots, so
  every network node keeps its index (verified on five holo models: geometry identical).
  The density comes from the network when its map lies on the ligand group (<= 1.5 A),
  otherwise it is a 1 A sphere on the group.
- Nodes carry `origin="observed"` and an `origin_note` (residue, distance, network score,
  density source). The feature list shows them as "(observed)" with that note as tooltip.
- Added on 2 Dec 2026: 1EQG +3 (Arg120 salt bridge, Arg120 NH2 and Tyr355 OH H-bonds),
  1IEP +1 (Thr315), 2AIQ/BEN +2 (Asp189, Thr190), 2AIQ/ACT +3, 1EVE 0.

**Retrospective check** (1EQG, 31 NSAID entries among the 2124 e-Drug3D molecules, GUI
default feature selection):

| Ranking | AUROC before -> after | EF5% before -> after | Ibuprofen rank before -> after |
|---|---|---|---|
| Raw score | 0.571 -> 0.826 | 0.0 -> 0.6 | 1052 -> 299 |
| Score per sqrt(heavy atoms) | 0.649 -> 0.874 | 0.0 -> 6.5 | 771 -> 136 |

EF1% stays 0: the top 1% is taken by large anions, mostly phosphorylated metabolites.

**Revert**: `OBSERVED_RESCUE = False` (module.py), `PERCEPTION_MODE = "legacy"`
(ligand_utils.py), `CHARGE_MODEL = "neutral"` (prepare_ligands.py). The pre-change code is
in `~/PyPMNet_backups/PyPMNet_code_before_electrostatics_2026-12-02.tar.gz`.

### 10.11 Display defaults: hit as sticks, reference ligand as grey lines, no hydrogens (2 Dec 2026)

Requested by A. Paiardini before the 2 Dec 2026 release.

| | Before | Now |
|---|---|---|
| Aligned hit (double click in the results) | `show sticks` added to PyMOL's default representation (lines and sticks with `auto_show_lines on`) | sticks only (`style_aligned_hit`) |
| Reference ligand `<prefix>Ligand` | PyMOL default (lines, element colours) | dark-grey lines, `grey40` (`style_reference_ligand`) |
| Hydrogens | polar H of the site residues; every H of both ligands | none; the **Show hydrogens** checkbox restores the previous display |
| Reference ligand on/off | PyMOL object panel only | **Show/Hide Ligand** button in the feature section |

Code: [utils/visualize.py](utils/visualize.py) has the constants `REFERENCE_LIGAND_COLOR` and
`SHOW_HYDROGENS_DEFAULT`, the helpers `_hydrogen_filter`, `style_reference_ligand` and
`style_aligned_hit`, and `apply_site_view(..., show_hydrogens)`; it calls them in
`visualize_single` and `visualize_multiple`. [gui.py](gui.py) has the row with the button and
the checkbox, `stored_show_hydrogens`, `_apply_ligand_style`, `_on_hydrogens_toggled`,
`_toggle_reference_ligand` and `_refresh_ligand_button`, with hooks in `load_vs_objects`,
the PyMOL sync tick and `_draw_pose`. Every scene change runs with PyMOL's Undo recorder
paused (`pymol_undo_paused`).

Checked headless on 1EQG (PyMOL 3.1.4.1, offscreen Qt, the user's pymolrc), on the
development copy and again on the installed plugin:

- File > Open Model draws the reference ligand as lines on all 15 heavy atoms, colour
  `grey40`, and no stick on it.
- An old session is restyled from element colours to `grey40` when the GUI loads it.
- The button goes Hide → Show → Hide and follows a toggle made in PyMOL's object panel.
- The hit (ibuprofen from e-Drug3D) shows sticks on its 15 heavy atoms, no lines, and none
  of its 17 hydrogens.
- With hydrogens added to the site, the default draws none of the 588; Show hydrogens
  draws 34 polar ones (no C–H) and the 17 of each ligand, also on a new pose; switching it
  off removes them all.
- The choice is stored and read back by a new window, and the Undo mode is restored
  afterwards.

**Ray-traced pictures**: with `ray_trace_mode 1` and `ray_trace_color front` on the
plugin's black background, PyMOL outlines the thin lines in white, so the reference ligand
looks lighter in ray-traced images than on screen. `ray_trace_mode 0`, or a white
background, keeps it dark grey.

**Revert**: `SHOW_HYDROGENS_DEFAULT = True` shows hydrogens by default again, and
`REFERENCE_LIGAND_COLOR` sets another colour. The pre-change files are in
`~/PyPMNet_backups/PyPMNet_code_before_display_2026-12-02.tar.gz`.

### 10.12 Select by interaction type (2 Dec 2026, after release 2.3.0)

Requested by A. Paiardini: a panel above the feature list that selects or deselects all
the features of one kind, e.g. the charged ones, the hydrophobic ones or the H-bonds.

- **Grouping**: by the ligand-side pharmacophore type `node.type`, the same type that
  colours the sphere in PyMOL and the swatch in the list
  (`features.PHARMACOPHORE_TYPES`, `pharmacophore_type`, `type_label`, `type_order`). The
  engine's interaction types fall into the seven groups as follows:

  | Group | Interaction types |
  |---|---|
  | Cation⁺ | salt bridge (ligand cation), cation–π (ligand cation) |
  | Anion⁻ | salt bridge (ligand anion) |
  | H-bond donor | `HBond_ldon` |
  | H-bond acceptor | `HBond_pdon` |
  | Aromatic | both π-stackings, cation–π (ligand ring) |
  | Halogen | halogen bond |
  | Hydrophobic | hydrophobic |

  Only the types present in the model are shown, four per row, each with its count.
- **Behaviour**: a click selects every feature of the type, or deselects them all when
  they already are (`_toggle_type`). It does so through the feature checkboxes themselves,
  so PyMOL, the residue rows, the cluster toggles, Reset selection and the screened model
  follow exactly as for one click per feature. The box shows all / some / none
  (`_refresh_type_checkboxes`, called from `_refresh_aggregates`), so it also follows
  single clicks, Select All, Reset selection and toggles made in PyMOL's object panel.
- **Checked headless** (offscreen Qt, installed plugin), on the 2AIQ model with all seven
  types and on 1EQG:
  - order and counts match the model, and the initial states match the default
    selection;
  - H-bond donor: one click selects 5/5 and enables their 5 spheres; a second click
    deselects 0/5, disables the spheres and puts all five among the features left out of
    the screening;
  - a single hydrophobic feature switched off by hand gives "some";
  - Select All gives "all" everywhere, and Reset selection restores the initial states;
  - an anion feature switched off in PyMOL's panel gives Anion "some" (2/3).

**Revert**: the pre-change `gui.py` and `features.py` are in
`~/PyPMNet_backups/PyPMNet_code_before_type_panel_2026-12-02.tar.gz`.

### 10.13 Continuous clash model as default (2 Dec 2026, after release 2.3.0)

A. Paiardini: "the pose position is too sensitive to the clash threshold (2.5 Å, exponential
penalty)"; he asked for a model closer to the physics of binding that still allows for induced
fit and imperfect poses. The study (proposta_modello_clash_PyPMNet_2026-12-02.md, version 6)
was made on a copy of the code. Its numbers are on the plugin's GUI default model of 1EQG
against e-Drug3D c50 (31 NSAID entries) and on five holo complexes.

**Diagnosis.** The count is a step function of its threshold:

- ±10 % on 2.5 Å moved 49–51 % of the chosen library poses by more than 2 Å (62 % at ±20 %);
- imatinib on 1IEP went from 2.48 to 12.90 Å between 2.20 and 2.25 Å (reproduced with
  `pose.pose_choice_report` itself);
- in 89 crystal complexes (5 user holo structures plus 84 of the Astex Diverse Set) no
  non-polar contact is shorter than 2.74 Å, while 1.9 % of the N/O–N/O contacts are shorter
  than 2.5 Å. One cut-off for all pairs is too lenient for C···C and too strict for H-bonds.

**Model** ([clash_model.py](clash_model.py)):

```
E      = Σ_ij w_j · max(0, d0_ij − d_ij)²        heavy atoms, ATOM records
d0_ij  = 0.85 · (R_i + R_j)                       Bondi radii
d0_ij  = min(0.85 · (R_i + R_j), 2.6 Å)           ligand N/O – protein N/O (H-bond, salt bridge)
key    = score · 0.5^(E / E½),  E½ = 1.0 Å²       pose choice and, with the penalty, adj_score
```

- **s = 0.85 is physical and fixed.** Only 1 of 12 068 crystal non-polar contacts falls inside
  it, and s is as stiff as the old threshold, so it is not a dialog control.
- **E½ = 1.0 Å² is calibrated** on the native poses of 1EQG, 6OIM and 2AIQ: the window's
  geometric centre, 0.94 Å², rounded. It is the soft knob: ±10–20 % moves only 2.7–7.3 % of
  the poses.
- **The orientation search** for 1–2-feature matches (2 pairs: the spin about the feature axis;
  1 pair: 64 rotations) is part of the key.
- **Options:**
  - side-chain weights (γ 0.6, δ 0.4, ε+ 0.25, times occupancy);
  - covalent: for each free Cys SG, the closest ligand C/N gets d0 = 1.9 Å; cysteines in a
    disulfide are excluded.

**Decisions** (A. Paiardini, 2 Dec 2026):

1. overlap as the default, with the count kept as the "legacy" choice;
2. side-chain tolerance as a checkbox, off;
3. orientation search in the ranking;
4. no cap on run time;
5. covalent option, off;
6. a cross-docking recalibration.

The rigid-body relaxation that came with point 3 was measured afterwards on the library. It is
left out of the key (`relax_top_k = 0`): it drops EF1 % to 3.3–9.8, because 18 of the top 21
become di- and triphosphates of nucleoside analogues. It serves the displayed pose only (§10.14).

**Cross-docking (phase 2).** 18 RCSB structures give 35 pairs (5 native, 18 cross, 12 self):
COX-1, Abl, Torpedo AChE, KRAS G12C, and the 2AIQ protein C activator with two bovine
trypsins. 2AIQ is the *Agkistrodon* protein C activator, a trypsin-like serine protease, not
trypsin; there is no apo COX-1 or Abl structure.

| Rule (E½ = 1 Å²) | Pairs < 2 Å (of 35) | Median RMSD | 1EQG AUROC / EF1 % / EF5 % | Pose search, ms/molecule (mean / median) |
|---|---|---|---|---|
| Count, 2.5 Å (legacy) | 12 | 4.03 Å | 0.917 / 42.4 / 15.5 | 267 / 28 |
| Overlap, rigid | 12 | 3.14 Å | 0.926 / 42.4 / 16.2 | 418 / 34 |
| **Overlap, rigid + orientation search (default)** | **13** | **3.02 Å** | **0.912 / 39.2 / 14.9** | **~1024 / 111** |

- All variants fall between 10 and 13 pairs: the set does not separate them, so the result
  is provisional.
- The ΔEF1 of the default against the count is −3.3, 95 % CI [−13.1, 6.5]: not significant.
- Covalent option: neutral on the library, and no gain on KRAS (sotorasib on 5V9U 2.52 → 5.60 Å).
- Side-chain weights: gains not robust (+2/−3 pairs).

**Integration.**

- `pose.BumpPenalty` gained `model`, `e_half`, `radius_scale`, `hbond_distance`, `flex`,
  `rot_scan`, `relax_top_k`, `relax_trust`, `covalent` and `covalent_distance`. `BumpPenalty()`
  still means "nothing applies".
- `pose.BumpReport` gained `energy`, `factor`, `overlap_atoms`, `max_overlap`, `R`, `t` and
  `refined`. With the orientation search the pose is the report's own move, and the double
  click draws exactly that.
- `pose.adjusted_score` and `ranking_score` use the energy for "overlap".
- `screening.func` and `_score_in_worker` take the penalty. The CSV gets `clash_E` and
  `clash_factor`. The command line keeps the count by default (`--clash_model overlap`,
  `--e_half`, `--flex`, `--no_rot_scan`, `--covalent`, ...).
- `gui.py`:
  - `DEFAULT_BUMP_PENALTY` is the overlap model;
  - Screening Settings has the clash model menu, E½ and the options (*Covalent ligand* under
    the folded *Advanced clash options* since 3 Dec 2026, §10.14), and the count's controls
    are shown only with the legacy choice;
  - `screening.log` gets a "Clash model:" line, which `read_screening_log` reads back (a log
    without it is a count run);
  - `compute_feature_alignment` uses the report's R, t;
  - the grey line of the results window reports E and the factor.

**Checks** (headless, plugin's bundle Python):

- the port reproduces the study prototype exactly (same pose, ΔE = 0, ΔR/Δt = 0) on 153
  molecules in three settings and on 62 with the covalent option;
- the count gives the same columns as before on 153 molecules;
- the covalent option on the 6OIM crystal pose: E 1.42 → 0.06 Å²;
- end to end through the GUI (Screening Settings → run on 1EQG × e-Drug3D c50 → results
  window), the ranking is identical to the study's (AUROC 0.912442, EF1 % 39.152, EF5 % 14.867,
  ibuprofen 25th). The double-clicked ibuprofen is drawn 1.24 Å from the crystal, and an old
  screening reopens with the count.

**Cost.** The orientation search makes small molecules ~10x slower in the pose search (165 vs
15.6 ms below 10⁴ candidates) and the largest ~2.6x (7.8 vs 3.0 s above 10⁵). Unticking
*Orient 1–2-feature poses* brings the pose search back to ~0.42 s per molecule.

**Revert**: choose *Bump count (legacy)* in Screening Settings (the rule of 2.3.0). The pre-change
files are in `~/PyPMNet_backups/PyPMNet_code_before_clash_model_2026-12-02.tar.gz`; `clash_model.py`
is new.

### 10.14 Refined pose on double click; covalent option under Advanced (3 Dec 2026)

A. Paiardini's decisions on the open points of §10.13 (3 Dec 2026):

1. relax the displayed pose only, on by default, provided a measurement shows it does not make
   the pose worse;
2. move *Covalent ligand* under a folded *Advanced clash options* row;
3. no extension of the cross-docking set;
4. no grid maps for now;
5. release 2.4.0 after points 1–2.

**What is drawn** (`clash_model.display_pose_report`). The pose the key chose goes through the
rigid-body descent of `relax_pose` on the same overlap energy E. Two constraints apply. The
feature RMSD may grow by about 1 Å at most (the study's soft trust region). No heavy atom may
move more than `DISPLAY_MAX_SHIFT` = 1 Å from the ranked pose: this is a hard cap, and a trial
step that would exceed it is halved like a step that does not lower the objective. There is no
new orientation. With the default orientation search the chosen pose already is the best
orientation (the study's display scan moved 0 of 2161 poses); without it the drawn pose keeps
the ranked orientation. The ranking, the pose choice, the CSV and `screening.log` are untouched.
`relax_pose` without `max_shift` (the ranking's relaxation, off by default) is unchanged.

**Why the cap.** The option was agreed as "a small rigid move of at most ~1 Å". The study's
trust region limits the feature fit, not the atoms. Without the cap, over the 2115 library poses
of 1EQG the most-displaced atom moved a median 0.97 Å, more than 2 Å in 8.3 % of the poses, and
up to 8.5 Å (peptides and macrocycles with heavy clashes).

**Measurement** (study tooling; ovRS choice; 5 natives, 35 cross-docking pairs, 2115 library
poses of 1EQG × e-Drug3D c50):

| Pose drawn | Natives < 2 Å | Pairs < 2 Å / < 2.5 Å (of 35) | Median RMSD (35 pairs) | Library E, median | Largest atom move (library) |
|---|---|---|---|---|---|
| Ranked pose | 3/5 | 13 / 15 | 3.02 Å | 0.654 Å² | – |
| Relaxed, no cap (study prototype) | 3/5 | 13 / 15 | 2.79 Å | 0.035 Å² | 8.5 Å |
| **Relaxed, 1 Å cap (shipped)** | **3/5** | **13 / 15** | **2.79 Å** | **0.077 Å²** | **1.0 Å** |

- With the cap no pair changes by more than 0.41 Å, and no pose crosses 2 or 2.5 Å. Above
  0.2 Å, 2 pairs improve and 3 worsen; all three were already wrong (bosutinib, imatinib on
  2GQG, sotorasib on 5V9U, > 2.5 Å).
- Poses within 2 Å of the crystal change by −0.10 to +0.02 Å.
- In the library, the cap stops 45 % of the relaxations. The median rotation is 5.1° (18.8° at
  most). The drawn pose keeps a little more overlap than without the cap.
- About 5 ms per pose (median; CPU time on a loaded machine, indicative).

**Results window.**

- *Refine displayed pose* sits at the right end of the grey line under the table: QSettings key
  `refine_displayed_pose`, on by default (`REFINE_POSE_DEFAULT`), enabled only for Overlap
  screenings.
- `compute_feature_alignment` computes the refined pose next to the ranked one and passes it in
  its 7th item (`clash["display"]`). `_draw_pose` draws it when the box is ticked, and toggling
  the box redraws the last pose from that result, with no new search.
- When the pose moved, the grey line reads, e.g., "refined pose (moved 0.24 Å): clash E
  0.18 Å², ranked pose 0.39 Å² (factor 0.76); feature RMSD 1.11 Å, closest protein atom 2.54 A".
  It adds "1 Å limit reached" when the cap stopped the relaxation.

**Screening Settings.** *Advanced clash options* is a folded row (arrow and label, the pattern of
*Advanced scoring settings*) under the overlap options, holding *Covalent ligand*. It is closed by
default, opens on arrival when the option is on, and is hidden with the legacy count. The
compact dialog grows from 663 to 691 px (+32 px when the row is open).

**Checks** (headless, bundle Python; development copy, then the installed plugin):

- end to end through the GUI on 1EQG × e-Drug3D c50, the ranking is identical to the run of
  2 Dec 2026 (2124/2124 rows) on a 1EQG model rebuilt with the installed code (20 nodes,
  3 observed);
- fospropofol: the drawn pose moved 0.24 Å RMSD (max 0.37 Å), E 0.39 → 0.18 Å², and the drawn
  coordinates moved by exactly that; ibuprofen (E = 0) is left where it is, 1.24 Å from the
  crystal;
- the box redraws without a new search, its state is remembered, and it is disabled for a
  bump-count screening;
- the 12 library molecules with the largest uncapped moves stay within 1.000 Å;
- the Advanced row is closed by default, holds the covalent box, and opens and hides as
  described.

**Revert**: untick *Refine displayed pose* (remembered), or set `REFINE_POSE_DEFAULT = False` in
gui.py; to bring *Covalent ligand* back to the front row, add `self.covalent_check` to `ov_layout`
again. The pre-change files are in
`~/PyPMNet_backups/PyPMNet_code_before_refine_display_2026-12-03.tar.gz`.

---

### 10.15 Flexible refinement of the displayed pose (23 Dec 2026)

**Why.** The pose behind the ranking score is the library conformer laid rigidly on the matched
features. On drug complexes the right position was usually among the matches explored, but seldom
the one with the best key: the limit was the choice and the rigidity of the pose, not the
conformers of the library.

**What** ([pose_refine.py](pose_refine.py), numpy only). On a double click, with *Refine displayed
pose* on and the Overlap clash model:

1. the 20,000 assignments of highest ranking key are thinned to at most 150 poses at least 1 Å
   apart (`candidate_poses`); when the matched centres lie on a line the spin about it is scanned,
   also with three or more pairs (the ranking still scans only with one or two);
2. each pose is relaxed over position, orientation and rotatable bonds, 20 BFGS steps, then the ten
   best to convergence (`refine_poses`), on the intermolecular terms of AutoDock Vina (Trott and
   Olson, 2010; published weights) plus the internal overlap of the ligand (1 kcal/mol per Å²) and
   a torsional restraint to the library conformer (0.5 kcal/mol per rad²);
3. the pose of lowest energy is drawn, hydrogens carried along with their parent atoms.

The contact energy compares poses of one molecule. It is not a score for ranking molecules, and
the ranking does not use it. Waters, metal ions and cofactors are not seen, as in the rest of the
plugin.

**Settings** were chosen on 39 complexes of the Astex Diverse Set (site from its residues, conformers
from SMILES): poses within 2 Å of the crystal went from 13 (pose behind the score) to 28, median
RMSD from 2.84 to 0.94 Å.

**Time**: 3 to 15 s per molecule, off the GUI thread. **Revert**: untick *Refine displayed pose*; the
pose behind the score is drawn, as computed for the ranking. If the refinement fails, the rigid
relaxation of §10.14 is used and the reason is printed.

## 11. Citation & license

PharmacoNet — Seo, S. & Kim, W. Y. *PharmacoNet: deep learning-guided
pharmacophore modeling for ultra-large-scale virtual screening.*
**Chemical Science** (2024). DOI: 10.1039/D4SC04854G.
Plugin and upstream code are released under the **MIT License** (see
[LICENSE](LICENSE)).

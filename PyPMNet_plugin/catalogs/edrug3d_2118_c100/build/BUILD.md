# `edrug3d_2118_c100` — how this catalogue was built

e-Drug3D 2118 (2024, CC-BY-4.0, Zenodo 10.5281/zenodo.17063565) at **up to 100 distinct
conformers per molecule, selected from 500**: the most mutually different low-energy
conformers, pairwise at least 0.25 Å apart (1–100 per molecule, median 63; 122,083 records).

## Source

`catalogs/edrug3d_2118_c50`, prepared in place (2124 molecules). For every molecule file
the first record — the e-Drug3D conformer as the plugin prepared it: salts stripped,
neutralised, stereochemistry defined, explicit hydrogens — is the template. Protonation
state, stereochemistry, atom order, hydrogens, title and tags of the output records are the
template's, so every record of a file shares one atom order, as the scorer requires.

## Per molecule (`build/confgen100.py`, RDKit 2024.09.2 of the PyMOL 3.1 bundle)

1. **Generation.** 500 ETKDGv3 conformers, embedded in seeded batches (seed 0xF00D + batch
   index), no RMS pruning. Batches of 50; batches of 10, starting from random coordinates,
   for molecules with ≥ 70 heavy atoms or a ring of ≥ 12 atoms. A batch that comes back
   short switches the rest of the molecule to random-coordinate starts.
2. **Minimisation.** Each batch is minimised right after it is embedded: MMFF94s with a
   distance-dependent dielectric (ε = 4r), up to 4 × 1000 iterations; UFF where MMFF has
   no parameters (e.g. boron). The screened dielectric keeps vacuum electrostatics from
   making folded, internally H-bonded conformers look artificially stable when energies are
   compared. Conformers whose stereochemistry (perceived from 3D) differs from the
   template's are discarded. Per-molecule deadline 60 min: a molecule that reaches it keeps
   the conformers minimised so far (a worker that never returns is killed at 75 min and the
   molecule keeps its c50 ensemble). `--rescue` (used for ivermectin and rifampin, on which
   ETKDG never returns): at most 50 attempts per conformer, 10 embedding threads, and after
   a batch that comes back empty the final chirality check is switched off — the stereo
   filter then removes the conformers it lets through with the wrong stereochemistry.
3. **RMSD.** All-pairs heavy-atom RMSD after optimal superposition (Kabsch), minimised
   over the molecule's graph automorphisms: ring flips, equivalent substituents, terminal
   conjugated groups (carboxyl/nitro O, amidine/guanidine N) treated as equivalent; ring
   and aromatic bond types are kept, so a phenyl never maps onto a cyclohexyl. Above 64
   automorphisms the terminal atoms of symmetric groups (CF3, tBu, SO2, …) are left out of
   the RMSD. Checked against RDKit `GetBestRMS`: identical to 1e-5 Å.
4. **Selection.** Energy window: 10 kcal/mol above the minimum, widened when needed so
   that it reaches 5 kcal/mol beyond the 100th-lowest conformer (large flexible molecules).
   Inside the window, coarse-to-fine sphere exclusion: RMSD thresholds *t* decrease from
   the largest pairwise RMSD in 10 % steps (down to 0.001 Å, then 0); at each level the
   conformers are visited in order of increasing energy and one is accepted when it is at
   least *t* from every conformer accepted so far; the procedure stops at 100. Every
   region of conformational space is therefore represented by its lowest-energy conformer
   before any finer split is made, and the final set has the largest minimum pairwise
   RMSD the procedure reaches. A molecule with fewer than 100 distinct conformers (rigid
   ones) gets all of them, and the remaining slots hold its lowest-energy near-duplicates,
   so every file still holds 100 records.
5. **Output.** The 100 conformers in order of increasing energy. Tags added to each record:
   `conformer_rank` (1 = lowest energy), `E_MMFF94s_eps4r_kcal_mol`, `dE_kcal_mol` (above
   the molecule's lowest minimised conformer).

Then `catalogs.py build --per-file` and `catalogs.py prepare` (keep mode), exactly as for
the other bundled catalogues; finally the near-duplicates were removed (next section). The catalogue does not replace `edrug3d_2118_c50`, which is
unchanged.

`build/edrug3d_2118_c100_report.csv` has one row per molecule: conformers generated,
convergence, stereo rejections, force field, energy window, number of conformers in the
window and of distinct ones at 0.25 Å, final RMSD threshold, minimum/median pairwise RMSD
of the selection (and, for comparison, of the 100 lowest-energy conformers), energy span,
timings.

## Near-duplicates removed (16 Nov 2026)

Rigid and semi-rigid molecules do not have 100 distinct conformers, so the selection above
filled their files with near-duplicates. `build/dedup_c100.py` removed them in place: within
each file (records in energy order) a record is kept only if its heavy-atom RMSD
(symmetry-aware, same code as the selection) to every record kept before it is ≥ 0.25 Å, so
each group is represented by its lowest-energy member. Kept records are copied verbatim
except for `conformer_rank` and `_pypmnet_record`, renumbered 1..n, and each rewritten file
was re-read and checked against the original coordinates; the catalogue was then prepared
again in place (keep mode).

- 90,317 of 212,400 records removed (1260 molecules changed), 122,083 kept: screening
  handles 43 % fewer conformers.
- Removed: 67 % the same minimum as a kept record (RMSD < 0.01 Å, |ΔE| < 0.01 kcal/mol),
  15 % the same heavy-atom skeleton with hydrogens placed differently (OH/NH orientation,
  which O of an acid carries the H), 18 % neighbouring minima at 0.05–0.25 Å.
- Conformers per molecule: 100 for 864 molecules, 50–99 for 274, 10–49 for 541, 2–9 for
  368, 1 for 77.
- The version with 100 records per molecule is in
  `~/PyPMNet_backups/edrug3d_2118_c100_molecules_padded_2026-11-16.tar.gz` (molecules/ and
  manifest.json). `near_duplicate_pairs.csv` and `near_duplicates_by_molecule.csv` describe
  that version (record = position in it); `edrug3d_2118_c100_report.csv` describes the
  selection of 100.
- The results table's mean score is now a mean over 1–100 conformers depending on the
  molecule; the ranking, on the best conformer, is not affected.

## Outcome of the selection of 100 (16 Nov 2026, 43 CPU-hours on 22 cores)

- 2124 molecules × 100 conformers = 212,400 records; prepared in place with nothing
  failed, repaired, desalted or split. The 27 molecules that keep a single e-Drug3D
  conformer in `edrug3d_2118_c50` have 100 here as well.
- 2115 molecules selected from 500 conformers; 9 giants reached the deadline and were
  selected from 240–432 (see the manifest notes).
- No minimisation left unconverged; 113 conformers discarded for stereochemistry
  (16 molecules, mostly E/Z flips in polyenes); 6 boron compounds on UFF.
- 1257 molecules have fewer than 100 distinct conformers (0.25 Å) inside the window (77
  have one): all distinct ones are included and near-duplicates of the lowest-energy ones
  fill the file. 90,317 records (1260 molecules) lie within 0.25 Å of a lower-energy
  record of the same file — 67 % the same minimum, 15 % the same skeleton with hydrogens
  placed differently, 18 % neighbouring minima at 0.05–0.25 Å; 122,083 records are
  distinct (`near_duplicate_pairs.csv`, `near_duplicates_by_molecule.csv`).
- Median over molecules of the minimum pairwise RMSD of the selection 0.02 Å (≥ 0.5 Å for
  657 molecules, ≥ 1 Å for 290); median pairwise RMSD 1.44 Å against 1.24 Å for the 100
  lowest-energy conformers; median energy span of the selection 9.1 kcal/mol.

## Rebuild

```bash
P=~/.pymol/startup/PyPMNet_plugin; PY=~/.local/share/pymol3/bin/python
B=$P/catalogs/edrug3d_2118_c100/build; cp -r $B /tmp/c100_build   # --overwrite below deletes it
# 1. generation + selection (restartable: finished molecules are skipped)
$PY /tmp/c100_build/confgen100.py $P/catalogs/edrug3d_2118_c50/molecules /tmp/c100_raw \
    --workers 22 --timeout 4500
$PY /tmp/c100_build/confgen100.py $P/catalogs/edrug3d_2118_c50/molecules /tmp/c100_raw \
    --workers 2 --timeout 4500 --rescue --only IVERMECTIN.sdf RIFAMPIN.sdf
#    (kill the first run once only these two are left: they never return)
# 2. the catalogue folder, then prepare in place (keep mode: a copy pass, 3 min)
cd $P && $PY catalogs.py build --source /tmp/c100_raw --dest catalogs/edrug3d_2118_c100 \
    --id edrug3d_2118_c100 --name "e-Drug3D approved drugs, 100 conformers (diverse, low energy)" \
    --version "2118 (2024), 100 of 500 conformers" --per-file --overwrite \
    --license "CC-BY-4.0 (Zenodo 10.5281/zenodo.17063565)" \
    --source-url "https://zenodo.org/records/17063565" \
    --citation "Douguet D. ACS Med Chem Lett 2018, 9(3):204-209. doi:10.1021/acsmedchemlett.7b00462" \
    --description "..." --prepare --conformers 100 --mode keep
cp -r /tmp/c100_build catalogs/edrug3d_2118_c100/build
# 3. remove the near-duplicates, then prepare again in place
$PY catalogs/edrug3d_2118_c100/build/dedup_c100.py catalogs/edrug3d_2118_c100/molecules --write
$PY catalogs.py prepare --catalog catalogs/edrug3d_2118_c100 --conformers 100 --mode keep
# then rewrite the manifest's name, version, description and notes
```
The per-molecule reports go to `/tmp/c100_raw_report/`; `summarise_c100.py` turns them
into the CSV.
(`--overwrite` deletes the folder, `build/` included: copy `build/` out first.)

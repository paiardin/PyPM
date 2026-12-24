# PyPM validation data

Everything described below is in `PyPM_validation_data.zip`, in this folder.

Data and code behind the validation in "PyPM: a PyMOL plugin for deep learning-based pharmacophore
modeling and virtual screening" (plugin version 2.5.0, archive PyPMNet_plugin_v2.5.0).

## results/  (tables, CSV)
| File | Content |
|---|---|
| targets.csv | The 22 proteins: PDB entries, bound drug, number of known drugs evaluated |
| known_drugs.csv | Target, known drug, library files of the drug, Tanimoto similarity to the bound drug |
| scores_pypm_ligand_guided.csv, ..._site_guided.csv, ..._ligand_free.csv, ..._alphafold.csv | Penalized score (the ranking key) of the 2,124 library files on each protein |
| scores_refined_pose_energy.csv | Ranking tested and not adopted: contact energy of the refined pose, site-guided models |
| scores_pypm_original_settings.csv | PyPM with the settings of PharmacoNet (mean score over the conformers) |
| scores_pharmaconet.csv | PharmacoNet 2.1.2, run unmodified |
| scores_pharmit.csv | Pharmit rank score: number of features matched, ties broken by RMSD |
| similarity_to_bound_drug.csv, heavy_atoms.csv | The two controls |
| auroc_ef5.csv | AUROC and EF5% of each method on each protein |
| poses_68_complexes.csv | RMSD of the three poses in the 68 test complexes |
| repurposing_13_cases.csv | Percentage of the library ranked above each repurposed drug |
| interface_pockets.csv | The trial on KRAS G12C, BCL-2 and HIF-2alpha |

The bound drug is in the score tables but is excluded from every statistic.

## models/, structures/
Pharmacophore models (.pm, readable by PyPM; suffix H ligand-guided, C site-guided, A ligand-free,
P AlphaFold, UH original settings) and the prepared receptors.

## code/
Scripts and C engine used for the screenings. `pyeng.py` reads the plugin folder from the variable
PYPM_CODE; `screen.py <models> <molecules> <output.npz> <processes> <suffix>` repeats a screening
with the e-Drug3D catalogue supplied with the plugin.

`code/statistics.py` recomputes the statistics of the article from the CSV tables. The other scripts are
the ones used for the analyses; their paths are relative to a working folder and have to be adapted.

## Structures without ligand
The binding site must contain neither an organic small molecule nor a peptide. ACE: 1O8A (4APH contains
angiotensin II). PPARalpha: 9IWJ (6KAX contains palmitic acid). CDK6: 1BLX, chain A only (the chain of
p19INK4d, which occupies part of the site, was removed).
## Sources and licenses
Structures: Protein Data Bank (CC0) and AlphaFold Protein Structure Database (CC BY 4.0). Drug-target pairs: ChEMBL (CC BY-SA 3.0). Molecules: e-Drug3D release 2118 (CC BY 4.0, 10.5281/zenodo.17063565).

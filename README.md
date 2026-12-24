# PyPM

**PyPM** is a [PyMOL](https://pymol.org) plugin for deep learning-based pharmacophore modeling and virtual
screening. It predicts a pharmacophore from the structure of a protein, with or without a known ligand, lets you
edit it residue by residue, screens a library of compounds and shows the refined pose of each hit, all inside PyMOL.

The pharmacophores are predicted by the network of [PharmacoNet](https://github.com/SeonghwanSeo/PharmacoNet)
(Seo and Kim, 2024), on which PyPM is built. Inside PyMOL the plugin appears under its package name, **PyPMNet**.

![Overview of PyPM: steps of a session, plugin window and pharmacophore of KRAS G12C](docs/pypm_overview.png)

## Installation

1. Download **`PyPMNet_plugin_v2.5.0.zip`** (308 MB) from the
   [v2.5.0 release](https://github.com/paiardin/PyPM/releases/tag/v2.5.0). It contains the network weights and the
   compound catalogues.
2. In PyMOL choose *Plugin → Plugin Manager → Install New Plugin → Choose file…* and select the ZIP file.
3. Open *Plugin → PyPMNet*. At first launch the plugin checks the packages it needs (PyTorch, RDKit, Open Babel and
   others) and offers to install those that are missing. Restart PyMOL when it finishes.

> Do not install the archive that GitHub makes with *Code → Download ZIP*: it holds the source code only, without the
> weights and the catalogues.

PyPM runs on macOS, Windows and Linux. Version 2.5.0 was tested on macOS and Linux.

## Use

1. **Structure**: load an experimental structure or an AlphaFold model.
2. **Binding site**: choose a bound ligand, a PyMOL selection (for example, the residues of a pocket) or a point.
3. **Pharmacophore**: run the model, then keep, remove, move or resize its features by residue or by type.
4. **Library**: use a supplied catalogue or your own SDF or SMILES files.
5. **Screening**: molecules are ranked on the pharmacophore score, reduced by the overlap with the protein.
6. **Results**: double-click a compound to see its refined pose in the site.

The full description of the plugin, its settings and its command-line scripts is in
[PyPMNet_Plugin_Description.md](PyPMNet_plugin/PyPMNet_Plugin_Description.md).

## Contents

| | |
|---|---|
| [PyPMNet_plugin/](PyPMNet_plugin) | Source code of the plugin, with a manifest and build notes for each catalogue |
| [validation/](validation) | Data and code of the validation reported in the article: results, pharmacophore models, prepared structures and scripts |
| [Release v2.5.0](https://github.com/paiardin/PyPM/releases/tag/v2.5.0) | Complete plugin, ready to install, with the network weights and the compound catalogues |

To run the plugin from a clone of this repository, copy `src/pmnet/weights/model.tar` and the `molecules/` folders of
`catalogs/` from the release. The docking-proxy module of PharmacoNet (`src/pmnet_appl`), which PyPM does not use, is
only in the release.

## Compound catalogues

| Catalogue | Molecules | License |
|---|---|---|
| e-Drug3D approved drugs, release 2118 (two versions: 50 conformers; up to 100 distinct conformers) | 2,124 | CC BY 4.0, [10.5281/zenodo.17063565](https://doi.org/10.5281/zenodo.17063565); conformers added for PyPM |
| NCI Diversity Set VII | 2,662 | US Government work, NCI Developmental Therapeutics Program |
| PharmacoNet example library | 1,016 | MIT |

## Citation

The reference of the article on PyPM will be added here on publication. Until then, please cite this repository:

> Lustrino, E., Rosignoli, S., and Paiardini, A. (2026). PyPM: a PyMOL plugin for deep learning-based pharmacophore
> modeling and virtual screening. https://github.com/paiardin/PyPM

and always cite PharmacoNet:

> Seo, S., and Kim, W. Y. (2024). PharmacoNet: deep learning-guided pharmacophore modeling for ultra-large-scale
> virtual screening. *Chem. Sci.* 15, 19473–19487. https://doi.org/10.1039/D4SC04854G

If you use the e-Drug3D catalogue, cite Douguet, D. (2018). *ACS Med. Chem. Lett.* 9, 204–209.
https://doi.org/10.1021/acsmedchemlett.7b00462

## License

[MIT](LICENSE), as PharmacoNet. The catalogues and the validation data keep the licenses of their sources.

## Contact

Please open an [issue](https://github.com/paiardin/PyPM/issues) for problems and questions.

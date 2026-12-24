# Ready-made catalogues

Each sub-folder here is one catalogue: a `manifest.json` next to a `molecules/` folder
holding one SDF per molecule, already in 3D, with the molecule's name on the title line.
The GUI lists them at the top of the **Library to screen** drop-down (*Details…* opens
the catalogue dialog); your own go in the per-user folder shown there (on macOS
`~/Library/Application Support/PyPMNet/catalogs/`), so they survive a plugin reinstall.

`molecules/` folders are generated and can be large, so they are not meant for version
control (see `.gitignore`); rebuild them with the commands below. `catalogs.py list`
shows what is installed, whether each catalogue is ready (prepared in place) and reports
any folder it had to ignore.

## Prepare in place: a catalogue that needs no preparation step

Building only splits and titles the vendor records. A screening still passes every file
through the plugin's preparation (`prepare_database_3d`: salts stripped and neutralised,
records RDKit refuses repaired, each file checked to hold one 3D molecule), which on a
ready-made 3D catalogue is a read-and-copy pass kept in the prepared-library cache.
`catalogs.py prepare` runs that pass once, over the catalogue itself, and swaps the output
in as `molecules/`; the manifest gets its counts recomputed and a `prepared` block (date,
settings, the preparation's counters, the code and RDKit version that did it). From then
on the GUI, in the default **Use existing 3D conformers** mode, screens the folder directly:
no preparation thread, nothing cached, the screening log says «the catalogue as shipped».
The other two modes (top up, regenerate) still prepare. Molecules the preparation cannot
handle are absent from a prepared catalogue and listed in the manifest's notes.

```bash
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py prepare --catalog catalogs/<id>
# or in one go, after any of the build commands below:  ... --prepare
```

`--conformers N` and `--mode keep|top-up|regenerate` are the dialog's conformer settings
(defaults: 10, keep). The pass is idempotent in keep mode. A copy of the unprepared
folders is at `~/PyPMNet_backups/catalogs_molecules_pre_prepare_2026-11-04.tar.gz`.

## Rebuild the bundled example catalogue

The 1000-molecule library shipped with PharmacoNet (`examples/library.tar`, MIT):

```bash
mkdir -p /tmp/pmnet_examples && tar xf examples/library.tar -C /tmp/pmnet_examples
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py build \
  --source /tmp/pmnet_examples/library --dest catalogs/pharmaconet_example \
  --id pharmaconet_example --name "PharmacoNet example library" \
  --version "upstream examples/library.tar" --per-file --overwrite \
  --license "MIT (shipped with PharmacoNet, github.com/SeonghwanSeo/PharmacoNet)" \
  --source-url "https://github.com/SeonghwanSeo/PharmacoNet" \
  --citation "Seo S., Kim W.Y. PharmacoNet. Chem. Sci. 2024 (arXiv:2310.00681)" \
  --description "The 1000-molecule example library distributed with PharmacoNet: drug-like molecules already in 3D, 7-8 ETKDG conformers each." --prepare
```

`--per-file` means one molecule per source file (its records are that molecule's
conformers). Without it, every record is one molecule — the vendor-catalogue convention.

## Build e-Drug3D at 50 conformers (`edrug3d_2118_c50`)

Redistributable release: Zenodo record 17063565, version e-Drug3D_2118 (2024),
CC-BY-4.0, file `e-Drug3D_2118.zip` (1.9 MB) containing `e-Drug3D_2118.sdf`.
The newer release on the e-Drug3D website (2197 structures, 2026) carries no stated
license, so only the Zenodo versions may be shipped.

The bundled catalogue holds the 2118 molecules with the e-Drug3D conformer first and 49
ETKDGv3+MMFF conformers after it (the GUI's keep-and-top-up mode, seed 0xF00D, RMS pruning
0.5 Å). A one-conformer e-Drug3D catalogue used to be bundled too (`edrug3d_2118`, removed
5 Nov 2026: with the ranking on the best conformer the 50-conformer set dominates it); it is
now only the intermediate step 1 below, built in `/tmp`.

```bash
curl -L -o /tmp/e-Drug3D_2118.zip "https://zenodo.org/records/17063565/files/e-Drug3D_2118.zip?download=1"
unzip -o /tmp/e-Drug3D_2118.zip -d /tmp/edrug3d
# step 1: one record per molecule, named by INN (one conformer each)
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py build \
  --source /tmp/edrug3d/e-Drug3D_2118.sdf --dest /tmp/edrug3d_cat1 \
  --id tmp --name tmp --name-tag name --name-tag ID --prefer-tag --overwrite
# step 2: top every molecule up to 50 conformers, with a per-molecule timeout
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs/topup_catalog.py \
  /tmp/edrug3d_cat1/molecules /tmp/edrug3d_c50 --conformers 50 --timeout 240
# step 3: the catalogue, one file per molecule holding its conformers
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py build \
  --source /tmp/edrug3d_c50 --dest catalogs/edrug3d_2118_c50 \
  --id edrug3d_2118_c50 --name "e-Drug3D approved drugs, 50 conformers" \
  --version "2118 (2024), 50 conformers" --per-file --overwrite \
  --license "CC-BY-4.0 (Zenodo 10.5281/zenodo.17063565)" \
  --source-url "https://zenodo.org/records/17063565" \
  --citation "Douguet D. ACS Med Chem Lett 2018, 9(3):204-209. doi:10.1021/acsmedchemlett.7b00462" \
  --description "FDA-approved drugs and active metabolites (e-Drug3D 2118, 2024) topped up to 50 conformers per molecule: the e-Drug3D conformer (ionised at physiological pH) comes first, the other 49 are ETKDGv3+MMFF conformers generated by the plugin's own preparation step (seed 0xF00D, RMS pruning 0.5 Å). Named by INN."
# step 4: prepare in place (keep mode: a copy pass, 7 min for the 104,577 records)
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py prepare --catalog catalogs/edrug3d_2118_c50
```

e-Drug3D keeps the INN in the `name` tag; 1696 title lines are empty and 422 hold a
leftover `_c001` from its modelling pipeline, which is why `--name-tag name --prefer-tag`
matters: without them the ranking would show `_c001` and file numbers. 23 of the 2118
records are rejected chemically by RDKit; the preparation repairs them.

`topup_catalog.py` exists because a plain batch run freezes: ETKDG never returns on
ivermectin and rifampin (large macrolides), and a single stuck molecule held the whole
run for an hour. It tops molecules up one at a time in a worker process, kills the worker
after `--timeout` seconds and keeps that molecule's supplier conformer alone; it is
restartable and skips files already written. Measured 4 Nov 2026 on the M1 Pro: about
0.8 s per molecule, 35 min for the catalogue plus 4 min per timeout; 473 MB on disk.
2091 molecules reach 50 conformers; 27 (peptides, glycopeptides, macrolides, listed in
the manifest notes) keep their single e-Drug3D conformer because ETKDG could not supply
the other 49, and are therefore ranked on one conformer. The manifest notes are written
by hand after the build (the builder reports counts, not names). Preparing in place
split 6 files whose conformers differed in stereochemistry, so the catalogue lists 2124
molecules.

## Build the NCI Diversity Set VII (1581 compounds, prepared at 10 conformers)

The plated compound set of the NCI Developmental Therapeutics Program: one representative
per chemical family, chosen by pharmacophore diversity from the ~140,000-compound DTP open
repository. Structures are US Government work with no stated restriction, but DTP warns
they are the ones assigned by the originator and were not verified for identity or purity.
The physical plates are shipped free to academic laboratories, but as of November 2026
only to addresses inside the United States.

The official SDF files are **2D** (title line `NSC 18473`, tags `NSC`, `CAS`, `PubChem SID`;
two files for plates 4907-4916 and 4917-4926, 800 + 781 records, mixed CRLF/LF). The bundled
catalogue is therefore built in two steps: the plugin's own preparation first (10 ETKDG
conformers, salts stripped, unspecified stereocentres enumerated up to 16 isomers, exactly
what a screening would do), then `--per-file` over the prepared folder. Measured 4 Nov 2026:
33 minutes on the dev Mac; 1581 compounds become 2407 molecules (286 expanded, 45 desalted);
NSC 153365 fails to embed in every isomer and is absent, and the two NSC 48388 isomers keep a
single conformer because the top-up cannot find more. 126 isomer attempts over 22 compounds
fail, almost all bridgehead stereo combinations of bicyclic cages that cannot exist in 3D;
the other isomers of those compounds are present. Screening this catalogue re-embeds
nothing and keeps every coordinate (checked on 60 files), with one caveat: 66 compounds had
more unspecified stereo elements than the 16-isomer cap and were prepared as one *mixed*
ensemble each; when the preparation reads such a file back it groups the conformers by
stereo key, so 36 of those files are split into 291 stereo-defined molecules. Preparing the
catalogue in place (step 4 below, keep mode) did exactly that split once and for all: the
bundled catalogue holds 2662 molecules at 1-10 conformers, and those compounds appear as
several rows in the ranking.

```bash
B="https://wiki.nci.nih.gov/download/attachments/160989212"
mkdir -p /tmp/div7/src && curl -L -o /tmp/div7/src/DIV7_4907-4916.sdf "$B/DIV7_4907-4916.sdf?version=2&api=v2" \
  && curl -L -o /tmp/div7/src/DIV7_4917-4926.sdf "$B/DIV7_4917-4926.sdf?version=1&api=v2"
# step 1: the 2D records, one file per compound, named by NSC
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py build \
  --source /tmp/div7/src --dest /tmp/div7/cat2d --id tmp --name tmp --overwrite
# step 2: the plugin's preparation (same settings as the Screening dialog defaults)
/Applications/PyMOL.app/Contents/bin/python3.10 -c "
import sys; sys.path.insert(0, 'src')
from pmnet.scoring.prepare_ligands import prepare_database_3d
print(prepare_database_3d('/tmp/div7/cat2d/molecules', '/tmp/div7/prepared', num_conformers=10, regenerate_all=False, uniform_conformers=True))"
# step 3: the catalogue, one file per molecule holding its conformers
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py build \
  --source /tmp/div7/prepared --dest catalogs/nci_diversity_set_7 \
  --id nci_diversity_set_7 --name "NCI Diversity Set VII" --version "VII (plates 4907-4926, 2024), 10 conformers" \
  --per-file --overwrite \
  --license "US Government work (NCI/DTP), no stated restriction; structures as assigned by the originator, not verified by DTP" \
  --source-url "https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/160989212/Compound+Sets" \
  --citation "NCI Developmental Therapeutics Program, Diversity Set VII (dtp.cancer.gov)" \
  --description "The NCI/DTP Diversity Set VII: one representative per chemical family, chosen by pharmacophore diversity from the ~140,000-compound DTP open repository. Prepared by the plugin from the official 2D SDF: 10 ETKDG conformers per molecule, salts stripped, unspecified stereocentres enumerated (up to 16 isomers), named by NSC number. 1580 of the 1581 compounds as 2662 molecules (compounds with more unspecified stereo elements than the 16-isomer cap were first kept as one mixed ensemble, then split by stereochemistry when the catalogue was prepared in place); NSC 153365 could not be embedded in 3D and the two NSC 48388 isomers hold a single conformer."
# step 4: prepare in place (keep mode: a copy pass that also splits the mixed ensembles)
/Applications/PyMOL.app/Contents/bin/python3.10 catalogs.py prepare --catalog catalogs/nci_diversity_set_7
```

A prepared file is named after its title (`NSC_100058__10R_15R_16R_.sdf`), so a partial
re-run of step 2 on a few files produces new names rather than replacing the old ones:
delete the old files before rebuilding.

The same page holds the other plated sets, built the same way: Mechanistic Set VI
(`MEC6.sdf`, 811 records), Natural Products Set VI (`NP6_Structures.sdf`, 373) and
Approved Oncology Drugs Set XI (`AODXI.sdf`, 179). The full NCI Open Database (265,242
structures, already 3D from CORINA, 198 MB gzipped) is at
https://cactus.nci.nih.gov/download/nci/NCI-Open_2012-05-01.sdf.gz and belongs in the
per-user folder, not in the plugin.

## Other redistributable sources

PubChem `Compound_3D` (public domain), the NCI Open Database on CACTUS (see above) and
COCONUT 3D (CC0) can be built the same way from their SDF or SDF.GZ chunks (`--source` accepts
gzipped files). Vendor catalogues (MolPort, Enamine, Mcule, ZINC tranches) may be built
from a download you are licensed for, but must not be shipped with the plugin. See
`ANALISI_cataloghi_pronti.md` §3 for the licensing table and per-source caveats.

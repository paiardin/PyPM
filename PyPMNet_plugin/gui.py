from datetime import datetime
from functools import partial
from PyQt5.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QLabel, QPushButton, QComboBox,
    QProgressBar, QMessageBox, QWidget, QCheckBox, QScrollArea, QGroupBox, QAction,
    QFileDialog, QTableWidget, QTableWidgetItem, QMainWindow, QLineEdit,  QToolButton,
    QDoubleSpinBox, QGridLayout, QHBoxLayout, QSizePolicy, QAbstractItemView, QInputDialog, QSpinBox,
    QMenuBar, QStackedWidget, QStyle, QStyleOptionGroupBox, QWIDGETSIZE_MAX,
    QRadioButton, QButtonGroup, QMenu, QStyledItemDelegate, QStyleOption, QStyleOptionViewItem,
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer, QSize, QSettings, QStandardPaths, QUrl
from PyQt5.QtGui import QPalette, QColor, QBrush, QPainter, QDesktopServices

import atexit
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from .utils.visualize import (visualize_single, close_model_groups, apply_site_view,
                              pymol_undo_paused, undo_paused,
                              style_reference_ligand, style_aligned_hit, SHOW_HYDROGENS_DEFAULT,
                              SITE_RADIUS_DEFAULT, INTERACTION_COLOR_DICT, PHARMACOPHORE_COLOR_DICT)
import sys
import csv
import html
import json
import math
import numpy as np
from src.pmnet.scoring.ligand import Ligand

# Ensure that the project root directory (where `src/` lives) 
# is included in sys.path for imports to work correctly.
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.pmnet import PharmacophoreModel
from src.pmnet.scoring.prepare_ligands import (
    prepare_database_3d, count_library_molecules, count_2d_molecules,
    library_counts_are_exact, LIBRARY_EXTENSIONS,
)

from src.pmnet.pharmacophore_model import ModelNodeCluster
from src.pmnet.scoring import graph_match as _graph_match
from src.pmnet.scoring.graph_match import engine_info, engine_summary
from .modeling import run_pharmacophore_model
from screening import run_screening
from ranking import NORM_MODES, NORM_LABELS, NORM_COLUMN, norm_description
from pose import (rigid_transform_3d, superpose_points, bumps_for_pose, BUMP_DISTANCE,
                  BumpPenalty, pose_choice_report, CLASH_MODELS, protein_index)
import clash_model
import pose_refine

# What Screening Settings proposes before the user touches it (5 Nov 2026): pose search
# on, exponential penalty, no free clash. `BumpPenalty()` itself stays "nothing applies"
# (CLI defaults, `read_screening_log` fallback, a run with no settings), so only the
# dialog and the main window's initial choice read this.
# NOTE(plugin, 2 Dec 2026, A. Paiardini's decisions): the continuous clash model
# (clash_model.py) is the default -- rigid protein, orientation search of 1-2-feature poses
# in the key, E_half 1.0 A^2, covalent option off. The count stays selectable ("legacy").
DEFAULT_BUMP_PENALTY = BumpPenalty(enabled=True, mode="halving", free_bumps=0, pose_search=True,
                                   model="overlap", e_half=clash_model.E_HALF, flex="rigid",
                                   rot_scan=True, relax_top_k=0, covalent=False)
from catalogs import discover_catalogs, screens_as_shipped, seed_scan, user_catalog_dir
import workers
import prep_cache
import features
import residues
from pymol import cmd

# Single source of truth for the formats the library can hold, so a message can never
# advertise a different set from the one the preparation actually walks.
_SUPPORTED_EXTS_TEXT = " / ".join(LIBRARY_EXTENSIONS)

DEFAULT_WEIGHTS = {
    "Cation": 8.0,
    "Anion": 8.0,
    "Aromatic": 4.0,
    "HBond_donor": 4.0,
    "HBond_acceptor": 4.0,
    "Halogen": 4.0,
    "Hydrophobic": 1.0,
}

# Hover text for the result-table headers: what each number is and what it is not.
COLUMN_TOOLTIPS = {
    "score": "Graph-matching score of the BEST conformer (raw, as PharmacoNet computes it).",
    "adj_score": ("Score multiplied by the bump penalty factor (see Screening Settings). "
                  "The table is ranked on this column when the penalty is on; `score` stays raw."),
    "norm_score": ("The ranked score normalised for size or coverage (Screening Settings, "
                   "Advanced). The table is ranked on this column when a normalisation is "
                   "on; `score` stays raw."),
    "mean_score": "Mean of the per-conformer scores (what upstream PharmacoNet returns).",
    "n_heavy": "Heavy atoms of the molecule: the score grows with size (an alkane C20 outscores benzene).",
    "n_clusters": ("Ligand feature clusters that entered the search (at most 20: PharmacoNet drops "
                   "the rest in silence)."),
    "coverage": ("Weighted fraction of the model's hotspot clusters matched by the best pairing: "
                 "1.0 = the whole pharmacophore, 0.2 = a corner of it."),
    "n_conformers": "Conformers scored for this molecule (sampling depth).",
    "bumps": ("Ligand heavy atoms closer than the bump distance to a protein heavy atom in the "
              "pose shown on double click (the best-match pose, or the searched one when "
              "'Search all matches' is on). The score cannot see the scaffold; this says "
              "whether it fits. Empty: no match, so no pose."),
    "min_dist": "Closest ligand-protein heavy-atom distance (Å) in the pose shown on double click.",
    "pose_score": ("Raw score of the pairing the pose was chosen from (pose search on). "
                   "Usually below `score`: the pose with the fewest clashes matches fewer "
                   "hotspots than the best-scoring one, which is often the molecule placed "
                   "backwards."),
    "clash_E": ("Overlap energy of the pose shown on double click (Å², clash model 'Overlap'): "
                "sum over ligand-protein heavy-atom pairs of max(0, 0.85 x (sum of van der Waals "
                "radii) - distance)^2; H-bond and salt-bridge pairs count only below 2.6 Å. "
                "0 = no overlap."),
    "clash_factor": ("0.5^(clash_E / E½): what the clash takes off the pose's score. 1 = no "
                     "overlap, 0.5 = one E½ of overlap; adj_score = pose_score x clash_factor "
                     "when the penalty is on."),
}

# Create a single QApplication instance if one does not exist already.
# This prevents multiple instances from being created when reloading the plugin.
app = QApplication.instance() or QApplication([])

# Apply Fusion style (modern, flat look)
app.setStyle("Fusion")
# Optional: set custom font
# app.setFont(QFont("Segoe UI", 10))
# ----- Configure Dark Theme Palette -----
palette = QPalette()
# General window background
palette.setColor(QPalette.Window, QColor(53, 53, 53))
# Default text color
palette.setColor(QPalette.WindowText, Qt.white)
# Input fields background
palette.setColor(QPalette.Base, QColor(25, 25, 25))
# Alternate row backgrounds (e.g., in tables)
palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
# Tooltips: dark background + light text. (Both were white before, so the text
# was invisible and the tooltip looked like an empty white box.)
palette.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
palette.setColor(QPalette.ToolTipText, Qt.white)
# Text and button colors
palette.setColor(QPalette.Text, Qt.white)
palette.setColor(QPalette.Button, QColor(53, 53, 53))
palette.setColor(QPalette.ButtonText, Qt.white)
# Highlight / alert colors
palette.setColor(QPalette.BrightText, Qt.red)
palette.setColor(QPalette.Link, QColor(42, 130, 218))
palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
palette.setColor(QPalette.HighlightedText, Qt.black)
# Disabled state colors
palette.setColor(QPalette.Disabled, QPalette.Button, QColor(35, 35, 35))  # darker background
palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(120, 120, 120))  # gray text
palette.setColor(QPalette.Disabled, QPalette.Text, QColor(120, 120, 120))  # affects line edits, etc.
# Labels of checkboxes/labels use WindowText, not Text: without this they stayed
# bright white when disabled, so a frozen control did not look frozen.
palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor(120, 120, 120))
# Apply the custom palette globally
app.setPalette(palette)


# --- Plugin Directories Setup ---

# Absolute path to plugin directory
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))

# Where models and screenings are written (3 Nov 2026). Until then everything went to
# `<plugin>/Results`, i.e. INSIDE the PyMOL application bundle: invisible in the Finder,
# wiped by a PyMOL update, and mixed with the plugin's own code. The root is now a folder
# of the user's, remembered in QSettings and changeable from Settings > Choose Results Folder…; the
# default is ~/Documents/PyPMNet. Nothing is created at import time: the folder appears
# with the first model. Older results stay where they were; Open Model… and Open
# Screening Results… browse anywhere.
LEGACY_RESULT_DIR = os.path.join(PLUGIN_DIR, "Results")
RESULTS_ROOT_KEY = "results/root"
# Size cap of the prepared-library cache (prep_cache.py), in MB. No dialog sets it: the
# default suits a laptop, and `defaults write`/the plist is there for the rare exception.
PREP_CACHE_MAX_MB_KEY = "prep_cache/max_mb"


def open_prep_cache():
    """The prepared-library cache with the remembered cap, or None (disabled, unwritable)."""
    try:
        max_mb = int(QSettings("PyPMNet", "PyPMNet").value(PREP_CACHE_MAX_MB_KEY, 0, type=int)) or None
    except Exception:
        max_mb = None
    return prep_cache.PreparedLibraryCache.open_default(max_mb)


def default_results_root() -> str:
    docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or os.path.expanduser("~")
    return os.path.join(docs, "PyPMNet")


def results_root() -> str:
    """The folder new models and screenings go to (remembered; default under Documents)."""
    try:
        stored = QSettings("PyPMNet", "PyPMNet").value(RESULTS_ROOT_KEY, "", type=str)
    except Exception:
        stored = ""
    stored = os.path.expanduser(str(stored or "").strip())
    return stored if os.path.isabs(stored) else default_results_root()


def set_results_root(path: str | None):
    """Remember `path` as the results folder; None or "" goes back to the default."""
    settings = QSettings("PyPMNet", "PyPMNet")
    if path:
        settings.setValue(RESULTS_ROOT_KEY, os.path.abspath(os.path.expanduser(str(path))))
    else:
        settings.remove(RESULTS_ROOT_KEY)


# `rigid_transform_3d` (Kabsch) now lives in pose.py, shared with the screening worker, so
# the pose drawn here and the bump count in the results table come from the same code.


def pymol_matrix_from_rt(R, t):
    """
    PyMOL 4x4 row-major transform matrix.
    """
    return [
        float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(t[0]),
        float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(t[1]),
        float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(t[2]),
        0.0,            0.0,            0.0,            1.0,
    ]


def transformed_point(point, R, t):
    point = np.asarray(point, dtype=float)
    return R @ point + t


# The aligned hit drawn on double click in the results window: one top group in
# PyMOL's object panel, so the whole pose goes on and off with a single click, the
# ligand and the matched features under it, and one subgroup per matched pair
# (ligand feature, model hotspot, dashed link) to switch a single match.
PMNET_ALIGN_GROUP = "PMNetAlign"
PMNET_ALIGN_LIGAND = "PMNetAlign_ligand"
PMNET_ALIGN_MATCHES = "PMNetAlign_matches"

# NOTE(plugin, 2 Dec 2026): hydrogens on or off in every view the plugin draws (off by
# default, utils/visualize.py SHOW_HYDROGENS_DEFAULT). One remembered setting, shared by
# the main window (receptor site, reference ligand) and the results window (aligned hit).
SHOW_HYDROGENS_KEY = "show_hydrogens"


def stored_show_hydrogens() -> bool:
    """The remembered "Show hydrogens" choice, or the default (off)."""
    try:
        return bool(QSettings("PyPMNet", "PyPMNet").value(SHOW_HYDROGENS_KEY, SHOW_HYDROGENS_DEFAULT, type=bool))
    except Exception:
        return SHOW_HYDROGENS_DEFAULT


# NOTE(plugin, 3 Dec 2026): "Refine displayed pose" in the results window. The pose drawn on
# a double click is the chosen pose after clash_model.display_pose_report (rigid relaxation on
# the overlap energy, no atom moving more than 1 A); the ranking, the pose choice and the CSV
# never change. On by
# default (A. Paiardini, 3 Dec 2026); one remembered setting; Overlap screenings only.
REFINE_POSE_KEY = "refine_displayed_pose"
REFINE_POSE_DEFAULT = True


def stored_refine_pose() -> bool:
    """The remembered "Refine displayed pose" choice, or the default (on)."""
    try:
        return bool(QSettings("PyPMNet", "PyPMNet").value(REFINE_POSE_KEY, REFINE_POSE_DEFAULT, type=bool))
    except Exception:
        return REFINE_POSE_DEFAULT


def clear_pmnet_alignment_objects():
    """
    Remove previously displayed aligned screening ligand/features.
    """
    # Deleting a group deletes its members too: the top group takes everything with
    # it; the loose names cover a session where the objects were not grouped.
    cmd.delete(PMNET_ALIGN_GROUP)
    for name in list(cmd.get_names()):
        if name.startswith("PMNetAlign_"):
            cmd.delete(name)


# Box-center preview objects drawn by the modeling panel.
PMNET_CENTER_OBJ = "PMNet_center"
PMNET_BOX_OBJ = "PMNet_box"

# Feature objects created by utils/visualize.py: '<prefix>_hotspot3', '<prefix>_point3',
# '<prefix>_interaction3'.
_PLUGIN_FEATURE_RE = re.compile(r"(?:^|_)(?:hotspot|point|interaction)\d+$")


def is_plugin_object(name: str) -> bool:
    """
    True for PyMOL objects created by the plugin itself.

    The pharmacophore visualization adds two pseudoatoms per feature
    (`*_hotspot<N>`, `*_point<N>`) plus a distance object, and the box-center
    preview / screening alignment add their own. Those are `object:molecule`
    just like a receptor, so without this filter they would flood the
    receptor/ligand pickers as soon as a model is loaded — which now matters,
    because the modeling panel lives in the main window and stays visible.
    """
    return (
        name in (PMNET_CENTER_OBJ, PMNET_BOX_OBJ)
        or name.startswith("PMNetAlign_")
        or bool(_PLUGIN_FEATURE_RE.search(name))
    )


def _cuda_available() -> bool:
    """True only if a CUDA GPU is actually usable (NVIDIA + a CUDA build of torch).

    On macOS / CPU-only torch this is always False, so the GPU option stays
    disabled and the modeling runs on CPU.
    """
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


OVERLAP_DISTANCE = 1.5  # mirrors src/pmnet/utils/density_map.py

# PharmacoNet voxel box: size 64 * resolution 0.5 (src/pmnet/data/parser.py),
# so the half-extent of the cube actually seen by the network is (64-1)*0.5/2.
# Used both for the preview cube and for the pre-run check on the box content.
BOX_HALF_EXTENT = 0.5 * (64 - 1) / 2

# How close a group that pocket extraction will delete has to be before the user
# is warned about it. Calibrated on a 29-structure panel (metalloenzymes, heme /
# flavo / NAD enzymes, kinases, plus negative controls whose box holds only
# crystallization additives): every cutoff between 7.0 and 8.5 A flags all 19
# structures whose ligand really touches a metal or a cofactor and none of the 10
# that only have junk in the box, so 8.0 A sits in the middle of the plateau.
SITE_RADIUS_LIGAND = 8.0
# Same sweep measured from the box center alone — the only thing known in
# apo / manual / selection mode, where there is no ligand to measure from. The
# plateau moves to 12.0-13.5 A; the ~5 A offset is the measured centroid penalty
# (median 3.0 A, up to 7.2 A for an elongated ligand such as sotorasib in 6oim).
SITE_RADIUS_CENTER = 13.0
# Below this, a "neighbour" is not a neighbour: it is an alternate conformation of
# the selected ligand modelled under a second het code, or a fragment covalently
# bonded to it (0.3 A for the doxepin E/Z pair in 3rze, 0.1 A for the hydrolysed
# topotecan in 1k4t, 1.4 A across the LINK of the multi-residue inhibitor in 6lu7).
# Real co-bound species cannot come closer than a van der Waals contact — the
# nearest one on the calibration panel is the 3nxu heme at 2.2 A — so anything
# under this belongs to the ligand and is not reported as pocket content.
SITE_CONTACT_FLOOR = 1.6

# Chemical elements whose presence in a pocket changes what a ligand can do, i.e.
# metals a ligand can coordinate. Group 1 (Li, Na, K, Rb, Cs) is deliberately
# absent: Na is the most frequent het code in the PDB and is almost always a
# surface or buffer ion, so flagging it would cost the guard its credibility.
# Halides and the metalloids As/Se/B are absent too — they are ligand atoms or
# buffer components (and Se keeps selenomethionine from ever tripping this).
METAL_ELEMENTS = frozenset("""
    BE MG AL CA SC TI V CR MN FE CO NI CU ZN GA SR Y ZR NB MO RU RH PD AG CD
    IN SN SB BA LA CE PR ND SM EU GD TB DY HO ER TM YB LU HF TA W RE OS IR PT
    AU HG TL PB BI U
""".split())
_ALKALI_ELEMENTS = frozenset(("LI", "NA", "K", "RB", "CS"))

# Het codes that are never worth a note. Mostly crystallization chemistry —
# solvents, cryoprotectants, buffers, precipitants, detergents, spectator ions —
# but also heavy-atom phasing metals (HG, PT, AU, CD, lanthanides), which must
# override the element rule above so a mercury derivative does not warn on an
# ordinary run, and the peptide capping groups ACE/NME/NH2.
#
# This is a suppression list, NOT a definition of "unimportant": anything absent
# from it is reported. That direction is deliberate — a cofactor missing from a
# whitelist would be dropped in silence, which is the bug being fixed here, while
# an unlisted additive merely adds its name to the one-line note.
SILENT_HET_RESN = frozenset("""
    ACE ACN ACT ACY AG AM AR AU AZI BA BCT BET BGL BME BNG BOG BR BTB BU1 BU2
    BU3 C8E CAC CCN CD CE CHD CIT CL CO3 CPS CS CXE CXS D10 D12 DDQ DGA DIO DMF
    DMS DMU DOD DR6 DTD DTL DTT DTU DTV DXC DY EDO EDT EOH EPE ETA ETF ETX EU F
    F09 FLC FMT GAI GD GOL HED HEX HEZ HG HO HOH HP6 HTG IMD IOD IPA JEF K
    KR LA LDA LI LI1 LMN LMT LMU LU M2M MB3 MES MLA MLI MLT MOH MPD MPO MPT MRD
    MTL MXE MYS NA ND NE NH2 NH4 NHE NME NO2 NO3 OCT OLC OXD OXL P15 P33 P4C P6G
    PB PC1 PDO PDT PE3 PE4 PE5 PE8 PEE PEG PG0 PG4 PG5 PG6 PGE PGO PGR PGT PI
    PIN PLC PO4 POV PR PT PUT PX4 PYE RB SCN SDS SIN SM SO3 SO4 SOR SPD SPM SR
    TAM TAR TAU TB TBU TCE TFA TL TLA TMA TOE TRI TRS TRT UND URE WAT XE XPE YB
    YT3 1BO 1PE 2CV 2HP 2PE 7PE 12P 15P
""".split())


def build_edited_model_state(state, skip_indices=None, position_overrides=None, radius_overrides=None):
    """
    Apply node-level edits (deselect / move / radius) to a serialized
    PharmacophoreModel *state dict* and return a new, fully consistent state.

    The edits are keyed by ``node.index`` — the SAME index shown in the GUI —
    and applied to the FINAL model nodes, never to the pre-segmentation hotspot
    list. This is what makes deselect/move/radius hit exactly the intended
    feature (fixes the index-aliasing bug where one hotspot maps to several
    nodes). No network re-inference is performed: edges and clusters are
    recomputed from the surviving nodes with the original formulas
    (edge: mean=||c_i-c_j||, std=sqrt(r_i^2+r_j^2), overlap if mean<1.5;
    cluster: center=mean(centers), size=max(||c-center||+2r)), so unedited
    nodes keep identical geometry.
    """
    skip = {int(i) for i in (skip_indices or [])}
    pos = {int(k): tuple(float(c) for c in v) for k, v in (position_overrides or {}).items()}
    rad = {int(k): float(v) for k, v in (radius_overrides or {}).items()}

    # 1) Surviving nodes (keep original order); apply position/radius edits.
    survivors, remap = [], {}
    for n in state["nodes"]:
        oi = int(n["index"])
        if oi in skip:
            continue
        m = dict(n)
        if oi in pos:
            # The override carries the new PHARMACOPHORE POINT position. Only
            # `center` drives scoring (cluster centers + edge distances); the
            # protein-side `hotspot_position` (visual anchor) is left untouched.
            m["center"] = [float(c) for c in pos[oi]]
        if oi in rad:
            m["radius"] = rad[oi]
        remap[oi] = len(survivors)
        survivors.append(m)

    centers = [tuple(float(c) for c in m["center"]) for m in survivors]
    radii = [float(m["radius"]) for m in survivors]
    itypes = [m["interaction_type"] for m in survivors]   # density type -> edge_type
    ptypes = [m["type"] for m in survivors]                # pharmacophore type -> cluster
    n = len(survivors)

    # 2) Rebuild the complete edge graph (with self-loops, as in the original).
    edges = []
    neighbor = [dict() for _ in range(n)]
    overlapped = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            dm = math.dist(centers[i], centers[j])
            ds = math.sqrt(radii[i] ** 2 + radii[j] ** 2)
            idx = len(edges)
            edges.append(dict(
                index=idx,
                node_indices=[i, j],
                edge_type=[min(itypes[i], itypes[j]), max(itypes[i], itypes[j])],
                distance_mean=dm,
                distance_std=ds,
            ))
            neighbor[i][j] = idx
            neighbor[j][i] = idx
            if dm < OVERLAP_DISTANCE:
                overlapped[i].append(j)
                if i != j:
                    overlapped[j].append(i)
    for i, m in enumerate(survivors):
        m["index"] = i
        m["neighbor_edge_dict"] = {str(j): neighbor[i][j] for j in neighbor[i]}
        m["overlapped_nodes"] = overlapped[i]

    # 3) Recompute clusters over the surviving members (drop emptied clusters).
    new_cluster_dict = {}
    for ctype, clusters in state["node_cluster_dict"].items():
        kept = []
        for c in clusters:
            members = [remap[oi] for oi in (int(x) for x in c["node_indices"]) if oi in remap]
            if not members:
                continue
            cx = sum(centers[m][0] for m in members) / len(members)
            cy = sum(centers[m][1] for m in members) / len(members)
            cz = sum(centers[m][2] for m in members) / len(members)
            size = max(math.dist((cx, cy, cz), centers[m]) + 2 * radii[m] for m in members)
            kept.append(dict(
                cluster_type=c["cluster_type"],
                node_indices=list(members),
                node_types=sorted({ptypes[m] for m in members}),
                center=[cx, cy, cz],
                size=size,
            ))
        new_cluster_dict[ctype] = kept

    # 4) node_dict: filter + remap onto the new indices.
    new_node_dict = {
        it: [remap[oi] for oi in (int(x) for x in idxs) if oi in remap]
        for it, idxs in state["node_dict"].items()
    }

    return dict(
        pdbblock=state.get("pdbblock"),
        nodes=survivors,
        edges=edges,
        node_cluster_dict=new_cluster_dict,
        node_dict=new_node_dict,
    )

class ListResizeGrip(QWidget):
    """
    Drag handle under the feature list: dragging it resizes the list.

    It works by resizing the *window* by the dragged amount. The list is the only
    section that stretches, so all of it lands there — and the other sections keep
    the height their contents need. (A splitter would instead take the room from
    the neighbouring sections, whose contents are fixed-size, so their panes would
    only gain empty space.)
    """

    HEIGHT = 11
    # Dots drawn in the middle, as a splitter handle does.
    DOTS = 7
    DOT_SIZE = 3
    DOT_GAP = 3
    # Dots use the text colour so they contrast with the background in any theme;
    # these alphas keep them a hint rather than a heading, and brighten on hover.
    DOT_ALPHA = 190
    DOT_ALPHA_HOVER = 255

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self._window = window
        self.setFixedHeight(self.HEIGHT)
        self.setCursor(Qt.SizeVerCursor)
        self.setAttribute(Qt.WA_Hover, True)
        self._press_y = None
        self._start_height = 0
        self._hover = False

    # -- drag ----------------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        self._press_y = event.globalY()
        self._start_height = self._window.height()
        event.accept()

    def mouseMoveEvent(self, event):
        if self._press_y is None:
            return super().mouseMoveEvent(event)
        wanted = self._start_height + (event.globalY() - self._press_y)
        # Qt clamps the shrinking side against minimumSizeHint() on its own; only
        # growing needs a limit: the window's bottom edge must stay on the screen
        # (its top edge does not move while dragging, hence "in place").
        limit = 0
        if hasattr(self._window, "_max_height_in_place"):
            limit = self._window._max_height_in_place()
        else:
            screen = QApplication.primaryScreen()
            if screen is not None:
                limit = screen.availableGeometry().height()
        if limit:
            wanted = min(wanted, limit)
        self._window.resize(self._window.width(), max(0, wanted))
        event.accept()

    def mouseReleaseEvent(self, event):
        self._press_y = None
        event.accept()

    # -- look ----------------------------------------------------------
    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        color = QColor(self.palette().color(QPalette.WindowText))
        color.setAlpha(self.DOT_ALPHA_HOVER if self._hover else self.DOT_ALPHA)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        span = self.DOTS * self.DOT_SIZE + (self.DOTS - 1) * self.DOT_GAP
        x = (self.width() - span) // 2
        y = (self.height() - self.DOT_SIZE) // 2
        for _ in range(self.DOTS):
            painter.drawEllipse(x, y, self.DOT_SIZE, self.DOT_SIZE)
            x += self.DOT_SIZE + self.DOT_GAP


class CollapsibleGroupBox(QGroupBox):
    """
    A QGroupBox that folds its contents away, with the arrow left of the title.

    Qt cannot place a widget inside a group-box title, so the arrow is a child
    button positioned over the title area (its exact spot comes from the style,
    so it follows the platform's title metrics) and the title text is pushed
    right by the same amount through the stylesheet.

    The contents go into a single child widget, which is what gets hidden: that
    keeps the fold state independent of whatever the section holds. A folded
    section also drops its padding and its frame, so it shows as a plain title
    row instead of an empty box.

    Use `expanded_changed` rather than QGroupBox.toggled — the latter belongs to
    the checkable-groupbox feature, which this class does not use.
    """

    ARROW_SIZE = 14
    # Gap kept between the arrow and the title text.
    ARROW_SPACING = 4

    expanded_changed = pyqtSignal(bool)

    def __init__(self, title, content_layout=None, parent=None, expanded=True):
        super().__init__(title, parent)
        # Room for the arrow inside the title; the frame is dropped while folded.
        self._title_style = (
            "QGroupBox::title { padding-left: %dpx; }"
            % (self.ARROW_SIZE + self.ARROW_SPACING)
        )
        self._folded_style = self._title_style + " QGroupBox { border: none; }"

        self.arrow = QToolButton(self)
        self.arrow.setFixedSize(self.ARROW_SIZE, self.ARROW_SIZE)
        self.arrow.setAutoRaise(True)
        self.arrow.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.arrow.setCheckable(True)
        self.arrow.setChecked(bool(expanded))
        self.arrow.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.arrow.setFocusPolicy(Qt.NoFocus)
        self.arrow.setCursor(Qt.PointingHandCursor)
        self.arrow.toggled.connect(self._on_arrow_toggled)

        self.content = QWidget(self)
        outer = QVBoxLayout(self)
        outer.addWidget(self.content)
        _m = outer.contentsMargins()
        self._margins = (_m.left(), _m.top(), _m.right(), _m.bottom())
        if content_layout is not None:
            self.content.setLayout(content_layout)
        self.content.setVisible(bool(expanded))
        self._apply_fold_style(bool(expanded))

    # -- API -----------------------------------------------------------
    def content_layout(self):
        return self.content.layout()

    def is_expanded(self) -> bool:
        return self.arrow.isChecked()

    def set_expanded(self, expanded: bool):
        self.arrow.setChecked(bool(expanded))

    # -- internals -----------------------------------------------------
    def _apply_fold_style(self, expanded: bool):
        """Frame + padding: full box when expanded, bare title row when folded."""
        self.setStyleSheet(self._title_style if expanded else self._folded_style)
        outer = self.layout()
        if outer is not None:
            left, _, right, _ = self._margins
            outer.setContentsMargins(
                *(self._margins if expanded else (left, 0, right, 0))
            )
        # A folded section is only a title row, so nothing may stretch it into an
        # empty box. minimumSizeHint(), not sizeHint(): with the contents hidden
        # the latter is 0 (an empty layout), the former is the title row Qt draws.
        self.setMaximumHeight(QWIDGETSIZE_MAX if expanded
                              else self.minimumSizeHint().height())

    def _on_arrow_toggled(self, expanded: bool):
        self.content.setVisible(expanded)
        self.arrow.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self._apply_fold_style(expanded)
        # The style change moves the title, so the arrow has to follow it.
        self._position_arrow()
        self.expanded_changed.emit(expanded)

    def _title_rect(self):
        """Rect of the title text, as the current style lays it out."""
        opt = QStyleOptionGroupBox()
        self.initStyleOption(opt)
        return self.style().subControlRect(
            QStyle.CC_GroupBox, opt, QStyle.SC_GroupBoxLabel, self
        )

    def _position_arrow(self):
        """Centre the arrow vertically on the title, just left of its text."""
        label = self._title_rect()
        # `label` already includes the stylesheet padding, so the arrow goes into
        # that padding: at the label's left edge minus the reserved width.
        x = max(0, label.left() - self.ARROW_SIZE - self.ARROW_SPACING)
        y = label.top() + (label.height() - self.ARROW_SIZE) // 2
        self.arrow.move(x, max(0, y))
        self.arrow.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_arrow()

    def showEvent(self, event):
        super().showEvent(event)
        self._position_arrow()

    def mousePressEvent(self, event):
        """Clicking anywhere on the title row folds/unfolds, as the arrow does."""
        label = self._title_rect()
        on_title = (event.button() == Qt.LeftButton
                    and label.top() <= event.y() <= label.bottom())
        if on_title:
            self.arrow.toggle()
            event.accept()
            return
        super().mousePressEvent(event)


class CollapsibleRow(QWidget):
    """
    A single feature row with a toggle arrow and a hidden content area.
    The header holds your checkbox; the content is a small panel that expands/collapses.
    """
    def __init__(self, header_widget: QWidget, content_widget: QWidget, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        # Header: arrow + header widget (e.g., checkbox)
        header = QWidget(self)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(8)

        self.toggle_btn = QToolButton(header)
        self.toggle_btn.setFixedSize(24, 24)
        self.toggle_btn.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.toggle_btn.setArrowType(Qt.RightArrow)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(False)

        hl.addWidget(self.toggle_btn)
        hl.addWidget(header_widget, 1)
        outer.addWidget(header)

        # Content area (hidden by default)
        self.content = QWidget(self)
        v = QVBoxLayout(self.content)
        v.setContentsMargins(24, 4, 8, 8)  # indent a bit to align under the header
        v.addWidget(content_widget)
        self.content.setVisible(False)
        outer.addWidget(self.content)

        # Toggle logic
        self.toggle_btn.toggled.connect(self._on_toggled)

    def _on_toggled(self, checked: bool):
        self.content.setVisible(checked)
        self.toggle_btn.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)

class ScreenFitMixin:
    """
    Keeps a top-level window entirely on the screen it is on.

    For a window whose page lives in a WindowScrollArea (attribute `page_scroll`):
    on first show it opens at its natural height when that fits, else as tall as
    the screen allows; whenever it grows afterwards, _place_on_screen() caps it to
    the screen and pushes it back on. Mixed into PMNetGUI and WeightsDialog, ahead
    of the Qt base class.
    """

    def showEvent(self, event):
        first = not getattr(self, "_shown_once", False)
        self._shown_once = True
        if first:
            # Before the native window exists Qt opens a top-level at its size
            # hint bounded to 2/3 of the screen; set the real initial size now so
            # the first frame already has it...
            self._fit_to_contents()
        super().showEvent(event)
        if first:
            # ...and redo it once the title bar height is known, which on some
            # platforms is only after the window has been mapped.
            QTimer.singleShot(0, self._fit_to_contents)

    # ------------------------------------------------------------------
    # Screen bounds: the window stays entirely on its screen, whatever it holds
    # ------------------------------------------------------------------
    def _fit_to_contents(self):
        """
        Open at the natural height when that fits the screen, else as tall as the
        screen allows (the page then scrolls). Also used after the contents
        change size (a folded section), in place of adjustSize().
        """
        # A section shown or hidden a moment ago has only posted its layout
        # request: make the size hint current before reading it.
        page_scroll = getattr(self, "page_scroll", None)
        if page_scroll is not None:
            page_scroll.updateGeometry()
        own = self.layout()
        if own is not None:
            own.invalidate()
            own.activate()
        wanted = self.sizeHint().height()
        max_h = self._max_height()
        self.resize(self.width(), min(wanted, max_h) if max_h else wanted)
        self._place_on_screen()

    def _screen_area(self):
        """Usable area (menu bar and dock excluded) of the screen the window is on."""
        screen = self.screen() or QApplication.primaryScreen()
        return screen.availableGeometry() if screen is not None else None

    def _frame_extra(self):
        """Height the title bar adds around the client area (0 before the first show)."""
        return max(0, self.frameGeometry().height() - self.geometry().height())

    def _max_height(self):
        """Tallest client height that fits on the screen (0 when unknown)."""
        area = self._screen_area()
        if area is None:
            return 0
        return max(0, area.height() - self._frame_extra())

    def _max_height_in_place(self):
        """
        Tallest client height whose bottom edge stays on the screen without moving
        the window (0 when unknown). This is the grip's growth limit.
        """
        area = self._screen_area()
        if area is None:
            return 0
        return max(0, area.bottom() + 1 - self.frameGeometry().top() - self._frame_extra())

    def _place_on_screen(self):
        """
        Shrink and/or move the window so that all of it is on its screen.

        Growing (a loaded model, an unfolded section) keeps the top edge in place,
        so it is the bottom -- where the Run button is -- that ends up off screen.
        The window is capped to the screen height first (possible now that the page
        scrolls), then pushed up, or left, as far as needed.
        """
        area = self._screen_area()
        if area is None or not self.isVisible():
            return
        max_h = self._max_height()
        if max_h and self.height() > max_h:
            self.resize(self.width(), max_h)
        frame = self.frameGeometry()
        x = max(area.left(), min(frame.x(), area.right() + 1 - frame.width()))
        y = max(area.top(), min(frame.y(), area.bottom() + 1 - frame.height()))
        if (x, y) != (frame.x(), frame.y()):
            # For a top-level window, move() positions the frame's top-left corner.
            self.move(x, y)


class WindowScrollArea(QScrollArea):
    """
    Scroll area holding the whole page of the main window.

    Qt never lets a window shrink below the minimum its contents ask for, and the
    page (modeling panel, feature list, databases) has grown past the height of a
    laptop screen. With the page in here the window's own minimum is small: when
    the window is shorter than the page, the page scrolls instead of the window
    running off the screen (or refusing to shrink onto it).

    QScrollArea.sizeHint() is capped at 36x24 font heights, which would make the
    window open far smaller than its contents even on a tall screen; the hint is
    taken from the page itself instead, so the window opens at its natural size
    whenever that fits (ScreenFitMixin._fit_to_contents).
    """

    # Window height below which scrolling the page stops being useful.
    MIN_HEIGHT = 160

    def __init__(self, page, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        # The page is part of the window, not a document: keep the window colour
        # instead of the darker Base colour a scroll area's viewport uses.
        self.viewport().setBackgroundRole(QPalette.Window)
        self.setWidget(page)

    def sizeHint(self):
        page = self.widget()
        if page is None:
            return super().sizeHint()
        frame = 2 * self.frameWidth()
        hint = page.sizeHint()
        layout = page.layout()
        if layout is not None and layout.hasHeightForWidth():
            # A word-wrapped label's sizeHint is taken at an arbitrary width, so a page
            # full of them asks for far more height than it uses once laid out. Ask the
            # layout for the height at the width the page will actually get: the
            # viewport's once shown, the page's own hint before that.
            width = max(hint.width(), page.minimumSizeHint().width())
            if self.isVisible():
                width = max(width, self.viewport().width())
            hint.setHeight(max(layout.heightForWidth(width),
                               page.minimumSizeHint().height()))
        return hint + QSize(frame, frame)

    def minimumSizeHint(self):
        page = self.widget()
        if page is None:
            return super().minimumSizeHint()
        frame = 2 * self.frameWidth()
        # Never narrower than the page (there is no horizontal scrolling), plus
        # the room the vertical scroll bar takes when it shows.
        width = (page.minimumSizeHint().width() + frame
                 + self.verticalScrollBar().sizeHint().width())
        return QSize(width, self.MIN_HEIGHT)


PREPARED_LIB_PREFIX = "pmnet_prepared_"
# A library whose owning process is gone is an orphan. One named by an older plugin build
# carries no owner to ask about, so it is given a day of grace instead.
_UNOWNED_LIB_GRACE_S = 24 * 3600


def _prepared_lib_owner(name: str) -> int | None:
    """The pid stamped into a prepared-library directory name, None for the old format."""
    if not name.startswith(PREPARED_LIB_PREFIX):
        return None
    head = name[len(PREPARED_LIB_PREFIX):].split("_", 1)[0]
    return int(head) if head.isdigit() else None


def _process_is_alive(pid: int) -> bool:
    """Whether a pid is still running. When it cannot be told, say yes and keep the files."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True           # running, owned by another user
    except OSError:
        return True           # cannot tell: never delete on a guess
    return True


def prepared_library_is_orphan(name: str, age_s: float) -> bool:
    """Whether this process may delete a prepared library it did not create.

    The owner's pid is part of the directory name, so a library another PyMOL is
    screening with is never swept. It used to be: the sweep deleted every
    `pmnet_prepared_*` in the temp directory, so opening the plugin in a second PyMOL
    pulled the library out from under a running screening, which then reported
    «could not write» for every molecule left (F1-10).

    A pid can be recycled by the system, in which case an orphan looks alive and survives
    one sweep; the next one collects it, which is the harmless side to err on. Directories
    named before the owner stamp existed have no pid to read, so their age is the only
    signal available, and a library being written to right now is never old.
    """
    owner = _prepared_lib_owner(name)
    if owner is None:
        return age_s > _UNOWNED_LIB_GRACE_S
    return not _process_is_alive(owner)


class PreparedLibrary:
    """Owner of the temporary 3D library of one screening run.

    The directory used to leak on five separate exits: an exception during preparation,
    an empty library, an exception between preparation and launch, closing PyMOL with the
    results window open, and — the likeliest of all — pressing ESC on the results window,
    which hides a QDialog without ever emitting closeEvent. In "regenerate uniform
    ensemble" mode each molecule costs N conformers, so the leftovers reach GB.

    Ownership is explicit: whoever holds the object releases it, `release()` is idempotent,
    and an atexit hook plus a startup sweep catch whatever still slips through.
    """

    _live: "set[PreparedLibrary]" = set()

    def __init__(self, path=None, owned=True):
        # No path: a temporary folder of our own, as always. A path: a folder someone else
        # keeps (an entry of the prepared-library cache, 4 Nov 2026), which `release()`
        # must leave alone — the next run wants it.
        if path is None:
            path = tempfile.mkdtemp(prefix=f"{PREPARED_LIB_PREFIX}{os.getpid()}_")
            owned = True
        self.path = str(path)
        self.owned = bool(owned)
        if self.owned:
            PreparedLibrary._live.add(self)

    @classmethod
    def borrowed(cls, path):
        """A library held by the cache: usable like any other, never deleted by us."""
        return cls(path=path, owned=False)

    def release(self):
        PreparedLibrary._live.discard(self)
        if self.owned and self.path and os.path.isdir(self.path):
            shutil.rmtree(self.path, ignore_errors=True)
        self.path = None

    @classmethod
    def release_all(cls):
        for lib in list(cls._live):
            lib.release()

    @staticmethod
    def sweep_stale():
        """Delete prepared libraries orphaned by an earlier session (e.g. a crash)."""
        removed = 0
        try:
            root = Path(tempfile.gettempdir())
            now = time.time()
            for d in root.glob(f"{PREPARED_LIB_PREFIX}*"):
                if not d.is_dir():
                    continue
                try:
                    age = now - d.stat().st_mtime
                except OSError:
                    continue   # vanished under us, or not ours to look at
                if not prepared_library_is_orphan(d.name, age):
                    continue
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        except Exception as e:
            print(f"[PyPMNet] could not sweep stale prepared libraries: {e}")
        if removed:
            print(f"[PyPMNet] removed {removed} orphaned prepared librar(ies) from a previous session")


atexit.register(PreparedLibrary.release_all)


class VirtualScreeningRunner(QThread):
    finished = pyqtSignal(str, bool, int)  # csv path, was cancelled, molecules scored
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int)        # done, total

    def __init__(self, model_path, library_path, result_path, cpus=1, weights=None, prep_failures=None,
                 bump_penalty=None, normalize="none"):
        super().__init__()
        self.model_path = model_path
        self.library_path = library_path
        self.result_path = result_path
        self.cpus = cpus
        self.weights = weights or {}
        self.prep_failures = prep_failures or []
        self.bump_penalty = bump_penalty
        self.normalize = normalize
        # Set from the GUI thread, read from this one: a plain bool is enough, since a
        # single flipped flag needs no atomicity and it is only ever set to True.
        self._cancel = False

    def request_cancel(self):
        self._cancel = True

    def run(self):
        try:
            valid, _failures, cancelled = run_screening(
                pharmacophore_model_path=self.model_path,
                library_dir=self.library_path,
                out_csv_path=self.result_path,
                cpus=self.cpus,
                weights=self.weights,
                prep_failures=self.prep_failures,
                progress_cb=lambda done, total: self.progress.emit(done, total),
                should_cancel=lambda: self._cancel,
                bump_penalty=self.bump_penalty,
                normalize=self.normalize,
            )
            self.finished.emit(self.result_path, cancelled, len(valid))
        except Exception as e:
            self.error.emit(str(e))


class LibraryPreparationRunner(QThread):
    """Builds the 3D library off the GUI thread.

    The preparation used to run inside the button handler: a `ProgressWindow` was shown,
    `processEvents()` was called once, and then the window froze for the whole job with an
    indeterminate bar and no way out — measured 26 s per 2000 molecules, so tens of minutes
    on a real catalogue. Same shape as `VirtualScreeningRunner`, so both steps of a run
    behave the same way.
    """

    finished = pyqtSignal(object)      # PreparationResult
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int)    # done, total

    def __init__(self, input_dir, output_dir, num_conformers=10, regenerate_all=False,
                 uniform_conformers=False, cache=None):
        super().__init__()
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.num_conformers = num_conformers
        self.regenerate_all = regenerate_all
        self.uniform_conformers = uniform_conformers
        # A `prep_cache.PreparedLibraryCache`, or None to prepare into `output_dir` as
        # before. With a cache, `output_dir` is ignored: the thread decides where the
        # library ends up and reports it on the result (`prepared_dir`, `cache_hit`,
        # `cache_entry`), because the GUI thread must not stat 10,000 files to find out.
        self.cache = cache
        # Set from the GUI thread, read from this one: a plain bool is enough, since a
        # single flipped flag needs no atomicity and it is only ever set to True.
        self._cancel = False

    def request_cancel(self):
        self._cancel = True

    def run(self):
        try:
            self.finished.emit(self._run())
        except Exception as e:
            self.error.emit(str(e))

    def _prepare(self, output_dir):
        return prepare_database_3d(
            self.input_dir,
            output_dir,
            num_conformers=self.num_conformers,
            regenerate_all=self.regenerate_all,
            uniform_conformers=self.uniform_conformers,
            progress_cb=lambda done, total: self.progress.emit(done, total),
            should_cancel=lambda: self._cancel,
        )

    @staticmethod
    def _tag(result, prepared_dir, cache_hit=False, cache_entry=None):
        result.prepared_dir = prepared_dir
        result.cache_hit = cache_hit
        result.cache_entry = cache_entry
        return result

    def _run(self):
        if self.cache is None:
            return self._tag(self._prepare(self.output_dir), self.output_dir)
        settings = {"num_conformers": int(self.num_conformers),
                    "regenerate_all": bool(self.regenerate_all),
                    "uniform_conformers": bool(self.uniform_conformers)}
        signature, n_files = prep_cache.library_signature(self.input_dir)
        fingerprint = prep_cache.code_fingerprint()
        key = prep_cache.cache_key(signature, settings, fingerprint)
        entry = self.cache.lookup(key)
        if entry is not None:
            result = prep_cache.result_from_manifest(entry.manifest["result"])
            self.progress.emit(result[0], result[0])
            return self._tag(result, str(entry.molecules), cache_hit=True, cache_entry=entry)
        staging = self.cache.stage(key)
        try:
            result = self._prepare(str(staging))
        except Exception:
            self.cache.discard(staging)
            raise
        if getattr(result, "cancelled", False) or result[0] == 0:
            # A prefix of the library, or nothing: never an entry.
            self.cache.discard(staging)
            return self._tag(result, None)
        entry = self.cache.commit(
            key, staging, result, settings,
            {"path": str(self.input_dir), "n_files": n_files, "signature": signature}, fingerprint)
        evicted = self.cache.evict(keep=key)
        if evicted:
            print(f"[3D PREP] prepared-library cache over {prep_cache.describe_bytes(self.cache.max_bytes)}: "
                  f"dropped {evicted} least recently used librar(ies)")
        return self._tag(result, str(entry.molecules), cache_hit=False, cache_entry=entry)


class ProgressWindow(QDialog):
    """Progress dialog. Indeterminate by default; `cancellable=True` adds a Cancel button.

    Cancelling is a REQUEST, not a close: the worker has to notice the flag, stop its
    process pool and write out what it has. The dialog therefore stays up, with the button
    disabled, until the run actually reports back. ESC is wired to the same request instead
    of dismissing the dialog and leaving the run orphaned.

    Because of that, the owner of the run must dismiss this dialog with `force_close()` and
    never with `close()`: Qt routes `close()` through `closeEvent` -> `reject()`, which is
    hijacked here into a cancel request, so a plain `close()` is silently swallowed.
    """

    # Emitted once, by the Cancel button OR by ESC — both have to reach the worker, so
    # listeners connect to this rather than to the button.
    cancelled = pyqtSignal()

    _CANCELLING_TEXT = "Cancelling — finishing the molecules already in flight…"

    def __init__(self, title="Working...", parent=None, cancellable=False,
                 progress_verb="Scoring molecules"):
        super().__init__(parent)
        self.setWindowTitle(title)
        # What the determinate bar counts. The dialog serves both steps of a run, and
        # "Scoring molecules" during the 3D preparation was simply wrong.
        self._progress_verb = progress_verb

        # A floating panel: on macOS Qt.Tool puts it one level above the normal
        # windows, so it stays over the plugin window and the PyMOL viewer while a
        # run is in progress (that is its job: progress and Cancel must stay in
        # sight), and it hides with PyMOL when another application is in front.
        # No WindowStaysOnTopHint: that level is above every window of every
        # application, which is far more than this panel needs.
        self.setWindowFlags(Qt.Tool)

        self._cancel_requested = False
        # True only between `force_close()` and the actual close, so `reject()` can tell a
        # dismissal by the OWNER of the run (the run is over, really close) from one by the
        # user (ESC or the title-bar X, which mean "stop the run" and must not close).
        self._closing = False

        layout = QVBoxLayout()
        self.label = QLabel("Processing, please wait...")
        # Room for the widest line the label can show, reserved up front. The width
        # used to be a minimum on the dialog itself, and Qt keeps an explicit window
        # minimum as it is (SetDefaultConstraint), so a longer text set later — the
        # "Cancelling…" line — did not widen the dialog and was clipped at the edge.
        # With the floor on the label instead, the layout sizes the window from it.
        metrics = self.label.fontMetrics()
        widest = max(metrics.horizontalAdvance(text) for text in (
            self._CANCELLING_TEXT, f"{progress_verb} — 1000000 of 1000000"))
        self.label.setMinimumWidth(max(widest, 300))
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # indeterminate until we know the total

        layout.addWidget(self.label)
        layout.addWidget(self.progress_bar)

        self.cancel_button = None
        if cancellable:
            row = QHBoxLayout()
            row.addStretch(1)
            self.cancel_button = QPushButton("Cancel")
            self.cancel_button.clicked.connect(self.request_cancel)
            row.addWidget(self.cancel_button)
            layout.addLayout(row)

        self.setLayout(layout)

    def request_cancel(self):
        """Ask the running job to stop; it decides when it actually can."""
        if self._cancel_requested:
            return
        self._cancel_requested = True
        self.label.setText(self._CANCELLING_TEXT)
        if self.cancel_button is not None:
            self.cancel_button.setEnabled(False)
        self.cancelled.emit()

    def cancel_requested(self) -> bool:
        return self._cancel_requested

    def set_progress(self, done: int, total: int):
        """Switch to a determinate bar and show how far along the run is."""
        if total > 0:
            if self.progress_bar.maximum() != total:
                self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(done)
            if not self._cancel_requested:
                self.label.setText(f"{self._progress_verb} — {done} of {total}")

    def force_close(self):
        """Close for good: the run has reported back, whatever its outcome.

        The only correct way for the caller to dismiss a cancellable ProgressWindow. Plain
        `close()` reaches the overridden `reject()` below, which turns it into a cancel
        request and leaves the window on screen with no way to dismiss it — a dead
        "Cancelling…" dialog stuck at 100%, which is exactly what this flag prevents.
        """
        self._closing = True
        self.close()

    def reject(self):
        # ESC or the title-bar X on a cancellable dialog means "stop the run", not "hide the
        # dialog and let it keep going invisibly". A plain progress dialog, and any dismissal
        # coming from `force_close()`, keep the default behaviour.
        if self.cancel_button is not None and not self._closing:
            self.request_cancel()
            return
        super().reject()


class _SortableItem(QTableWidgetItem):
    """A result cell that sorts on its value, not on its text.

    The displayed text is formatted (3 decimals, counts as integers), so a plain
    text sort would put "9.000" after "10.000". The raw number is kept under
    SORT_ROLE; a cell with no number (an ERROR score, an empty `bumps`) sinks to
    the bottom whichever way the column is sorted, so the real values stay on top.
    """

    SORT_ROLE = Qt.UserRole + 1

    def __lt__(self, other):
        a = self.data(self.SORT_ROLE)
        b = other.data(self.SORT_ROLE)
        a_num = isinstance(a, (int, float))
        b_num = isinstance(b, (int, float))
        if a_num and b_num:
            return a < b
        if a_num != b_num:
            table = self.tableWidget()
            descending = (table is not None and
                          table.horizontalHeader().sortIndicatorOrder() == Qt.DescendingOrder)
            # Ascending: numbers first. Descending (reversed by Qt): still numbers first.
            return b_num if descending else a_num
        return self.text().lower() < other.text().lower()


class _CheckItem(QTableWidgetItem):
    """The tick-box cell: sorting its column groups the ticked molecules together."""

    def __lt__(self, other):
        return self.checkState() < other.checkState()


def read_screening_log(path):
    """(weights, BumpPenalty) a past run was made with, from its `screening.log`.

    Reopening a screening needs them for the pose on double click to be the one the
    table's numbers describe. Anything missing falls back to the defaults, so a log
    written before a field existed still opens.
    """
    weights, penalty = None, BumpPenalty()
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return weights, penalty
    enabled, mode, threshold, free, pose_search = (penalty.enabled, penalty.mode, penalty.threshold,
                                                   penalty.free_bumps, penalty.pose_search)
    # NOTE(plugin, 2 Dec 2026): the clash model line; a log without it is a count run.
    clash = {}
    in_weights = False
    found = {}
    for line in lines:
        stripped = line.strip()
        if stripped == "Weights:":
            in_weights = True
            continue
        if in_weights:
            m = re.match(r"^(\w+):\s*([-+0-9.eE]+)$", stripped)
            if m and m.group(1) in DEFAULT_WEIGHTS:
                found[m.group(1)] = float(m.group(2))
                continue
            in_weights = False
        m = re.match(r"^Bump check: .*within ([0-9.]+) A", stripped)
        if m:
            threshold = float(m.group(1))
        if stripped.startswith("Pose search: ON"):
            pose_search = True
        m = re.match(r"^Bump penalty: ON, mode `(\w+)`, free bumps (\d+)", stripped)
        if m:
            enabled, mode, free = True, m.group(1), int(m.group(2))
        m = re.match(r"^Clash model: overlap \(E_half ([0-9.]+) A\^2, s ([0-9.]+), d_hb ([0-9.]+) A, "
                     r"protein (\w+), orientation search (on|off), relaxation top (\d+) within ([0-9.]+) A, "
                     r"covalent (on|off)(?: below ([0-9.]+) A)?\)", stripped)
        if m:
            clash = dict(model="overlap", e_half=float(m.group(1)), radius_scale=float(m.group(2)),
                         hbond_distance=float(m.group(3)), flex=m.group(4), rot_scan=m.group(5) == "on",
                         relax_top_k=int(m.group(6)), relax_trust=float(m.group(7)),
                         covalent=m.group(8) == "on")
            if m.group(9):
                clash["covalent_distance"] = float(m.group(9))
    if found:
        weights = dict(DEFAULT_WEIGHTS)
        weights.update(found)
    return weights, BumpPenalty(enabled=enabled, mode=mode, threshold=threshold,
                                free_bumps=free, pose_search=pose_search, **clash)


def _source_record(source):
    """(path, record) of a `source` cell: `"<file> #<n>"` plus optional notes, or a bare path."""
    source = str(source or "").strip()
    m = re.match(r"^(.*?) #(\d+)(?:\s.*)?$", source)
    if m:
        return m.group(1), int(m.group(2))
    return source, None


def compute_feature_alignment(model, ligand_path, weights=None, bump_penalty=None, refine=True):
    """The pose of one screened molecule on the model, as the scorer chose it.

    Superposes the molecule onto the pharmacophore using the SAME ligand->model
    cluster correspondence and conformer that the scorer found: with the pose
    search on, the best `score x 0.5^bumps` pairing of the run (`pose_choice_report`,
    the rule of the screening worker); otherwise the best match
    (`GraphMatcher.best_match`). Use the SAME weights as the screening run for a pose
    faithful to the score.

    Returns (R, t, pairs, conformer_id, rmsd, (bumps, min_distance)); the last item is
    the bump check of pose.py on this very pose, i.e. the numbers of the `bumps` and
    `min_dist` columns recomputed for the molecule being shown. Pure computation
    (model and pose.py, no PyMOL call), so `PoseAlignmentRunner` can run it off the
    GUI thread.
    """
    if model is None:
        raise ValueError("No pharmacophore model is available for alignment.")
    if bump_penalty is None:
        bump_penalty = BumpPenalty()

    if getattr(bump_penalty, "model", "count") == "overlap":
        # NOTE(plugin, 2 Dec 2026): the clash model of the run (clash_model.py). The pose is
        # the report's own move (R, t): with the orientation search or the relaxation it is
        # NOT the plain superposition of the pairs, so it must not be recomputed from them.
        # A 7th item carries the clash numbers for the grey line.
        params = clash_model.params_from_penalty(bump_penalty)
        if getattr(bump_penalty, "pose_search", True):
            _ligand, _detail, _match, candidates = model.scoring_file_detail_candidates(
                ligand_path, weights=weights)
            report, result = clash_model.pose_choice_report_overlap(model, _ligand, candidates, params)
        else:
            _ligand, _detail, result = model.scoring_file_detail_match(ligand_path, weights)
            report = clash_model.clash_report_for_match(model, _ligand, result, params)
        if result is None or report is None:
            raise ValueError("No reliable pharmacophore match found for this molecule.")
        cluster_pairs, conformer_id = result
        pairs = [{"ligand_point": np.asarray(lc.center[conformer_id], dtype=float),
                  "model_point": np.asarray(mc.center, dtype=float),
                  "type": lc.type} for lc, mc in cluster_pairs]
        clash = {"energy": report.energy, "factor": report.factor, "overlap_atoms": report.overlap_atoms,
                 "max_overlap": report.max_overlap, "refined": report.refined, "e_half": params.e_half,
                 "display": None}
        # NOTE(plugin, 3 Dec 2026): the refined pose of "Refine displayed pose"
        # (clash_model.display_pose_report) is computed every time -- a few ms -- so the
        # results window can switch between the two poses without searching again. The six
        # first items stay the RANKED pose; a failure here only leaves "display" empty.
        # NOTE(plugin, 23 Dec 2026): the drawn pose is now the flexible refinement of
        # pose_refine.py (up to 150 distinct pharmacophore poses relaxed over position and
        # torsions, lowest contact energy). The rigid relaxation of 3 Dec stays as the fallback:
        # without the pose search there are no candidates, and a failure must still draw a pose.
        disp, info = None, None
        if refine and getattr(bump_penalty, "pose_search", True):
            try:
                clash["display"] = _flexible_pose(model, _ligand, ligand_path, candidates, params)
            except Exception as e:
                print(f"[PyPMNet] Flexible pose refinement skipped: {e}")
        if clash["display"] is None:
            try:
                disp, info = clash_model.display_pose_report(model, _ligand, report, result, params)
            except Exception as e:
                print(f"[PyPMNet] Pose refinement skipped: {e}")
        if disp is not None:
            clash["display"] = {"R": np.asarray(disp.R, dtype=float), "t": np.asarray(disp.t, dtype=float),
                                "feature_rmsd": float(disp.feature_rmsd), "bumps": int(disp.bumps),
                                "min_distance": float(disp.min_distance), "energy": float(disp.energy),
                                "factor": float(disp.factor), "how": info["how"],
                                "atom_rmsd": info["atom_rmsd"], "max_shift": info["max_shift"]}
        return (np.asarray(report.R, dtype=float), np.asarray(report.t, dtype=float), pairs,
                int(conformer_id), float(report.feature_rmsd), (report.bumps, report.min_distance), clash)

    if getattr(bump_penalty, "pose_search", False):
        _ligand, _detail, _match, candidates = model.scoring_file_detail_candidates(
            ligand_path, weights=weights)
        _report, result = pose_choice_report(model, _ligand, candidates, bump_penalty.threshold)
        if result is None:
            raise ValueError("No reliable pharmacophore match found for this molecule.")
        cluster_pairs, conformer_id = result
    else:
        _ligand, result = model.best_alignment_file(ligand_path, weights=weights)
        if result is None:
            raise ValueError("No reliable pharmacophore match found for this molecule.")
        cluster_pairs, conformer_id, _score = result

    # Use each matched cluster's center FOR THE BEST CONFORMER (ligand side)
    # and the model cluster center (pocket side).
    pairs = []
    for lig_cluster, model_cluster in cluster_pairs:
        pairs.append({
            "ligand_point": np.asarray(lig_cluster.center[conformer_id], dtype=float),
            "model_point": np.asarray(model_cluster.center, dtype=float),
            "type": lig_cluster.type,
        })

    ligand_points = np.array([p["ligand_point"] for p in pairs], dtype=float)
    model_points = np.array([p["model_point"] for p in pairs], dtype=float)

    # Same superposition as the screening worker (pose.py): Kabsch with >= 3 pairs,
    # translation only below that. `rmsd` is over the matched feature centres after
    # the move (pose quality); `bumps` is the clash check on the posed heavy atoms.
    R, t, rmsd = superpose_points(ligand_points, model_points)
    bumps = bumps_for_pose(model, _ligand, conformer_id, R, t, bump_penalty.threshold)
    return R, t, pairs, conformer_id, rmsd, bumps


def _flexible_pose(model, ligand, ligand_path, candidates, params):
    """The "display" entry of `compute_feature_alignment` for a flexible refined pose, or None.

    `coords_all` are the coordinates of every atom of the ligand file (hydrogens included), in file
    order; `pairs` the matched features of the assignment the pose grew from, ligand side already in
    the refined pose."""
    best = pose_refine.best_refined_pose(model, ligand, candidates, params)
    if best is None:
        return None
    cluster_pairs, conformer_id, score = candidates[best["candidate"]]
    coords = best["coords"]
    coords_all = pose_refine.full_atom_coords(ligand_path, conformer_id, coords)
    if coords_all is None:
        return None
    points = pose_refine.feature_points(ligand, cluster_pairs, coords)
    centres = np.array([np.asarray(mc.center, dtype=float) for _lc, mc in cluster_pairs]).reshape(-1, 3)
    lig_r, lig_pol = clash_model.ligand_types(ligand)
    prot = clash_model.protein_table(model)
    rcut = clash_model.max_contact_distance([params], lig_r, prot)
    E, _o, _p, _n = clash_model.energy_of_points(coords[None], lig_r, lig_pol, prot, params, rcut)
    d = protein_index(model).nearest(coords)
    return {"coords_all": coords_all, "conformer": int(conformer_id), "contact": best["contact"],
            "pairs": [{"ligand_point": points[i], "model_point": centres[i], "type": lc.type}
                      for i, (lc, _mc) in enumerate(cluster_pairs)],
            "feature_rmsd": float(np.sqrt(((points - centres) ** 2).sum(1).mean())),
            "bumps": int(np.count_nonzero(d < BUMP_DISTANCE)), "min_distance": float(d.min()),
            "energy": float(E[0]), "atom_rmsd": best["rmsd_moved"], "max_shift": float("inf"),
            "n_candidates": best["n_candidates"]}


class PoseAlignmentRunner(QThread):
    """`compute_feature_alignment` off the GUI thread, for the results window's double click.

    Emits `ready(ligand_path, result)` or `failed(ligand_path, message)`, then Qt's own
    `finished`. The window draws the pose in `_on_pose_ready`: every PyMOL call stays
    on the GUI thread, this thread only computes. The runner has no Qt parent and is
    kept in `_LIVE_POSE_RUNNERS` until it finishes, so closing the window while a pose
    is being computed never destroys a running thread.
    """
    ready = pyqtSignal(str, object)
    failed = pyqtSignal(str, str)

    def __init__(self, model, ligand_path, weights=None, bump_penalty=None, refine=True):
        super().__init__()
        self.model = model
        self.ligand_path = str(ligand_path)
        self.weights = weights
        self.bump_penalty = bump_penalty
        self.refine = bool(refine)

    def run(self):
        try:
            result = compute_feature_alignment(self.model, self.ligand_path,
                                               weights=self.weights, bump_penalty=self.bump_penalty,
                                               refine=self.refine)
        except Exception as e:
            self.failed.emit(self.ligand_path, str(e).strip() or type(e).__name__)
            return
        self.ready.emit(self.ligand_path, result)


# Pose runners still computing: a QThread must outlive its run, whatever happens to
# the window that started it (see PoseAlignmentRunner).
_LIVE_POSE_RUNNERS: set = set()


class ResultTableWindow(QDialog):

    # Table layout: a narrow tick column is prepended to the CSV columns, so the
    # molecule name sits in column 1 and the score in column 2.
    CHECK_COL = 0
    NAME_COL = 1
    SCORE_COL = 2
    # Role on the tick cell: index of the row in `displayed_rows`. The table can be
    # sorted, so a visual row is not an index into the data.
    ROW_ROLE = Qt.UserRole + 2

    # Base labels of the two selection-driven actions; the current count is
    # appended to them in _refresh_selection_state.
    SAVE_SELECTED_LABEL = "Save selected results as CSV…"
    EXPORT_SELECTED_LABEL = "Export selected molecules (3D)…"

    # The grey line under the table: the window's main action, and while a pose is
    # being computed off the GUI thread, what is going on.
    POSE_HINT = "Double-click a molecule row to show its pose in the PyMOL viewer."
    REFINE_TOOLTIP = (
        "Draw the double-clicked molecule in its refined pose: up to 150 different poses proposed by the "
        "pharmacophore are relaxed in the site (position, orientation and rotatable bonds) and the one "
        "with the lowest contact energy is shown. It takes a few seconds per molecule.\n"
        "The ranking and the CSV do not change. Off: the pose behind the ranking score.\n"
        "On by default; the choice is remembered.")
    REFINE_TOOLTIP_COUNT = ("Only for screenings run with the Overlap clash model: this one used the "
                            "bump count.")
    POSING_HINT = ("Posing {name}… (the pose search runs again over every pairing of the "
                   "run; a few seconds on a large model)")

    # Above this many files an export asks for confirmation first: with
    # "Select All" a single click can otherwise copy a whole library.
    EXPORT_CONFIRM_THRESHOLD = 200

    def __init__(self, csv_path, model_path=None, parent=None, prepared_lib=None, weights=None,
                 bump_penalty=None):
        super().__init__(parent)
        self.setWindowTitle("Virtual Screening Results")
        self.setMinimumWidth(560)
        self.setMinimumHeight(400)

        self.model_path = model_path
        self.model = PharmacophoreModel.load(model_path) if model_path else None
        # Same weights as the screening run -> the displayed best-match (and pose)
        # corresponds to the score shown.
        self.weights = weights
        # Same bump distance as the run -> the count printed on double click is the one
        # in the `bumps` column.
        self.bump_penalty = bump_penalty if bump_penalty is not None else BumpPenalty()
        # The pose being computed off the GUI thread (PoseAlignmentRunner), if any.
        self._pose_runner = None
        self._pose_cursor = False   # a busy cursor of ours is up
        self._closed = False        # done(): a pose arriving later is not drawn
        self._last_pose = None      # (ligand_path, result) drawn last: "Refine displayed pose" redraws it
        self._all_headers = []   # every CSV column, `file` included (set by load_csv)
        self._display_cols = []  # CSV index of each shown column, in table order
        self._initial_sort = None  # (column, order) to show on first fill, see load_csv
        # Temp folder holding the prepared 3D molecules for THIS run. It is NOT kept
        # in Results (avoids duplicating the whole library on disk); it lives only
        # while this window is open and is released on ANY dismissal. "Export" copies
        # from it, so it must stay alive until then.
        self.prepared_lib = prepared_lib
        self.prepared_dir = prepared_lib.path if prepared_lib is not None else None
        # Reopened screenings (File > Open Screening Results…) have no prepared library any more:
        # single-record files extracted from the SOURCE file on demand live here, and go
        # with the window like the prepared library does.
        self._fallback_dir = None
        self._fallback_files = {}
        run_dir = os.path.dirname(os.path.abspath(csv_path))
        if os.path.basename(run_dir).startswith("vs_result_"):
            self.setWindowTitle(f"Virtual Screening Results — "
                                f"{os.path.basename(os.path.dirname(run_dir))}/{os.path.basename(run_dir)}")

        self.all_rows = []       # every result row, best score first
        self.displayed_rows = []  # the subset currently listed (search filter)
        # Rank of each row in the WHOLE result set (1 = best), keyed on id(row):
        # the number on the left of the table. It belongs to the molecule, not to
        # the visual position, so a search or a sort never renumbers (6 Nov 2026).
        self._rank_by_id = {}
        # Full paths of the ticked molecules: this IS the selection that
        # Save/Export "selected" act on. Keyed on the path (a row's unique id)
        # rather than on the row index, so the ticks survive a search — which
        # rebuilds the table — and rows hidden by the filter stay ticked.
        self.checked_paths = set()
        # display_rows() writes the tick states programmatically; the guard keeps
        # _on_item_changed from mistaking that for user input.
        self._loading_rows = False

        layout = QVBoxLayout()

        # ---- Menu bar (File) with the save/export options.
        menubar = QMenuBar(self)
        menubar.setNativeMenuBar(False)  # show inside the window (needed on macOS)
        file_menu = menubar.addMenu("File")

        self.act_save_selected = QAction(self.SAVE_SELECTED_LABEL, self)
        self.act_save_selected.triggered.connect(self.save_selected_results_csv)
        file_menu.addAction(self.act_save_selected)
        act_csv = QAction("Save all results as CSV…", self)
        act_csv.triggered.connect(self.save_all_results_csv)
        file_menu.addAction(act_csv)
        file_menu.addSeparator()
        self.act_export_selected = QAction(self.EXPORT_SELECTED_LABEL, self)
        self.act_export_selected.triggered.connect(self.export_selected)
        file_menu.addAction(self.act_export_selected)
        act_all = QAction("Export all molecules (3D)…", self)
        act_all.triggered.connect(self.export_all)
        file_menu.addAction(act_all)
        layout.setMenuBar(menubar)

        self.search_bar = QLineEdit()
        self.search_bar.setPlaceholderText("Search...")
        self.search_bar.textChanged.connect(self.search_table)
        layout.addWidget(self.search_bar)

        # ---- Selection bar: the bulk ways to tick rows. Row highlighting is only
        # for reading the table; what gets saved/exported is what is ticked.
        selection_bar = QWidget()
        selection_layout = QHBoxLayout(selection_bar)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(6)

        self.select_all_checkbox = QCheckBox("Select All")
        self.select_all_checkbox.setTristate(True)  # can show the "partial" state
        self.select_all_checkbox.setToolTip(
            "Tick/untick every molecule in the list.\n"
            "With a search filter active it only covers the rows shown."
        )
        # 'clicked' = user interaction only, so refreshing the tristate below
        # cannot re-trigger the toggle.
        self.select_all_checkbox.clicked.connect(self.toggle_select_all)
        selection_layout.addWidget(self.select_all_checkbox)

        selection_layout.addSpacing(12)
        self.first_n_button = QPushButton("Select first")
        self.first_n_button.setAutoDefault(False)
        self.first_n_button.setToolTip(
            "Tick exactly the first N molecules of the list and untick the rest.\n"
            "Counted in the order shown: best score first unless you sorted on\n"
            "another column."
        )
        self.first_n_button.clicked.connect(self.select_first_n)
        selection_layout.addWidget(self.first_n_button)
        self.first_n_spin = QSpinBox()
        self.first_n_spin.setRange(1, 1)
        self.first_n_spin.setFixedWidth(90)
        self.first_n_spin.setToolTip("How many top rows to tick.")
        selection_layout.addWidget(self.first_n_spin)

        selection_layout.addSpacing(12)
        self.clear_selection_button = QPushButton("Clear selection")
        self.clear_selection_button.setAutoDefault(False)
        self.clear_selection_button.setToolTip("Untick every molecule.")
        self.clear_selection_button.clicked.connect(self.clear_selection)
        selection_layout.addWidget(self.clear_selection_button)

        selection_layout.addStretch(1)
        self.selection_label = QLabel()
        self.selection_label.setStyleSheet("color: #8A8A8A; font-size: 11px;")
        selection_layout.addWidget(self.selection_label)
        layout.addWidget(selection_bar)

        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        # Read-only: without this a double-click also opened a cell editor.
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self.load_aligned_molecule_from_row)
        self.table.itemChanged.connect(self._on_item_changed)
        # Click a header to sort on that column, click again to flip. Sorting is
        # applied by hand (not setSortingEnabled) so that filling the table does not
        # re-sort after every cell; display_rows re-applies the indicator once.
        header = self.table.horizontalHeader()
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.sortIndicatorChanged.connect(self._apply_sort)
        # The row numbers on the left are the global rank (see _label_ranks), not
        # the visual position: with a search or a sort they move with their row.
        self.table.verticalHeader().setToolTip(
            "Rank in the whole result set (1 = best), as written in the CSV.\n"
            "It stays with the molecule when you search or sort."
        )
        layout.addWidget(self.table)

        # The double click is the window's main action and nothing else in it says
        # so: one grey line under the table, in the style of the selection count.
        # NOTE(plugin, 3 Dec 2026): "Refine displayed pose" at its right end (see
        # REFINE_POSE_KEY); the line wraps rather than widening the window.
        hint_row = QHBoxLayout()
        hint_row.setContentsMargins(0, 0, 0, 0)
        self.hint_label = QLabel(self.POSE_HINT)
        self.hint_label.setStyleSheet("color: #8A8A8A; font-size: 11px;")
        self.hint_label.setWordWrap(True)
        hint_row.addWidget(self.hint_label, 1)
        self.refine_check = QCheckBox("Refine displayed pose")
        overlap = getattr(self.bump_penalty, "model", "count") == "overlap"
        self.refine_check.setChecked(stored_refine_pose())
        self.refine_check.setEnabled(overlap)
        self.refine_check.setToolTip(self.REFINE_TOOLTIP if overlap else self.REFINE_TOOLTIP_COUNT)
        self.refine_check.toggled.connect(self._on_refine_toggled)
        hint_row.addWidget(self.refine_check, 0, Qt.AlignTop)
        layout.addLayout(hint_row)

        self.setLayout(layout)

        self.load_csv(csv_path)

    # ------------------------------------------------------------------
    # Selection (tick boxes)
    # ------------------------------------------------------------------
    def _col(self, name, default):
        """Index of a CSV column by name: the schema varies (`adj_score` is only written
        when the bump penalty is on), so positions are looked up, not assumed."""
        try:
            return self._all_headers.index(name)
        except ValueError:
            return default

    def _row_path(self, row):
        """Prepared-file path of a result row — its unique id.

        Last column of the CSV. An error row has it empty: nothing was ever prepared, so
        it can be neither ticked nor exported.
        """
        return row[-1] if row and len(row) >= 4 else ""

    def _row_source(self, row):
        """Where the molecule came from in the ORIGINAL library — survives the temp dir."""
        j = self._col("source", 2)
        return row[j] if row and len(row) > j else ""

    @staticmethod
    def _is_error_row(row):
        """True for a row whose 'score' is an ERROR message (never prepared/scored)."""
        return len(row) > 1 and str(row[1]).startswith("ERROR")

    def selected_rows(self):
        """The ticked rows, in the best-first order of the results file."""
        return [row for row in self.all_rows if self._row_path(row) in self.checked_paths]

    def _on_item_changed(self, item):
        """Mirror a tick the user clicked into `checked_paths`."""
        if self._loading_rows or item.column() != self.CHECK_COL:
            return
        path = item.data(Qt.UserRole)
        if not path:
            return
        if item.checkState() == Qt.Checked:
            self.checked_paths.add(path)
        else:
            self.checked_paths.discard(path)
        self._refresh_selection_state()

    def _set_checked_paths(self, paths):
        """Replace the selection and mirror it onto the rows currently listed."""
        self.checked_paths = set(paths)
        self._loading_rows = True
        for r in range(self.table.rowCount()):
            item = self.table.item(r, self.CHECK_COL)
            if item is None:
                continue
            state = Qt.Checked if item.data(Qt.UserRole) in self.checked_paths else Qt.Unchecked
            if item.checkState() != state:
                item.setCheckState(state)
        self._loading_rows = False
        self._refresh_selection_state()

    def toggle_select_all(self, _checked=False):
        """
        Tick/untick every listed molecule.

        The target is decided from the rows themselves, not from the checkbox
        (which with tristate can read "partial"): all ticked -> untick them,
        otherwise tick them all. Rows hidden by the search filter are left alone.
        """
        shown = [self._row_path(row) for row in self.displayed_rows]
        if not shown:
            # Nothing listed (search filter): undo the click on the checkbox.
            self._refresh_selection_state()
            return
        paths = set(self.checked_paths)
        if all(p in paths for p in shown):
            paths.difference_update(shown)
        else:
            paths.update(shown)
        self._set_checked_paths(paths)

    def select_first_n(self):
        """
        Tick exactly the first N listed molecules and untick everything else —
        the usual "keep the top hits" step. "First" is in the order on screen:
        best score first by default, or whatever column the user sorted on.
        """
        if not self.displayed_rows:
            return  # nothing listed (search filter): do not wipe the selection
        shown = self._rows_in_table_order()
        n = min(self.first_n_spin.value(), len(shown))
        self._set_checked_paths(self._row_path(row) for row in shown[:n])

    def clear_selection(self):
        """Untick every molecule."""
        self._set_checked_paths(())

    def _refresh_selection_state(self):
        """
        Keep the counter, the 'Select All' tristate and the two selection-driven
        menu entries in sync with `checked_paths`.
        """
        n_selected = len(self.checked_paths)
        n_all = len(self.all_rows)
        n_shown = len(self.displayed_rows)

        text = f"{n_selected} of {n_all} selected"
        if n_shown != n_all:
            text += f"  ({n_shown} shown)"
        self.selection_label.setText(text)

        # Aggregate state of the listed rows: checked / empty / partial.
        shown = [self._row_path(row) for row in self.displayed_rows]
        n_shown_selected = sum(1 for p in shown if p in self.checked_paths)
        if not shown or n_shown_selected == 0:
            state = Qt.Unchecked
        elif n_shown_selected == len(shown):
            state = Qt.Checked
        else:
            state = Qt.PartiallyChecked
        if self.select_all_checkbox.checkState() != state:
            self.select_all_checkbox.blockSignals(True)
            self.select_all_checkbox.setCheckState(state)
            self.select_all_checkbox.blockSignals(False)

        # The count makes the actions self-explanatory, and they stay disabled
        # while nothing is ticked.
        self.act_save_selected.setEnabled(n_selected > 0)
        self.act_export_selected.setEnabled(n_selected > 0)
        self.act_save_selected.setText(f"{self.SAVE_SELECTED_LABEL} ({n_selected})")
        self.act_export_selected.setText(f"{self.EXPORT_SELECTED_LABEL} ({n_selected})")

    # ------------------------------------------------------------------
    # Saving / exporting
    # ------------------------------------------------------------------
    def _prepared_path(self, row):
        """Prepared 3D file of a result row, or None if there is nothing to copy.

        For a reopened screening the prepared file is gone; the molecule's source record
        stands in when it is a 3D file (`_fallback_file`)."""
        if self._is_error_row(row):
            return None
        p = self._row_path(row)
        if p and os.path.exists(p):
            return p
        path, _why = self._fallback_file(row)
        return path

    def _fallback_file(self, row):
        """(path, reason) of a 3D file for `row` taken from its SOURCE, when the prepared
        file is gone: the source file itself, or its record `#n` extracted once into a
        temp folder of this window. `path` is None with the reason when there is none
        (2D or SMILES source, file gone, unreadable record)."""
        source = self._row_source(row)
        if source in self._fallback_files:
            return self._fallback_files[source]
        result = self._resolve_source(source)
        self._fallback_files[source] = result
        return result

    def _resolve_source(self, source):
        path, record = _source_record(source)
        if not path or not os.path.exists(path):
            return None, f"source file not found: {path or source}"
        ext = os.path.splitext(path)[1].lower()
        if ext in (".smi", ".smiles", ".txt", ".csv"):
            return None, "the source is SMILES (2D): no 3D geometry to show"
        if record is None:
            return path, None
        try:
            block = self._extract_record(path, ext, record)
        except Exception as e:
            return None, f"record #{record} of {os.path.basename(path)} unreadable: {e}"
        if block is None:
            return None, f"record #{record} not found in {os.path.basename(path)}"
        if ext in (".sdf", ".mol", ".sd") and self._sdf_is_flat(block):
            return None, "the source record is 2D: no 3D geometry to show"
        if self._fallback_dir is None:
            self._fallback_dir = tempfile.mkdtemp(prefix="pmnet_reopen_")
        out = os.path.join(self._fallback_dir, f"{os.path.splitext(os.path.basename(path))[0]}_{record}{ext}")
        with open(out, "w", encoding="utf-8") as f:
            f.write(block)
        return out, None

    @staticmethod
    def _extract_record(path, ext, record):
        """Text of the 1-based `record` of a multi-record SDF or MOL2, or None."""
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if ext in (".sdf", ".mol", ".sd"):
            blocks = [b for b in text.split("$$$$\n") if b.strip()]
            if record < 1 or record > len(blocks):
                return None
            return blocks[record - 1] + "$$$$\n"
        if ext == ".mol2":
            marker = "@<TRIPOS>MOLECULE"
            blocks = [b for b in text.split(marker) if b.strip()]
            if record < 1 or record > len(blocks):
                return None
            return marker + blocks[record - 1]
        return text if record == 1 else None

    @staticmethod
    def _sdf_is_flat(block):
        """True when every atom of a molblock has z == 0 (a 2D drawing)."""
        lines = block.splitlines()
        if len(lines) < 4:
            return False
        try:
            n_atoms = int(lines[3][:3])
        except ValueError:
            return False
        zs = []
        for line in lines[4:4 + n_atoms]:
            try:
                zs.append(float(line[20:30]))
            except ValueError:
                return False
        return bool(zs) and all(abs(z) < 1e-6 for z in zs)

    def _gather_paths(self, rows):
        """Split rows into exportable files, error rows and rows gone missing."""
        paths, skipped, missing = [], 0, 0
        for row in rows:
            p = self._prepared_path(row)
            if p:
                paths.append(p)
            elif self._is_error_row(row):
                skipped += 1
            else:
                missing += 1
        return paths, skipped, missing

    def _export_files(self, paths, skipped_errors=0, missing=0):
        def footnotes():
            notes = ""
            if skipped_errors:
                notes += f"\n({skipped_errors} error row(s) skipped — they were never prepared.)"
            if missing:
                notes += f"\n({missing} molecule(s) skipped — the prepared file is no longer there.)"
            return notes

        if not paths:
            QMessageBox.information(self, "Export", "No exportable molecules." + footnotes())
            return
        dest = QFileDialog.getExistingDirectory(self, "Export molecules to folder",
                                                os.path.expanduser("~"))
        if not dest:
            return
        if len(paths) > self.EXPORT_CONFIRM_THRESHOLD:
            answer = QMessageBox.question(
                self, "Export molecules",
                f"Copy {len(paths)} molecule files into:\n{dest}\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
            )
            if answer != QMessageBox.Yes:
                return
        copied = 0
        QApplication.setOverrideCursor(Qt.WaitCursor)  # a large export takes a while
        try:
            for p in paths:
                try:
                    shutil.copy2(p, os.path.join(dest, os.path.basename(p)))
                    copied += 1
                except Exception as e:
                    print(f"[EXPORT] failed to copy {p}: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        note = f"Exported {copied} of {len(paths)} molecule(s) to:\n{dest}" + footnotes()
        if copied < len(paths):
            note += f"\n({len(paths) - copied} file(s) could not be copied — see the PyMOL log.)"
        QMessageBox.information(self, "Export complete", note)

    def export_selected(self):
        """Export the prepared 3D conformers of the ticked molecules."""
        rows = self.selected_rows()
        if not rows:
            QMessageBox.information(
                self, "Export",
                "Tick the molecules to export first — the check box of a row, "
                "'Select All' or 'Select first'."
            )
            return
        self._export_files(*self._gather_paths(rows))

    def export_all(self):
        """
        Export the prepared 3D conformers of every scored molecule — the whole
        result set, regardless of the ticks and of the search filter.
        """
        self._export_files(*self._gather_paths(self.all_rows))

    def _save_rows_csv(self, rows, title, default_name):
        """Write `rows` (molecule name, score, original source) to a CSV chosen by the user.

        `source` points into the ORIGINAL library, not the temporary prepared one, so the
        saved file still resolves after this window is closed and the temp dir deleted.
        """
        path, _ = QFileDialog.getSaveFileName(
            self, title,
            os.path.join(os.path.expanduser("~"), default_name),
            "CSV Files (*.csv)",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["molecule", "score", "source"])
                for row in rows:
                    name = row[0] if row else ""
                    score = row[1] if len(row) > 1 else ""
                    w.writerow([name, score, self._row_source(row)])
            QMessageBox.information(
                self, "Saved", f"{len(rows)} result(s) saved to:\n{path}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Save failed", str(e))

    def save_selected_results_csv(self):
        """Save only the ticked results."""
        rows = self.selected_rows()
        if not rows:
            QMessageBox.information(
                self, "Save results",
                "Tick the molecules to save first — the check box of a row, "
                "'Select All' or 'Select first'."
            )
            return
        self._save_rows_csv(rows, "Save selected results as CSV",
                            "vs_results_selected.csv")

    def save_all_results_csv(self):
        """Save the whole result set, regardless of the ticks and of the search."""
        self._save_rows_csv(self.all_rows, "Save all results as CSV",
                            "vs_results.csv")

    def _release_library(self):
        """Free the temporary prepared library. Idempotent; safe to call from anywhere."""
        if self.prepared_lib is not None:
            self.prepared_lib.release()
            self.prepared_lib = None
        self.prepared_dir = None
        if self._fallback_dir is not None:
            shutil.rmtree(self._fallback_dir, ignore_errors=True)
            self._fallback_dir = None
            self._fallback_files = {}

    def closeEvent(self, event):
        self._release_library()
        super().closeEvent(event)

    def done(self, result):
        # ESC on a QDialog calls reject() -> done(), and NEVER closeEvent: relying on
        # closeEvent alone leaked the whole prepared library on the most common way of
        # dismissing this window. done() is the one hook every dismissal goes through.
        self._closed = True
        self._release_library()
        super().done(result)

    def load_csv(self, csv_path):
        with open(csv_path, newline='') as f:
            reader = csv.reader(f)
            headers = next(reader)
            if headers and headers[0].lower() == "path":
                headers[0] = "molecule"  # results written before the schema change

            self.all_rows = list(reader)  # Store original rows
        # The file is ranked best first: the position in it is the global rank.
        # An error row was never scored, so it has none.
        self._rank_by_id, rank = {}, 0
        for row in self.all_rows:
            if not self._is_error_row(row):
                rank += 1
                self._rank_by_id[id(row)] = rank

        # The last column is the prepared-file path: it is the row id, not information
        # the user wants to read (a temp path that stops existing when this window
        # closes). Keep it in the data, drop it from the display.
        self._all_headers = list(headers)
        shown = headers[:-1] if len(headers) >= 4 else list(headers)
        # `source` is the full path of the record in the original library: the widest
        # cell of the table and the least read. It goes last, so the numbers one
        # compares (score, bumps, min_dist…) stay side by side; the CSV keeps its order.
        if "source" in shown:
            shown = [h for h in shown if h != "source"] + ["source"]
        self.headers = shown
        self._display_cols = [self._all_headers.index(h) for h in shown]
        # The file is ranked best first on `adj_score` (penalty on) or `score`: start
        # with the indicator on that column so the arrow tells the truth from the
        # first look, and a stable sort on it reproduces the file order exactly.
        ranking = (NORM_COLUMN if NORM_COLUMN in self.headers
                   else "adj_score" if "adj_score" in self.headers else "score")
        ranking_col = self.headers.index(ranking) + 1 if ranking in self.headers else self.SCORE_COL
        # Applied by display_rows once the columns exist: QHeaderView shifts the
        # indicator when sections are inserted, so setting it on an empty table is lost.
        self._initial_sort = (ranking_col, Qt.DescendingOrder)
        self.display_rows(self.all_rows)
        # Start "Select first" on the usual top-N triage instead of a bare 1.
        self.first_n_spin.setValue(min(10, max(1, len(self.all_rows))))
    
    def display_rows(self, rows, highlight_text=""):
        # Filling the table writes tick states programmatically -> mute the handler.
        self._loading_rows = True

        # Column 0 holds the tick box, the CSV columns follow.
        self.table.setColumnCount(len(self.headers) + 1)
        self.table.setHorizontalHeaderLabels([""] + self.headers)
        if self._initial_sort is not None:
            header = self.table.horizontalHeader()
            header.blockSignals(True)   # the sort itself runs below, once the rows are in
            header.setSortIndicator(*self._initial_sort)
            header.blockSignals(False)
            self._initial_sort = None
        header_item = self.table.horizontalHeaderItem(self.CHECK_COL)
        if header_item is not None:
            header_item.setToolTip("Tick the molecules to save or export\n"
                                   "(click the header to group the ticked ones)")
            header_item.setData(Qt.InitialSortOrderRole, int(Qt.DescendingOrder))
        for j, name in enumerate(self.headers, start=1):
            tip = COLUMN_TOOLTIPS.get(name)
            header_item = self.table.horizontalHeaderItem(j)
            if header_item is None:
                continue
            header_item.setToolTip(((tip + "\n") if tip else "") + "Click to sort; click again to flip.")
            # First click on a number column: biggest on top (best first); on a
            # text column (molecule, source): A to Z.
            first = Qt.AscendingOrder if name in ("molecule", "source") else Qt.DescendingOrder
            header_item.setData(Qt.InitialSortOrderRole, int(first))
        self.table.setRowCount(len(rows))

        highlight_text = highlight_text.lower()
        self.displayed_rows = rows

        for i, row in enumerate(rows):
            full_path = self._row_path(row)
            # An error row has a non-numeric "score" starting with "ERROR:".
            is_error = self._is_error_row(row)
            # Column 0 already holds the molecule name recorded at preparation time —
            # no longer derived from the (sanitised, de-duplicated) file stem. The
            # cells follow the table order (`source` last), not the CSV order.
            display_row = [row[j] if j < len(row) else "" for j in self._display_cols]

            # The per-row tick box: the selection Save/Export "selected" read.
            check_item = _CheckItem()
            check_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            check_item.setTextAlignment(Qt.AlignCenter)
            check_item.setData(Qt.UserRole, full_path)
            check_item.setData(self.ROW_ROLE, i)
            check_item.setCheckState(
                Qt.Checked if full_path in self.checked_paths else Qt.Unchecked
            )
            self.table.setItem(i, self.CHECK_COL, check_item)

            for j, cell in enumerate(display_row):
                text = str(cell)
                sort_value = None  # the number behind the text, for sorting
                # Numeric columns (e.g. the score) -> 3 decimals; a count (n_conformers,
                # bumps) is written as an integer and stays one.
                if j != 0:
                    try:
                        sort_value = int(text)
                    except ValueError:
                        try:
                            sort_value = float(cell)
                            text = f"{sort_value:.3f}"
                        except (ValueError, TypeError):
                            pass
                item = _SortableItem(text)
                if sort_value is not None:
                    item.setData(_SortableItem.SORT_ROLE, sort_value)

                if j == 0:
                    item.setData(Qt.UserRole, full_path)
                    # Two molecules can legitimately share a name (two .smi lines, two
                    # entries of a split catalogue): the tooltip says which one this is.
                    src = self._row_source(row)
                    if src:
                        item.setToolTip(src)

                if is_error:
                    item.setForeground(QBrush(QColor("#ff6b6b")))  # red: could not be scored
                elif highlight_text and highlight_text in str(cell).lower():
                    item.setForeground(QBrush(QColor("yellow")))
                    item.setBackground(QBrush(QColor("#444444")))

                self.table.setItem(i, j + 1, item)

        self._apply_sort()
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(self.CHECK_COL, 30)  # just the tick box
        self._loading_rows = False

        # Bound "Select first" by the whole result set, not by the filtered list:
        # a search must not silently rewrite the number the user typed. Asking for
        # more rows than are listed simply ticks all of them (see select_first_n).
        self.first_n_spin.setMaximum(max(1, len(self.all_rows)))
        self._refresh_selection_state()

    def _apply_sort(self, *_args):
        """Sort the table on the header's current indicator (column + direction)."""
        header = self.table.horizontalHeader()
        col = header.sortIndicatorSection()
        if 0 <= col < self.table.columnCount():
            self.table.sortItems(col, header.sortIndicatorOrder())
        self._label_ranks()

    def _label_ranks(self):
        """Write each row's global rank in the vertical header.

        Qt numbers the vertical header by visual position and does not move its
        items when the table sorts, so the labels are rewritten after every sort and
        every refill: a filtered or re-sorted list keeps the rank of the whole run.
        """
        for r in range(self.table.rowCount()):
            item = self.table.item(r, self.CHECK_COL)
            if item is None:
                continue
            row = self.displayed_rows[item.data(self.ROW_ROLE)]
            rank = self._rank_by_id.get(id(row))
            label = QTableWidgetItem(str(rank) if rank else "–")
            label.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setVerticalHeaderItem(r, label)

    def _rows_in_table_order(self):
        """The listed rows top to bottom as the user sees them (after sorting)."""
        rows = []
        for r in range(self.table.rowCount()):
            item = self.table.item(r, self.CHECK_COL)
            if item is not None:
                rows.append(self.displayed_rows[item.data(self.ROW_ROLE)])
        return rows

    def search_table(self, text):
        text = text.lower()
        filtered = [
            row for row in self.all_rows
            if any(text in str(cell).lower() for cell in row)
        ]
        self.display_rows(filtered, highlight_text=text)

    def get_feature_alignment(self, ligand_path):
        """`compute_feature_alignment` with this window's model and settings (synchronous;
        the double click uses `PoseAlignmentRunner` instead, off the GUI thread)."""
        return compute_feature_alignment(self.model, ligand_path,
                                         weights=getattr(self, "weights", None),
                                         bump_penalty=self.bump_penalty)

    def load_aligned_molecule_from_row(self, row, column):
        """Double click: show the molecule's pose on the model in the PyMOL viewer.

        The pose is computed off the GUI thread (`PoseAlignmentRunner`) and drawn by
        `_on_pose_ready` when it arrives. With the pose search on, the computation
        repeats the search over every pairing of the run: on a large model that is
        seconds and up to a gigabyte for the top-ranked molecules (1iep, 12 Nov 2026:
        regorafenib 1.5 M candidates, 5 s; ripretinib 2.8 M, 7 s), which used to
        freeze PyMOL for that long on every double click. One pose at a time: a
        double click while one is being computed is answered in the grey line.
        """
        # A double-click on the tick box is a (double) tick, not a request to align.
        if column == self.CHECK_COL:
            return

        item = self.table.item(row, self.NAME_COL)
        if item is None:
            return

        # Error rows can't be aligned — show why instead.
        score_item = self.table.item(row, self.SCORE_COL)
        if score_item is not None and str(score_item.text()).startswith("ERROR"):
            QMessageBox.information(
                self, "Molecule not scored",
                f"This molecule could not be scored:\n\n{score_item.text()}"
            )
            return

        ligand_path = item.data(Qt.UserRole)

        if not ligand_path or not os.path.exists(ligand_path):
            # A reopened screening: the prepared file went with its temp folder. Use
            # the source record when it is 3D, otherwise say why there is no pose.
            row_data = self.displayed_rows[row] if row < len(self.displayed_rows) else None
            fallback, why = self._fallback_file(row_data) if row_data else (None, "row not found")
            if not fallback:
                QMessageBox.information(
                    self, "Load Molecule",
                    "The prepared 3D file of this run is gone (it lived in a temporary "
                    f"folder), and the source cannot stand in: {why}.")
                return
            ligand_path = fallback

        running = self._pose_runner
        if running is not None and running.isRunning():
            self.hint_label.setText(
                f"Still posing {os.path.basename(running.ligand_path)}… it will show when "
                "ready; double-click again afterwards for another molecule.")
            return
        self._start_pose(ligand_path)

    def _start_pose(self, ligand_path):
        """Compute the pose of `ligand_path` off the GUI thread; `_on_pose_ready` draws it."""
        runner = PoseAlignmentRunner(self.model, ligand_path,
                                     weights=getattr(self, "weights", None),
                                     bump_penalty=self.bump_penalty, refine=self._refine_on())
        _LIVE_POSE_RUNNERS.add(runner)   # alive until it finishes, whatever this window does
        runner.ready.connect(self._on_pose_ready)
        runner.failed.connect(self._on_pose_failed)
        runner.finished.connect(lambda r=runner: self._on_pose_runner_finished(r))
        self._pose_runner = runner
        self.hint_label.setText(self.POSING_HINT.format(name=os.path.basename(ligand_path)))
        QApplication.setOverrideCursor(Qt.BusyCursor)
        self._pose_cursor = True
        runner.start()

    def _on_pose_runner_finished(self, runner):
        """The thread is over (pose shown or failed): release it and the busy cursor."""
        _LIVE_POSE_RUNNERS.discard(runner)
        if self._pose_runner is runner:
            self._pose_runner = None
        if self._pose_cursor:
            QApplication.restoreOverrideCursor()
            self._pose_cursor = False

    def _on_pose_failed(self, ligand_path, message):
        if self._closed:
            return
        self.hint_label.setText(self.POSE_HINT)
        QMessageBox.critical(
            self,
            "Alignment Failed",
            f"Could not align molecule to pharmacophore features:\n{message}"
        )

    def _on_pose_ready(self, ligand_path, result):
        """Draw the computed pose in PyMOL (GUI thread: every `cmd` call lives here)."""
        if self._closed:
            return
        # With PyMOL's Undo recorder on, the redrawn objects end up unselectable and the
        # zoom lands on the default view, i.e. an empty viewer (see `pymol_undo_paused` in
        # utils/visualize.py).
        self._last_pose = (ligand_path, result)
        with pymol_undo_paused():
            self._draw_pose(ligand_path, result)

    def _refine_on(self) -> bool:
        """Whether the pose to draw is the refined one ("Refine displayed pose")."""
        check = getattr(self, "refine_check", None)
        return bool(check is not None and check.isEnabled() and check.isChecked())

    def _on_refine_toggled(self, checked):
        """Remember the choice and redraw the pose on show from the last result (the refined pose is
        computed when it is not there yet). Nothing to redraw while a pose is being computed or when the
        aligned hit is no longer in PyMOL."""
        try:
            QSettings("PyPMNet", "PyPMNet").setValue(REFINE_POSE_KEY, bool(checked))
        except Exception:
            pass
        last = self._last_pose
        running = self._pose_runner
        if last is None or self._closed or (running is not None and running.isRunning()):
            return
        try:
            shown = PMNET_ALIGN_LIGAND in cmd.get_names("objects")
        except Exception:
            shown = False
        if shown:
            extra = last[1][6:]
            have = extra and extra[0] is not None and "coords_all" in (extra[0].get("display") or {})
            if checked and not have and getattr(self.bump_penalty, "pose_search", True):
                self._start_pose(last[0])       # drawn unrefined so far: compute the refined pose now
            else:
                self._on_pose_ready(*last)

    def _draw_pose(self, ligand_path, result):
        """The PyMOL drawing of `_on_pose_ready`; runs with PyMOL's Undo recorder paused."""
        R, t, pairs, conformer_id, rmsd, (n_bumps, min_dist), *extra = result
        clash = extra[0] if extra else None
        # "Refine displayed pose" (3 Dec 2026): the relaxed pose of the same candidate.
        disp = clash.get("display") if (clash is not None and self._refine_on()) else None
        flexible = disp is not None and "coords_all" in disp      # pose_refine.py, 23 Dec 2026
        if disp is not None:
            if flexible:
                R, t = np.eye(3), np.zeros(3)                     # the coordinates are final
                pairs, conformer_id = disp["pairs"], disp["conformer"]
            else:
                R, t = disp["R"], disp["t"]
            rmsd, n_bumps, min_dist = disp["feature_rmsd"], disp["bumps"], disp["min_distance"]
        try:
            clear_pmnet_alignment_objects()

            mol_obj = PMNET_ALIGN_LIGAND
            tmp_obj = "PMNetAlign_tmp"
            cmd.load(ligand_path, tmp_obj)
            # Keep only the best-scoring conformer (state), then align that one.
            n_states = cmd.count_states(tmp_obj)
            state = min(conformer_id + 1, n_states) if n_states else 1
            cmd.create(mol_obj, tmp_obj, source_state=state, target_state=1)
            cmd.delete(tmp_obj)
            if flexible:
                # ID is the position of the atom in the file, whatever order PyMOL sorts them in.
                xyz = {i + 1: [float(v) for v in c] for i, c in enumerate(disp["coords_all"])}
                if cmd.count_atoms(mol_obj) != len(xyz):
                    raise RuntimeError(f"{os.path.basename(ligand_path)}: atom count differs from the refined pose.")
                cmd.alter_state(1, mol_obj, "(x,y,z) = xyz[ID]", space={"xyz": xyz})
                cmd.rebuild(mol_obj)
            else:
                cmd.transform_object(mol_obj, pymol_matrix_from_rt(R, t))
            # Sticks only, hydrogens per "Show hydrogens" (off by default): with the
            # user's auto_show_lines, `show sticks` alone left the lines on as well.
            style_aligned_hit(mol_obj, stored_show_hydrogens())

            # Groups first, so that every object lands in an existing one: the whole
            # pose under PMNET_ALIGN_GROUP, the matched features under one subgroup,
            # and each pair in a group of its own.
            cmd.group(PMNET_ALIGN_GROUP, mol_obj)
            cmd.group(PMNET_ALIGN_MATCHES)
            cmd.group(PMNET_ALIGN_GROUP, PMNET_ALIGN_MATCHES)

            # Draw matched feature centers and links.
            for i, pair in enumerate(pairs):
                ligand_feature_pos = transformed_point(pair["ligand_point"], R, t)
                model_feature_pos = pair["model_point"]
                feature_type = pair["type"]

                pair_group = f"PMNetAlign_pair_{i}_{feature_type}"
                lig_feat_obj = f"PMNetAlign_ligfeat_{i}_{feature_type}"
                model_feat_obj = f"PMNetAlign_hotspot_{i}_{feature_type}"
                dist_obj = f"PMNetAlign_match_{i}_{feature_type}"

                cmd.pseudoatom(
                    lig_feat_obj,
                    pos=ligand_feature_pos.tolist(),
                    label=f"L:{feature_type}"
                )

                cmd.pseudoatom(
                    model_feat_obj,
                    pos=model_feature_pos.tolist(),
                    label=f"M:{feature_type}"
                )

                cmd.distance(dist_obj, lig_feat_obj, model_feat_obj)

                cmd.show("spheres", lig_feat_obj)
                cmd.show("spheres", model_feat_obj)

                cmd.group(pair_group, f"{lig_feat_obj} {model_feat_obj} {dist_obj}")
                cmd.group(PMNET_ALIGN_MATCHES, pair_group)

            # Folded in the panel: one line for the pose, the pairs behind an arrow.
            for grp in (PMNET_ALIGN_MATCHES, PMNET_ALIGN_GROUP):
                cmd.group(grp, action="close")
            # The matched features start hidden: by default the aligned pose is just
            # the ligand on the model, and the spheres, labels and dashes come up with
            # one click on the matches group in the object panel (Elisa, 4 Nov 2026).
            cmd.disable(PMNET_ALIGN_MATCHES)

            # Never zoom on a name PyMOL cannot select: cmd.zoom would fall back to the
            # default view (camera on the origin) without an error, i.e. an empty viewer.
            if cmd.count_atoms(mol_obj) == 0:
                raise RuntimeError(f"PyMOL did not register {mol_obj}: nothing to show.")
            cmd.zoom(mol_obj)
            closest = f"{min_dist:.2f} A" if math.isfinite(min_dist) else "n/a"
            name = os.path.basename(ligand_path)
            moved = disp is not None and disp["max_shift"] >= 0.01
            if flexible:
                print(f"[PyPMNet] Aligned {name} (conformer {state}, refined pose: best of "
                      f"{disp['n_candidates']} pharmacophore poses after flexible refinement, contact energy "
                      f"{disp['contact']:.1f} kcal/mol, clash E {disp['energy']:.2f} A^2, feature RMSD {rmsd:.2f} A, "
                      f"closest protein atom {closest}; the ranking uses the unrefined pose, clash E "
                      f"{clash['energy']:.2f} A^2, factor {clash['factor']:.2f})")
                self.hint_label.setText(
                    f"Shown: {name}, conformer {state}, refined pose (best of {disp['n_candidates']} "
                    f"pharmacophore poses, contact energy {disp['contact']:.1f} kcal/mol, clash E "
                    f"{disp['energy']:.2f} Å²); closest protein atom {closest}. Double-click another row for its pose.")
            elif clash is not None and moved:
                how = {"scan": ", orientation searched", "relax": ", relaxed"}.get(clash.get("refined"), "")
                # The relaxation stopped by the 1 A cap (clash_model.DISPLAY_MAX_SHIFT) leaves
                # some overlap on purpose: say so, or a residual E looks like a failure.
                at_cap = disp["max_shift"] >= clash_model.DISPLAY_MAX_SHIFT - 0.01
                cap_txt = f", {clash_model.DISPLAY_MAX_SHIFT:g} Å limit reached" if at_cap else ""
                print(f"[PyPMNet] Aligned {name} "
                      f"(conformer {state}, refined pose: atoms moved {disp['atom_rmsd']:.2f} A RMSD, "
                      f"max {disp['max_shift']:.2f} A{' (limit)' if at_cap else ''}; clash E {disp['energy']:.2f} A^2, ranked pose "
                      f"{clash['energy']:.2f} A^2, factor {clash['factor']:.2f}{how}; feature RMSD "
                      f"{rmsd:.2f} A, closest protein atom {closest})")
                self.hint_label.setText(
                    f"Shown: {name}, conformer {state}, refined pose (moved {disp['atom_rmsd']:.2f} Å{cap_txt}): "
                    f"clash E {disp['energy']:.2f} Å², ranked pose {clash['energy']:.2f} Å² (factor "
                    f"{clash['factor']:.2f}{how}); feature RMSD {rmsd:.2f} Å, closest protein atom "
                    f"{closest}.")
            elif clash is not None:
                how = {"scan": ", orientation searched", "relax": ", relaxed"}.get(clash.get("refined"), "")
                print(f"[PyPMNet] Aligned {name} "
                      f"(conformer {state}, feature RMSD {rmsd:.2f} A, clash E {clash['energy']:.2f} A^2, "
                      f"factor {clash['factor']:.2f}{how}, closest protein atom {closest})")
                self.hint_label.setText(
                    f"Shown: {name}, conformer {state}, feature RMSD {rmsd:.2f} Å, clash E "
                    f"{clash['energy']:.2f} Å² (factor {clash['factor']:.2f}{how}), closest protein atom "
                    f"{closest}. Double-click another row for its pose.")
            else:
                print(f"[PyPMNet] Aligned {name} "
                      f"(conformer {state}, feature RMSD {rmsd:.2f} A, "
                      f"bumps {n_bumps} at {self.bump_penalty.threshold} A, closest protein atom {closest})")
                self.hint_label.setText(
                    f"Shown: {name}, conformer {state}, feature RMSD {rmsd:.2f} Å, bumps {n_bumps}, "
                    f"closest protein atom {closest}. Double-click another row for its pose.")

        except Exception as e:
            self.hint_label.setText(self.POSE_HINT)
            QMessageBox.critical(
                self,
                "Alignment Failed",
                f"Could not align molecule to pharmacophore features:\n{str(e)}"
            )

    # def load_molecule_from_row(self, row, column):
    #     item = self.table.item(row, 0)
    #     if item is None:
    #         return

    #     ligand_path = item.data(Qt.UserRole)

    #     if not ligand_path or not os.path.exists(ligand_path):
    #         QMessageBox.warning(
    #             self,
    #             "Load Molecule",
    #             f"Molecule file not found:\n{ligand_path}"
    #         )
    #         return

    #     obj_name = "PMNet_selected_screening_molecule"

        # try:
        #     if self.current_loaded_molecule is not None:
        #         cmd.delete(self.current_loaded_molecule)

        #     cmd.load(ligand_path, obj_name)
        #     cmd.show("sticks", obj_name)
        #     cmd.zoom(obj_name)

        #     self.current_loaded_molecule = obj_name

        #     print(f"[PyPMNet] Loaded screened molecule: {ligand_path}")

        # except Exception as e:
        #     QMessageBox.critical(
        #         self,
        #         "Load Molecule Failed",
        #         f"Could not load molecule into PyMOL:\n{str(e)}"
        #     )


class WrappedLabel(QLabel):
    """A word-wrapping QLabel whose sizeHint is its height at the width it really has.

    QLabel sizes wrapped text for a guessed width (roughly a 4:3 box), so a sentence that
    renders on one line reports two to four, and each such label adds 20-60 px to the
    dialog's sizeHint: the number the dialog opens at and the fit test measures
    (tests/test_window_fits_screen_qt.py). Here the height is `heightForWidth` of the
    width the layout last gave the label, or of `GUESS_WIDTH` before the first layout
    pass (a little under the dialog's 600 px minimum, less the group margins).
    """

    GUESS_WIDTH = 560

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)
        self._laid_width = 0

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != self._laid_width:
            self._laid_width = event.size().width()
            self.updateGeometry()

    def _width_hint(self):
        return self._laid_width if self._laid_width > 0 else self.GUESS_WIDTH

    def sizeHint(self):
        w = self._width_hint()
        text_w = self.fontMetrics().horizontalAdvance(self.text()) if self.text() else 0
        return QSize(min(text_w, w), self.heightForWidth(w))

    def minimumSizeHint(self):
        # Wrapping may go narrower than the hint; the height is the one line at least.
        return QSize(0, self.heightForWidth(self._width_hint()))


class WeightsDialog(ScreenFitMixin, QDialog):
    """Screening Settings.

    Same look as the main window: framed groups, "label: control" rows, one grey
    status line per group, explanations in tooltips. Four groups (molecular
    conformations, steric clash handling, performance, advanced scoring settings
    folded away) and a read-only screening summary above the buttons. Every control
    maps to one backend parameter that already existed (see the `get_*` methods);
    the dialog only decides what to show and says, from the cached library scan,
    what the chosen settings will do.
    """

    # Conformer modes, in radio order. The default keeps a supplier's ensemble as it is:
    # with the best-conformer score there is no denominator to equalise, and topping a
    # one-conformer catalogue up to N would cost almost the whole 3D generation for nothing.
    # The labels are what `screening.log` records as "Conformer mode".
    MODE_KEEP = "Use existing 3D conformers"
    MODE_TOP_UP = "Keep existing and generate more"
    MODE_REGENERATE = "Generate all conformers from scratch"
    CONFORMER_MODES = [
        (MODE_KEEP,
         "Preserve supplied geometries. Generate conformers only for 2D inputs."),
        (MODE_TOP_UP,
         "Preserve supplied conformers and generate additional ones up to the target "
         "count. Ensembles longer than the target are truncated to it."),
        (MODE_REGENERATE,
         "Discard existing 3D coordinates and generate a new conformer ensemble."),
    ]

    # Bump penalty modes, in radio order (keys are pose.PENALTY_MODES). The formulas
    # live in pose.adjusted_score; these are only names for them.
    # NOTE(plugin, 2 Dec 2026): the clash model (clash_model.py); key, label, tooltip.
    CLASH_MODEL_LABELS = [
        ("overlap", "Overlap (van der Waals)",
         "Judge a pose by its overlap energy E = sum of w·max(0, 0.85·(Ri+Rj) − d)² over "
         "ligand-protein heavy-atom pairs (van der Waals radii; H-bond and salt-bridge pairs "
         "count only below 2.6 Å). The pose kept, and with the penalty on the ranking, use "
         "score × 0.5^(E/E½). Continuous: a small change of E½ moves few poses (2 Dec 2026)."),
        ("count", "Bump count (legacy)",
         "The rule used before 2 Dec 2026: ligand heavy atoms closer than the threshold to a "
         "protein heavy atom, score × 0.5 per clash. A step function of the threshold (±10 % "
         "moved half the poses of a library); kept to reproduce earlier runs."),
    ]

    PENALTY_LABELS = [
        ("fraction", "Proportional",
         "Reduce the score according to the fraction of ligand heavy atoms involved in "
         "clashes: score × (1 − penalised clashes / heavy atoms). Size-normalised and "
         "gentle."),
        ("halving", "Exponential",
         "Halve the score for each penalised clash: score × 0.5 per clash. Harsh: "
         "clashing molecules leave the top of the list."),
    ]

    # Feature weight keys (DEFAULT_WEIGHTS) and the label shown for each.
    FEATURE_LABELS = [
        ("Cation", "Cation"),
        ("Anion", "Anion"),
        ("Aromatic", "Aromatic"),
        ("HBond_donor", "Hydrogen-bond donor"),
        ("HBond_acceptor", "Hydrogen-bond acceptor"),
        ("Halogen", "Halogen"),
        ("Hydrophobic", "Hydrophobic"),
    ]

    STANDARD_WEIGHTS_TEXT = "Using standard PharmacoNet feature weights"

    def __init__(self, initial_weights=None, parent=None, initial_cpus=None,
                 initial_conformers=10, initial_regenerate=False, library_path=None,
                 initial_uniform=False, initial_bump_penalty=None, initial_normalize="none",
                 library_ready=False, library_catalog=False):
        super().__init__(parent)
        self.setWindowTitle("Screening Settings")
        # 660, not 600 (5 Nov 2026): the penalty row carries switch, method and allowance,
        # and the ranking line stays on one line at this width.
        self.setMinimumWidth(660)
        self._library_path = library_path
        # The library is a ready-made catalogue: its conformers are the catalogue's
        # business, so the conformer section opens folded (the summary still says what
        # happens). A browsed library of the user's own opens it, since that is where
        # 2D input and conformer choices live.
        self._library_catalog = bool(library_catalog)
        # A catalogue prepared in place (`catalogs.prepare_catalog`): in keep mode it is
        # screened as it is, so there is nothing to prepare, nothing to cache and no disk
        # to check for. The main window decides this (`screens_as_shipped`) and says so.
        self._library_ready = bool(library_ready)
        self._library_scan = None  # (total, needs_3d, exact) once read; the scan is cached
        # Where the prepared library will go and how full that place is, read once: the
        # summary says what this run adds to the disk, and the Run button refuses to start
        # a preparation the volume cannot hold (`_disk_space_ok`).
        self._cache = open_prep_cache()
        try:
            self._cache_used = self._cache.total_bytes() if self._cache is not None else 0
        except Exception:
            self._cache_used = 0
        if self._cache is not None:
            # The Run button's check and the summary speak of the same folder.
            self._prepared_where = str(self._cache.root)
        else:
            self._prepared_where = tempfile.gettempdir()
        self.sections = {}

        # The settings page scrolls when the dialog is shorter than it (with the
        # advanced weights open it outgrows a short screen); Cancel / Run stay
        # pinned below the scroll area. Same arrangement as the main window.
        self.page = QWidget()
        layout = QVBoxLayout(self.page)
        self.page_scroll = WindowScrollArea(self.page)
        margins = layout.contentsMargins()
        layout.setContentsMargins(
            margins.left(), margins.top(), margins.right(), layout.spacing()
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.page_scroll, 1)
        self._button_row = QHBoxLayout()
        self._button_row.setContentsMargins(
            margins.left(), 0, margins.right(), margins.bottom()
        )
        outer.addLayout(self._button_row)

        bp = initial_bump_penalty if initial_bump_penalty is not None else DEFAULT_BUMP_PENALTY
        self._initial_bp = bp   # carries the settings without a control (s, d_hb, relaxation)

        # ------------------------------------------------------------------ #
        # 1. Molecular conformations
        # ------------------------------------------------------------------ #
        # The ranked score is the BEST conformer's score (PharmacoNet paper, arXiv:2310.00681
        # §3.1), so the conformer count is a sampling depth, not a denominator. The count
        # applies wherever conformers are generated (2D / SMILES input, the top-up, or every
        # molecule in regenerate mode) and is hidden only when nothing will be generated.
        # Folded for a catalogue, unless the caller carries a non-default mode: a user
        # who chose to top up or regenerate must not be shown a dialog that looks reset
        # (same rule as the advanced scoring settings).
        conf_expanded = (not (self._library_catalog or self._library_ready)
                         or bool(initial_regenerate) or bool(initial_uniform))
        conf_group, conf_layout = self._group("Molecular conformations", collapsible=True,
                                              expanded=conf_expanded)
        self.conformer_group = conf_group
        self.conformer_mode_group = QButtonGroup(self)
        self.conformer_mode_radios = []
        for i, (label, tip) in enumerate(self.CONFORMER_MODES):
            radio = QRadioButton(label)
            radio.setToolTip(tip)
            self.conformer_mode_group.addButton(radio, i)
            self.conformer_mode_radios.append(radio)
            conf_layout.addWidget(radio)
        if initial_regenerate:
            self.conformer_mode_radios[2].setChecked(True)
        elif initial_uniform:
            self.conformer_mode_radios[1].setChecked(True)
        else:
            self.conformer_mode_radios[0].setChecked(True)

        # Target count, in its own widget so it can be hidden without losing its value.
        self.conformers_row = QWidget()
        n_row = QHBoxLayout(self.conformers_row)
        n_row.setContentsMargins(0, 2, 0, 0)
        n_row.addWidget(QLabel("Target conformers per molecule:"))
        self.conformers_spin = QSpinBox()
        self.conformers_spin.setRange(1, 100)
        self.conformers_spin.setValue(max(1, min(int(initial_conformers), 100)))
        self.conformers_spin.setMaximumWidth(80)
        self.conformers_spin.setToolTip(
            "How deeply each molecule is sampled where conformers are generated. The "
            "ranked score is the best conformer's score, not an average, so it is not "
            "divided by this number; a deeper search can still find a higher-scoring pose."
        )
        n_row.addWidget(self.conformers_spin)
        n_row.addStretch(1)
        conf_layout.addWidget(self.conformers_row)

        self.library_preview_label = self._status_line()
        self.library_preview_label.setToolTip("What will happen to the selected library.")
        conf_layout.addWidget(self.library_preview_label)
        layout.addWidget(conf_group)

        # ------------------------------------------------------------------ #
        # 2. Steric clash handling
        # ------------------------------------------------------------------ #
        # The clash columns (`bumps`, `min_dist`) are always written; the penalty that
        # lets them change the RANKING is opt-in, because it moves the plugin away from
        # the upstream ordering. The raw score is never touched (pose.py).
        clash_group, clash_layout = self._group("Steric clash handling")

        # Clash model (2 Dec 2026): Overlap (default) or the legacy count. With Overlap the
        # pose search is always on (its key IS the model) and the threshold, pose-search,
        # method and allowance controls of the count are hidden; E½ and three options show.
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Clash model:"))
        self.clash_model_combo = QComboBox()
        for i, (_key, label, tip) in enumerate(self.CLASH_MODEL_LABELS):
            self.clash_model_combo.addItem(label)
            self.clash_model_combo.setItemData(i, tip, Qt.ToolTipRole)
        self.clash_model_combo.setCurrentIndex(
            next((i for i, (k, _l, _t) in enumerate(self.CLASH_MODEL_LABELS)
                  if k == getattr(bp, "model", "count")), 0))
        self.clash_model_combo.setToolTip(
            "How a pose is judged for clashes. Overlap: continuous van der Waals overlap energy "
            "(default since 2 Dec 2026). Bump count: the earlier rule, a count below a distance.")
        model_row.addWidget(self.clash_model_combo)
        model_row.addSpacing(12)
        self.e_half_label = QLabel("E½:")
        model_row.addWidget(self.e_half_label)
        self.e_half_spin = QDoubleSpinBox()
        self.e_half_spin.setRange(0.1, 5.0)
        self.e_half_spin.setDecimals(2)
        self.e_half_spin.setSingleStep(0.1)
        self.e_half_spin.setSuffix(" Å²")
        self.e_half_spin.setValue(float(getattr(bp, "e_half", clash_model.E_HALF)))
        self.e_half_spin.setMaximumWidth(95)
        self.e_half_spin.setToolTip(
            "Overlap energy that halves a pose's score: key = score × 0.5^(E/E½).\n\n"
            f"Default {clash_model.E_HALF} Å² (calibrated on the native poses of 1EQG, 6OIM and "
            "2AIQ): one C···C contact 1 Å too short, or four contacts 0.5 Å too short. Lower = "
            "stricter, higher = more tolerant (try 2 for large, flexible ligands or apo structures). "
            "Unlike the old threshold, ±20 % moves only a few % of the poses.")
        model_row.addWidget(self.e_half_spin)
        model_row.addStretch(1)
        clash_layout.addLayout(model_row)

        self.overlap_options = QWidget()
        ov_layout = QHBoxLayout(self.overlap_options)
        ov_layout.setContentsMargins(0, 0, 0, 0)
        ov_layout.setSpacing(12)
        self.rot_scan_check = QCheckBox("Orient 1–2-feature poses")
        self.rot_scan_check.setChecked(bool(getattr(bp, "rot_scan", True)))
        self.rot_scan_check.setToolTip(
            "A match on only one or two features does not fix the molecule's orientation (it was "
            "only translated and kept the orientation of its file). On: the orientation with the "
            "least overlap is searched (2 features: spin about their axis; 1: rotations about it), "
            "for the pose shown and for the ranking. Benzamidine on 2AIQ: 1.52 -> 0.91 Å from the "
            "crystal; on 1EQG one active fewer in the top 1 %.")
        ov_layout.addWidget(self.rot_scan_check)
        self.sidechain_check = QCheckBox("Side-chain tolerance")
        self.sidechain_check.setChecked(getattr(bp, "flex", "rigid") != "rigid")
        self.sidechain_check.setToolTip(
            "Induced fit: overlaps with side-chain atoms weigh less the further they are from "
            "the backbone (γ 0.6, δ 0.4, ε and beyond 0.25), backbone and Cβ in full. Off by "
            "default (rigid protein): useful on apo structures or models, not yet validated on "
            "cross-docking.")
        ov_layout.addWidget(self.sidechain_check)
        self.covalent_check = QCheckBox("Covalent ligand")
        self.covalent_check.setChecked(bool(getattr(bp, "covalent", False)))
        self.covalent_check.setToolTip(
            "For Cys-reactive (covalent) ligands: the ligand C or N closest to each free cysteine "
            f"SG may sit at bond distance (contact distance {clash_model.COVALENT_DISTANCE} Å instead "
            "of ~3 Å), so the warhead's C-S bond is not a clash; cysteines in a disulfide are "
            "excluded. Without it the C-S bond of sotorasib on 6OIM alone takes the score to 39 %. "
            "Off by default: on the KRAS G12C cross-docking set it brought no gain.")
        ov_layout.addStretch(1)
        clash_layout.addWidget(self.overlap_options)

        # Advanced clash options (3 Dec 2026, A. Paiardini): folded like the advanced scoring
        # settings, closed unless an option inside is on. "Covalent ligand" lives here: right
        # for the crystal pose of a covalent ligand (6OIM: E 1.42 -> 0.06 A^2), no gain on the
        # KRAS G12C cross-docking set, so not a front-row option. Overlap model only.
        self.clash_advanced = QWidget()
        ca_layout = QVBoxLayout(self.clash_advanced)
        ca_layout.setContentsMargins(0, 0, 0, 0)
        ca_layout.setSpacing(2)
        ca_row = QHBoxLayout()
        ca_row.setContentsMargins(0, 0, 0, 0)
        ca_row.setSpacing(6)
        self.clash_adv_toggle = QToolButton()
        self.clash_adv_toggle.setFixedSize(24, 24)
        self.clash_adv_toggle.setAutoRaise(True)
        self.clash_adv_toggle.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.clash_adv_toggle.setCheckable(True)
        ca_row.addWidget(self.clash_adv_toggle)
        ca_row.addWidget(QLabel("Advanced clash options"))
        ca_row.addStretch(1)
        ca_layout.addLayout(ca_row)
        self.clash_adv_body = QWidget()
        cab = QHBoxLayout(self.clash_adv_body)
        cab.setContentsMargins(30, 0, 0, 0)
        cab.addWidget(self.covalent_check)
        cab.addStretch(1)
        ca_layout.addWidget(self.clash_adv_body)
        clash_layout.addWidget(self.clash_advanced)
        adv_open = self.covalent_check.isChecked()
        self.clash_adv_toggle.setChecked(adv_open)
        self.clash_adv_toggle.setArrowType(Qt.DownArrow if adv_open else Qt.RightArrow)
        self.clash_adv_body.setVisible(adv_open)
        self.clash_adv_toggle.toggled.connect(self._toggle_clash_advanced)

        dist_row = QHBoxLayout()
        dist_row.addWidget(QLabel("Clash distance threshold:"))
        self.bump_distance_spin = QDoubleSpinBox()
        self.bump_distance_spin.setRange(1.0, 4.0)
        self.bump_distance_spin.setDecimals(1)
        self.bump_distance_spin.setSingleStep(0.1)
        self.bump_distance_spin.setSuffix(" Å")
        self.bump_distance_spin.setValue(float(bp.threshold))
        self.bump_distance_spin.setMaximumWidth(90)
        self.bump_distance_spin.setToolTip(
            "Heavy-atom distances below this threshold are counted as steric clashes. "
            "Clashes are always measured on the best-match pose and reported in the "
            "results (bumps, min_dist), whether or not they are penalised.\n\n"
            f"Default {BUMP_DISTANCE} Å: on 6OIM the native, covalently bound ligand gives "
            "exactly one clash (the C-S bond) and nothing else. Hydrogen bonds sit at "
            "2.8-3.2 Å, so a cutoff that high would count honest contacts; the pose is "
            "approximate (feature centres only), so a tighter one misses real overlaps."
        )
        dist_row.addWidget(self.bump_distance_spin)

        # Pose search: fixes the pose, not the score. The best-scoring pairing is
        # routinely the molecule placed backwards (pose.py, module docstring); this
        # re-poses every pairing of the run and keeps the one with the fewest clashes
        # for its score. On by default (DEFAULT_BUMP_PENALTY) despite its cost on large
        # libraries: the best-match pose is too often backwards. On the
        # distance row, not a row of its own: the compact dialog has 704 px to fit in
        # (tests/test_window_fits_screen_qt.py) and one more row put it over.
        self.pose_search_check = QCheckBox("Search all matches for the pose")
        self.pose_search_check.setChecked(bool(getattr(bp, "pose_search", False)))
        self.pose_search_check.setToolTip(
            "The score compares distances between features, not positions, so the "
            "best-scoring match often places the molecule backwards in the pocket (measured "
            "on the native ligands of 1eve, 6oim and 1ol5: 4-10 Å from the crystal pose).\n\n"
            "On: every match the scorer visits is posed and clash-checked, and the pose "
            "kept is the one with the highest score × 0.5 per clash (2-5 Å from the crystal "
            "on the same complexes). The bumps, min_dist and pose_score columns and the "
            "double-click pose describe that pose; the raw score and, with the penalty "
            "off, the ranking do not change. With the penalty on, adj_score is that pose's "
            "own score times the factor.\n\n"
            "Costs about 10-60 ms per molecule (the candidates are posed in blocks and most "
            "are discarded on a score bound), against milliseconds for the best-match pose "
            "alone."
        )
        dist_row.addSpacing(12)
        dist_row.addWidget(self.pose_search_check)
        dist_row.addStretch(1)
        # In a widget of its own, so the legacy row can be hidden as a whole (Overlap).
        dist_row.setContentsMargins(0, 0, 0, 0)
        self.count_options = QWidget()
        self.count_options.setLayout(dist_row)
        clash_layout.addWidget(self.count_options)

        # Penalty row: switch, method and allowance on one row (5 Nov 2026: with the
        # penalty on by default, rows of their own put the compact dialog over its 704 px
        # budget, tests/test_window_fits_screen_qt.py). Method and allowance are shown
        # only while the penalty is on.
        penalty_row = QHBoxLayout()
        self.bump_penalty_check = QCheckBox("Penalize steric clashes in ranking")
        self.bump_penalty_check.setChecked(bool(bp.enabled))
        self.bump_penalty_check.setToolTip(
            "Rank molecules by a clash-adjusted score (adj_score) instead of the raw "
            "pharmacophore score. The raw score keeps its column."
        )
        penalty_row.addWidget(self.bump_penalty_check)
        self.penalty_controls = QWidget()
        pen_layout = QHBoxLayout(self.penalty_controls)
        pen_layout.setContentsMargins(8, 0, 0, 0)
        pen_layout.setSpacing(6)
        self.bump_mode_combo = QComboBox()
        for i, (_key, label, tip) in enumerate(self.PENALTY_LABELS):
            self.bump_mode_combo.addItem(label)
            self.bump_mode_combo.setItemData(i, tip, Qt.ToolTipRole)
        self.bump_mode_combo.setToolTip(
            "How the penalty scales the score. Proportional: by the fraction of ligand "
            "heavy atoms in clashes, gentle. Exponential: halved for each clash, harsh."
        )
        mode_index = next((i for i, (k, _l, _t) in enumerate(self.PENALTY_LABELS)
                           if k == bp.mode), 0)
        self.bump_mode_combo.setCurrentIndex(mode_index)
        pen_layout.addWidget(self.bump_mode_combo)
        pen_layout.addSpacing(4)
        pen_layout.addWidget(QLabel("Allowed clashes:"))
        self.free_bumps_spin = QSpinBox()
        self.free_bumps_spin.setRange(0, 10)
        self.free_bumps_spin.setValue(int(bp.free_bumps))
        self.free_bumps_spin.setMaximumWidth(80)
        self.free_bumps_spin.setToolTip(
            "Number of clashes ignored by the penalty. Default: 0. Set it to 1 for "
            "covalent ligands (the atom bonded to the protein counts as a clash)."
        )
        pen_layout.addWidget(self.free_bumps_spin)
        penalty_row.addWidget(self.penalty_controls)
        penalty_row.addStretch(1)
        clash_layout.addLayout(penalty_row)

        self.ranking_preview_label = self._status_line()
        clash_layout.addWidget(self.ranking_preview_label)
        layout.addWidget(clash_group)

        # ------------------------------------------------------------------ #
        # 3. Performance
        # ------------------------------------------------------------------ #
        # CPUs for parallel scoring (screening only). Capped to the machine cores.
        # NOTE: a worker no longer imports torch. `import screening` used to pull in
        # src.pmnet -> pharmacophore_model -> pmnet.typing -> torch (~248 MB RSS and ~1.9 s
        # per process); since 4 Nov 2026 that import is type-only and a worker costs ~79 MB
        # and ~0.9 s (see workers.WORKER_RSS_MB). What keeps the dual-OpenMP crash away is
        # still OMP_NUM_THREADS=1, set by plugin.py and inherited by the children: the
        # modeling step in the parent does import torch. N workers still means N times the
        # footprint, only a smaller one.
        #
        # `initial_cpus=None` means "first time in this session": the box opens on
        # `workers.default_workers()` rather than on 1. It used to open on 1 every time,
        # which on this 10-core Mac made every screening 4.6x slower than it needed to be
        # (200 molecules: 40.6 s at 1 worker, 8.8 s at 8) unless the user remembered to
        # raise it after each PyMOL restart. See workers.py for why the number is asked
        # of the machine instead of being a constant.
        perf_group, perf_layout = self._group("Performance")
        max_cpus = max(1, os.cpu_count() or 1)
        self.max_cpus = max_cpus
        if initial_cpus is None:
            initial_cpus = workers.default_workers()
        cpu_row = QHBoxLayout()
        cpu_row.addWidget(QLabel(f"Parallel workers (max {max_cpus}):"))
        self.cpus_spin = QSpinBox()
        self.cpus_spin.setRange(1, max_cpus)
        self.cpus_spin.setValue(max(1, min(int(initial_cpus), max_cpus)))
        self.cpus_spin.setMaximumWidth(80)
        self.cpus_spin.setToolTip(
            "Number of processes used for molecular scoring. Each worker loads PyTorch "
            "and increases memory usage: N workers take about N times the memory of one."
            f"\n\nProposed for this machine: {workers.explain()}."
            "\nRaise it if the machine is idle, lower it if other work needs the cores."
        )
        cpu_row.addWidget(self.cpus_spin)
        cpu_row.addStretch(1)
        perf_layout.addLayout(cpu_row)
        layout.addWidget(perf_group)

        # ------------------------------------------------------------------ #
        # 4. Advanced scoring settings (folded)
        # ------------------------------------------------------------------ #
        # The defaults come from PharmacoNet, and custom values make scores incomparable
        # with default runs, so this is expert-only and folded away.
        self.spins = {}
        weights = dict(DEFAULT_WEIGHTS)
        if initial_weights:
            weights.update(initial_weights)

        adv_row = QHBoxLayout()
        adv_row.setContentsMargins(0, 0, 0, 0)
        adv_row.setSpacing(6)
        self.advanced_toggle_btn = QToolButton()
        self.advanced_toggle_btn.setFixedSize(24, 24)
        self.advanced_toggle_btn.setAutoRaise(True)
        self.advanced_toggle_btn.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.advanced_toggle_btn.setArrowType(Qt.RightArrow)
        self.advanced_toggle_btn.setCheckable(True)
        adv_row.addWidget(self.advanced_toggle_btn)
        adv_row.addWidget(QLabel("Advanced scoring settings"))
        adv_row.addStretch(1)
        layout.addLayout(adv_row)

        # Status under the toggle, indented to its label; it keeps a non-default set
        # visible even while the controls are folded away.
        self.weights_summary_label = QLabel("")
        summary_row = QHBoxLayout()
        summary_row.setContentsMargins(30, 0, 0, 0)
        summary_row.addWidget(self.weights_summary_label)
        summary_row.addStretch(1)
        layout.addLayout(summary_row)

        self.weights_group = QGroupBox("Pharmacophore feature weights")
        # What a weight does depends on graph_match.WEIGHT_MODE (ledger B3): say it
        # here, in the words of screening.log, rather than let the user find out.
        if _graph_match.WEIGHT_MODE == "linear":
            self.weights_group.setToolTip(
                "How much each feature type counts in the score.<br>"
                "Every matched pair of features weighs the <b>geometric mean</b> of its two "
                "weights, so doubling a weight doubles the pairs of that type and multiplies "
                "the mixed pairs by 1.4; doubling every weight doubles the score.<br>"
                "A weight of 0 switches the type off."
            )
        else:
            self.weights_group.setToolTip(
                "How much each feature type counts in the score.<br>"
                "Every matched pair of features weighs the <b>product</b> of its two "
                "weights (PharmacoNet's rule), so doubling a weight <b>quadruples</b> the "
                "pairs of that type and doubles the mixed pairs; doubling every weight "
                "multiplies the score by 4. With the defaults a cation–cation distance "
                "counts 64 times a hydrophobic one.<br>"
                "A weight of 0 switches the type off."
            )
        weights_layout = QVBoxLayout(self.weights_group)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        for row, (key, label) in enumerate(self.FEATURE_LABELS):
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 999.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.setValue(float(weights[key]))
            spin.setMaximumWidth(100)
            spin.valueChanged.connect(self._refresh_weights_summary)
            self.spins[key] = spin
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(spin, row, 1)
        grid.setColumnStretch(2, 1)
        weights_layout.addLayout(grid)
        self.weights_warning_label = self._status_line(
            "Custom feature weights change the scoring configuration: scores may not be "
            "comparable with standard screening runs."
        )
        weights_layout.addWidget(self.weights_warning_label)
        # Reset lives inside the group so its scope ("resets the weights") is obvious.
        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        reset = QPushButton("Reset defaults")
        reset.setAutoDefault(False)
        reset_row.addWidget(reset)
        weights_layout.addLayout(reset_row)
        layout.addWidget(self.weights_group)

        # Open expanded when the caller carries custom weights, so a user who
        # customised them earlier isn't shown a dialog that looks reset.
        custom = self._has_custom_weights()
        self.advanced_toggle_btn.setChecked(custom)
        self.advanced_toggle_btn.setArrowType(Qt.DownArrow if custom else Qt.RightArrow)
        self.weights_group.setVisible(custom)

        # Score normalisation (ranking.py, ledger B5/B6): NOT in the dialog. Built on
        # 3 Nov 2026 and taken out the same day at Elisa's request, until the DUD-E /
        # DEKOIS bench has measured it; the CLI (`--normalize`) and `tests/parity/`
        # keep it. `get_normalize` stays so the plumbing (runner, log) needs no change.
        self.advanced_toggle_btn.toggled.connect(self._toggle_advanced)
        reset.clicked.connect(self._reset_defaults)

        # ------------------------------------------------------------------ #
        # 5. Screening summary
        # ------------------------------------------------------------------ #
        summary_group, summary_box = self._group("Screening summary")
        summary_grid = QGridLayout()
        summary_grid.setContentsMargins(0, 0, 0, 0)
        summary_grid.setHorizontalSpacing(10)
        summary_grid.setVerticalSpacing(0)
        self.summary_values = {}
        for row, key in enumerate(["Molecules", "Parallel workers", "3D geometries",
                                   "Prepared library", "Ranking", "Conformer generation"]):
            name = QLabel(f"{key}:")
            name.setStyleSheet("color: gray;")
            value = WrappedLabel("")
            if key == "Prepared library":
                value.setToolTip(
                    "Disk taken by the 3D files this run prepares, estimated from the "
                    "molecule count and the conformer settings (62 KB per molecule kept as "
                    "supplied, 36 KB per molecule regenerated at 10 conformers, measured).<br>"
                    "A ready-made catalogue prepared in place is screened as shipped when "
                    "existing 3D conformers are used: no preparation step, nothing cached.<br>"
                    "Prepared libraries are kept in the cache folder and reused by the next "
                    "screening of the same library with the same conformer settings, so a "
                    "second model or a changed feature selection skips the preparation. "
                    "Oldest-used libraries are dropped past the cache limit; "
                    "<b>Settings &gt; Clear Prepared Library Cache…</b> empties it."
                )
            if key == "Ranking":
                # The engine rides on this row (a row of its own pushed the compact
                # dialog past the 704 px budget). The words are the log's, so a
                # screening.log and this dialog never disagree.
                value.setToolTip(
                    "What the table is ranked on, and which engine scores it.<br>"
                    "<b>PharmacoNet ligand typing</b>: the original rules, so a "
                    "guanine-like NH<sub>2</sub> counts as a cation, as in the data the "
                    "network was trained on. Chemically corrected rules were measured on "
                    "DEKOIS and DUD-E and lose the targets whose hotspots expect that cation.<br>"
                    "<b>Complete tree search</b>: every pairing of ligand and model features "
                    "is explored; the original search truncates large ligands.<br>"
                    "Both are written to screening.log with every run."
                )
            self.summary_values[key] = value
            summary_grid.addWidget(name, row, 0, Qt.AlignTop)
            summary_grid.addWidget(value, row, 1)
        summary_grid.setColumnStretch(1, 1)
        summary_box.addLayout(summary_grid)
        layout.addWidget(summary_group)

        # Buttons
        btns = self._button_row
        self.run_button = QPushButton("Run screening")
        self.run_button.setDefault(True)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        btns.addStretch(1)
        btns.addWidget(self.cancel_button)
        btns.addWidget(self.run_button)
        self.run_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

        # Every control feeds the status lines and the summary; one slot refreshes all.
        self.conformer_mode_group.buttonToggled.connect(self._on_state_changed)
        self.conformers_spin.valueChanged.connect(self._on_state_changed)
        self.bump_penalty_check.toggled.connect(self._on_state_changed)
        self.pose_search_check.toggled.connect(self._on_state_changed)
        self.bump_mode_combo.currentIndexChanged.connect(self._on_state_changed)
        self.free_bumps_spin.valueChanged.connect(self._on_state_changed)
        self.bump_distance_spin.valueChanged.connect(self._on_state_changed)
        self.clash_model_combo.currentIndexChanged.connect(self._on_state_changed)
        self.e_half_spin.valueChanged.connect(self._on_state_changed)
        self.rot_scan_check.toggled.connect(self._on_state_changed)
        self.sidechain_check.toggled.connect(self._on_state_changed)
        self.covalent_check.toggled.connect(self._on_state_changed)
        self.cpus_spin.valueChanged.connect(self._on_state_changed)
        self._refresh_weights_summary()
        self._refresh_state()

    # ------------------------------------------------------------------ #
    # small widget helpers (the main window's look)
    # ------------------------------------------------------------------ #
    def _group(self, title, collapsible=False, expanded=True):
        """A framed group like the main window's sections; (box, contents layout).

        `collapsible` makes it a `CollapsibleGroupBox` (arrow in the title, folds to a
        bare title row) opened as `expanded`; the dialog follows its height.
        """
        if collapsible:
            inner = QVBoxLayout()
            inner.setSpacing(4)
            # The box's own layout already carries the group margins; the content
            # widget's layout must not add a second set, or the open section stands
            # ~19 px taller than a plain group and the dialog leaves its height budget.
            inner.setContentsMargins(0, 0, 0, 0)
            box = CollapsibleGroupBox(title, inner, expanded=expanded)
            box.expanded_changed.connect(self._on_section_folded)
        else:
            box = QGroupBox(title)
            inner = QVBoxLayout(box)
            inner.setSpacing(4)
        self.sections[title] = box
        return box, inner

    def _on_section_folded(self, _expanded):
        """A section folded or unfolded: the dialog grows or shrinks with it."""
        if getattr(self, "_shown_once", False):
            self._fit_to_contents()

    @staticmethod
    def _status_line(text=""):
        """The grey one-liner under a group's controls (cf. the main window's library line)."""
        lbl = WrappedLabel(text)
        lbl.setStyleSheet("color: gray;")
        return lbl

    # ------------------------------------------------------------------ #
    # state -> what the dialog shows
    # ------------------------------------------------------------------ #
    def _on_state_changed(self, *_args):
        self._refresh_state()

    def _refresh_state(self):
        """Visibility of conditional controls, the status lines and the summary."""
        mode = self.get_conformer_mode_index()
        total, n2d, _exact = self._library_stats()
        # The count is meaningful only where conformers are generated: in keep mode
        # that is the 2D molecules, so with none of them (and a known library) the
        # row goes away. Hiding keeps its value (`get_num_conformers` still reads it).
        show_count = mode != 0 or self._library_path is None or n2d > 0
        self.conformers_row.setVisible(show_count)
        overlap = self.get_clash_model() == "overlap"
        self.overlap_options.setVisible(overlap)
        self.clash_advanced.setVisible(overlap)
        self.e_half_label.setVisible(overlap)
        self.e_half_spin.setVisible(overlap)
        self.count_options.setVisible(not overlap)
        self.penalty_controls.setVisible(self.bump_penalty_check.isChecked() and not overlap)
        self.library_preview_label.setText(self._library_preview_text())
        self.ranking_preview_label.setText(self._ranking_preview_text())
        self._refresh_summary()
        # A row shown or hidden changes the page height: grow or shrink the dialog
        # like the advanced section does, but not before the window exists.
        if getattr(self, "_shown_once", False):
            self._fit_to_contents()

    def _refresh_summary(self):
        total, n2d, exact = self._library_stats()
        mode = self.get_conformer_mode_index()
        n = self.get_num_conformers()
        vals = self.summary_values
        if self._library_path is None:
            vals["Molecules"].setText("no library selected")
        else:
            vals["Molecules"].setText(self._fmt_count(total, exact))
        vals["Parallel workers"].setText(f"{self.get_cpus()} of {self.max_cpus}")
        if mode == 2:
            vals["3D geometries"].setText("Regenerated from topology")
        elif mode == 1:
            vals["3D geometries"].setText(f"Preserved, topped up to {n}")
        else:
            vals["3D geometries"].setText("Preserved")
        vals["Prepared library"].setText(self._prepared_library_text(total, n2d, mode, n))
        vals["Ranking"].setText(f"{self._ranking_metric_text()} · {engine_summary()}")
        vals["Conformer generation"].setText(self._generation_summary_text())

    def _prepared_library_text(self, total, n2d, mode, n):
        """«~605 MB on disk, kept for reuse (cache 1.3 GB of 2 GB)», or what applies."""
        if self._library_path is None or total <= 0:
            return "nothing to prepare"
        if self._library_ready and mode == 0:
            return "the catalogue as shipped, nothing to prepare"
        # One line at the summary's width (380 px): the words are few on purpose, the
        # tooltip carries the explanation.
        need = prep_cache.estimate_bytes(total, n2d, mode, n)
        size = f"~{prep_cache.describe_bytes(need)}"
        if self._cache is None:
            return f"{size}, temporary (cache off)"
        cap = self._cache.max_bytes
        fill = f"cache {prep_cache.describe_bytes(self._cache_used)} of {prep_cache.describe_bytes(cap)}"
        if need > cap:
            # `evict()` never drops the entry just made, so a library over the cap is
            # kept — alone, having pushed every other one out. Say so beforehand.
            return f"{size}: over the cache limit, kept alone"
        return f"{size}, kept for reuse · {fill}"

    def _disk_space_ok(self) -> bool:
        """Room for the prepared library where it will be written, or the user's say-so.

        The one disk question that earns a dialog: a preparation that runs out of space
        fails halfway with a far less clear error, and the user can fix it right here
        (free space, clear the cache, pick the mode that keeps supplier geometries).
        """
        total, n2d, _exact = self._library_stats()
        if not self._library_path or total <= 0:
            return True
        if self._library_ready and self.get_conformer_mode_index() == 0:
            return True
        need = prep_cache.estimate_bytes(total, n2d, self.get_conformer_mode_index(),
                                         self.get_num_conformers())
        where = self._prepared_where
        free = prep_cache.free_bytes(where)
        if free is None or free >= need * 1.2:
            return True
        reply = QMessageBox.warning(
            self, "Not enough disk space",
            f"The prepared library needs about {prep_cache.describe_bytes(need)} on\n{where}\n"
            f"but only {prep_cache.describe_bytes(free)} are free.\n\n"
            "Free some space, clear the prepared library cache (Settings menu), or choose "
            "«Use existing 3D conformers», which needs less.\n\nRun anyway?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return reply == QMessageBox.Yes

    def accept(self):
        if self._disk_space_ok():
            super().accept()

    # --- library statistics (cheap: the scan is cached by prepare_ligands) ---
    def _library_stats(self):
        """(total molecules, molecules needing 3D generation, counts exact)."""
        if self._library_scan is None:
            total = n2d = 0
            exact = True
            if self._library_path:
                try:
                    total = int(count_library_molecules(self._library_path))
                    n2d = int(count_2d_molecules(self._library_path))
                    exact = bool(library_counts_are_exact(self._library_path))
                except Exception:
                    total, n2d, exact = 0, 0, True
            self._library_scan = (total, n2d, exact)
        return self._library_scan

    @staticmethod
    def _fmt_count(n, exact=True, noun="molecule"):
        # "~" when the library was too large to count exactly (see prepare_ligands).
        s = f"{int(n):,}"
        return f"{'' if exact else '~'}{s} {noun}{'' if n == 1 else 's'}"

    def _library_preview_text(self):
        """One line on what the chosen mode does to the selected library."""
        total, n2d, exact = self._library_stats()
        mode = self.get_conformer_mode_index()
        n = self.get_num_conformers()
        if not self._library_path:
            return "No library selected."
        mols = self._fmt_count(total, exact)
        if mode == 2:
            return f"{mols}: 3D coordinates discarded, {n} new conformers generated each."
        if mode == 1:
            # Per-molecule conformer counts are not scanned, so this stays qualitative.
            text = f"{mols}: conformers kept, ensembles brought to {n} (truncated if longer)."
            if n2d > 0:
                text += f" {self._fmt_count(n2d, exact)} without 3D: {n} generated."
            return text
        if n2d == 0:
            return f"{mols} already in 3D: used as supplied, nothing to generate."
        if n2d >= total:
            return f"{mols} in 2D or SMILES: {n} conformers generated each."
        return (f"{self._fmt_count(total - n2d, exact)} in 3D used as supplied; "
                f"{self._fmt_count(n2d, exact)} in 2D or SMILES: {n} conformers generated each.")

    def _generation_summary_text(self):
        total, n2d, exact = self._library_stats()
        mode = self.get_conformer_mode_index()
        n = self.get_num_conformers()
        if mode == 2:
            if self._library_path:
                return f"{n} conformers for each of {self._fmt_count(total, exact)}"
            return f"{n} conformers per molecule"
        if mode == 1:
            return (f"Up to {n} where ensembles are shorter"
                    + (f"; {n} for {self._fmt_count(n2d, exact)} without 3D"
                       if n2d > 0 else ""))
        if not self._library_path:
            return f"{n} conformers per 2D or SMILES molecule"
        if n2d == 0:
            return "Not required"
        return f"{n} conformers for each of {self._fmt_count(n2d, exact)} without 3D"

    def _ranking_metric_text(self):
        if not self.bump_penalty_check.isChecked():
            text = "Raw pharmacophore score"
        elif self.get_clash_model() == "overlap":
            text = f"Adjusted score (overlap, E½ {self.e_half_spin.value():.2f} Å²)"
        else:
            key, label, _tip = self.PENALTY_LABELS[self.get_bump_mode_index()]
            free = int(self.free_bumps_spin.value())
            text = (f"Adjusted score ({label.lower()}, "
                    f"{free} clash{'' if free == 1 else 'es'} allowed)")
        mode = self.get_normalize()
        if mode != "none":
            text += f", {NORM_LABELS[mode][0]}"
        return text

    def _ranking_preview_text(self):
        # Columns as `screening.result_columns` writes them, in that order.
        overlap = self.get_clash_model() == "overlap"
        extra = ", pose_score" if (overlap or self.pose_search_check.isChecked()) else ""
        if overlap:
            extra += ", clash_E, clash_factor"
        norm = self.get_normalize() != "none"
        cols = "score" + (", adj_score" if self.bump_penalty_check.isChecked() else "")
        if norm:
            cols += f", {NORM_COLUMN}"
        cols += f", bumps, min_dist{extra}"
        ranked = NORM_COLUMN if norm else "adj_score" if self.bump_penalty_check.isChecked() else "score"
        return f"Ranked on {ranked} · columns: {cols}"

    # ------------------------------------------------------------------ #
    # advanced section
    # ------------------------------------------------------------------ #
    def _toggle_advanced(self, checked):
        self.weights_group.setVisible(bool(checked))
        self.advanced_toggle_btn.setArrowType(
            Qt.DownArrow if checked else Qt.RightArrow
        )
        # Grow to show the section -- no further than the screen, the page scrolls
        # past that -- and shrink back to the compact height when it is collapsed.
        self._fit_to_contents()

    def _toggle_clash_advanced(self, checked):
        """Fold or unfold "Advanced clash options" (3 Dec 2026), resizing like `_toggle_advanced`."""
        self.clash_adv_body.setVisible(bool(checked))
        self.clash_adv_toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self._fit_to_contents()

    def _custom_weight_keys(self):
        """Weights that differ from the PharmacoNet defaults."""
        return [k for k, spin in self.spins.items()
                if abs(float(spin.value()) - float(DEFAULT_WEIGHTS[k])) > 1e-9]

    def _has_custom_weights(self) -> bool:
        return bool(self._custom_weight_keys())

    def _refresh_weights_summary(self):
        n = len(self._custom_weight_keys())
        if n == 0:
            self.weights_summary_label.setText(self.STANDARD_WEIGHTS_TEXT)
            self.weights_summary_label.setStyleSheet("color: gray; font-style: italic;")
        else:
            self.weights_summary_label.setText(
                f"{n} custom feature weight{'s' if n > 1 else ''}"
            )
            self.weights_summary_label.setStyleSheet(
                "color: #C25E00; font-style: italic;"
            )

    def _reset_defaults(self):
        for k, v in DEFAULT_WEIGHTS.items():
            self.spins[k].setValue(float(v))

    # ------------------------------------------------------------------ #
    # values handed to the screening pipeline (unchanged parameters)
    # ------------------------------------------------------------------ #
    def get_weights(self) -> dict:
        return {k: float(spin.value()) for k, spin in self.spins.items()}

    def get_cpus(self) -> int:
        return int(self.cpus_spin.value())

    def get_num_conformers(self) -> int:
        return int(self.conformers_spin.value())

    def get_conformer_mode_index(self) -> int:
        return max(0, self.conformer_mode_group.checkedId())

    def get_regenerate_all(self) -> bool:
        return self.get_conformer_mode_index() == 2

    def get_uniform_conformers(self) -> bool:
        """True when supplier ensembles are to be brought to exactly N conformers."""
        return self.get_conformer_mode_index() == 1

    def get_conformer_mode_label(self) -> str:
        return self.CONFORMER_MODES[self.get_conformer_mode_index()][0]

    def get_bump_mode_index(self) -> int:
        return max(0, self.bump_mode_combo.currentIndex())

    def get_normalize(self) -> str:
        """Always "none": the normalisation (ranking.py) is kept out of the dialog until
        the bench has measured it. The runner and the log read this, so the day it
        comes back nothing else moves."""
        return "none"

    def get_clash_model(self) -> str:
        return self.CLASH_MODEL_LABELS[max(0, self.clash_model_combo.currentIndex())][0]

    def get_bump_penalty(self) -> BumpPenalty:
        overlap = self.get_clash_model() == "overlap"
        base = getattr(self, "_initial_bp", DEFAULT_BUMP_PENALTY)
        return BumpPenalty(
            enabled=bool(self.bump_penalty_check.isChecked()),
            mode=self.PENALTY_LABELS[self.get_bump_mode_index()][0],
            threshold=float(self.bump_distance_spin.value()),
            free_bumps=int(self.free_bumps_spin.value()),
            # With Overlap the search is the model itself: always on.
            pose_search=True if overlap else bool(self.pose_search_check.isChecked()),
            model=self.get_clash_model(),
            e_half=float(self.e_half_spin.value()),
            radius_scale=float(getattr(base, "radius_scale", clash_model.RADIUS_SCALE)),
            hbond_distance=float(getattr(base, "hbond_distance", clash_model.HBOND_DISTANCE)),
            flex="sidechain" if self.sidechain_check.isChecked() else "rigid",
            rot_scan=bool(self.rot_scan_check.isChecked()),
            relax_top_k=int(getattr(base, "relax_top_k", 0)),
            relax_trust=float(getattr(base, "relax_trust", 1.0)),
            covalent=bool(self.covalent_check.isChecked()),
            covalent_distance=float(getattr(base, "covalent_distance", clash_model.COVALENT_DISTANCE)),
        )


class CatalogDialog(QDialog):
    """Lists the installed ready-made catalogues; `selected` is the chosen `Catalog`."""

    def __init__(self, parent=None, current_id=None):
        super().__init__(parent)
        from PyQt5.QtWidgets import QListWidget, QListWidgetItem, QTextBrowser, QDialogButtonBox
        self.setWindowTitle("Ready-made Catalogues")
        self.setMinimumSize(680, 400)
        self.selected = None
        self._catalogs, problems = discover_catalogs()

        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.list = QListWidget()
        self.list.setMinimumWidth(250)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setWordWrap(True)
        for cat in self._catalogs:
            item = QListWidgetItem(f"{cat.name}\n{cat.total_molecules} molecules · "
                                   f"{cat.conformers_label} conf · {cat.origin}")
            item.setData(Qt.UserRole, cat.id)
            item.setToolTip(str(cat.molecules_dir))
            self.list.addItem(item)
        row.addWidget(self.list, 0)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        row.addWidget(self.details, 1)
        layout.addLayout(row)

        hint = QLabel(
            f"Your own catalogues go in {user_catalog_dir()} — "
            "build one from a vendor SDF with:  python catalogs.py build --help"
        )
        hint.setToolTip("A catalogue is a folder with a manifest.json and a molecules/ sub-folder.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray;")
        layout.addWidget(hint)
        if problems:
            warn = QLabel("Ignored (broken) catalogue folders:\n" + "\n".join(f"• {p}" for p in problems))
            warn.setWordWrap(True)
            warn.setStyleSheet("color: #d08000;")
            layout.addWidget(warn)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.use_button = buttons.button(QDialogButtonBox.Ok)
        self.use_button.setText("Use this catalogue")
        self.use_button.setEnabled(False)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.list.currentRowChanged.connect(self._show)
        self.list.itemDoubleClicked.connect(lambda _item: self._accept())
        if self._catalogs:
            ids = [c.id for c in self._catalogs]
            self.list.setCurrentRow(ids.index(current_id) if current_id in ids else 0)
        else:
            self.details.setHtml("<p><b>No catalogues installed.</b></p>"
                                 "<p>The plugin looked in its own <code>catalogs/</code> folder and in "
                                 f"<code>{user_catalog_dir()}</code>.</p>")

    def _show(self, row):
        if row < 0 or row >= len(self._catalogs):
            self.details.clear()
            self.use_button.setEnabled(False)
            return
        c = self._catalogs[row]
        esc = lambda t: (str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        parts = [f"<h3>{esc(c.name)} <small>{esc(c.version)}</small></h3>"]
        parts.append("<table cellspacing='0' cellpadding='2'>")
        parts.append(f"<tr><td><b>Molecules</b></td><td>{c.total_molecules}</td></tr>")
        parts.append(f"<tr><td><b>Conformers per molecule</b></td><td>{esc(c.conformers_label)}</td></tr>")
        parts.append(f"<tr><td><b>Need 3D generation</b></td><td>{c.needs_3d}</td></tr>")
        if c.is_prepared:
            res = c.prepared.get("result") or {}
            ready = (f"yes — prepared in place {esc(c.prepared_on)}: "
                     f"{int(res.get('desalted', 0))} desalted, {int(res.get('repaired', 0))} repaired, "
                     f"{len(res.get('failed') or [])} absent")
        else:
            ready = "no — prepared at each screening (a copy pass, kept in the cache)"
        parts.append(f"<tr><td><b>Ready to screen</b></td><td>{ready}</td></tr>")
        parts.append(f"<tr><td><b>License</b></td><td>{esc(c.license) or 'not stated'}</td></tr>")
        if c.source_url:
            parts.append(f"<tr><td><b>Source</b></td><td><a href='{esc(c.source_url)}'>{esc(c.source_url)}</a></td></tr>")
        if c.citation:
            parts.append(f"<tr><td><b>Citation</b></td><td>{esc(c.citation)}</td></tr>")
        if c.built:
            parts.append(f"<tr><td><b>Built</b></td><td>{esc(c.built)}</td></tr>")
        parts.append(f"<tr><td><b>Location</b></td><td><code>{esc(c.molecules_dir)}</code></td></tr>")
        parts.append("</table>")
        if c.description:
            parts.append(f"<p>{esc(c.description)}</p>")
        if c.notes:
            parts.append("<p><b>Notes</b></p><ul>" + "".join(f"<li>{esc(n)}</li>" for n in c.notes) + "</ul>")
        parts.append("<p style='color:gray'>The ranked score is the best conformer's score, so a "
                     "one-conformer catalogue is comparable with your own library prepared at "
                     "more conformers, up to sampling depth. With the default conformer mode "
                     "its records are screened exactly as supplied; a catalogue prepared in "
                     "place (<code>python catalogs.py prepare</code>) then skips the preparation "
                     "step altogether.</p>")
        self.details.setHtml("".join(parts))
        self.use_button.setEnabled(True)

    def _accept(self):
        row = self.list.currentRow()
        if 0 <= row < len(self._catalogs):
            self.selected = self._catalogs[row]
            self.accept()


class PMNetRunner(QThread):
    # Signal emitted when the process is finished
    # Sends the receptor and ligand names as identifiers
    finished = pyqtSignal(str, str)
    # Emitted instead of `finished` when modeling raises. Without it the exception
    # would die inside the thread, `finished` would never fire and the panel would
    # stay stuck on "Modeling…" with the Generate button disabled.
    error = pyqtSignal(str)

    def __init__(self, receptor_path, ligand_path, receptor_name, ligand_name, pdb_name,
             skip_indices=None, filtered=False, out_dir=None, hotspot_position_overrides=None,
             hotspot_radius_overrides=None, center=None, use_cuda=False,
             site_radius=SITE_RADIUS_DEFAULT):
        super().__init__()

        # File paths for the receptor and ligand PDB files
        self.receptor_path = receptor_path
        self.ligand_path = ligand_path

        self.out_dir = out_dir

        # Logical names used to label the results
        self.receptor_name = receptor_name
        self.ligand_name = ligand_name
        self.pdb_name = pdb_name

        self.skip_indices = skip_indices or []
        self.filtered = filtered
        self.hotspot_position_overrides = hotspot_position_overrides
        self.hotspot_radius_overrides = hotspot_radius_overrides
        # Explicit box center used when there is no ligand (apo / manual / selection).
        self.center = center
        # Use the GPU for inference (only when a CUDA device is actually available).
        self.use_cuda = use_cuda
        # Radius (A) of the site view written into the session (utils/visualize.py).
        self.site_radius = site_radius

    def run(self):
        if self.filtered == False:
            prefix = f"{self.pdb_name}_{self.ligand_name}"
        else:
            prefix = f"{self.pdb_name}"

        try:
            pharmacophore_model = run_pharmacophore_model(
                protein_path=self.receptor_path,
                ligand_path=self.ligand_path,
                prefix=prefix,
                suffix="json",
                out_dir=self.out_dir,
                weight_path=None,
                use_cuda=self.use_cuda,
                force=False,
                verbose=True,
                skip_indices=self.skip_indices,
                hotspot_position_overrides=self.hotspot_position_overrides,
                hotspot_radius_overrides=self.hotspot_radius_overrides,
                center=self.center,
                site_radius=self.site_radius,
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))
            return

        print("Modeling completed.")
        self.finished.emit(self.receptor_name, self.ligand_name)


class PharmacophoreModelPanel(QWidget):
    """
    Pharmacophore modeling controls, embedded in the main window.

    These controls used to live in a separate 'PMNet Pharmacophore Modelling'
    dialog, opened by a "Generate Model" button. They are now part of the main
    window's "Pharmacophore Model" section, so picking the receptor and the
    binding site, the compute options, the run (inline progress) and loading the
    resulting features all happen in one place.

    Because the panel is always on screen, it keeps itself in sync with PyMOL:
    the molecule pickers follow objects being loaded or deleted, and the plugin's
    own visualization objects are filtered out (see `is_plugin_object`).

    Once features are loaded every input here is frozen for good (`lock`): from then
    on they document the model on screen and nothing can make them describe anything
    else. The freeze has no counterpart by design — see `lock`.

    Signals
    -------
    model_generated(receptor_path, ligand_path, receptor_name, ligand_name, pdb_name)
        Emitted once the generated model has been loaded into PyMOL. `ligand_path`
        is None in the centerless (apo / selection / manual) modes, hence the
        `object` signature instead of `str`.
    inputs_locked()
        Emitted once, when features are loaded and the inputs are frozen (see
        `lock`), so the main window can show that state in the section title.
    """

    model_generated = pyqtSignal(object, object, object, object, object)
    inputs_locked = pyqtSignal()

    # ---- Box-center preview objects (see is_plugin_object).
    CENTER_OBJ = PMNET_CENTER_OBJ
    BOX_OBJ = PMNET_BOX_OBJ

    # Caption of the mode-dependent input row, indexed like center_mode_combo.
    _TARGET_LABELS = ("Ligand:", "Selection:", "Center:")

    def __init__(self, parent_gui=None, parent=None):
        super().__init__(parent)
        self.parent_gui = parent_gui   # main GUI (PMNetGUI)
        self._running = False          # a modeling run is in flight
        self._locked = False           # features loaded -> inputs frozen (one-way)
        self._known_molecules = []     # molecule list last read from PyMOL
        self._type_cache = {}          # object name -> cmd.get_type(name)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        # -----------------------------------------------------------------
        # Inputs: receptor, center mode, and the mode-specific input
        # -----------------------------------------------------------------
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        grid.addWidget(QLabel("Receptor:"), 0, 0)
        self.receptor_combo = QComboBox()
        self.receptor_combo.setToolTip("PyMOL molecule used as the receptor.")
        self.receptor_combo.currentIndexChanged.connect(self.on_molecule_changed)
        grid.addWidget(self.receptor_combo, 0, 1)

        # Manual re-scan: the automatic one reacts to objects appearing or
        # disappearing, not to edits *inside* an object (e.g. removed waters).
        self.refresh_button = QToolButton()
        self.refresh_button.setText("↻")
        self.refresh_button.setToolTip("Re-read the molecules from PyMOL")
        self.refresh_button.clicked.connect(self.refresh)
        grid.addWidget(self.refresh_button, 0, 2)

        # ---- Box center source: ligand (default), PyMOL selection, or manual
        # (the default when the receptor has no ligand: _auto_select_center_mode).
        # PharmacoNet is protein-based: the ligand only locates the box center, so
        # a selection/manual center lets you model apo proteins (no bound ligand).
        grid.addWidget(QLabel("Center from:"), 1, 0)
        self.center_mode_combo = QComboBox()
        self.center_mode_combo.addItems(
            ["From ligand", "From PyMOL selection", "Manual coordinates"]
        )
        self.center_mode_combo.currentIndexChanged.connect(self._update_center_mode_ui)
        grid.addWidget(self.center_mode_combo, 1, 1, 1, 2)

        # ---- Mode-dependent input, stacked so the panel height never jumps.
        self.center_target_label = QLabel(self._TARGET_LABELS[0])
        grid.addWidget(self.center_target_label, 2, 0)
        self.center_stack = QStackedWidget()

        # Mode 1: ligand residue (its atoms' center is used)
        self.ligand_combo = QComboBox()
        self.ligand_combo.setToolTip("Residue whose atom centroid locates the box.")
        self.ligand_combo.currentIndexChanged.connect(self.validate_selection)
        self.ligand_combo.currentIndexChanged.connect(self._refresh_center_preview)
        self.center_stack.addWidget(self.ligand_combo)

        # Mode 2: PyMOL selection (its geometric center is used)
        self.selection_edit = QLineEdit("sele")
        self.selection_edit.setPlaceholderText("e.g. sele, or resi 57+102+195")
        self.selection_edit.textChanged.connect(self.validate_selection)
        self.selection_edit.textChanged.connect(self._refresh_center_preview)
        self.center_stack.addWidget(self.selection_edit)

        # Mode 3: manual X / Y / Z coordinates
        manual_row = QWidget()
        manual_layout = QHBoxLayout(manual_row)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        manual_layout.setSpacing(4)
        self.x_center = QDoubleSpinBox()
        self.y_center = QDoubleSpinBox()
        self.z_center = QDoubleSpinBox()
        for spin, axis in ((self.x_center, "X"), (self.y_center, "Y"), (self.z_center, "Z")):
            spin.setDecimals(3)
            spin.setRange(-9999.0, 9999.0)
            spin.setSingleStep(0.5)
            spin.setPrefix(f"{axis} ")  # keeps the axis readable without 3 labels
            # Wide enough for a real coordinate with the axis prefix and a sign
            # (e.g. "X -123.456"): a narrower box silently truncates the digits.
            # The cap keeps these three boxes from dictating the window width
            # (their natural hint sizes for the never-used "-9999.000").
            spin.setMinimumWidth(98)
            spin.setMaximumWidth(112)
            spin.valueChanged.connect(self._refresh_center_preview)
            manual_layout.addWidget(spin)
        self.center_stack.addWidget(manual_row)
        grid.addWidget(self.center_stack, 2, 1, 1, 2)

        outer.addLayout(grid)

        # Shown when PyMOL holds nothing to model (Generate stays disabled).
        self.hint_label = QLabel("No molecule in PyMOL — load a structure first.")
        self.hint_label.setStyleSheet("color: #C25E00; font-size: 10px;")
        self.hint_label.setVisible(False)
        outer.addWidget(self.hint_label)

        # Optional: draw the chosen center (and the 32 A box) in PyMOL, live.
        self.preview_check = QCheckBox("Show box center in PyMOL")
        self.preview_check.toggled.connect(self._toggle_center_preview)
        outer.addWidget(self.preview_check)

        # ---- Compute: optional GPU (CUDA) acceleration for the inference.
        # Enabled only when a CUDA device is actually available; otherwise it stays
        # disabled (e.g. macOS / CPU-only torch) so the user can't trigger a crash.
        self.cuda_check = QCheckBox("Use GPU (CUDA) for modeling")
        # Kept on the instance: _set_running must never re-enable the checkbox on a
        # machine without CUDA (that option would crash the inference).
        self._cuda_ok = _cuda_ok = _cuda_available()
        self.cuda_check.setEnabled(_cuda_ok)
        if _cuda_ok:
            self.cuda_check.setToolTip("Run inference on an NVIDIA GPU (much faster).")
        else:
            # Make the unavailable state unmistakably "disabled" looking: the custom
            # dark palette doesn't grey the checkbox label, so force it via styling.
            self.cuda_check.setText("Use GPU (CUDA) for modeling — not available")
            self.cuda_check.setStyleSheet("QCheckBox:disabled { color: gray; }")
            self.cuda_check.setToolTip("No CUDA GPU available — modeling runs on CPU.")
        outer.addWidget(self.cuda_check)

        # -----------------------------------------------------------------
        # Run: generate, then load the result into PyMOL
        # -----------------------------------------------------------------
        self.generate_button = QPushButton("Generate Pharmacophore Model")
        self.generate_button.setAutoDefault(False)
        self.generate_button.clicked.connect(self.on_generate_clicked)
        outer.addWidget(self.generate_button)

        # The sibling of Generate, not a file operation: opening a saved model ends
        # in the same place (load_vs_objects / on_model_done) and locks this panel
        # just the same, so it belongs right under Generate rather than only in the
        # File menu — where it also stays, for when the section is folded away.
        self.open_project_button = QPushButton("Open Model File…")
        self.open_project_button.setAutoDefault(False)
        self.open_project_button.setToolTip(
            "Open an existing pharmacophore model (*_model.json) instead of "
            "generating one — same as File > Open Model."
        )
        self.open_project_button.clicked.connect(self.on_open_project_clicked)
        # Deliberately quieter than Generate: the primary action here is modeling, and
        # a second full-width button read as its equal. Styled as a link rather than
        # scaled down, so it carries no button chrome at all.
        #
        # The colours are the app palette's own (see the QPalette at the top of this
        # module), not new ones: Link blue #2A82DA at rest, and the palette's disabled
        # text grey #787878 when disabled. That distinction is the point — everywhere
        # else in this panel grey text *means* disabled (`cuda_check` without CUDA,
        # `status_label`), so a link left grey would read as dead rather than quiet.
        # Underline on hover/focus keeps it discoverable as a control, including for
        # keyboard users, since border: none removes the usual focus ring.
        self.open_project_button.setStyleSheet(
            "QPushButton {"
            "  border: none; background: transparent; padding: 2px 0px;"
            "  color: #2A82DA; font-size: 11px; text-align: left;"
            "}"
            "QPushButton:hover, QPushButton:focus { text-decoration: underline; }"
            "QPushButton:pressed { color: #1C6CB8; }"
            "QPushButton:disabled { color: #787878; text-decoration: none; }"
        )
        self.open_project_button.setCursor(Qt.PointingHandCursor)
        # Natural width, left-aligned: a link stretched across the panel would just be
        # a borderless button again.
        outer.addWidget(self.open_project_button, 0, Qt.AlignLeft)

        # Fallback only: the features are loaded automatically when modeling ends
        # (see on_pmnet_finished). This button appears if that fails, so the result
        # on disk is not stranded. Hidden by default, so its row costs height only in
        # the failure case that summons it.
        self.load_features_button = QPushButton("Load Features")
        self.load_features_button.setAutoDefault(False)
        self.load_features_button.setToolTip(
            "Retry loading the generated model into PyMOL."
        )
        self.load_features_button.setVisible(False)
        self.load_features_button.clicked.connect(self.load_features)
        outer.addWidget(self.load_features_button)

        # Inline progress + status, in place of the old separate progress window.
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # indeterminate ("busy") animation
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setMaximumHeight(8)
        self.progress_bar.setVisible(False)
        outer.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)
        self.set_status("")

        # Objects can appear in PyMOL at any moment and this panel is always
        # visible, so poll for changes instead of only reading the list once.
        # PyMOL emits no Qt events, hence the polling (same approach as the
        # feature-checkbox sync). Runs only while the panel is on screen.
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1000)  # ms
        self._poll_timer.timeout.connect(self._maybe_refresh_molecules)

        # Populate the lists, then apply the initial mode visibility.
        self._refresh_molecules()
        self._update_center_mode_ui()

    def showEvent(self, event):
        super().showEvent(event)
        self._poll_timer.start()

    def hideEvent(self, event):
        # Nothing to watch while the panel is off screen.
        self._poll_timer.stop()
        super().hideEvent(event)

    # ------------------------------------------------------------------
    # Status / progress
    # ------------------------------------------------------------------
    def set_status(self, text, color="#8A8A8A"):
        """
        One-line feedback under the Generate button (empty text hides it).

        `_box_note` (set by on_generate_clicked, see _check_box_content) names the
        non-protein groups of the site that PharmacoNet leaves out of the model.
        It rides in grey under every status of that run — "Modeling…", "Model
        ready" — so it is still there when the hotspots are being read, instead
        of interrupting the run with a dialog about something nobody can change.
        """
        self.status_label.setStyleSheet(f"color: {color}; font-size: 10px;")
        note = getattr(self, "_box_note", "")
        if text and note:
            self.status_label.setTextFormat(Qt.RichText)
            self.status_label.setText(
                f"{html.escape(text)}<br>"
                f"<span style=\"color: #8A8A8A;\">{html.escape(note).replace(chr(10), '<br>')}</span>"
            )
        else:
            self.status_label.setTextFormat(Qt.PlainText)
            self.status_label.setText(text)
        self.status_label.setVisible(bool(text))

    def _set_running(self, running: bool):
        """Switch the panel between idle and 'modeling in progress'."""
        self._running = running
        self.progress_bar.setVisible(running)
        if running:
            self.load_features_button.setVisible(False)
        self._apply_input_state()

    def _apply_input_state(self):
        """
        Enable the inputs only while the panel is idle and unlocked.

        Two states freeze them. While a job runs they cannot influence it any more,
        and the preview must not end up in the session saved by the modeling. Once
        features are loaded they describe the model on screen, and that freeze is
        permanent (see `lock`).
        """
        editable = not (self._running or self._locked)
        for widget in (self.receptor_combo, self.refresh_button, self.center_mode_combo,
                       self.center_stack, self.preview_check):
            widget.setEnabled(editable)
        # GPU option: only ever enabled when a CUDA device really exists.
        self.cuda_check.setEnabled(self._cuda_ok and editable)
        # Deliberately NOT frozen by the lock: opening a project reads none of the
        # inputs above, and File > Open Model stays available too — a greyed twin
        # of a working menu item would just read as broken. Only a run in flight
        # disables it (see on_load_clicked, which guards the menu path as well).
        self.open_project_button.setEnabled(
            not self._running and self.parent_gui is not None
        )
        if editable:
            self.validate_selection()
        else:
            # Locked: Generate stays visible but greyed out with the inputs it
            # reads, so the section reads as finished rather than truncated.
            self.generate_button.setEnabled(False)

    # ------------------------------------------------------------------
    # Lock: the inputs turn read-only for good once features are loaded
    # ------------------------------------------------------------------
    def is_locked(self) -> bool:
        """True once the inputs have been frozen because features are loaded."""
        return self._locked

    def is_running(self) -> bool:
        """True while a modeling run is in flight."""
        return self._running

    def lock(self):
        """
        Freeze every input of the modeling section — permanently.

        Called once features reach the main window: from then on the receptor, the
        binding-site center and the compute options document the model on screen, so
        changing them could only describe something these features are not (and the
        pickers would drift to the objects of the session loaded with them).

        There is deliberately no way back. The plugin window is a singleton kept
        alive by plugin.py, so a panel that can model again means a fresh window,
        i.e. restarting PyMOL; an already generated model can still be opened with
        File > Open Model. Idempotent: locking twice does nothing.
        """
        if self._locked:
            return
        self._locked = True
        if self.preview_check.isChecked():
            # An input aid; over the loaded features it is only clutter.
            self.preview_check.setChecked(False)  # -> _toggle_center_preview
        self._apply_input_state()
        self.inputs_locked.emit()

    # ------------------------------------------------------------------
    # Molecule lists (receptor / ligand)
    # ------------------------------------------------------------------
    def refresh(self, *args):
        """Re-read PyMOL's objects, keeping the current picks when still valid."""
        self._refresh_molecules()

    def _molecule_objects(self):
        """Molecule objects usable as a receptor (plugin-made ones excluded)."""
        try:
            names = list(cmd.get_names("objects"))
        except Exception:
            return []
        # Forget cached types of objects that no longer exist.
        alive = set(names)
        self._type_cache = {n: k for n, k in self._type_cache.items() if n in alive}
        molecules = []
        for name in names:
            if is_plugin_object(name):
                continue
            kind = self._type_cache.get(name)
            if kind is None:
                try:
                    kind = cmd.get_type(name)
                except Exception:
                    continue
                self._type_cache[name] = kind
            if kind == "object:molecule":
                molecules.append(name)
        return molecules

    def _refresh_molecules(self):
        """(Re)populate the receptor list, preserving the current selection."""
        if self._locked:
            # Frozen for good: the pickers must keep showing what produced the loaded
            # features, not the objects of the session that was loaded with them.
            return
        names = self._molecule_objects()
        self._known_molecules = names

        previous = self.receptor_combo.currentText()
        self.receptor_combo.blockSignals(True)
        self.receptor_combo.clear()
        self.receptor_combo.addItems(names)
        if previous in names:
            self.receptor_combo.setCurrentIndex(names.index(previous))
        self.receptor_combo.blockSignals(False)

        # Rebuild the ligand list only if the receptor actually changed, so the
        # user's ligand pick survives an unrelated object being loaded.
        current = self.receptor_combo.currentText()
        if current != previous or self.ligand_combo.count() == 0:
            self.update_ligand_list(current)
        else:
            self.validate_selection()

        self.hint_label.setVisible(not names)
        self._refresh_center_preview()

    def _maybe_refresh_molecules(self):
        """Timer tick: pick up molecules loaded/deleted after the panel was built."""
        if self._running or self._locked or not self.isVisible():
            return
        # Never yank the list out from under an open dropdown.
        for combo in (self.receptor_combo, self.ligand_combo):
            view = combo.view()
            if view is not None and view.isVisible():
                return
        if self._molecule_objects() != self._known_molecules:
            self._refresh_molecules()

    def on_molecule_changed(self):
        # Called when the receptor selection changes
        self.update_ligand_list(self.receptor_combo.currentText())

    def update_ligand_list(self, molecule_name):
        # Clear current ligand options
        self.ligand_combo.clear()
        if not molecule_name:
            self.validate_selection()
            return

        # Get all non-protein, non-water residues as ligands
        excluded = [
            "HOH",
            "A", "C", "G", "U",  # RNA
            "DA", "DC", "DG", "DT", "DI",  # DNA
            # "dAMP", "dADP", "dATP", "dGMP", "dGDP", "dGTP",
            # "dCMP", "dCDP", "dCTP", "dUMP", "dUDP", "dUTP",
        ]
        resn_filter = " and ".join([f"not resn {resn}" for resn in excluded])
        try:
            all_residues = cmd.get_model(
                f"{molecule_name} and not polymer.protein and {resn_filter}"
            )
            ligands = sorted(set(atom.resn for atom in all_residues.atom))
        except Exception:
            ligands = []

        self.ligand_combo.addItems(ligands if ligands else ["No Ligand Found"])
        self._auto_select_center_mode(bool(ligands))

        # Validate the updated selection
        self.validate_selection()

    def _auto_select_center_mode(self, has_ligand):
        """Fall back to manual coordinates when the receptor carries no ligand.

        An apo structure has nothing to measure the box center from, so leaving
        "From ligand" selected only greys out Generate. The switch is remembered
        and undone when a receptor with a ligand is picked next; a mode the user
        chose by hand is never touched.
        """
        combo = self.center_mode_combo
        if not has_ligand:
            if combo.currentIndex() == 0:  # From ligand
                self._center_mode_auto = True
                combo.setCurrentIndex(2)  # Manual coordinates (prefills centroid)
        elif getattr(self, "_center_mode_auto", False) and combo.currentIndex() == 2:
            combo.setCurrentIndex(0)  # -> _update_center_mode_ui clears the flag

    @staticmethod
    def _ligand_selection(molecule_name, resname):
        """Select every copy of the ligand `resname` in the object.

        The ligand combo lists residues that are `not polymer.protein`, and the
        same filter has to be applied here. A bare `resn X` also matches the
        protein's own residues when the ligand is a free amino acid (GLU bound
        to an iGluR ligand-binding domain, LYS, PRO, ...), which would list every
        glutamate of the chain as a "copy" and strip them all from the receptor.
        """
        return f"({molecule_name}) and resn {resname} and not polymer.protein"

    @staticmethod
    def _is_reserved_name(name):
        """True when PyMOL refuses `name` as an object name.

        Selection keywords (`all`, `gap`, `in`, `rep`, `id`, `ss`, ...) are matched
        case-insensitively, and real wwPDB het codes such as ALL (D-allose), GAP or
        IN collide with them. PyMOL's own rule is used rather than a hand-written
        list: `get_unused_name` appends an underscore to a reserved word and a
        number to a name that is merely taken.
        """
        if not name:
            return False
        try:
            candidate = cmd.get_unused_name(name, 0)
        except Exception:
            return False
        return candidate != name and candidate.startswith(f"{name}_")

    def _reserved_ligand_message(self, molecule_name, resname):
        """Text of the warning shown when the chosen ligand has a reserved name."""
        suggested = f"{resname[:2]}1"
        return (
            f"The ligand residue name '{resname}' is a reserved PyMOL keyword, so "
            f"PyMOL cannot create objects with that name and the model could not be "
            f"visualized.\n\n"
            f"Rename the residue in PyMOL and try again, for example:\n\n"
            f"    alter {molecule_name} and resn {resname}, resn='{suggested}'\n"
            f"    sort\n\n"
            f"then press \u21bb next to the receptor list to re-read the ligands."
        )

    def _ligand_copies(self, molecule_name, resname):
        """
        List the individual copies (instances) of a ligand present in the object.

        PharmacoNet builds a ~32 A box centered on the AVERAGE of the ligand's
        atoms. If the same `resn` appears in multiple chains/sites (e.g. homodimers
        like 1iep, where STI is bound in chains A and B ~62 A apart), averaging ALL
        the copies moves the center halfway and the box covers no real site.
        For this reason we enumerate the copies as (chain, resi, segi) and will use
        only ONE, as the original `parse_pdb` does (resn + resi + chain).
        """
        copies = []
        for at in cmd.get_model(self._ligand_selection(molecule_name, resname)).atom:
            key = (at.chain, at.resi, at.segi)
            if key not in copies:
                copies.append(key)
        return copies

    def _instance_selection(self, molecule_name, resname, copy):
        """Build the PyMOL selection for ONE single copy (chain, resi, segi)."""
        chain, resi, segi = copy
        sel = self._ligand_selection(molecule_name, resname)
        if resi:
            sel += f" and resi {resi}"
        if chain:
            sel += f" and chain {chain}"
        if segi:
            sel += f" and segi {segi}"
        return sel

    @staticmethod
    def _ligand_altlocs(ligand_sel):
        """Alternate locations of ONE ligand copy: [(altloc, atoms, occupancy)], best first.

        A ligand refined in two positions (saquinavir in 3oxc: altlocs A/B at
        0.51/0.49, the two orientations in the symmetric site) is exported by
        `cmd.save` with BOTH sets of atoms, so the backend reads a doubled
        molecule: the box center lands between the two positions, and the
        ligand-side features used to tag the hotspots (rings, donors, charges)
        are perceived on a molecule with bonds across the two conformers.
        Only non-blank altlocs are listed; atoms with no altloc are shared by
        every conformer and are always kept. Occupancy is the mean over the
        altloc's atoms.
        """
        occupancies: dict[str, list[float]] = {}
        try:
            model = cmd.get_model(ligand_sel)
        except Exception:
            return []
        for at in model.atom:
            alt = (at.alt or "").strip()
            if alt:
                occupancies.setdefault(alt, []).append(float(at.q))
        out = [(alt, len(qs), sum(qs) / len(qs)) for alt, qs in occupancies.items()]
        out.sort(key=lambda t: (-t[2], -t[1], t[0]))
        return out

    def _resolve_center(self, molecule_name):
        """Return (center, ligand_sel, receptor_sel, site_label) for the active mode.

        Returns None on user-cancel / invalid input (after showing a message).
        - ligand mode: center is None (the backend derives it from the ligand copy),
          ligand_sel is one ligand instance, receptor excludes every het copy of
          that residue name (protein residues with the same code are kept).
        - selection/manual mode: center is an (x,y,z) tuple, no ligand, receptor is
          the whole molecule (works for apo proteins).
        """
        mode = self.center_mode_combo.currentText()
        # One line for the status/notes when a ligand conformer is chosen below.
        self._altloc_note = ""

        if mode == "From ligand":
            ligand_resname = self.ligand_combo.currentText()
            if not ligand_resname or ligand_resname == "No Ligand Found":
                return None
            copies = self._ligand_copies(molecule_name, ligand_resname)
            if len(copies) > 1:
                labels = []
                for (chain, resi, segi) in copies:
                    txt = f"chain {chain or '?'} · resi {resi}"
                    if segi:
                        txt += f" · segi {segi}"
                    labels.append(txt)
                choice, ok = QInputDialog.getItem(
                    self, "Ligand present in multiple copies",
                    f"'{ligand_resname}' is present in {len(copies)} copies.\n"
                    "Select the binding site to model:",
                    labels, 0, False,
                )
                if not ok:
                    return None
                chosen = copies[labels.index(choice)]
            elif copies:
                chosen = copies[0]
            else:
                chosen = (None, None, None)
            ligand_sel = self._instance_selection(molecule_name, ligand_resname, chosen)
            # A ligand refined in alternate positions: model ONE conformer (see
            # `_ligand_altlocs`). The highest occupancy is offered first; the
            # atoms without an altloc are shared and stay in either case.
            altlocs = self._ligand_altlocs(ligand_sel)
            if len(altlocs) > 1:
                labels = [f"{alt} \u2014 occupancy {q:.2f} ({n} atoms)"
                          for alt, n, q in altlocs]
                chain, resi, _segi = chosen
                where = f"chain {chain or '?'} \u00b7 resi {resi}" if resi else "this copy"
                choice, ok = QInputDialog.getItem(
                    self, "Ligand with alternate conformations",
                    f"'{ligand_resname}' ({where}) is refined in {len(altlocs)} alternate "
                    f"positions.\nThe box center and the ligand features can follow only "
                    f"one of them.\nSelect the conformation to model:",
                    labels, 0, False,
                )
                if not ok:
                    return None
                alt, _n, occupancy = altlocs[labels.index(choice)]
                ligand_sel += f" and alt ''+{alt}"
                left_out = ", ".join(a for a, _n, _q in altlocs if a != alt)
                self._altloc_note = (
                    f"{ligand_resname}: alternate position {alt} modeled "
                    f"(occupancy {occupancy:.2f}); {left_out} left out.")
            # Drop every copy of the ligand (all sites, as upstream does), but
            # only the het copies: protein residues sharing the three-letter
            # code (free GLU/LYS/... ligands) must stay in the receptor.
            receptor_sel = (f"({molecule_name}) and not "
                            f"({self._ligand_selection(molecule_name, ligand_resname)})")
            return (None, ligand_sel, receptor_sel, ligand_resname)

        # ----- centerless modes (apo-capable): no ligand, whole molecule -----
        if mode == "From PyMOL selection":
            sel = self.selection_edit.text().strip()
            if not sel:
                QMessageBox.warning(self, "Empty selection",
                                    "Type a PyMOL selection to use its center.")
                return None
            try:
                if cmd.count_atoms(sel) == 0:
                    raise ValueError("the selection is empty")
                # Use the UNWEIGHTED geometric centroid, exactly like the ligand
                # path (PharmacoNet.get_center -> np.mean of atom coords). NOTE:
                # cmd.centerofmass() is mass-weighted and would shift the box
                # center (~0.5 A for GDP), giving a different model/scores.
                coords = cmd.get_coords(sel)
                if coords is None or len(coords) == 0:
                    raise ValueError("the selection has no coordinates")
                center = tuple(float(c) for c in coords.mean(axis=0))
            except Exception as e:
                QMessageBox.critical(self, "Invalid selection",
                                     f"Could not compute a center from:\n{sel}\n\n{e}")
                return None
        else:  # Manual coordinates
            center = (self.x_center.value(), self.y_center.value(), self.z_center.value())

        return (center, None, f"{molecule_name}", "center")

    # ------------------------------------------------------------------
    # What the network will actually see (pre-run check)
    # ------------------------------------------------------------------
    def _box_composition(self, receptor_sel, center, ligand_sel=None, state=None):
        """
        Group the heavy atoms inside the modeling box by what happens to them.

        Pocket extraction keeps ONLY standard amino-acid residues
        (`AMINO_ACID` / `DistSelect.accept_residue` in
        src/pmnet/data/extract_pocket.py): everything else — nucleic acids,
        metals, cofactors, glycans, crystallization chemistry — is deleted
        before voxelization, silently. This reproduces that criterion on the
        PyMOL side so the omission can be stated next to the model (status
        line under Generate, modeling_notes.txt in the run folder).

        The classification is per RESIDUE, not per atom, so a heme is one
        prosthetic group rather than '1 Fe atom' plus '42 other atoms'.
        Returns a dict, or None if the check itself cannot be performed:
          kept      int, amino-acid heavy atoms (what the network will see)
          nucleic   {resn: atoms}, anywhere in the box — a duplex crossing the
                    box matters even where it does not touch the ligand
          metal     {resn: (atoms, distance)}, lone metal ions near the site
          group     {resn: (atoms, distance)}, everything else near the site:
                    cofactors, prosthetic groups, glycans, other ligand copies
          modified  {resn: (atoms, distance)}, residues bonded into a protein
                    chain whose name is outside the whitelist (YCM, HYP, ACE…):
                    a piece of the pocket wall, not a co-bound group
          dropped   {resn: atoms}, EVERY discarded residue in the box including
                    the far and silenced ones, for the no-protein-at-all report
          measured_from  'ligand' or 'center', i.e. what the distances mean
        Waters never appear: PyMOL's `solvent` flag covers HOH/DOD/WAT/TIP/SOL…
        so they are filtered out in the selection below.

        `state` is the PyMOL state to inspect. It must be the one the run will
        export (`cmd.save` writes the state being viewed), otherwise on a
        multi-state object — an NMR ensemble, docking poses, MD frames — the
        check would classify a conformation nobody is modeling.
        """
        if state is None:
            state = cmd.get_state()
        try:
            from src.pmnet.data.extract_pocket import AMINO_ACID
            amino_acids = set(AMINO_ACID)
            model = cmd.get_model(f"({receptor_sel}) and not hydro and not solvent",
                                  state=state)
        except Exception as e:
            print(f"[PyPMNet] Box content check skipped: {e}")
            return None

        # `polymer.nucleic` misses modified nucleotides (e.g. TGP in 1k4t), which
        # are HETATM records bonded into the strand: `extend 1` picks them up.
        nucleic_resn, chain_resn = set(), set()
        try:
            nucleic_model = cmd.get_model(
                f"byres ((({receptor_sel}) and polymer.nucleic) extend 1)", state=state
            )
            nucleic_resn = {at.resn for at in nucleic_model.atom} - amino_acids
        except Exception:
            pass
        # Modified amino acids fused into a chain (YCM in 5c1m, hydroxyproline)
        # are dropped by the whitelist too, but they are pocket wall, not a
        # co-bound group, and saying so is the difference between a useful
        # warning and a confusing one. No `extend 1` here: PyMOL infers bonds by
        # distance, so extending would follow metal-His and heme-Cys coordination
        # and label a catalytic Zn or a heme a "modified residue" (measured: 3hs4
        # ZN and 4cox HEM both came back 100% covered). `polymer.protein` is a
        # per-residue classification and separates them cleanly instead.
        try:
            chain_model = cmd.get_model(
                f"({receptor_sel}) and polymer.protein", state=state
            )
            chain_resn = {at.resn for at in chain_model.atom} - amino_acids - nucleic_resn
        except Exception:
            pass

        # PyMOL's `metals` flag is the only thing that finds a metal *inside* a
        # prosthetic group (heme Fe is `organic`, not `inorganic`), and it still
        # works on files with no element column, where at.symbol degrades to a
        # single garbage character. It over-triggers on Na/K/Ca, so it is only
        # ever used together with the element sets. Keyed on (model, index)
        # because both collide across objects in a multi-object selection.
        metal_keys = set()
        try:
            metal_model = cmd.get_model(f"(({receptor_sel}) and metals)", state=state)
            metal_keys = {(at.model, at.index) for at in metal_model.atom}
        except Exception:
            pass

        # Reference geometry for "near the site": the real ligand atoms when the
        # user picked a ligand, the bare center point otherwise. Heavy atoms only,
        # to match the receptor side and the heavy-atom distances the radii above
        # were calibrated on — measuring to an explicit hydrogen would shorten
        # every distance by up to ~0.9 A and flip borderline cases.
        site_coords, radius, measured_from = None, SITE_RADIUS_CENTER, "center"
        if ligand_sel is not None:
            try:
                coords = cmd.get_coords(f"({ligand_sel}) and not hydro", state=state)
                if coords is not None and len(coords):
                    coords = np.asarray(coords, dtype=float)
                    coords = coords[np.isfinite(coords).all(axis=1)]
                    if len(coords):
                        site_coords = coords
                        radius, measured_from = SITE_RADIUS_LIGAND, "ligand"
            except Exception:
                pass
        if site_coords is None:
            site_coords = np.asarray([center], dtype=float)
        # The contact floor identifies things superposed on the SELECTED LIGAND, so
        # it only means anything when the distance is measured from that ligand. In
        # center mode a group sitting on the typed coordinates is real pocket
        # content, not an alternate conformation of anything.
        floor = SITE_CONTACT_FLOOR if measured_from == "ligand" else 0.0

        cx, cy, cz = center
        kept = 0
        nucleic: dict[str, int] = {}
        dropped: dict[str, int] = {}
        # Candidate residues: keyed per instance, so two copies of the same
        # cofactor are measured separately and reported under one resn.
        residues: dict[tuple, dict] = {}
        for at in model.atom:
            x, y, z = at.coord
            # A non-finite coordinate (a broken minimizer/converter, a corrupt
            # frame) would poison this residue's whole distance through np.min:
            # drop the atom instead of reporting a `nan A` neighbour.
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            in_box = (abs(x - cx) <= BOX_HALF_EXTENT and abs(y - cy) <= BOX_HALF_EXTENT
                      and abs(z - cz) <= BOX_HALF_EXTENT)
            resn = at.resn
            if resn in amino_acids:
                if in_box:
                    kept += 1
                continue
            # Insertion code included: 100 and 100A are different residues. Altloc
            # deliberately NOT included — partial altlocs would split one residue
            # into several, and both conformers really are written to the pocket,
            # so counting their atom records together is the honest number.
            key = (at.model, at.segi, at.chain, at.resi, at.ins_code, resn)
            entry = residues.get(key)
            if entry is None:
                entry = residues[key] = {"resn": resn, "coords": [], "in_box": 0,
                                         "metal": False}
            entry["coords"].append((x, y, z))
            if in_box:
                entry["in_box"] += 1
            symbol = (at.symbol or "").strip().upper()
            if symbol in METAL_ELEMENTS or (
                    (at.model, at.index) in metal_keys and symbol not in _ALKALI_ELEMENTS):
                entry["metal"] = True

        metal: dict[str, tuple[int, float]] = {}
        group: dict[str, tuple[int, float]] = {}
        modified: dict[str, tuple[int, float]] = {}
        for entry in residues.values():
            if not entry["in_box"]:
                continue  # outside the voxel box: never reaches the network anyway
            resn = entry["resn"]
            dropped[resn] = dropped.get(resn, 0) + entry["in_box"]
            if resn in nucleic_resn:
                nucleic[resn] = nucleic.get(resn, 0) + entry["in_box"]
                continue
            if resn in SILENT_HET_RESN:
                continue
            # Nearest approach to the site, over the whole residue: a cofactor
            # clipped by the box edge is still measured from the atom that
            # actually faces the ligand.
            coords = np.asarray(entry["coords"], dtype=float)
            distance = float(
                np.linalg.norm(coords[:, None, :] - site_coords[None, :, :], axis=-1).min()
            )
            # `not <=` rather than `>`: keeps a NaN that survived out of the report.
            if not (floor <= distance <= radius):
                continue
            if resn in chain_resn:
                bucket = modified
            elif entry["metal"] and len(entry["coords"]) == 1:
                bucket = metal
            else:
                bucket = group
            atoms, previous = bucket.get(resn, (0, distance))
            bucket[resn] = (atoms + entry["in_box"], min(previous, distance))

        return {
            "kept": kept,
            "nucleic": nucleic,
            "metal": metal,
            "group": group,
            "modified": modified,
            "dropped": dropped,
            "measured_from": measured_from,
        }

    @staticmethod
    def _format_residue_counts(counts, limit=6):
        """'DA (36), DG (29), ...' ordered by atom count."""
        items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        text = ", ".join(f"{resn} ({n})" for resn, n in items[:limit])
        if len(items) > limit:
            text += f", +{len(items) - limit} more"
        return text

    @staticmethod
    def _format_near_groups(entries, limit=6):
        """'HEM (43 atoms, 2.2 Å), ZN (1 atom, 1.9 Å)' ordered by distance."""
        items = sorted(entries.items(), key=lambda kv: (kv[1][1], kv[0]))
        text = ", ".join(
            f"{resn} ({atoms} atom{'s' if atoms != 1 else ''}, {distance:.1f} Å)"
            for resn, (atoms, distance) in items[:limit]
        )
        if len(items) > limit:
            text += f", +{len(items) - limit} more"
        return text

    def _check_box_content(self, receptor_sel, center, ligand_sel=None, state=None):
        """
        (proceed, note): proceed is False only when the pocket would be empty;
        note is a one-line summary of what the model leaves out, or "".

        Pocket extraction keeps standard amino-acid residues only. That is how
        PharmacoNet works and nothing in the plugin can change it, so it is not
        worth a dialog: the user cannot act on it, and a question before every
        run on a metalloprotein just trains them to click it away. Two cases
        the backend still handles badly on its own:
        - no amino acid in the box (e.g. a DNA/RNA-ligand complex): the pocket
          voxelizes to nothing and modeling dies with a bare `StopIteration`,
          which reaches the user as an error dialog with an empty message. This
          one is a real error and stays a blocking dialog;
        - a metal, cofactor, modified residue or nucleic acid in the site (Zn
          in a metalloprotease, heme in a CYP, Mg + nucleotide in a kinase, a
          DNA duplex): silently deleted, so hotspots facing them are predicted
          against an empty cavity. In 3nxu the thiazole of ritonavir
          coordinates the heme iron at 2.2 Å and all 43 heme atoms go. This is
          what the note is for: it stays under the Generate button with the
          finished model and goes into the run folder, where it matters when
          the hotspots are read.

        Crystallization chemistry (see `SILENT_HET_RESN`) and anything further
        from the site than `SITE_RADIUS_*` stay quiet.
        """
        composition = self._box_composition(receptor_sel, center, ligand_sel, state)
        if composition is None:
            return True, ""  # cannot inspect: leave the backend to report
        kept = composition["kept"]
        nucleic, metal, group, modified = (composition["nucleic"], composition["metal"],
                                           composition["group"], composition["modified"])
        n_nucleic, n_dropped = sum(nucleic.values()), sum(composition["dropped"].values())
        box_side = 2 * BOX_HALF_EXTENT

        if kept == 0:
            lines = [
                "PharmacoNet models protein pockets: pocket extraction keeps only "
                "standard amino-acid residues, and the "
                f"{box_side:.0f} Å box centered on this site contains none.",
                "",
            ]
            if n_dropped:
                lines.append("Inside the box (0 protein atoms):")
                if n_nucleic:
                    lines.append(f"• {n_nucleic} nucleic-acid atoms — "
                                 f"{self._format_residue_counts(nucleic)}")
                others = {resn: n for resn, n in composition["dropped"].items()
                          if resn not in nucleic}
                if others:
                    lines.append(f"• {sum(others.values())} other atoms — "
                                 f"{self._format_residue_counts(others)}")
                lines += [
                    "",
                    "All of them would be discarded, leaving an empty pocket, so "
                    "modeling cannot produce a model. Choose a protein binding "
                    "site, or a center on the protein part of the complex.",
                ]
            else:
                lines.append(
                    "In fact the box contains no atoms at all — the center is "
                    "probably wrong. Check the coordinates or the selection."
                )
            self.set_status("No protein inside the modeling box.", "#ff6b6b")
            QMessageBox.critical(self, "Nothing to model", "\n".join(lines))
            return False, ""

        if not (n_nucleic or metal or group or modified):
            return True, ""

        # One line, nearest first: "MG 2.2 Å, MOV 3.6 Å, nucleic acid (412 atoms)".
        near = {}
        near.update(metal)
        near.update(group)
        near.update(modified)
        parts = [f"{resn} {distance:.1f} Å"
                 for resn, (atoms, distance) in sorted(near.items(),
                                                       key=lambda kv: (kv[1][1], kv[0]))]
        if n_nucleic:
            parts.append(f"nucleic acid ({n_nucleic} atoms)")
        note = ("Not in the model (PharmacoNet keeps amino acids only): "
                + ", ".join(parts))
        return True, note

    def on_open_project_clicked(self, checked=False):
        """
        Open a saved model instead of generating one (the row's second button).

        Delegates to the main window, so this button and File > Open Model are the
        very same action — see PMNetGUI.on_load_clicked.
        """
        if self.parent_gui is None:
            return
        self.parent_gui.on_load_clicked()

    # ------------------------------------------------------------------
    # Run the modeling
    # ------------------------------------------------------------------
    @undo_paused
    def on_generate_clicked(self):
        """Export receptor (and ligand copy) to disk, then start the modeling thread."""
        if self._running or self._locked:
            return

        # `_resolve_center` can open modal dialogs, which run their own event
        # loop: disable the button first so a second click can't re-enter here.
        self.generate_button.setEnabled(False)

        molecule_name = self.receptor_combo.currentText()
        if not molecule_name:
            self.validate_selection()
            return

        # A ligand whose het code is a PyMOL reserved keyword (ALL, GAP, IN, ...)
        # cannot be loaded back under its own name by the visualization step, so
        # the run would fail after the network has already done its work. Refuse
        # it here, before any dialog or file, and tell the user to rename it.
        if self.center_mode_combo.currentText() == "From ligand":
            ligand_resname = self.ligand_combo.currentText()
            if self._is_reserved_name(ligand_resname):
                self.set_status(f"Ligand name '{ligand_resname}' is not valid: rename the residue.",
                                "#ff6b6b")
                QMessageBox.warning(self, "Ligand name not valid",
                                    self._reserved_ligand_message(molecule_name, ligand_resname))
                self.validate_selection()
                return

        resolved = self._resolve_center(molecule_name)
        if resolved is None:  # invalid input or user cancel (already reported)
            self.validate_selection()
            return
        center, ligand_sel, receptor_sel, site_label = resolved

        # Check what the network will actually see before writing anything to
        # disk or starting the thread. In ligand mode the backend derives the
        # center itself, so recompute it here from the CHOSEN copy (not from all
        # copies of the residue name, which is what `_current_center` averages).
        # `cmd.save` below writes the state being viewed, so the check has to read
        # that same state: on an NMR ensemble / docking poses / MD frames loaded as
        # one multi-state object, PyMOL's default of state 1 would inspect a
        # conformation nobody is modeling (silent pass, or a bogus block).
        state = cmd.get_state()
        probe_center = center
        if probe_center is None and ligand_sel is not None:
            try:
                coords = cmd.get_coords(ligand_sel, state=state)
                if coords is not None and len(coords):
                    probe_center = tuple(float(c) for c in coords.mean(axis=0))
            except Exception:
                probe_center = None
        self._box_note = ""
        if probe_center is not None:
            proceed, self._box_note = self._check_box_content(
                receptor_sel, probe_center, ligand_sel, state)
            if not proceed:
                self.validate_selection()
                return
        altloc_note = getattr(self, "_altloc_note", "")
        if altloc_note:
            self._box_note = "\n".join(filter(None, [altloc_note, self._box_note]))

        # Object / logical names
        self.receptor_name = f"{molecule_name}_receptor"
        self.pdb_name = self.receptor_name.split('_')[0]
        self.ligand_name = site_label  # "center" for apo/selection/manual modes

        # Unique output folder: <pdb>_<site_label>[_N]
        base_name = f"{self.pdb_name}_{site_label}"
        root = results_root()
        self.model_folder = os.path.join(root, base_name)
        counter = 1
        while os.path.exists(self.model_folder):
            self.model_folder = os.path.join(root, f"{base_name}_{counter}")
            counter += 1

        # Save the receptor (and the single ligand copy, if any) to disk.
        try:
            os.makedirs(self.model_folder)
            # Export through private temporary objects, never through the logical
            # names (`<mol>_receptor`, bare residue name). Two reasons:
            #  - PyMOL matches reserved keywords case-insensitively, so the het
            #    code `ALL` (D-allose) would make `create` silently rename to
            #    `ALL_`, `save` write every atom of the session as the ligand,
            #    and `delete` wipe every object the user had loaded.
            #  - a user object with the same name (e.g. a reloaded
            #    `6oim_receptor.pdb`, or `create GDP, resn GDP`) would be merged
            #    into and then deleted.
            # `get_unused_name` guarantees a fresh name; `finally` drops it even
            # when `save` fails.
            self.receptor_path = os.path.join(self.model_folder, f"{self.receptor_name}.pdb")
            tmp_obj = cmd.get_unused_name("_pmnet_receptor")
            cmd.create(tmp_obj, receptor_sel)
            try:
                cmd.save(self.receptor_path, tmp_obj)
            finally:
                cmd.delete(tmp_obj)
            print(f"[PyPMNet] Receptor saved to: {self.receptor_path}")

            if ligand_sel is not None:
                self.ligand_path = os.path.join(self.model_folder, f"{self.ligand_name}.pdb")
                tmp_obj = cmd.get_unused_name("_pmnet_ligand")
                cmd.create(tmp_obj, ligand_sel)
                try:
                    if altloc_note:
                        # One conformer was kept: write it as a plain ligand, so
                        # nothing downstream (Open Babel, the session) sees a
                        # partial altloc.
                        cmd.alter(tmp_obj, "alt=''")
                    cmd.save(self.ligand_path, tmp_obj)
                finally:
                    cmd.delete(tmp_obj)
                print(f"[PyPMNet] Ligand saved to: {self.ligand_path}")
            else:
                self.ligand_path = None
                print(f"[PyPMNet] No ligand — using box center {tuple(round(c, 2) for c in center)}")

            if self._box_note:
                # Same line as under the Generate button, kept with the model.
                print(f"[PyPMNet] {self._box_note}")
                with open(os.path.join(self.model_folder, "modeling_notes.txt"),
                          "w", encoding="utf-8") as f:
                    f.write(self._box_note + "\n")
        except Exception as e:
            self.set_status("Could not export the structure.", "#ff6b6b")
            QMessageBox.critical(self, "Export failed",
                                 f"Could not save the receptor/ligand for modeling:\n{e}")
            self.validate_selection()
            return

        # Remove the center/box preview now that we are generating the model
        # (the modeling saves a PyMOL session, which would capture it).
        self._clear_center_preview()

        # Inline progress; the inputs stay frozen until the run ends.
        self._set_running(True)
        self.set_status(
            f"Modeling {self.pdb_name} · {self.ligand_name} — "
            "this can take a few minutes…"
        )

        # Start background model generation thread
        self.runner = PMNetRunner(
            self.receptor_path, self.ligand_path, self.receptor_name, self.ligand_name,
            self.pdb_name, out_dir=self.model_folder, center=center,
            use_cuda=self.cuda_check.isChecked(),
            site_radius=(self.parent_gui.site_radius() if self.parent_gui is not None
                         else SITE_RADIUS_DEFAULT),
        )
        self.runner.finished.connect(self.on_pmnet_finished)
        self.runner.error.connect(self.on_pmnet_error)
        self.runner.start()

    def on_pmnet_finished(self, *args):
        """
        Modeling thread done: load the result into PyMOL right away.

        No confirmation step is needed. The .pse restored here was written by the
        modeling itself as a snapshot of the live session (utils/visualize.py draws
        the features in PyMOL and only then saves), so loading it shows what is
        already on screen — it is not a jump to an unrelated session.
        """
        # The busy bar stays up: loading the session is the tail of the same job.
        self.set_status("Modeling complete — loading features…", "#2E8B57")
        QApplication.processEvents()  # paint the status before the blocking load
        loaded = self.load_features()

        self._set_running(False)
        self.validate_selection()
        if not loaded:
            # Auto-load failed (missing/unreadable result): offer a manual retry
            # instead of stranding a model that exists on disk.
            self.load_features_button.setVisible(True)

    def on_pmnet_error(self, message):
        """Modeling thread failed: report it and leave the panel usable."""
        self._set_running(False)
        self.validate_selection()
        self.set_status("Modeling failed.", "#ff6b6b")
        QMessageBox.critical(self, "Pharmacophore Modeling Failed",
                             f"Modeling did not complete:\n\n{message}")

    @undo_paused
    def load_features(self, *args):
        """
        Load the generated model into PyMOL and hand it to the main GUI.

        Restores the .pse written during modeling and passes on the .json — the
        model the screening step uses. Returns True on success; the caller
        (on_pmnet_finished, or the fallback button) decides what to do otherwise.
        """
        folder = getattr(self, "model_folder", None)
        if not folder:  # nothing was generated in this session
            return False
        prefix = f"{self.pdb_name}_{self.ligand_name}"
        pse_path = os.path.join(folder, f"{prefix}_model_pymol.pse")
        json_path = os.path.join(folder, f"{prefix}_model.json")

        if not os.path.exists(json_path):
            self.set_status("Generated model not found.", "#ff6b6b")
            QMessageBox.critical(self, "Load Features",
                                 f"The generated model was not found:\n{json_path}")
            return False
        try:
            cmd.load(pse_path)
            print(f"[PyPMNet] Loaded result: {pse_path}")
            # Folded in the object panel, whatever state the session restored.
            close_model_groups(f"{prefix}_")
            model = PharmacophoreModel.load(json_path)
        except Exception as e:
            self.set_status("Could not load the generated model.", "#ff6b6b")
            QMessageBox.critical(self, "Load Features",
                                 f"Could not load the generated model:\n{e}")
            return False

        self.model = model
        self.load_features_button.setVisible(False)

        # The box preview was an input aid; with the features on screen it is only
        # clutter (and the refresh below would redraw it over the result).
        if self.preview_check.isChecked():
            self.preview_check.setChecked(False)

        # Feed the main GUI: model path + editable feature list.
        if self.parent_gui is not None:
            self.parent_gui.model = json_path
            self.parent_gui.load_vs_objects(model, self.pdb_name, self.ligand_name)

        # Loading a session replaces PyMOL's objects: re-read the pickers. A no-op
        # once the main window locked the panel above — from there on the pickers stay
        # on the receptor/site that produced these features.
        self._refresh_molecules()

        self.model_generated.emit(
            self.receptor_path,
            self.ligand_path,
            self.receptor_name,
            self.ligand_name,
            self.pdb_name,
        )
        return True

    # ------------------------------------------------------------------
    # Center mode UI
    # ------------------------------------------------------------------
    def _update_center_mode_ui(self, *args):
        """Show only the input relevant to the selected center mode."""
        index = self.center_mode_combo.currentIndex()
        if index != 2:
            # Any mode other than the automatic fallback was picked by hand (or is
            # the return to "From ligand"): no automatic switch back from it.
            self._center_mode_auto = False
        self.center_stack.setCurrentIndex(index)
        self.center_target_label.setText(self._TARGET_LABELS[index])
        if index == 2:  # Manual coordinates
            self._prefill_manual_center()
        self.validate_selection()
        self._refresh_center_preview()  # keep the preview in sync with the mode

    def _prefill_manual_center(self):
        """Seed the X/Y/Z fields with the molecule centroid (only if still zero)."""
        if not (self.x_center.value() == 0.0 and self.y_center.value() == 0.0
                and self.z_center.value() == 0.0):
            return
        mol = self.receptor_combo.currentText()
        if not mol:
            return
        try:
            if cmd.count_atoms(mol) > 0:
                # Unweighted geometric centroid (consistent with get_center and the
                # selection mode), not the mass-weighted cmd.centerofmass.
                coords = cmd.get_coords(mol)
                if coords is not None and len(coords) > 0:
                    cx, cy, cz = coords.mean(axis=0)
                    self.x_center.setValue(float(cx))
                    self.y_center.setValue(float(cy))
                    self.z_center.setValue(float(cz))
        except Exception:
            pass

    # ---- Box-center preview in PyMOL ------------------------------------

    def _current_center(self):
        """Geometric center for the active mode (or None if not available)."""
        mode = self.center_mode_combo.currentText()
        mol = self.receptor_combo.currentText()
        try:
            if mode == "From ligand":
                lig = self.ligand_combo.currentText()
                if not mol or lig in ("", "No Ligand Found"):
                    return None
                coords = cmd.get_coords(f"{mol} and resn {lig}")
            elif mode == "From PyMOL selection":
                sel = self.selection_edit.text().strip()
                if not sel or cmd.count_atoms(sel) == 0:
                    return None
                coords = cmd.get_coords(sel)
            else:  # Manual coordinates
                return (self.x_center.value(), self.y_center.value(), self.z_center.value())
            if coords is None or len(coords) == 0:
                return None
            return tuple(float(c) for c in coords.mean(axis=0))
        except Exception:
            return None

    @undo_paused
    def _clear_center_preview(self):
        for name in (self.CENTER_OBJ, self.BOX_OBJ):
            try:
                cmd.delete(name)
            except Exception:
                pass

    @undo_paused
    def _draw_center_preview(self, center):
        """Draw a marker at `center` and the 32 A modeling box around it."""
        self._clear_center_preview()
        cx, cy, cz = center
        try:
            cmd.pseudoatom(self.CENTER_OBJ, pos=[cx, cy, cz])
            cmd.color("magenta", self.CENTER_OBJ)
            cmd.show("spheres", self.CENTER_OBJ)
            cmd.set("sphere_scale", 1.0, self.CENTER_OBJ)
            self._draw_box(self.BOX_OBJ, center, BOX_HALF_EXTENT)
        except Exception as e:
            print(f"[PyPMNet] Center preview failed: {e}")

    def _draw_box(self, name, center, half, color=(1.0, 1.0, 0.0)):
        """Wireframe cube (12 edges) of side 2*half centered at `center`."""
        from pymol import cgo
        cx, cy, cz = center
        signs = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        corners = [(cx + sx * half, cy + sy * half, cz + sz * half) for (sx, sy, sz) in signs]
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
                 if sum(1 for k in range(3) if signs[a][k] != signs[b][k]) == 1]
        obj = [cgo.LINEWIDTH, 2.0, cgo.BEGIN, cgo.LINES, cgo.COLOR, *color]
        for a, b in edges:
            obj += [cgo.VERTEX, *corners[a], cgo.VERTEX, *corners[b]]
        obj += [cgo.END]
        cmd.load_cgo(obj, name)

    def _refresh_center_preview(self, *args):
        """Redraw the preview if the checkbox is on (live update)."""
        chk = getattr(self, "preview_check", None)
        if chk is not None and chk.isChecked():
            c = self._current_center()
            if c is not None:
                self._draw_center_preview(c)

    def _toggle_center_preview(self, checked):
        if checked:
            c = self._current_center()
            if c is None:
                QMessageBox.information(
                    self, "Center preview",
                    "No valid center for the current mode yet."
                )
                self.preview_check.setChecked(False)
                return
            self._draw_center_preview(c)
        else:
            self._clear_center_preview()

    def on_window_closed(self):
        """Main window closed: drop the preview (a running job keeps going)."""
        self._clear_center_preview()

    def validate_selection(self, *args):
        """Enable Generate only when the active center mode has a usable input."""
        if self._running or self._locked:
            # The button belongs to the running job, or the inputs are frozen for
            # good and Generate stays greyed out with them.
            return
        molecule = self.receptor_combo.currentText()
        if not molecule:
            self.generate_button.setEnabled(False)
            return
        mode = self.center_mode_combo.currentText()
        if mode == "From ligand":
            ligand = self.ligand_combo.currentText()
            valid = ligand not in ("", "No Ligand Found")
            # Warn as soon as a reserved het code is picked; Generate stays enabled
            # so the click explains the problem in a dialog (on_generate_clicked).
            reserved = valid and self._is_reserved_name(ligand)
            if reserved:
                self.set_status(f"Ligand name '{ligand}' is not valid: rename the residue.",
                                "#ff6b6b")
                self._reserved_name_hint = True
            elif getattr(self, "_reserved_name_hint", False):
                self.set_status("")
                self._reserved_name_hint = False
        elif mode == "From PyMOL selection":
            valid = bool(self.selection_edit.text().strip())
        else:  # Manual coordinates
            valid = True
        self.generate_button.setEnabled(valid)


# --------------------------
#  Main plugin GUI class
# --------------------------
class PMNetMainMenu:
    """
    A class that builds and attaches the menu bar to a QMainWindow.
    Parameters
    ----------
    main_window : QMainWindow
        The window that will receive the menu bar and actions.
    """

    def __init__(self, main_window):
        self.main_window = main_window
        self.build_menu()

    def build_menu(self):
        # Create and attach the menu bar and connect actions.
        menubar = self.main_window.menuBar()
        menubar.setNativeMenuBar(False)  # Required for MacOS to show menu in app window
        # File menu: what you open (a model, a past screening) and the window itself.
        # Where things are written and the cache live under Settings (4 Nov 2026): one
        # menu that mixed "Open Project", "Open Results", "Results folder…" and "Show
        # results folder" read as four variations of the same thing.
        file_menu = menubar.addMenu("File")
        file_menu.setToolTipsVisible(True)
        win = self.main_window
        open_action = QAction("Open Model…", win)
        open_action.setToolTip("Open a saved pharmacophore model (*_model.json).")
        open_action.triggered.connect(win.on_load_clicked)
        file_menu.addAction(open_action)
        self.recent_projects_menu = file_menu.addMenu("Open Recent Model")
        self.recent_projects_menu.aboutToShow.connect(
            lambda: win._fill_recent_menu(self.recent_projects_menu, win.RECENT_PROJECTS_KEY,
                                          win.open_project))
        file_menu.addSeparator()
        # A past screening, from its vs_output.csv: the table, the search, the CSV
        # export and the pose on double click, months after the run (3 Nov 2026).
        results_action = QAction("Open Screening Results…", win)
        results_action.setToolTip("Reopen a past screening from its vs_output.csv.")
        results_action.triggered.connect(win.open_results_dialog)
        file_menu.addAction(results_action)
        self.recent_results_menu = file_menu.addMenu("Open Recent Screening")
        self.recent_results_menu.aboutToShow.connect(
            lambda: win._fill_recent_menu(self.recent_results_menu, win.RECENT_RESULTS_KEY,
                                          win.open_results))
        file_menu.addSeparator()
        # win.close() closes this window, not PyMOL: "Exit" promised more than it did.
        exit_action = QAction("Close Window", win)
        exit_action.triggered.connect(win.close)
        file_menu.addAction(exit_action)
        # Settings menu: the results folder and the prepared-library cache.
        settings_menu = menubar.addMenu("Settings")
        settings_menu.setToolTipsVisible(True)
        folder_action = QAction("Choose Results Folder…", win)
        folder_action.setToolTip("Where new models and screenings are written.")
        folder_action.triggered.connect(win.choose_results_root)
        settings_menu.addAction(folder_action)
        show_action = QAction("Show Results Folder", win)
        show_action.setToolTip("Reveal the results folder in the file manager.")
        show_action.triggered.connect(win.show_results_root)
        settings_menu.addAction(show_action)
        settings_menu.addSeparator()
        cache_action = QAction("Clear Prepared Library Cache…", win)
        cache_action.setToolTip("List the prepared 3D libraries kept between runs and delete them.")
        cache_action.triggered.connect(win.clear_prepared_cache)
        settings_menu.addAction(cache_action)
        # Help Menu
        help_menu = menubar.addMenu("Help")
        deps_action = QAction("Check / Install Dependencies…", self.main_window)
        deps_action.triggered.connect(self.main_window.show_dependency_installer)
        help_menu.addAction(deps_action)
        about_action = QAction("About", self.main_window) # TODO: localize this label;
        about_action.triggered.connect(self.main_window.show_about_dialog)
        help_menu.addAction(about_action)


class LibraryComboDelegate(QStyledItemDelegate):
    """Paints the library drop-down as an outline: group titles flush left, the
    entries under them pushed right by INDENT pixels.

    The titles are disabled items and the groups are split by separators, but
    under Fusion a disabled line reads much like an enabled one, so the indent is
    what makes the hierarchy visible at a glance. The placeholder (entry 0) is not
    under any title and stays flush. Separators are painted the way Qt's own
    combo delegate paints them, since replacing the delegate drops that.
    """

    INDENT = 18

    @staticmethod
    def is_separator(index):
        return index.data(Qt.AccessibleDescriptionRole) == "separator"

    @staticmethod
    def is_entry(index):
        """An item that sits under a group title (not a title, not the placeholder)."""
        data = index.data(Qt.UserRole)
        return isinstance(data, dict) and data.get("kind") != "none"

    def paint(self, painter, option, index):
        if self.is_separator(index):
            rect = option.rect
            view = option.widget
            if isinstance(view, QAbstractItemView):
                rect.setWidth(view.viewport().width())
            opt = QStyleOption()
            opt.rect = rect
            style = view.style() if view is not None else QApplication.style()
            style.drawPrimitive(QStyle.PE_IndicatorToolBarSeparator, opt, painter, view)
            return
        opt = QStyleOptionViewItem(option)
        if self.is_entry(index):
            opt.rect.adjust(self.INDENT, 0, 0, 0)
        super().paint(painter, opt, index)

    def sizeHint(self, option, index):
        if self.is_separator(index):
            pm = QApplication.style().pixelMetric(QStyle.PM_DefaultFrameWidth, None, option.widget)
            return QSize(pm, pm)
        size = super().sizeHint(option, index)
        if self.is_entry(index):
            size.setWidth(size.width() + self.INDENT)
        return size

class PMNetGUI(ScreenFitMixin, QMainWindow):
    """
    Main window for the PMNet Virtual Screening workflow.

    Sections
    --------
    - Pharmacophore Model: the full modeling panel (receptor, binding-site center,
      compute options, run) — previously a separate dialog behind a button.
    - Select Features: choose which features to include (with a 'Select All' toggle).
    - Library to screen: pick a ready-made catalogue, browse a folder or a single
      molecule file, or re-pick a recent one — all from one drop-down.
    - Run Virtual Screening: execute the screening pipeline.

    Notes
    -----
    QMainWindow uses a central widget; do not set a layout directly on the window.
    """

    # The PyMOL -> plugin checkbox sync polls at this rate; a tick costs microseconds
    # (two name lists and set lookups), so the rate is about responsiveness only.
    PYMOL_SYNC_INTERVAL_MS = 500

    # Feature rows the list shows without scrolling once a model is loaded.
    VISIBLE_FEATURE_ROWS = 10
    # Fraction of the screen height the window may take when it grows to fit them.
    MAX_SCREEN_FRACTION = 0.92

    MODEL_GROUP_TITLE = "Pharmacophore Model"
    LIBRARY_GROUP_TITLE = "Library to screen"
    CHOOSE_LIBRARY_TEXT = "Choose a library…"
    NO_LIBRARY_TEXT = "No library selected."
    # Browsed folders and files the drop-down offers again, newest first.
    MAX_RECENT_LIBRARIES = 5
    _RECENT_LIBRARIES_KEY = "library/recent"
    # Models opened or generated, and screenings run or reopened, newest first
    # (File > Open Recent …). Paths that no longer exist are dropped when listed.
    MAX_RECENT = 8
    RECENT_PROJECTS_KEY = "project/recent"
    RECENT_RESULTS_KEY = "results/recent"
    # Base label of the button that undoes the per-feature coordinate/radius edits
    # (a count is appended while edits exist).
    RESET_COORDS_LABEL = "Reset coordinates"
    # Label of the button that brings the checkboxes back to the default selection.
    RESET_SELECTION_LABEL = "Reset selection"

    def __init__(self, parent=None):
        # `parent` is PyMOL's own main window when the plugin is opened from the
        # PyMOL menu: the panel then belongs to PyMOL (it goes away with it) but
        # stays a top-level window of its own.
        super().__init__(parent)
        self.setWindowTitle("PMNet Virtual Screening")
        self.setMinimumWidth(400)
        # The library to screen: a folder, a single file, or a catalogue's molecules/
        # folder (then `selected_catalog` is that catalogue).
        self.selected_db_path = None
        self.selected_catalog = None
        self._catalogs = []

        # Prepared libraries stranded by an earlier session (a crash, a force quit) are
        # never reclaimed otherwise, and each one can be gigabytes.
        PreparedLibrary.sweep_stale()
        cache = prep_cache.PreparedLibraryCache.open_default()
        if cache is not None:
            n = cache.sweep_stale(_process_is_alive)
            if n:
                print(f"[PyPMNet] removed {n} unfinished prepared librar(ies) left by an earlier session")
        self.prepared_lib = None

        # An ordinary window, at the same level as PyMOL's: it can be sent behind
        # the viewer, PyMOL's own dialogs or another application. Earlier it was a
        # Qt.Tool | WindowStaysOnTopHint panel, which on macOS lives at a window
        # level above every normal window; and since a dialog takes at least the
        # level of its parent, every dialog of the plugin floated there too, so
        # nothing could ever be put in front of them. The hierarchy is kept by
        # other means: the settings and catalogue dialogs are modal, the progress
        # panel is a Qt.Tool (see ProgressWindow), and the results window is a
        # dialog of this window (it opens over it and closes with it).

        # Build and attach the menu bar
        self.menu = PMNetMainMenu(self)

        # ---- Central container & top-level layout
        # NOTE: no leading stretch here. The spare vertical space must go to the
        # feature list (added with stretch=1 below), not to an empty gap: that is
        # what makes enlarging the window show more features.
        main_layout = QVBoxLayout()
        container = QWidget()
        container.setLayout(main_layout)
        self.page = container
        # The page scrolls whenever the window is shorter than its contents (see
        # WindowScrollArea), so the window can always be made to fit the screen.
        # The Run button sits below the scroll area, in view whatever is scrolled.
        self.page_scroll = WindowScrollArea(container)
        margins = main_layout.contentsMargins()
        # The gap between the page and the Run button is the layout spacing, as it
        # was when the button sat in the same layout; the button row carries the
        # bottom margin instead.
        main_layout.setContentsMargins(
            margins.left(), margins.top(), margins.right(), main_layout.spacing()
        )
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.page_scroll, 1)
        self._run_row = QHBoxLayout()
        self._run_row.setContentsMargins(
            margins.left(), 0, margins.right(), margins.bottom()
        )
        central_layout.addLayout(self._run_row)
        self.setCentralWidget(central)  # correct way for QMainWindow

        # -------------------------
        # Pharmacophore Model Section
        # The modeling controls live here directly (receptor, binding-site center,
        # GPU option, run + progress): they used to be a separate dialog opened by
        # a "Generate Model" button.
        # Foldable (arrow next to the title): hiding the modeling inputs frees
        # ~200 px for the feature list once the model has been generated.
        model_layout = QVBoxLayout()
        self.model_panel = PharmacophoreModelPanel(parent_gui=self)
        self.model_panel.model_generated.connect(self.on_model_done)
        model_layout.addWidget(self.model_panel)
        self.model_group = CollapsibleGroupBox(self.MODEL_GROUP_TITLE, model_layout)
        self.model_group.expanded_changed.connect(self._on_section_folded)

        # -------------------------
        # Feature Selection Section
        feature_layout = QVBoxLayout()

        # Scroll area setup for dynamic list of features
        self.scroll_area = QScrollArea()
        self.scroll_area_widget = QWidget()
        self.scroll_layout = QVBoxLayout()
        self.scroll_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        # self.scroll_layout.setSizeConstraint(QVBoxLayout.SetFixedSize)

        # Set layout for the scroll area container widget
        self.scroll_area_widget.setLayout(self.scroll_layout)
        self.scroll_area.setWidgetResizable(True)
        # Empty-state height only: once a model is loaded, _fit_feature_rows raises
        # this so VISIBLE_FEATURE_ROWS entries fit without scrolling.
        self.scroll_area.setMinimumHeight(120)
        self.scroll_area.setWidget(self.scroll_area_widget)

        # Global toggle to select/deselect all features
        self.select_all_checkbox = QCheckBox("Select All")
        self.select_all_checkbox.stateChanged.connect(self.toggle_all_checkboxes)

        # Top row: 'Select All' and 'Reset selection' on the left (both act on
        # WHICH features are selected), the site radius on the right.
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.addWidget(self.select_all_checkbox)
        top_row.addSpacing(8)
        # Brings the checkboxes back to the selection the list started with (the
        # default of features.default_selection). Without it, the default view
        # was lost at the first click and could only be rebuilt from memory. It
        # stays disabled while the selection IS the default.
        self.reset_selection_button = QPushButton(self.RESET_SELECTION_LABEL)
        self.reset_selection_button.setAutoDefault(False)
        self.reset_selection_button.setMaximumWidth(130)
        self.reset_selection_button.setToolTip(
            "Select again the features chosen by default when the model was loaded: "
            "with a reference ligand, one feature per residue (the highest-priority "
            "one); without a ligand, all of them.\n"
            "Edited positions and radii are not affected."
        )
        self.reset_selection_button.clicked.connect(self.reset_selection)
        self._refresh_reset_selection_button()
        top_row.addWidget(self.reset_selection_button)
        top_row.addStretch(1)
        # Site view radius (request D, 28 Oct 2026): how far from the reference
        # ligand — or from the spheres, without one — the protein is drawn.
        # Changing it redraws the live scene; the value is remembered.
        site_label = QLabel("Site radius:")
        self.site_radius_spin = QDoubleSpinBox()
        self.site_radius_spin.setDecimals(1)
        self.site_radius_spin.setRange(2.0, 15.0)
        self.site_radius_spin.setSingleStep(0.5)
        self.site_radius_spin.setSuffix(" Å")
        self.site_radius_spin.setValue(self._stored_site_radius())
        self.site_radius_spin.setMaximumWidth(80)
        self.site_radius_spin.setToolTip(
            "Residues drawn around the binding site: within this distance of the "
            "reference ligand, or of the feature spheres when there is no ligand.\n"
            "Residues that carry a feature are always drawn."
        )
        self.site_radius_spin.valueChanged.connect(self._on_site_radius_changed)
        top_row.addWidget(site_label)
        top_row.addWidget(self.site_radius_spin)
        feature_layout.addLayout(top_row)

        # Scene controls (2 Dec 2026, A. Paiardini): the reference ligand on and off in
        # one click, and the hydrogens -- not drawn by default -- back on for every
        # molecule the plugin shows. The button follows the ligand's state in PyMOL
        # (see _sync_checkboxes_from_pymol), so it is right after a click in PyMOL's
        # object panel too.
        view_row = QHBoxLayout()
        view_row.setContentsMargins(0, 0, 0, 0)
        self.ligand_button = QPushButton("Hide Ligand")
        self.ligand_button.setAutoDefault(False)
        self.ligand_button.setMaximumWidth(130)
        self.ligand_button.setEnabled(False)
        self.ligand_button.setToolTip("Show or hide the reference ligand (dark-grey lines) in PyMOL.")
        self.ligand_button.clicked.connect(self._toggle_reference_ligand)
        view_row.addWidget(self.ligand_button)
        view_row.addSpacing(8)
        self.hydrogens_check = QCheckBox("Show hydrogens")
        self.hydrogens_check.setChecked(stored_show_hydrogens())
        self.hydrogens_check.setToolTip(
            "Draw the hydrogens again: the polar ones of the binding-site residues, all "
            "of them on the reference ligand and on the aligned hit.\n"
            "Off by default; the choice is remembered."
        )
        self.hydrogens_check.toggled.connect(self._on_hydrogens_toggled)
        view_row.addWidget(self.hydrogens_check)
        view_row.addStretch(1)
        feature_layout.addLayout(view_row)

        # "Select by interaction type" (2 Dec 2026, A. Paiardini): one tri-state box per
        # pharmacophore type present in the model -- the ligand-side type that colours
        # the sphere and the swatch (features.PHARMACOPHORE_TYPES) -- with that colour and
        # the count. A click selects every feature of the type, or deselects them all
        # when they already are, through the feature checkboxes themselves: PyMOL, the
        # residue rows, the cluster toggles and the screened model follow exactly as for
        # one click per feature. Filled by load_vs_objects / _build_type_bar.
        self.type_bar = QWidget()
        type_bar_outer = QVBoxLayout(self.type_bar)
        type_bar_outer.setContentsMargins(0, 0, 0, 2)
        type_bar_outer.setSpacing(2)
        type_caption = QLabel("Select by interaction type:")
        type_caption.setStyleSheet("color: #8A8A8A; font-size: 10px;")
        type_bar_outer.addWidget(type_caption)
        self.type_bar_layout = QGridLayout()
        self.type_bar_layout.setContentsMargins(0, 0, 0, 0)
        self.type_bar_layout.setHorizontalSpacing(14)
        self.type_bar_layout.setVerticalSpacing(2)
        type_bar_outer.addLayout(self.type_bar_layout)
        self.type_bar.setVisible(False)
        self._type_checkbox = {}            # pharmacophore type -> its panel QCheckBox
        self._type_to_checkboxes = {}       # pharmacophore type -> feature QCheckBoxes
        feature_layout.addWidget(self.type_bar)

        # "Cluster" bar by ligand-based label (matching ligand / different group /
        # outside). Each entry selects/deselects in bulk the features with that
        # label; it stays hidden for apo models (without a reference ligand, where
        # the features have no label). It is repopulated by
        # load_vs_objects / _build_cluster_bar.
        self.cluster_bar = QWidget()
        cluster_bar_outer = QVBoxLayout(self.cluster_bar)
        cluster_bar_outer.setContentsMargins(0, 0, 0, 2)
        cluster_bar_outer.setSpacing(2)
        cluster_caption = QLabel("Select by ligand cluster:")
        cluster_caption.setStyleSheet("color: #8A8A8A; font-size: 10px;")
        cluster_bar_outer.addWidget(cluster_caption)
        self.cluster_bar_layout = QHBoxLayout()
        self.cluster_bar_layout.setContentsMargins(0, 0, 0, 0)
        self.cluster_bar_layout.setSpacing(12)
        cluster_bar_outer.addLayout(self.cluster_bar_layout)
        self.cluster_bar.setVisible(False)
        # label(status) -> QCheckBox del cluster; popolata da _build_cluster_bar.
        self._status_cluster_checkbox = {}
        self._status_to_checkboxes = {"match": [], "mismatch": [], "unoccupied": []}
        feature_layout.addWidget(self.cluster_bar)

        feature_layout.addWidget(self.scroll_area)
        # Drag handle right under the list, so its height is the user's to set.
        self.list_grip = ListResizeGrip(self)
        feature_layout.addWidget(self.list_grip)
        # Bottom row: undoes the per-feature X/Y/Z + Radius edits — NOT the
        # selection, which has its own button in the top row. It shows how many
        # features carry edits and stays disabled while there is nothing to undo.
        # At the foot of the section, under the rows it acts on.
        bottom_row = QHBoxLayout()
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.addStretch(1)
        self.reset_coords_button = QPushButton(self.RESET_COORDS_LABEL)
        self.reset_coords_button.setAutoDefault(False)
        self.reset_coords_button.setToolTip(
            "Restore the original position (X/Y/Z) and radius of every edited "
            "feature — the same as pressing 'Reset' inside each one.\n"
            "Which features are selected is not affected."
        )
        self.reset_coords_button.clicked.connect(self.reset_all_features)
        bottom_row.addWidget(self.reset_coords_button)
        self._refresh_reset_button()
        feature_layout.addLayout(bottom_row)
        self.feature_group = CollapsibleGroupBox("Select Features", feature_layout)
        self.feature_group.expanded_changed.connect(self._on_feature_group_folded)

        # ----------------------------
        # Library Section
        # One drop-down holds every way to pick the library to screen: the installed
        # catalogues (one click, no dialog), the two browse actions, and the folders or
        # files picked before. The line under it says what will be screened; the
        # Details button opens the catalogue dialog (or the path and counts of a
        # browsed library).
        db_layout = QVBoxLayout()
        pick_row = QHBoxLayout()
        self.db_combo = QComboBox()
        self.db_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.db_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.db_combo.setMinimumContentsLength(20)
        self.db_combo.setItemDelegate(LibraryComboDelegate(self.db_combo))
        self.db_combo.setToolTip(
            "Ready-made catalogues are already in 3D with names filled in. "
            f"Your own catalogues go in:\n{user_catalog_dir()}"
        )
        # `activated` fires on a user pick only, so refilling the list never browses.
        self.db_combo.activated.connect(self._on_library_picked)
        pick_row.addWidget(self.db_combo, 1)
        self.db_info_button = QPushButton("Details…")
        self.db_info_button.setAutoDefault(False)
        self.db_info_button.setToolTip("Where the selected library comes from, and what it holds")
        self.db_info_button.setEnabled(False)
        self.db_info_button.clicked.connect(self.show_library_details)
        pick_row.addWidget(self.db_info_button, 0)
        db_layout.addLayout(pick_row)

        self.db_label = QLabel(self.NO_LIBRARY_TEXT)
        self.db_label.setWordWrap(True)
        self.db_label.setStyleSheet("color: gray;")
        db_layout.addWidget(self.db_label)
        self.db_group = CollapsibleGroupBox(self.LIBRARY_GROUP_TITLE, db_layout)
        self.db_group.expanded_changed.connect(self._on_section_folded)
        self._populate_library_combo()
        # ----------------------------
        # Virtual Screening Button
        self.vs_button = QPushButton("Run Virtual Screening")
        self.vs_button.setAutoDefault(False)
        self.vs_button.clicked.connect(self.run_virtual_screening)
        # ----------------------------
        # Add all group sections to main layout. Only the feature list gets a
        # stretch factor: every extra pixel of window height goes to it — which is
        # also what makes the grip under the list work.
        main_layout.addWidget(self.model_group)
        main_layout.addWidget(self.feature_group, 1)
        main_layout.addWidget(self.db_group)
        # Takes over the stretch while the feature list is folded, so the folded
        # sections stay compact at the top instead of the empty feature box
        # swallowing the window's spare height.
        main_layout.addStretch(0)
        self._filler_index = main_layout.count() - 1
        self._run_row.addWidget(self.vs_button)

        # Internal list to track feature checkboxes
        self.vs_checkboxes = []
        self.selected_weights = dict(DEFAULT_WEIGHTS)
        # Screening Settings opens on these and the run uses them (the dialog always
        # precedes a run; this keeps the log's fallback and the dialog's start in step).
        self.selected_bump_penalty = DEFAULT_BUMP_PENALTY

    # ------------------------------------------------------------------
    # Vertical space: keep ~10 features visible without a giant window
    # ------------------------------------------------------------------
    def _relayout(self):
        """
        Apply pending layout changes immediately.

        Qt normally recomputes size hints and minimums on a posted LayoutRequest,
        i.e. after the current handler returns. The height logic below reads those
        values in the same call, so it has to force the recalculation.
        """
        try:
            self.feature_group.layout().invalidate()
            inner = self.feature_group.content_layout()
            if inner is not None:
                inner.invalidate()
            central = self.page.layout()
            central.invalidate()
            central.activate()
            self.page_scroll.updateGeometry()
            # The window's own (QMainWindow) layout caches minimumSize separately:
            # without this, resize() is still clamped by the previous minimum.
            own = self.layout()
            if own is not None:
                own.invalidate()
                own.activate()
        except Exception:
            pass

    def _on_section_folded(self, expanded: bool):
        """
        A section was folded or unfolded.

        Folding lowers the window's minimum height; make that effective now so a
        following resize() is not clamped by the stale (expanded) minimum.
        """
        self._relayout()

    def _on_feature_group_folded(self, expanded: bool):
        """
        Same, plus the stretch hand-over.

        The feature list is the only stretchy section, so while it is folded the
        spare height has to go to the filler instead — otherwise an empty box
        grows to fill the window.
        """
        main_layout = self.page.layout()
        main_layout.setStretchFactor(self.feature_group, 1 if expanded else 0)
        main_layout.setStretch(self._filler_index, 0 if expanded else 1)
        self._relayout()
        # Nothing wants that height while the list is hidden, so give it back —
        # and on unfolding, grow again to the usual VISIBLE_FEATURE_ROWS.
        if expanded:
            self._fit_window_height()
        else:
            self.resize(self.width(), self.sizeHint().height())
            self._place_on_screen()

    def _fit_feature_rows(self, rows):
        """
        Record the pixel height needed to show VISIBLE_FEATURE_ROWS rows of the list.

        Since 28 Oct 2026 the rows handed in are the residue header rows (the
        features sit folded under them), so the number is residues on screen.
        Measured from the real rows instead of a hard-coded value: the font
        metrics differ per platform.
        """
        self._wanted_list_height = 0
        if not rows:
            return
        spacing = max(0, self.scroll_layout.spacing())
        row_h = max(r.sizeHint().height() for r in rows[:self.VISIBLE_FEATURE_ROWS])
        n = min(len(rows), self.VISIBLE_FEATURE_ROWS)
        self._wanted_list_height = n * (row_h + spacing) + 2 * self.scroll_area.frameWidth()

    def _window_height_for_list(self, list_height):
        """Window height that would leave the feature list `list_height` pixels."""
        viewport = self.scroll_area.viewport().height()
        if viewport > 0 and self.height() > 0:
            # The feature group is the only stretchy section, so window height maps
            # 1:1 onto the list height -- once the window shows the whole page.
            # While it is shorter than the page (the page scrolls), that cut-off
            # part has to be made up first.
            cut_off = max(0, self.page.height() - self.page_scroll.viewport().height())
            return self.height() + cut_off + (list_height - viewport)

        # Not laid out yet: ask the layout instead. The minimum is only set
        # temporarily — a permanent tall minimum would make the window impossible
        # to shrink on a short screen — and the layouts must be invalidated by hand
        # because a minimum-size change is otherwise applied on a posted
        # LayoutRequest, i.e. after this function has already read sizeHint().
        floor = self.scroll_area.minimumHeight()
        self.scroll_area.setMinimumHeight(list_height)
        self._relayout()
        height = self.sizeHint().height()
        self.scroll_area.setMinimumHeight(floor)
        return height

    def _fit_window_height(self):
        """
        Make the window tall enough to show VISIBLE_FEATURE_ROWS features.

        The feature group is the only section with a stretch factor, so the extra
        height goes to it. Never grows past the screen; if the screen is too short,
        the modeling section is folded away first — it has done its job by then, and
        unfolding it is one click on the group title.
        """
        wanted_list = getattr(self, "_wanted_list_height", 0)
        if not wanted_list:
            return

        available = self._max_height()
        cap = int(available * self.MAX_SCREEN_FRACTION) if available else 0

        # max(): never shrink a window the user has enlarged on purpose.
        target = max(self.height(), self._window_height_for_list(wanted_list))
        if cap and target > cap and self.model_group.is_expanded():
            self.model_group.set_expanded(False)  # -> _on_section_folded
            target = max(self.height(), self._window_height_for_list(wanted_list))
        self.resize(self.width(), min(target, cap) if cap else target)
        # Growing keeps the top edge where it is, so the bottom may now be off
        # the screen: push the window up if so.
        self._place_on_screen()

    def on_load_clicked(self, checked=False):
        """
        Open a pharmacophore model JSON, locate matching receptor/ligand PDBs,
        render a PyMOL session, and initialize the UI for virtual screening.

        Workflow
        --------
        1) Ask user to pick a `*_model.json`.
        2) Walk up the directory tree to find receptor/ligand .pdb files.
        3) Load the model, prepare PyMOL visualization (.pse), and load it.
        4) Call `on_model_done` with resolved paths and names.

        Reachable from two places — the button next to Generate and File > Open
        Model — hence the guard here rather than on either entry point: loading a
        session on top of a running modeling job would fight it for PyMOL's objects.
        """
        if self.model_panel.is_running():
            QMessageBox.information(
                self, "Modeling in Progress",
                "A pharmacophore model is being generated. Wait for it to finish "
                "before opening a saved project."
            )
            return

        root = results_root()
        start_dir = root if os.path.isdir(root) else (
            LEGACY_RESULT_DIR if os.path.isdir(LEGACY_RESULT_DIR) else os.path.expanduser("~"))
        json_file, _ = QFileDialog.getOpenFileName(
            self,
            "Select Pharmacophore Model (.json)",
            start_dir,
            "JSON Files (*.json)"
        )

        if not json_file:
            print("[PyPMNet] Load canceled by user.")
            return
        self.open_project(json_file)

    @undo_paused
    def open_project(self, json_file):
        """Load the model `json_file` (File > Open Model, the Open button, the recents)."""

        try:
            # Search upwards for receptor/ligand files
            current_dir = os.path.dirname(json_file)
            found = False

            while True:
                files = os.listdir(current_dir)
                receptor_pdb = None
                ligand_pdb = None

                for file in files:
                    lower_file = file.lower()
                    if file.endswith(".pdb"):
                        if "receptor" in lower_file:
                            receptor_pdb = os.path.join(current_dir, file)
                        elif ligand_pdb is None:
                            ligand_pdb = os.path.join(current_dir, file)

                if receptor_pdb:  # ligand is optional (apo / center-based models)
                    found = True
                    break

                parent = os.path.dirname(current_dir)
                if parent == current_dir:
                    break  # Reached filesystem root
                current_dir = parent

            if not found:
                raise FileNotFoundError("Receptor .pdb file not found in any parent directory.")

            # Parse model name components
            model_basename = os.path.splitext(os.path.basename(json_file))[0]
            model_name = model_basename.replace('_model','')
            try:
                pdb_name, ligand_name = model_name.split('_')
            except ValueError as e:
                raise ValueError(
                    "Model filename must be 'receptor_ligand_model.json' "
                    "(e.g., 6LU7_N3_model.json)."
                ) from e
            
            # Load pharmacophore model & prepare VS objects/visualization
            self.model = PharmacophoreModel.load(json_file)
            # Re-tag against the reference ligand with the current rules (28 Oct
            # 2026: ring atoms + orientation for stacking), so a model saved before
            # a rule change shows today's verdict. Non-destructive and idempotent;
            # the file on disk keeps its own tags. Only when the folder holds a
            # ligand next to the receptor (apo / centre models have none).
            if ligand_pdb is not None:
                try:
                    self.model.tag_nodes_by_ligand(ligand_pdb)
                except Exception as e:  # keep the saved tags rather than fail the load
                    print(f"[PyPMNet] Ligand re-tagging skipped: {e}")
            # Prepare and save PyMOL session
            pse_path = os.path.join(os.path.dirname(json_file), f"{model_name}_model_pymol.pse")
            visualize_single(
                model=self.model,
                protein_path=receptor_pdb,
                ligand_path=ligand_pdb,
                prefix=model_name,
                save_path=pse_path,
                site_radius=self.site_radius(),
            )

            if not os.path.exists(pse_path):
                raise FileNotFoundError("Visualization failed: PyMOL .pse file was not generated.")
        
            cmd.load(pse_path)
            close_model_groups(f"{model_name}_")

            # The list AFTER the session: its default selection disables the
            # objects of the features that start unselected, which must exist.
            self.load_vs_objects(self.model, pdb_name, ligand_name)
            # A model opened from a file has nothing left to set up in the
            # modeling section: fold it so the populated list is what shows.
            self.model_group.set_expanded(False)
            self._fit_window_height()

            self.model = json_file
            self.on_model_done(
                receptor_path=receptor_pdb,
                ligand_path=ligand_pdb,
                receptor_name=pdb_name,
                ligand_name=ligand_name,
                pdb_name=model_name
            )

        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load model:\n{str(e)}")

    # ------------------------------------------------------------------
    # Results folder, recents, reopening a screening (3 Nov 2026)
    # ------------------------------------------------------------------
    def _recent_paths(self, key):
        """Remembered paths under `key` that still exist, newest first."""
        try:
            paths = json.loads(self._settings().value(key, "[]", type=str))
        except Exception:
            paths = []
        out = []
        for p in paths:
            if isinstance(p, str) and p not in out and os.path.exists(p):
                out.append(p)
        return out[: self.MAX_RECENT]

    def _remember_recent(self, key, path, forget=False):
        path = os.path.abspath(path)
        paths = [p for p in self._recent_paths(key) if p != path]
        if not forget:
            paths.insert(0, path)
        try:
            self._settings().setValue(key, json.dumps(paths[: self.MAX_RECENT]))
        except Exception as e:
            print(f"[PyPMNet] could not save the recent list {key}: {e}")

    @staticmethod
    def _recent_label(path):
        """`<model folder>/<vs_result_N>` for a screening, `<model folder>` for a model."""
        folder = os.path.dirname(path)
        if os.path.basename(folder).startswith("vs_result_"):
            return os.path.join(os.path.basename(os.path.dirname(folder)), os.path.basename(folder))
        return os.path.basename(folder) or path

    def _fill_recent_menu(self, menu, key, opener):
        """Rebuild a File > Open Recent … submenu from the stored list."""
        menu.clear()
        paths = self._recent_paths(key)
        if not paths:
            empty = menu.addAction("(none yet)")
            empty.setEnabled(False)
            return
        for p in paths:
            act = menu.addAction(self._recent_label(p))
            act.setToolTip(p)
            act.setStatusTip(p)
            act.triggered.connect(lambda _checked=False, path=p: opener(path))
        menu.addSeparator()
        clear = menu.addAction("Clear list")
        clear.triggered.connect(lambda: self._settings().remove(key))

    def choose_results_root(self):
        """Settings > Choose Results Folder…: where new models and screenings are written."""
        current = results_root()
        chosen = QFileDialog.getExistingDirectory(
            self, "Folder for models and screening results",
            current if os.path.isdir(current) else os.path.dirname(current))
        if not chosen:
            return
        set_results_root(chosen)
        print(f"[PyPMNet] Results folder: {results_root()}")

    def show_results_root(self):
        """Settings > Show Results Folder: reveal it in the Finder / file manager."""
        root = results_root()
        try:
            os.makedirs(root, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Results folder", f"Cannot create {root}:\n{e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(root))

    def open_results_dialog(self):
        """File > Open Screening Results…: pick a vs_output.csv of a past screening."""
        root = results_root()
        start_dir = root if os.path.isdir(root) else (
            LEGACY_RESULT_DIR if os.path.isdir(LEGACY_RESULT_DIR) else os.path.expanduser("~"))
        csv_path, _ = QFileDialog.getOpenFileName(
            self, "Open a past screening (vs_output.csv)", start_dir,
            "Screening results (vs_output.csv);;CSV files (*.csv)")
        if csv_path:
            self.open_results(csv_path)

    def open_results(self, csv_path):
        """Reopen the screening whose results are in `csv_path`.

        The run's folder holds the model the screening used (the edited copy), and
        `screening.log` says with which weights and bump settings: both are read back so
        the pose on double click matches the numbers in the table. The prepared 3D
        library of the run is gone (it lived in a temporary folder); the window falls
        back to the source record of each molecule where that is a 3D file.
        """
        csv_path = os.path.abspath(csv_path)
        if not os.path.isfile(csv_path):
            QMessageBox.warning(self, "Open Screening Results", f"File not found:\n{csv_path}")
            self._remember_recent(self.RECENT_RESULTS_KEY, csv_path, forget=True)
            return
        folder = os.path.dirname(csv_path)
        models = sorted(f for f in os.listdir(folder) if f.lower().endswith(".json"))
        models = [m for m in models if m.endswith("_model.json")] or models
        model_path = os.path.join(folder, models[0]) if models else None
        weights, penalty = read_screening_log(os.path.join(folder, "screening.log"))
        try:
            viewer = ResultTableWindow(csv_path, model_path=model_path, parent=self,
                                       prepared_lib=None, weights=weights, bump_penalty=penalty)
        except Exception as e:
            QMessageBox.critical(self, "Open Screening Results", f"Could not open {csv_path}:\n{e}")
            return
        if model_path is None:
            viewer.setWindowTitle(viewer.windowTitle() + "  (no model found: double-click pose unavailable)")
        self._reopened_viewers = [v for v in getattr(self, "_reopened_viewers", []) if v.isVisible()]
        self._reopened_viewers.append(viewer)
        viewer.show()
        self._remember_recent(self.RECENT_RESULTS_KEY, csv_path)
        return viewer

    def show_about_dialog(self):
            """Show a simple About dialog."""
            QMessageBox.information(self, "About PMNet Plugin", "PMNet Virtual Screening Plugin\nVersion 1.0")

    def show_dependency_installer(self):
        """Re-open the dependency installer (e.g. to add the optional Numba)."""
        from . import dependencies
        dependencies.open_installer(parent=self)
    
    @property
    def model_edited(self) -> bool:
        """
        True while any feature has a manually edited position or radius.

        Derived from the override dicts rather than stored as a flag: a flag that
        was cleared after each screening while the overrides stayed in place made
        an unchanged re-run silently screen the original, unedited model (F1-2).
        """
        return self._edited_feature_count() > 0

    def _edited_feature_count(self) -> int:
        """How many features have an edited position and/or radius."""
        positions = getattr(self, "hotspot_position_overrides", None) or {}
        radii = getattr(self, "hotspot_radius_overrides", None) or {}
        return len(set(positions) | set(radii))

    def _refresh_reset_button(self):
        """
        Keep the reset button's label and enabled state in sync with the edits.

        The count makes the button self-explanatory ("Reset coordinates (3)") and
        it stays disabled while there is nothing to undo, so it can no longer be
        mistaken for a control over the selection.
        """
        button = getattr(self, "reset_coords_button", None)
        if button is None:
            return
        n = self._edited_feature_count()
        button.setEnabled(n > 0)
        button.setText(
            self.RESET_COORDS_LABEL if n == 0 else f"{self.RESET_COORDS_LABEL} ({n})"
        )

    def _selection_is_default(self) -> bool:
        """True while the checked features are exactly the default selection."""
        default = getattr(self, "_default_selection", None)
        checkboxes = getattr(self, "_label_to_checkbox", None)
        if default is None or not checkboxes:
            return True
        current = {key for key, cb in checkboxes.items() if cb.isChecked()}
        return current == set(default)

    def _refresh_reset_selection_button(self):
        """Enable 'Reset selection' only while the selection differs from the default."""
        button = getattr(self, "reset_selection_button", None)
        if button is None:
            return
        button.setEnabled(not self._selection_is_default())

    def reset_selection(self):
        """
        Bring every checkbox back to the default selection of the loaded model.

        Each checkbox change goes through toggle_group_visibility, so PyMOL and the
        aggregates (Select All, cluster bar, residue rows) follow as for a click.
        No confirmation: the button is disabled when it would change nothing, and
        a selection is quick to redo. Position and radius edits are left alone.
        """
        default = getattr(self, "_default_selection", None)
        if default is None:
            return
        for key, cb in getattr(self, "_label_to_checkbox", {}).items():
            cb.setChecked(key in default)
        self._refresh_aggregates()

    def reset_all_features(self):
        """
        Restore the original position and radius of every edited feature.

        Confirmed first: the edits are manual work and there is no undo. The
        selected/deselected state is deliberately left alone — 'Select All' owns it.
        """
        n = self._edited_feature_count()
        if not n:
            return
        answer = QMessageBox.question(
            self, "Reset coordinates",
            f"Discard the manual edits on {n} feature(s)?\n\n"
            "Their position (X/Y/Z) and radius go back to the values computed by "
            "the model. Which features are selected does not change.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        for reset in list(getattr(self, "_feature_resetters", [])):
            try:
                reset()
            except Exception:
                pass
        self._refresh_reset_button()

    def toggle_all_checkboxes(self, state: int):
        """
        Toggle all feature checkboxes at once.

        Parameters
        ----------
        state : int
            Qt state from the 'Select All' checkbox; checked => select all.
        """
        check = (state == Qt.Checked)
        for cb in self.vs_checkboxes:
            cb.setChecked(check)

    def showEvent(self, event):
        """
        Re-read PyMOL's molecules every time the window is shown.

        The window is a singleton kept alive between openings (see plugin.py), so
        without this the modeling panel would still list the objects that existed
        when it was first built.

        The first show also sizes the window to the screen (ScreenFitMixin).
        """
        super().showEvent(event)
        self.model_panel.refresh()
        if getattr(self, "_label_to_checkbox", None):
            self._start_pymol_sync()

    def hideEvent(self, event):
        # The PyMOL -> plugin checkbox sync has nothing to show while hidden.
        self._stop_pymol_sync()
        super().hideEvent(event)

    def closeEvent(self, event):
        self._stop_pymol_sync()
        # Drop the box-center preview objects; a running modeling job is unaffected.
        self.model_panel.on_window_closed()
        # Closing the plugin with a results window still open used to strand its
        # prepared library on disk for good.
        PreparedLibrary.release_all()
        super().closeEvent(event)

    def on_model_done(self, receptor_path, ligand_path, receptor_name, ligand_name, pdb_name):
        """
        Finalize state after a model is loaded or generated and bring the window to front.
        """
        self.receptor_path = receptor_path
        self.ligand_path = ligand_path
        self.receptor_name = receptor_name
        self.ligand_name = ligand_name
        self.pdb_name = pdb_name

        # The panel's inputs are frozen for good by now (load_vs_objects locked
        # them), so the status names the model they describe.
        self.model_panel.set_status(f"Model ready: {pdb_name} · {ligand_name}.", "#2E8B57")
        # Both ways in (generated, opened) leave the JSON path in `self.model`.
        model_path = getattr(self, "model", None)
        if isinstance(model_path, str) and model_path.lower().endswith(".json"):
            self._remember_recent(self.RECENT_PROJECTS_KEY, model_path)

        # Bring window to foreground (useful when dialogs were open)
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _object_names_for_node(self, pdb_name: str, ligand_name: str, node) -> tuple[str, str]:
        """Return the PyMOL object names for this node."""
        hotspot = f"{pdb_name}_{ligand_name}_hotspot{node.index}"
        point   = f"{pdb_name}_{ligand_name}_point{node.index}"
        return hotspot, point

    @undo_paused
    def _move_object_abs(self, obj_name: str, x: float, y: float, z: float):
        """Move a pseudoatom object to the absolute position (x,y,z)."""
        try:
            # if it is a single pseudoatom, this works
            cur = cmd.get_atom_coords(f"({obj_name})")
            dx, dy, dz = (x - cur[0], y - cur[1], z - cur[2])
            cmd.translate([dx, dy, dz], f"({obj_name})", camera=0)
        except Exception:
            # fallback: absolute set of the coordinates (requires rebuild)
            cmd.alter_state(1, f"({obj_name})", f"x={x}; y={y}; z={z}")
            cmd.rebuild()

    @undo_paused
    def _set_object_radius(self, obj_name: str, radius: float):
        """Update the visual radius of the pharmacophore point sphere.

        visualize_single renders the radius with `sphere_scale` on the `point`
        object (utils/visualize.py): here we update the SAME parameter on the SAME
        object, so you "scale what you see" and it stays consistent with generation.
        """
        cmd.set("sphere_scale", float(radius), f"({obj_name})")
        cmd.show("spheres", f"({obj_name})")
        cmd.rebuild()

    def _on_xyz_changed(self, node, x_spin, y_spin, z_spin, pdb_name, ligand_name):
        # The X/Y/Z spinboxes edit the PHARMACOPHORE POINT (node.center) — the
        # coordinate that actually drives scoring — so the user moves what they
        # see. The protein-side hotspot anchor is left in place.
        x, y, z = x_spin.value(), y_spin.value(), z_spin.value()
        node.center = (x, y, z)
        hotspot, point = self._object_names_for_node(pdb_name, ligand_name, node)
        try:
            self._move_object_abs(point, x, y, z)
        except Exception:
            pass
        if hasattr(node, "index"):
            # keyed by node.index; applied to node.center by build_edited_model_state
            self.hotspot_position_overrides[int(node.index)] = (x, y, z)
        self._refresh_reset_button()

    def _on_radius_changed(self, node, r_spin, pdb_name, ligand_name):
        # The Radius spinbox controls the pharmacophore point's spatial extent,
        # i.e. the sphere drawn on the `point` object (sphere_scale). Update that
        # object so the visible tolerance sphere matches the edited value.
        r = float(r_spin.value())
        try:
            node.radius = r
        except Exception:
            pass
        hotspot, point = self._object_names_for_node(pdb_name, ligand_name, node)
        try:
            self._set_object_radius(point, r)
        except Exception:
            pass
        if hasattr(node, "index"):
            self.hotspot_radius_overrides[int(node.index)] = r
        self._refresh_reset_button()

    def make_pair(text: str, min_val=-999.99, max_val=999.99, step=0.1, decimals=2, fixed_width=80):
        w = QWidget()
        w.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)   # <- stays compact
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)

        lbl = QLabel(f"{text}:")
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(min_val, max_val)
        spin.setSingleStep(step)
        if fixed_width:
            spin.setFixedWidth(fixed_width)

        lbl.setBuddy(spin)  # accessibility + focus with Alt+<key> if you add mnemonics later

        h.addWidget(lbl)
        h.addWidget(spin)

        # expose the spinbox if you need to read/write values later
        w.spin = spin
        return w

    def load_vs_objects(self, model: PharmacophoreModel, pdb_name: str, ligand_name: str):
        """
        Build the feature list in the scrollable panel, one block per residue.

        Every feature is tied to the residue that put it there (residues.py), and
        the list shows one RESIDUE row per residue — disclosure arrow, a tri-state
        checkbox with the residue name, a grey count — with the residue's features
        folded underneath, each on its own row: numeric id (`#<node.index>`, the
        same number as the PyMOL object suffix), the interaction in words, the
        ligand caption, and behind its own arrow the X/Y/Z + Radius editor.

        Which features start selected is features.default_selection's call: with a
        reference ligand, the best feature of each residue by the decided hierarchy;
        without one, all of them. One checkbox means both "shown in PyMOL" and "in
        the screened model" (decision 1 of 28 Oct 2026), so a feature left
        unselected is also left out of the screening until it is ticked.

        Effects:
        - Moves the PyMOL objects when you change X/Y/Z or Radius.
        - Updates 'node.center' and 'node.radius' in the model.
        - Records the edits in 'self.hotspot_position_overrides' / '_radius_overrides'.
        - Populates 'self.label_to_objects' used by 'toggle_group_visibility'.

        Every per-feature map is keyed by ``int(node.index)`` — the key the model,
        the PyMOL object names (`…_point<index>`) and the edit overrides already
        share — and each checkbox carries that index as its "node_index" property.
        The row title is display text only: nothing parses it back.
        """
        # Save current references
        self.current_model = model
        self.pdb_name = pdb_name
        self.ligand_name = ligand_name
        # The prefix of this model's PyMOL objects, fixed here: `on_model_done`
        # later overwrites `pdb_name` with the model name on the Open Model File
        # path ("1eve_E20"), which would make a rebuilt prefix "1eve_E20_E20_".
        self._scene_prefix = f"{pdb_name}_{ligand_name}_"

        # Clear the scroll layout
        for i in reversed(range(self.scroll_layout.count())):
            w = self.scroll_layout.itemAt(i).widget()
            if w:
                w.setParent(None)

        # State structures
        self.vs_checkboxes = []
        self.label_to_objects = {}          # node index -> [hotspot, point, interaction, NCI group]
        # node index -> "probe" objects for the on/off state (only those with atoms:
        # hotspot and point). The 'interaction' object is a DISTANCE without atoms:
        # it is not detectable from selections, so it must be excluded from the test.
        self._label_to_probe = {}
        self._label_to_groups = {}          # node index -> groups above its objects
        self._label_to_checkbox = {}        # node index -> QCheckBox (sync with PyMOL)
        # ligand status -> list of QCheckBox (used by the "cluster" toggles).
        # Recreated on every load: reset here and filled in the loop over nodes.
        self._status_to_checkboxes = {"match": [], "mismatch": [], "unoccupied": []}
        # pharmacophore type -> list of QCheckBox (the "Select by interaction type" panel).
        self._type_to_checkboxes = {}
        self.label_to_node = {}             # node index -> node
        self.hotspot_position_overrides = {}  # index(int) -> (x,y,z)
        self.hotspot_radius_overrides = {} # index(int) -> radius
        self._feature_resetters = []        # callables: reset a feature to its original values
        # One entry per residue block: {"checkbox", "summary", "keys", "content", "arrow"}
        self._residue_rows = []

        # ---- Residues and the default selection (pure logic, see residues.py / features.py)
        try:
            refs = residues.annotate_residues(model)
        except Exception as e:  # a model with no readable receptor block: flat list
            print(f"[PyPMNet] Residue attribution skipped: {e}")
            refs = {}
        self._residue_refs = refs
        node_by_index = {int(n.index): n for n in model.nodes}
        groups = residues.group_by_residue(refs)
        unassigned = [k for k in sorted(node_by_index) if k not in refs]
        show_chain = residues.needs_chain(refs.values())
        selected = features.default_selection(model.nodes, refs)
        self._default_selection = set(selected)

        blocks = [(refs[members[0]].label(show_chain), members) for members in groups.values()]
        if unassigned:
            blocks.append(("Other features", unassigned))

        header_rows = []
        for title, members in blocks:
            ordered = features.order_nodes([node_by_index[k] for k in members])
            block, header = self._build_residue_block(title, ordered, selected, pdb_name, ligand_name)
            self.scroll_layout.addWidget(block)
            header_rows.append(header)

        # Final elastic space so the rows are not squeezed
        self.scroll_layout.addStretch(1)

        # Build the "cluster" toggles (matching ligand / different group / outside)
        # based on the labels actually present in the model, and the type panel.
        self._build_type_bar()
        self._build_cluster_bar()
        self._refresh_residue_checkboxes()
        self._refresh_select_all()
        # Fresh model -> the selection IS the default: the button starts disabled.
        self._refresh_reset_selection_button()

        # Fresh model -> no edits yet.
        self._refresh_reset_button()

        # Features are on screen: the modeling section turns read-only for good, so
        # its inputs cannot end up describing something other than these features.
        # Locked before the height fitting below, which may fold the section away.
        self.model_panel.lock()

        # Show ~10 residue rows at once, growing the window only as far as the
        # screen allows (folding the modeling section if that is what it takes).
        self._fit_feature_rows(header_rows)
        self._fit_window_height()

        # The scene follows the default selection: the objects of the features that
        # start unselected are disabled in PyMOL (those that exist; a list built
        # before its session is loaded is harmless, see on_load_clicked).
        self._apply_selection_to_pymol()
        # The site view follows the window's radius, whatever the session carried.
        self._apply_site_view()
        # The reference ligand as dark-grey lines and hydrogens per "Show hydrogens",
        # also on sessions saved before 2 Dec 2026; the button follows the ligand.
        self._apply_ligand_style()
        self._refresh_ligand_button()

        # Start (or restart) the PyMOL -> plugin checkbox synchronization.
        self._start_pymol_sync()

    # ------------------------------------------------------------------
    # Residue blocks
    # ------------------------------------------------------------------
    def _build_residue_block(self, title, nodes, selected, pdb_name, ligand_name):
        """One residue: a header row and, folded under it, the rows of its features.

        Returns (block widget, header widget). The header's checkbox is tri-state
        and summarises the features; clicking it switches them all.
        """
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        arrow = QToolButton()
        arrow.setCheckable(True)
        arrow.setChecked(False)
        arrow.setArrowType(Qt.RightArrow)
        arrow.setToolButtonStyle(Qt.ToolButtonIconOnly)
        arrow.setAutoRaise(True)
        arrow.setFixedSize(20, 20)
        arrow.setToolTip("Show the features of this residue")

        checkbox = QCheckBox(title)
        checkbox.setTristate(True)
        # No stylesheet here: on macOS any stylesheet on a QCheckBox drops the
        # native indicator, and the residue rows must look like the feature rows.
        checkbox.setProperty("residue_row", True)

        summary = QLabel("")
        summary.setStyleSheet("color: #8A8A8A; font-size: 10px;")

        header_layout.addWidget(arrow, 0)
        header_layout.addWidget(checkbox, 0)
        header_layout.addWidget(summary, 0)
        header_layout.addStretch(1)

        # Feature rows, indented under the residue.
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(26, 2, 0, 4)
        content_layout.setSpacing(4)
        keys = []
        for node in nodes:
            key = int(node.index)
            row = self._build_feature_row(node, pdb_name, ligand_name, key in selected)
            content_layout.addWidget(row)
            keys.append(key)
        content.setVisible(False)

        def on_toggle(opened: bool, btn=arrow, panel=content):
            btn.setArrowType(Qt.DownArrow if opened else Qt.RightArrow)
            panel.setVisible(opened)
            self._relayout()

        arrow.toggled.connect(on_toggle)

        entry = {"checkbox": checkbox, "summary": summary, "keys": keys,
                 "content": content, "arrow": arrow, "title": title}
        # 'clicked' = user interaction only: programmatic tri-state updates must
        # not re-enter here.
        checkbox.clicked.connect(partial(self._toggle_residue, entry))
        self._residue_rows.append(entry)

        block = QWidget()
        block_layout = QVBoxLayout(block)
        block_layout.setContentsMargins(0, 0, 0, 0)
        block_layout.setSpacing(2)
        block_layout.addWidget(header)
        block_layout.addWidget(content)
        return block, header

    def _toggle_residue(self, entry, _checked=False):
        """Switch every feature of a residue: all on unless they already all are."""
        cbs = [self._label_to_checkbox[k] for k in entry["keys"] if k in self._label_to_checkbox]
        if not cbs:
            return
        target = not all(cb.isChecked() for cb in cbs)
        for cb in cbs:
            if cb.isChecked() != target:
                cb.setChecked(target)  # -> toggle_group_visibility -> PyMOL
        self._refresh_aggregates()

    def _refresh_residue_checkboxes(self):
        """Tri-state and count of every residue row, from its features' checkboxes."""
        for entry in getattr(self, "_residue_rows", []):
            cbs = [self._label_to_checkbox[k] for k in entry["keys"] if k in self._label_to_checkbox]
            n_on = sum(1 for cb in cbs if cb.isChecked())
            n = len(cbs)
            if n_on == 0:
                state = Qt.Unchecked
            elif n_on == n:
                state = Qt.Checked
            else:
                state = Qt.PartiallyChecked
            ccb = entry["checkbox"]
            if ccb.checkState() != state:
                ccb.blockSignals(True)
                ccb.setCheckState(state)
                ccb.blockSignals(False)
            entry["summary"].setText(f"{n} feature{'s' if n != 1 else ''} · {n_on} active")

    def _refresh_aggregates(self):
        """Select All, the cluster toggles, the residue rows and 'Reset selection',
        after the leaves changed."""
        self._refresh_select_all()
        self._refresh_type_checkboxes()
        self._refresh_cluster_checkboxes()
        self._refresh_residue_checkboxes()
        self._refresh_reset_selection_button()

    def _apply_selection_to_pymol(self):
        """Disable in PyMOL the objects of every feature whose checkbox is off.

        Only objects that exist are touched, so this is safe before the session is
        loaded; the PyMOL -> plugin sync never re-enables them, it only reads.
        """
        try:
            existing = set(cmd.get_names("objects")) | set(cmd.get_names("group_objects"))
        except Exception:
            return
        for key, cb in self._label_to_checkbox.items():
            if cb.isChecked():
                continue
            for obj in self.label_to_objects.get(key, []):
                if obj in existing:
                    try:
                        cmd.disable(obj)
                    except Exception as e:
                        print(f"[PyPMNet] Error disabling '{obj}': {e}")

    # ------------------------------------------------------------------
    # One feature row
    # ------------------------------------------------------------------
    def _build_feature_row(self, node, pdb_name, ligand_name, checked: bool):
        """The row of one feature: swatch, checkbox, ligand caption, folded editor.

        Registers the node in every per-feature map (keyed by its index) and sets
        the checkbox BEFORE connecting it, so building the list never talks to
        PyMOL; `_apply_selection_to_pymol` does that once at the end.
        """
        key = int(node.index)
        hotspot = f"{pdb_name}_{ligand_name}_hotspot{node.index}"
        point = f"{pdb_name}_{ligand_name}_point{node.index}"
        interaction = f"{pdb_name}_{ligand_name}_interaction{node.index}"
        # PyMOL group that gathers hotspot+point+interaction of the feature
        # (created by visualize_single as '{prefix}NCI{index}').
        nci_group = f"{pdb_name}_{ligand_name}_NCI{node.index}"
        # Include the NCI group: this way (de)selecting from the plugin also
        # (dis)ables the group, not just the leaves, and the state stays
        # consistent in PyMOL's object panel.
        self.label_to_objects[key] = [hotspot, point, interaction, nci_group]
        self._label_to_probe[key] = [hotspot, point]
        # The groups above the feature's objects, innermost first, as
        # utils/visualize.py nests them: the PyMOL -> plugin sync reads their
        # enabled flags by name instead of evaluating a selection per group.
        self._label_to_groups[key] = [
            nci_group,
            f"{pdb_name}_{ligand_name}_{node.interaction_type}",
            f"{pdb_name}_{ligand_name}_Model",
        ]
        self.label_to_node[key] = node

        def make_pair(caption: str, min_val=-999.99, max_val=999.99, step=0.1, decimals=3, fixed_width=88):
            """Compact mini widget (Label + QDoubleSpinBox)."""
            w = QWidget()
            w.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(f"{caption}:")
            spin = QDoubleSpinBox()
            spin.setDecimals(decimals)
            spin.setRange(min_val, max_val)
            spin.setSingleStep(step)
            spin.setMaximumWidth(fixed_width)
            h.addWidget(lbl)
            h.addWidget(spin)
            w.spin = spin
            return w

        # ---------- Header (arrow + swatch + checkbox)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        # Colored swatch: same color used in the PyMOL visualization for this
        # feature, so the user links the list entry to the dot shown in the scene.
        swatch = QLabel()
        swatch.setFixedSize(12, 12)
        color_name = self._feature_color_name(node)
        qcol = self._pymol_color_to_qcolor(color_name)
        swatch.setStyleSheet(
            f"background-color: {qcol.name()}; "
            "border: 1px solid #202020; border-radius: 2px;"
        )
        swatch.setToolTip(f"Visualization color: {color_name}")

        # "#<index>  <interaction in words>": the number is node.index as is, the
        # same one PyMOL shows on the sphere and uses in the object names.
        label = f"#{node.index}  {features.interaction_label(node)}"
        # NOTE(plugin, 2 Dec 2026): a feature added because the reference ligand makes
        # this interaction in the crystal although the network scored it below its
        # threshold (module.OBSERVED_RESCUE) says so, with the residue and the distance.
        if getattr(node, "origin", None) == "observed":
            label += "  (observed)"
        checkbox = QCheckBox(label)
        if getattr(node, "origin", None) == "observed":
            checkbox.setToolTip(
                "<b>Observed in the crystal</b><br>"
                f"{getattr(node, 'origin_note', '') or ''}<br><br>"
                "The reference ligand makes this interaction, but the network scored the "
                "site below its threshold, so PharmacoNet alone would not show it. "
                "Added on top of the network's features; untick it to leave it out."
            )
        checkbox.setChecked(bool(checked))
        checkbox.setProperty("node_index", key)
        checkbox.stateChanged.connect(partial(self.toggle_group_visibility, key))
        self._label_to_checkbox[key] = checkbox
        self._type_to_checkboxes.setdefault(features.pharmacophore_type(node), []).append(checkbox)

        # Disclosure arrow. Small and flat: in a list of 15+ rows a full
        # button frame on every line is visual noise.
        expand_btn = QToolButton()
        expand_btn.setCheckable(True)
        expand_btn.setChecked(False)
        expand_btn.setArrowType(Qt.RightArrow)
        expand_btn.setToolButtonStyle(Qt.ToolButtonIconOnly)
        expand_btn.setAutoRaise(True)
        expand_btn.setFixedSize(20, 20)
        expand_btn.setToolTip("Show position (X/Y/Z) and radius")

        # ---------- Content (XYZ + Radius)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(26, 4, 0, 8)
        content_layout.setSpacing(6)

        xyz_row = QWidget()
        xyz_layout = QHBoxLayout(xyz_row)
        xyz_layout.setContentsMargins(0, 0, 0, 0)
        xyz_layout.setSpacing(8)
        x_pair = make_pair("X")
        y_pair = make_pair("Y")
        z_pair = make_pair("Z")

        # Initial values: the PHARMACOPHORE POINT (node.center), the coordinate
        # the scoring actually uses and the one the spinboxes move.
        try:
            x_init, y_init, z_init = node.center
        except Exception:
            x_init = y_init = z_init = 0.0

        # Limit the move to ±8 A from the original position: editing refines a
        # feature, it does not carry it out of the pocket.
        POS_DELTA = 8.0
        x_pair.spin.setRange(x_init - POS_DELTA, x_init + POS_DELTA)
        y_pair.spin.setRange(y_init - POS_DELTA, y_init + POS_DELTA)
        z_pair.spin.setRange(z_init - POS_DELTA, z_init + POS_DELTA)
        x_pair.spin.setValue(float(x_init))
        y_pair.spin.setValue(float(y_init))
        z_pair.spin.setValue(float(z_init))

        xyz_layout.addWidget(x_pair)
        xyz_layout.addWidget(y_pair)
        xyz_layout.addWidget(z_pair)
        xyz_layout.addStretch(1)
        content_layout.addWidget(xyz_row)

        # Radius. Safety limits: min 0.3 A (a radius ~0 zeroes out the scoring,
        # because it is the divisor distance_std=sqrt(r1^2+r2^2)) and a reasonable
        # max (typical radii ~1-1.5 A), without ever clipping the node's own value.
        try:
            r0 = float(getattr(node, "radius", 1.0))
        except Exception:
            r0 = 1.0
        r_pair = make_pair("Radius", min_val=0.3, max_val=max(5.0, r0 * 2.0),
                           step=0.1, decimals=3)
        r_pair.spin.setValue(r0)

        # Reset button: restores this feature to its original values.
        def reset_feature(_=False, node=node, point=point,
                          xs=x_pair.spin, ys=y_pair.spin, zs=z_pair.spin, rs=r_pair.spin,
                          x0=x_init, y0=y_init, z0=z_init, r0=r0):
            for sp, val in ((xs, x0), (ys, y0), (zs, z0), (rs, r0)):
                sp.blockSignals(True)
                sp.setValue(float(val))
                sp.blockSignals(False)
            try:
                node.center = (x0, y0, z0)
                node.radius = r0
            except Exception:
                pass
            try:
                self._move_object_abs(point, x0, y0, z0)
                self._set_object_radius(point, r0)
            except Exception:
                pass
            self.hotspot_position_overrides.pop(int(node.index), None)
            self.hotspot_radius_overrides.pop(int(node.index), None)
            self._refresh_reset_button()

        reset_btn = QPushButton("Reset")
        reset_btn.setMaximumWidth(80)
        reset_btn.setToolTip("Restore this feature's original position and radius.")
        reset_btn.clicked.connect(reset_feature)
        self._feature_resetters.append(reset_feature)

        radius_row = QWidget()
        radius_row_layout = QHBoxLayout(radius_row)
        radius_row_layout.setContentsMargins(0, 0, 0, 0)
        radius_row_layout.addWidget(r_pair)
        radius_row_layout.addStretch(1)
        radius_row_layout.addWidget(reset_btn)
        content_layout.addWidget(radius_row)
        content.setVisible(False)

        def on_toggle(opened: bool, btn=expand_btn, panel=content):
            btn.setArrowType(Qt.DownArrow if opened else Qt.RightArrow)
            panel.setVisible(opened)

        expand_btn.toggled.connect(on_toggle)

        for spin in (x_pair.spin, y_pair.spin, z_pair.spin):
            spin.valueChanged.connect(
                partial(self._on_xyz_changed, node, x_pair.spin, y_pair.spin, z_pair.spin, pdb_name, ligand_name)
            )
        r_pair.spin.valueChanged.connect(
            partial(self._on_radius_changed, node, r_pair.spin, pdb_name, ligand_name)
        )

        # ---------- Caption: ligand status (only for reference-ligand runs)
        # node.ligand_status is None when the model was built without a reference
        # ligand -> no caption. Otherwise one of match / mismatch / unoccupied.
        status = getattr(node, "ligand_status", None)
        lig_caption = None
        if status in ("match", "mismatch", "unoccupied"):
            # Group the checkbox by label: the "cluster" toggles act on every
            # feature with the same status.
            self._status_to_checkboxes[status].append(checkbox)
            dist = getattr(node, "ligand_distance", None)
            if status == "match":
                text, color = "matching ligand", "#2E8B57"     # green
            elif status == "mismatch":
                text, color = "different group", "#C25E00"      # amber
            else:  # unoccupied
                text, color = "outside", "#8A8A8A"             # gray
            # Same wording as the cluster toggle for this label, plus the
            # measurement for THIS feature.
            tip = self._LIGAND_STATUS_MEANING[status]
            if dist is not None:
                tip += f"<br><br><i>Nearest ligand heavy atom: {dist:.1f} Å</i>"
            angle = getattr(node, "ligand_ring_angle", None)
            if angle is not None:
                # Aromatic nodes only: plane-to-plane angle with the nearest
                # ligand ring (0° parallel, 90° perpendicular).
                tip += f"<br><i>Ring planes: {angle:.0f}° apart</i>"
            lig_caption = QLabel(text)
            # Indent = arrow (20) + spacing (8) + swatch (12) + spacing (8),
            # so the caption starts under the checkbox.
            lig_caption.setStyleSheet(
                f"color: {color}; font-style: italic; font-size: 10px; padding-left: 48px;"
            )
            lig_caption.setToolTip(tip)

        header_layout.addWidget(expand_btn, 0)
        header_layout.addWidget(swatch, 0)
        header_layout.addWidget(checkbox, 1)
        header_layout.addStretch(1)

        row = QWidget()
        row_layout = QVBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)
        row_layout.addWidget(header)
        if lig_caption is not None:
            row_layout.addWidget(lig_caption)
        row_layout.addWidget(content)

        # Track the checkbox for "Select All" and for the skip indices.
        self.vs_checkboxes.append(checkbox)
        return row

    # ------------------------------------------------------------------
    # Feature color (for the swatch in the list)
    # ------------------------------------------------------------------
    def _feature_color_name(self, node):
        """
        PyMOL color name used in the visualization for this feature.

        Uses the color of the pharmacophore POINT (PHARMACOPHORE_COLOR_DICT, the
        colored sphere the user sees in the scene); if the type is not known it
        falls back to the interaction color, and finally to 'gray'.
        """
        name = PHARMACOPHORE_COLOR_DICT.get(getattr(node, "type", None))
        if name is None:
            name = INTERACTION_COLOR_DICT.get(getattr(node, "interaction_type", None))
        return name or "gray"

    def _pymol_color_to_qcolor(self, color_name):
        """Convert a PyMOL color name (e.g. 'orange') into a QColor for the swatch."""
        try:
            rgb = cmd.get_color_tuple(color_name)
            if rgb and rgb != -1:
                return QColor(int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))
        except Exception:
            pass
        return QColor(150, 150, 150)

    # ------------------------------------------------------------------
    # Sincronizzazione PyMOL -> plugin
    # ------------------------------------------------------------------
    def _start_pymol_sync(self):
        """
        Start (or restart) the timer that reads which objects are enabled in PyMOL
        and aligns the plugin checkboxes, so that a feature (or a group) switched
        off in PyMOL's object panel unticks itself here.

        PyMOL emits no Qt events, so this polls. A tick is two `cmd.get_names` calls
        and set lookups (see `_sync_checkboxes_from_pymol`), it runs only while the
        window is on screen (`hideEvent` stops it, `showEvent` restarts it) and it
        touches nothing when PyMOL reports the same names as last time.

        Until 12 Nov 2026 a tick evaluated one selection per DISABLED GROUP
        (`get_names(..., selection="(group)")`), each creating and deleting a
        temporary selection: PyMOL 3.1 re-resolves group membership of every object
        for each, so the cost grew faster than the scene (3 ms at 158 objects,
        850 ms at 1900), the 500 ms timer refired back to back and the GUI thread
        never came free after a screening on a large model (1iep, 37 features).
        """
        if getattr(self, "_pymol_sync_timer", None) is None:
            self._pymol_sync_timer = QTimer(self)
            self._pymol_sync_timer.setInterval(self.PYMOL_SYNC_INTERVAL_MS)
            self._pymol_sync_timer.timeout.connect(self._sync_checkboxes_from_pymol)
        self._pymol_sync_snapshot = None
        self._pymol_sync_timer.start()

    def _stop_pymol_sync(self):
        """Nothing to watch while the window is off screen."""
        timer = getattr(self, "_pymol_sync_timer", None)
        if timer is not None:
            timer.stop()

    @staticmethod
    def _read_pymol_names():
        """(all object names, enabled object names) as PyMOL reports them now.

        Both are plain list walks in PyMOL (no selection is evaluated); `objects`
        includes the groups, whose own enabled flag is what hides their children.
        """
        names = list(cmd.get_names("objects"))
        enabled = set(cmd.get_names("objects", enabled_only=1))
        return names, enabled

    def _feature_is_visible(self, key, existing, enabled):
        """Whether feature `key` shows in the scene, from the names PyMOL reports.

        An object shows when its own flag is on AND every group above it is on:
        disabling a group keeps the children's flags but hides them. The groups
        above a feature's objects are known by name (utils/visualize.py builds
        `<prefix>Model` > `<prefix><interaction type>` > `<prefix>NCI<index>`, kept
        in `_label_to_groups`), so no selection has to be evaluated. A group that
        is not in the session (a scene arranged by hand) does not hide anything.

        Returns None when none of the feature's probe objects exists: then PyMOL
        says nothing about the feature and the checkbox is left alone.
        """
        probe = [o for o in self._label_to_probe.get(key, []) if o in existing]
        if not probe:
            return None
        for group in getattr(self, "_label_to_groups", {}).get(key, []):
            if group in existing and group not in enabled:
                return False
        return any(o in enabled for o in probe)

    def _sync_checkboxes_from_pymol(self):
        """
        One timer tick: reads the enabled objects in PyMOL and reflects the
        state onto the checkboxes, WITHOUT re-emitting enable/disable commands
        (the signals are blocked during the update to avoid feedback loops).
        """
        label_to_cb = getattr(self, "_label_to_checkbox", None)
        if not label_to_cb or not self.isVisible() or self.isMinimized():
            return
        try:
            names, enabled = self._read_pymol_names()
        except Exception:
            # PyMOL not available / session closed: nothing to synchronize.
            return
        snapshot = (tuple(names), frozenset(enabled))
        if snapshot == getattr(self, "_pymol_sync_snapshot", None):
            return   # nothing changed in PyMOL since the last tick
        self._pymol_sync_snapshot = snapshot
        existing = set(names)
        self._refresh_ligand_button(existing, enabled)

        changed = False
        for key, cb in label_to_cb.items():
            # Probe only hotspot/point (objects with atoms): the 'interaction'
            # object is a distance without atoms and is not detectable.
            is_on = self._feature_is_visible(key, existing, enabled)
            if is_on is None or cb.isChecked() == is_on:
                continue
            cb.blockSignals(True)
            cb.setChecked(is_on)
            cb.blockSignals(False)
            changed = True

        # Align "Select All", the "cluster" toggles and the residue rows after
        # synchronizing the individual features: here the checkbox signals are
        # blocked, so the aggregates must be updated by hand.
        if changed:
            self._refresh_aggregates()

    def _refresh_select_all(self):
        """
        Reflects the aggregate state onto the "Select All" toggle checkbox:
        checked only if ALL features are checked, otherwise unchecked.

        Updates with signals blocked so as not to restart
        'toggle_all_checkboxes' (which would otherwise force all features).
        """
        cbs = getattr(self, "vs_checkboxes", [])
        if not cbs:
            return
        all_checked = all(cb.isChecked() for cb in cbs)
        if self.select_all_checkbox.isChecked() != all_checked:
            self.select_all_checkbox.blockSignals(True)
            self.select_all_checkbox.setChecked(all_checked)
            self.select_all_checkbox.blockSignals(False)

    # ------------------------------------------------------------------
    # Toggle "cluster" per etichetta ligand-based
    # ------------------------------------------------------------------
    # (internal status, displayed text, color) — same vocabulary/colors
    # used for the caption under each feature in load_vs_objects.
    _CLUSTER_META = (
        ("match", "Matching ligand", "#2E8B57"),      # green
        ("mismatch", "Different group", "#C25E00"),   # amber
        ("unoccupied", "Outside", "#8A8A8A"),         # gray
    )

    # What each ligand-based label MEANS, in chemistry rather than in geometry: the
    # single source used both by the cluster toggles and by the caption under each
    # feature, so the two can no longer drift apart. Written as rich text (the <br>
    # also makes Qt wrap the tooltip instead of drawing one very long line).
    _LIGAND_STATUS_MEANING = {
        "match": (
            "The reference ligand makes this interaction: a group of the complementary type "
            "(a donor against an acceptor hotspot, a carbon in a hydrophobic one) sits at the "
            "predicted position."
            "<br>Interactions a new ligand should keep."
        ),
        "mismatch": (
            "The ligand reaches this position, but with a group of a different type — an "
            "apolar carbon where the pocket offers a hydrogen-bond partner: the space is "
            "filled, the interaction is not formed."
            "<br>A complementary substituent here could pick it up."
        ),
        "unoccupied": (
            "No ligand atom reaches this position: the pocket offers the interaction, the "
            "reference ligand does not use it."
            "<br>An empty sub-pocket to grow into — or drop it to screen for analogues of "
            "the reference ligand."
        ),
    }

    # ------------------------------------------------------------------
    # "Select by interaction type" panel (2 Dec 2026)
    # ------------------------------------------------------------------
    TYPE_BAR_COLUMNS = 4

    def _build_type_bar(self):
        """(Re)build the type panel: one swatch + tri-state box per pharmacophore type
        present in the model, in features.PHARMACOPHORE_TYPES order, 4 per row."""
        layout = self.type_bar_layout
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.setParent(None)
        self._type_checkbox = {}
        kinds = sorted((k for k, cbs in self._type_to_checkboxes.items() if cbs),
                       key=lambda k: (features.type_order(k), k))
        for i, kind in enumerate(kinds):
            cbs = self._type_to_checkboxes[kind]
            label = features.type_label(kind)
            cell = QWidget()
            cell_layout = QHBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(4)
            swatch = QLabel()
            swatch.setFixedSize(10, 10)
            color_name = PHARMACOPHORE_COLOR_DICT.get(kind, "gray")
            swatch.setStyleSheet(
                f"background-color: {self._pymol_color_to_qcolor(color_name).name()}; "
                "border: 1px solid #202020; border-radius: 2px;"
            )
            tcb = QCheckBox(f"{label} ({len(cbs)})")
            tcb.setTristate(True)  # can show the "partial" state
            tcb.setStyleSheet("font-size: 11px;")
            kinds_here = []
            for cb in cbs:
                node = self.label_to_node.get(self.checkbox_node_index(cb))
                text = features.interaction_label(node) if node is not None else ""
                if text and text not in kinds_here:
                    kinds_here.append(text)
            tcb.setToolTip(
                f"<b>{label}</b>: {len(cbs)} feature(s) ({', '.join(kinds_here)}).<br><br>"
                "Click to select them all; click again to deselect them all. A partly "
                "filled box means only some are selected. Sphere colour: "
                f"{color_name}."
            )
            # 'clicked' = user interaction only, as for the cluster toggles.
            tcb.clicked.connect(partial(self._toggle_type, kind))
            cell_layout.addWidget(swatch)
            cell_layout.addWidget(tcb)
            self._type_checkbox[kind] = tcb
            layout.addWidget(cell, i // self.TYPE_BAR_COLUMNS, i % self.TYPE_BAR_COLUMNS, Qt.AlignLeft)
        for col in range(self.TYPE_BAR_COLUMNS):
            layout.setColumnStretch(col, 0)
        layout.setColumnStretch(self.TYPE_BAR_COLUMNS, 1)
        self.type_bar.setVisible(bool(kinds))
        self._refresh_type_checkboxes()

    def _toggle_type(self, kind, _checked=False):
        """Select every feature of type `kind`, or deselect them all when they already are.

        Decided on the features' real state, not on the tri-state box; each change goes
        through the feature's own checkbox (-> toggle_group_visibility -> PyMOL).
        """
        cbs = self._type_to_checkboxes.get(kind, [])
        if not cbs:
            return
        target = not all(cb.isChecked() for cb in cbs)
        for cb in cbs:
            if cb.isChecked() != target:
                cb.setChecked(target)
        self._refresh_aggregates()

    def _refresh_type_checkboxes(self):
        """Each type box: checked if all its features are selected, empty if none, partial otherwise."""
        type_cbs = getattr(self, "_type_checkbox", None)
        if not type_cbs:
            return
        for kind, tcb in type_cbs.items():
            cbs = self._type_to_checkboxes.get(kind, [])
            if not cbs:
                continue
            n_checked = sum(1 for cb in cbs if cb.isChecked())
            if n_checked == 0:
                new_state = Qt.Unchecked
            elif n_checked == len(cbs):
                new_state = Qt.Checked
            else:
                new_state = Qt.PartiallyChecked
            if tcb.checkState() != new_state:
                tcb.blockSignals(True)
                tcb.setCheckState(new_state)
                tcb.blockSignals(False)

    def _build_cluster_bar(self):
        """
        (Re)builds the "cluster" toggle bar based on the ligand-based labels
        present in the current model. Shows a checkbox for each state actually
        represented (match / mismatch / unoccupied); it stays hidden for apo
        models, where no node has a label.
        """
        # Empty the previous bar.
        for i in reversed(range(self.cluster_bar_layout.count())):
            item = self.cluster_bar_layout.itemAt(i)
            w = item.widget() if item is not None else None
            if w is not None:
                w.setParent(None)
            elif item is not None:
                # any stretch: remove it from the layout
                self.cluster_bar_layout.removeItem(item)

        self._status_cluster_checkbox = {}
        any_cluster = False
        for status, text, color in self._CLUSTER_META:
            cbs = self._status_to_checkboxes.get(status, [])
            if not cbs:
                continue
            any_cluster = True
            ccb = QCheckBox(f"{text} ({len(cbs)})")
            ccb.setTristate(True)  # can show the "partial" state
            ccb.setStyleSheet(f"color: {color}; font-size: 11px;")
            ccb.setToolTip(
                f"Select/deselect all '{text}' features ({len(cbs)})."
                f"<br><br>{self._LIGAND_STATUS_MEANING[status]}"
            )
            # 'clicked' = only user interaction (not programmatic changes):
            # avoids re-entrancy when we update the state with setCheckState.
            ccb.clicked.connect(partial(self._toggle_cluster, status))
            self._status_cluster_checkbox[status] = ccb
            self.cluster_bar_layout.addWidget(ccb)
        self.cluster_bar_layout.addStretch(1)

        self.cluster_bar.setVisible(any_cluster)
        self._refresh_cluster_checkboxes()

    def _toggle_cluster(self, status, _checked=False):
        """
        Select/deselect in bulk the features of a cluster.

        Decides the target based on the REAL state of the member features (not on
        the cluster checkbox, which with tristate could be "partial"): if they are
        all active it turns them off, otherwise it turns them all on. Setting the
        individual checkboxes re-emits 'toggle_group_visibility', which (dis)ables
        the related objects in PyMOL -> selection and 3D scene stay synchronized.
        """
        cbs = self._status_to_checkboxes.get(status, [])
        if not cbs:
            return
        target = not all(cb.isChecked() for cb in cbs)
        for cb in cbs:
            if cb.isChecked() != target:
                cb.setChecked(target)  # -> toggle_group_visibility -> PyMOL
        # Realign the aggregates (the individual changes have already updated PyMOL).
        self._refresh_aggregates()

    def _refresh_cluster_checkboxes(self):
        """
        Reflects the aggregate state of each cluster onto its checkbox:
        checked if all the cluster's features are active, empty if none,
        "partial" (tristate) otherwise. Updates with signals blocked so as
        not to re-trigger the toggle.
        """
        status_cbs = getattr(self, "_status_cluster_checkbox", None)
        if not status_cbs:
            return
        for status, ccb in status_cbs.items():
            cbs = self._status_to_checkboxes.get(status, [])
            if not cbs:
                continue
            n_checked = sum(1 for cb in cbs if cb.isChecked())
            if n_checked == 0:
                new_state = Qt.Unchecked
            elif n_checked == len(cbs):
                new_state = Qt.Checked
            else:
                new_state = Qt.PartiallyChecked
            if ccb.checkState() != new_state:
                ccb.blockSignals(True)
                ccb.setCheckState(new_state)
                ccb.blockSignals(False)

    def unchecked_features(self) -> tuple[list[str], list[int]]:
        """(readable names, node indices) of the features whose checkbox is off.

        The index comes from the checkbox's own "node_index" property (set in
        load_vs_objects), never from its text; the name is for the screening log.
        """
        labels, indices = [], []
        for cb in self.vs_checkboxes:
            if cb.isChecked():
                continue
            idx = self.checkbox_node_index(cb)
            if idx is None:
                print(f"[PyPMNet] Checkbox without a node index: '{cb.text()}'")
                continue
            indices.append(idx)
            node = self.label_to_node.get(idx)
            labels.append(f"{node.interaction_type}_{idx}" if node is not None else str(idx))
        return labels, indices

    @staticmethod
    def checkbox_node_index(checkbox) -> int | None:
        """The node index a feature checkbox carries, or None for a foreign checkbox."""
        value = checkbox.property("node_index")
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def toggle_group_visibility(self, label, state):
        """
        Enable/disable a group of PyMOL objects tied to a feature checkbox.

        Parameters
        ----------
        label : int
            Node index, the key into `self.label_to_objects`.
        state : int
            Qt state of the checkbox.
        """
        obj_names = self.label_to_objects.get(label, [])
        for obj in obj_names:
            # Per-object: if one does not exist (e.g. the NCI group in a flow
            # without groups) it must not block the others.
            try:
                if state == Qt.Checked:
                    cmd.enable(obj)
                else:
                    cmd.disable(obj)
            except Exception as e:
                print(f"[PyPMNet] Error toggling visibility for '{obj}': {e}")
        # A feature (de)selected from the plugin interface must immediately also
        # update "Select All", the "cluster" toggles and its residue row.
        self._refresh_aggregates()


    def _count_molecule_files(self, path):
        """Count molecules in a library folder OR a single molecule file."""
        try:
            return count_library_molecules(path)
        except Exception:
            return 0

    # ------------------------------------------------------------------
    # Library to screen
    # ------------------------------------------------------------------
    @staticmethod
    def _settings():
        return QSettings("PyPMNet", "PyPMNet")

    # ------------------------------------------------------------------
    # Site view radius
    # ------------------------------------------------------------------
    SITE_RADIUS_KEY = "site_radius"

    def _stored_site_radius(self) -> float:
        """The remembered site radius, or the default."""
        try:
            value = float(self._settings().value(self.SITE_RADIUS_KEY, SITE_RADIUS_DEFAULT))
        except (TypeError, ValueError):
            value = SITE_RADIUS_DEFAULT
        return value if 2.0 <= value <= 15.0 else SITE_RADIUS_DEFAULT

    def site_radius(self) -> float:
        """The site view radius (A) currently set in the window."""
        spin = getattr(self, "site_radius_spin", None)
        return float(spin.value()) if spin is not None else SITE_RADIUS_DEFAULT

    def _on_site_radius_changed(self, value):
        self._settings().setValue(self.SITE_RADIUS_KEY, float(value))
        self._apply_site_view()

    def _apply_site_view(self):
        """Redraw the site view of the loaded model with the current radius.

        Nothing to do without a model; the ligand is detected from the scene
        (`<prefix>Ligand` present), so centre-mode models fall back on the spheres.
        """
        model = getattr(self, "current_model", None)
        prefix = getattr(self, "_scene_prefix", None)
        if model is None or not prefix:
            return
        try:
            has_ligand = f"{prefix}Ligand" in cmd.get_names("objects")
            apply_site_view(prefix, model, self.site_radius(), has_ligand, self.show_hydrogens())
        except Exception as e:  # PyMOL not available / no session: nothing to draw
            print(f"[PyPMNet] Site view not applied: {e}")

    # ------------------------------------------------------------------
    # Reference ligand and hydrogens (2 Dec 2026)
    # ------------------------------------------------------------------
    def show_hydrogens(self) -> bool:
        """Whether "Show hydrogens" is on in the window (the stored choice before it exists)."""
        check = getattr(self, "hydrogens_check", None)
        return bool(check.isChecked()) if check is not None else stored_show_hydrogens()

    def _reference_ligand_name(self):
        """`<prefix>Ligand` of the loaded model, or None (no model, or a model without ligand)."""
        prefix = getattr(self, "_scene_prefix", None)
        return f"{prefix}Ligand" if prefix else None

    def _apply_ligand_style(self):
        """The reference ligand as dark-grey lines, hydrogens per the switch."""
        prefix = getattr(self, "_scene_prefix", None)
        if not prefix:
            return
        try:
            with pymol_undo_paused():
                style_reference_ligand(prefix, self.show_hydrogens())
        except Exception as e:  # PyMOL not available / no session
            print(f"[PyPMNet] Ligand style not applied: {e}")

    def _on_hydrogens_toggled(self, checked):
        """Remember the choice and redraw the site, the reference ligand and the hit."""
        self._settings().setValue(SHOW_HYDROGENS_KEY, bool(checked))
        self._apply_site_view()
        self._apply_ligand_style()
        try:  # the aligned hit of the results window, when one is on screen
            if PMNET_ALIGN_LIGAND in cmd.get_names("objects"):
                with pymol_undo_paused():
                    style_aligned_hit(PMNET_ALIGN_LIGAND, bool(checked))
        except Exception as e:
            print(f"[PyPMNet] Hit style not applied: {e}")

    def _toggle_reference_ligand(self):
        """Show/Hide Ligand: switch the reference ligand object on or off in PyMOL."""
        name = self._reference_ligand_name()
        try:
            if name and name in cmd.get_names("objects"):
                with pymol_undo_paused():
                    if name in cmd.get_names("objects", enabled_only=1):
                        cmd.disable(name)
                    else:
                        cmd.enable(name)
        except Exception as e:
            print(f"[PyPMNet] Ligand not toggled: {e}")
        self._refresh_ligand_button()

    def _refresh_ligand_button(self, existing=None, enabled=None):
        """Button text from the ligand's state in PyMOL; disabled when there is no ligand."""
        button = getattr(self, "ligand_button", None)
        if button is None:
            return
        name = self._reference_ligand_name()
        try:
            if existing is None or enabled is None:
                existing = set(cmd.get_names("objects"))
                enabled = set(cmd.get_names("objects", enabled_only=1))
        except Exception:
            existing, enabled = set(), set()
        present = bool(name) and name in existing
        visible = present and name in enabled
        button.setEnabled(present)
        button.setText("Show Ligand" if present and not visible else "Hide Ligand")
        button.setToolTip(
            f"Show or hide the reference ligand ({name}, dark-grey lines) in PyMOL."
            if present else "No reference ligand in this model."
        )

    def _recent_libraries(self):
        """Browsed folders/files from earlier sessions that still exist, newest first."""
        try:
            raw = self._settings().value(self._RECENT_LIBRARIES_KEY, "[]", type=str)
            paths = json.loads(raw)
        except Exception:
            paths = []
        out = []
        for p in paths:
            if isinstance(p, str) and p not in out and os.path.exists(p):
                out.append(p)
        return out[: self.MAX_RECENT_LIBRARIES]

    def _remember_recent_library(self, path, forget=False):
        paths = [p for p in self._recent_libraries() if p != path]
        if not forget:
            paths.insert(0, path)
        try:
            self._settings().setValue(self._RECENT_LIBRARIES_KEY,
                                      json.dumps(paths[: self.MAX_RECENT_LIBRARIES]))
        except Exception as e:
            print(f"[PyPMNet] could not save the recent libraries: {e}")

    def _add_combo_header(self, text):
        """A greyed, unselectable line that names the group of entries under it."""
        combo = self.db_combo
        combo.addItem(text)
        item = combo.model().item(combo.count() - 1)
        if item is not None:
            item.setEnabled(False)

    def _populate_library_combo(self):
        """(Re)fill the drop-down: catalogues, browse actions, recent libraries.

        Three titled groups (see LibraryComboDelegate for how they are drawn);
        keeps the current selection, so it can be called after every change.
        """
        combo = self.db_combo
        combo.blockSignals(True)
        combo.clear()
        # Entry 0 stands for "nothing": the style here does not paint a placeholder,
        # and picking it again is how a selection is cleared.
        combo.addItem(self.CHOOSE_LIBRARY_TEXT, {"kind": "none"})
        try:
            self._catalogs, _problems = discover_catalogs()
        except Exception as e:
            print(f"[PyPMNet] could not list the catalogues: {e}")
            self._catalogs = []
        if self._catalogs:
            self._add_combo_header("Ready-made catalogues")
            for cat in self._catalogs:
                combo.addItem(cat.name, {"kind": "catalog", "id": cat.id})
                combo.setItemData(
                    combo.count() - 1,
                    f"{cat.total_molecules} molecules, {cat.conformers_label} conformer(s) each "
                    f"({cat.origin}{', ready to screen' if cat.is_prepared else ''}).\n"
                    f"{cat.description or ''}".rstrip(),
                    Qt.ToolTipRole)
            combo.insertSeparator(combo.count())
        self._add_combo_header("Local library")
        combo.addItem("Browse a folder…", {"kind": "browse_folder"})
        combo.setItemData(combo.count() - 1,
                          f"A folder of molecule files ({_SUPPORTED_EXTS_TEXT}); sub-folders are searched too.",
                          Qt.ToolTipRole)
        combo.addItem("Browse a single molecule file…", {"kind": "browse_file"})
        recents = self._recent_libraries()
        if recents:
            combo.insertSeparator(combo.count())
            self._add_combo_header("Recent")
            for p in recents:
                kind = "file" if os.path.isfile(p) else "folder"
                combo.addItem(f"{os.path.basename(p) or p} ({kind})", {"kind": "path", "path": p})
                combo.setItemData(combo.count() - 1, p, Qt.ToolTipRole)
        combo.blockSignals(False)
        self._sync_library_combo()

    def _sync_library_combo(self):
        """Point the drop-down at whatever is selected (or at the placeholder)."""
        combo = self.db_combo
        want = None
        cat = getattr(self, "selected_catalog", None)
        if cat is not None:
            want = ("catalog", cat.id)
        elif self.selected_db_path:
            want = ("path", self.selected_db_path)
        index = 0
        if want is not None:
            for i in range(combo.count()):
                d = combo.itemData(i)
                if isinstance(d, dict) and (d.get("kind"), d.get("id", d.get("path"))) == want:
                    index = i
                    break
        combo.blockSignals(True)
        combo.setCurrentIndex(index)
        combo.blockSignals(False)
        self.db_info_button.setEnabled(bool(self.selected_db_path))

    def _on_library_picked(self, index):
        """A drop-down entry was chosen by the user."""
        data = self.db_combo.itemData(index)
        kind = data.get("kind") if isinstance(data, dict) else None
        if kind == "none":
            self._clear_library()
            print("[PyPMNet] Library selection cleared.")
            return
        if kind == "catalog":
            cat = next((c for c in self._catalogs if c.id == data["id"]), None)
            ok = cat is not None and self._use_catalog(cat)
        elif kind == "browse_folder":
            ok = self.browse_database_file()
        elif kind == "browse_file":
            ok = self.browse_molecule_file()
        elif kind == "path":
            ok = self._use_library_path(data["path"])
        else:
            ok = False
        if ok:
            # A browsed path joins (or moves up in) the Recent group.
            self._populate_library_combo()
        else:
            self._sync_library_combo()

    def _clear_library(self):
        self.selected_db_path = None
        self.selected_catalog = None
        self._set_library_status(self.NO_LIBRARY_TEXT, "")

    def _set_library_status(self, text, path):
        """One short line under the drop-down; the full path lives in its tooltip."""
        self.db_label.setText(text)
        self.db_label.setToolTip(str(path))
        self._sync_library_combo()
        self._relayout()

    def _use_library_path(self, path):
        """Make a folder or single file the library, after checking it holds molecules."""
        if not os.path.exists(path):
            self._remember_recent_library(path, forget=True)
            QMessageBox.warning(self, "Library not found",
                                f"This library no longer exists:\n{path}")
            self._clear_library()
            return False
        count = self._count_molecule_files(path)
        if count == 0:
            if os.path.isdir(path):
                QMessageBox.warning(
                    self, "No molecules found",
                    "No molecule files were found in:\n"
                    f"{path}\n\n"
                    f"Choose a folder that holds molecule files ({_SUPPORTED_EXTS_TEXT}).\n"
                    "Sub-folders are searched too.",
                )
            else:
                QMessageBox.warning(self, "No molecules found",
                                    f"No molecules could be read from:\n{path}")
            self._clear_library()
            return False

        # "~" when the library was too large to count exactly: past a budget the scan
        # falls back to counting records instead of parsing them, so the number is an
        # upper bound rather than the molecule count.
        about = "" if library_counts_are_exact(path) else "~"
        try:
            n2d = count_2d_molecules(path)
        except Exception:
            n2d = 0
        kind = "file" if os.path.isfile(path) else "folder"
        parts = [f"{about}{count} molecule{'s' if count != 1 else ''}"]
        if n2d == 0:
            parts.append("already in 3D")
        elif n2d >= count:
            parts.append("2D, 3D will be generated")
        else:
            parts.append(f"{count - n2d} in 3D, {n2d} need 3D generation")
        self.selected_db_path = path
        self.selected_catalog = None
        self._remember_recent_library(path)
        self._set_library_status(" · ".join(parts), path)
        print(f"[PyPMNet] Selected library {kind}: {path} ({about}{count} molecules)")
        return True

    def _use_catalog(self, cat):
        """Make an installed catalogue the library, like any folder."""
        # The manifest already knows the counts: seed the scanner so neither the label
        # nor the settings dialog re-parses thousands of files on the GUI thread.
        try:
            seed_scan(cat)
        except Exception as e:
            print(f"[PyPMNet] could not seed the library scan for {cat.id}: {e}")
        self.selected_db_path = str(cat.molecules_dir)
        self.selected_catalog = cat
        conf = cat.conformers_label
        each = "conformer each" if conf == "1" else "conformers each"
        if cat.is_prepared and not cat.needs_3d:
            threed = "ready to screen"
        else:
            threed = "already in 3D" if not cat.needs_3d else f"{cat.needs_3d} need 3D generation"
        self._set_library_status(
            f"{cat.total_molecules} molecules · {conf} {each} · {threed}",
            f"{cat.origin} catalogue · {cat.molecules_dir}")
        print(f"[PyPMNet] Selected catalogue: {cat.name} {cat.version} "
              f"({cat.total_molecules} molecules, {conf} conformer(s)) "
              f"-> {cat.molecules_dir}")
        return True

    def browse_database_file(self):
        """
        Let the user choose a virtual-screening library folder, validating that it
        contains screenable molecules (see LIBRARY_EXTENSIONS). Sub-folders ARE searched,
        matching upstream PharmacoNet and the screening step itself — a library split
        into sub-folders used to be accepted and then silently screened minus everything
        below the top level. Returns whether a library was selected.
        """
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Select the library folder to screen",
            os.path.expanduser("~"),
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )
        if not folder_path:
            print("[PyPMNet] Library selection canceled.")
            return False
        if not self._use_library_path(folder_path):
            return False

        # Warn about molecular files in a format we can't read (e.g. .cif/.pdb),
        # which would otherwise be silently skipped.
        unsupported = self._unsupported_molecule_files(folder_path)
        if unsupported:
            shown = "\n".join(f"• {n}" for n in unsupported[:10])
            more = f"\n…and {len(unsupported) - 10} more." if len(unsupported) > 10 else ""
            QMessageBox.warning(
                self, "Some files will be skipped",
                f"{len(unsupported)} file(s) are in a format not supported for "
                f"screening (supported: {_SUPPORTED_EXTS_TEXT}) and will be ignored:\n\n"
                f"{shown}{more}",
            )
        return True

    # Molecular formats we cannot load (so the user is told instead of silently skipping).
    _UNSUPPORTED_MOL_EXTS = (".cif", ".pdb", ".pdbqt", ".xyz", ".mae", ".inchi", ".mol2.gz", ".sdf.gz")

    def _unsupported_molecule_files(self, folder):
        """Molecule-looking files under `folder` in a format we cannot load.

        Recursive, to match the library discovery — otherwise a folder whose unreadable
        files all sit in sub-folders got no warning at all.
        """
        out = []
        try:
            for p in Path(folder).rglob("*"):
                if p.is_file() and p.name.lower().endswith(self._UNSUPPORTED_MOL_EXTS):
                    out.append(str(p.relative_to(folder)))
        except Exception:
            pass
        out.sort()
        return out

    def browse_molecule_file(self):
        """Let the user pick a SINGLE molecule file to screen (see LIBRARY_EXTENSIONS)."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select a molecule file",
            os.path.expanduser("~"),
            f"Molecules ({' '.join('*' + e for e in LIBRARY_EXTENSIONS)})",
        )
        if not file_path:
            print("[PyPMNet] Molecule file selection canceled.")
            return False
        return self._use_library_path(file_path)

    def choose_catalog(self, current_id=None):
        """Open the catalogue dialog; a catalogue chosen there becomes the library."""
        dlg = CatalogDialog(self, current_id=current_id)
        if dlg.exec_() != QDialog.Accepted or dlg.selected is None:
            return False
        self._use_catalog(dlg.selected)
        self._populate_library_combo()
        return True

    def show_library_details(self):
        """The Details button: the catalogue dialog, or the path and counts of a browsed library."""
        cat = getattr(self, "selected_catalog", None)
        if cat is not None:
            self.choose_catalog(current_id=cat.id)
            return
        path = self.selected_db_path
        if not path:
            return
        kind = "Single file" if os.path.isfile(path) else "Folder"
        QMessageBox.information(
            self, "Selected library",
            f"{kind}:\n{path}\n\n{self.db_label.text()}\n\n"
            + ("" if kind == "Single file" else "Sub-folders are searched too. ")
            + f"Supported formats: {_SUPPORTED_EXTS_TEXT}.",
        )

    def run_virtual_screening(self):
        """Start the screening, making sure the Run button always comes back.

        The body disables the button and hands control to background work that re-enables
        it later, so a plain `finally` would re-enable it mid-run. Only an *unexpected*
        failure is handled here: without this the button stayed grey until PyMOL was
        restarted (PyMOL installs its own excepthook, so an exception in a slot only
        prints a traceback and the GUI carries on with a dead button).
        """
        self.vs_button.setEnabled(False)  # prevent double clicks
        try:
            self._run_virtual_screening()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._release_prepared_lib()
            self.vs_button.setEnabled(True)
            QMessageBox.critical(
                self, "Virtual Screening Failed",
                f"Unexpected error while starting the screening:\n{e}",
            )

    def _run_virtual_screening(self):
        """
        Start the virtual screening process.

        1. Validate that a model and database folder are selected.
        2. Collect unchecked features (for filtering).
        3. Create a new vs_result_N directory for output.
        4. Write a screening log.
        5. If features are unchecked OR the model was edited → remodel (PMNetRunner),
        else → copy model and start screening directly.
        """
        # `self.model` is normally a path, but a failed load can leave a
        # PharmacophoreModel object behind — and os.path.exists() raises TypeError on
        # one instead of returning False, which is how the button used to get stuck.
        model_path = getattr(self, "model", None)
        if not isinstance(model_path, (str, os.PathLike)) or not os.path.exists(model_path):
            QMessageBox.warning(self, "Missing Model", "No pharmacophore model is loaded or generated.")
            self.vs_button.setEnabled(True)
            return

        if not hasattr(self, "selected_db_path") or not self.selected_db_path:
            QMessageBox.warning(self, "Missing Database", "Please select a virtual screening database folder.")
            self.vs_button.setEnabled(True)
            return

        unchecked_labels, unchecked_indices = self.unchecked_features()

        # A model with no features left scores EVERY molecule 0.000 (GraphMatcher.run
        # returns 0 on an empty cluster list) and the table shows those zeros in plain
        # black, indistinguishable from a genuine result. Refuse before preparing the
        # whole library in 3D, which happens well before the edited model is even built.
        if self.vs_checkboxes and len(unchecked_labels) >= len(self.vs_checkboxes):
            QMessageBox.warning(
                self, "No features selected",
                "Every pharmacophore feature is deselected, so the model would be empty "
                "and every molecule would score 0.\n\nSelect at least one feature.",
            )
            self.vs_button.setEnabled(True)
            return

        # Remodel even when nothing is unchecked if any feature was moved/resized.
        # Derived from the override dicts (not a flag), so a second run after a
        # screening still sees the edits that are visible on screen.
        model_edited = self.model_edited
        filtered = len(unchecked_indices) > 0
        remodeling = filtered or model_edited

        # A catalogue prepared in place is screened as shipped in keep mode (see
        # `screens_as_shipped`): the dialog says so instead of estimating a cache entry.
        catalog = getattr(self, "selected_catalog", None)
        library_ready = screens_as_shipped(catalog, getattr(self, "selected_db_path", None),
                                           False, False)
        library_catalog = (catalog is not None and bool(getattr(self, "selected_db_path", None))
                           and str(catalog.molecules_dir) == str(self.selected_db_path))
        wd = WeightsDialog(initial_weights=self.selected_weights, parent=self,
                           initial_cpus=getattr(self, "selected_cpus", None),
                           initial_conformers=getattr(self, "selected_num_conformers", 10),
                           initial_regenerate=getattr(self, "selected_regenerate_all", False),
                           library_path=getattr(self, "selected_db_path", None),
                           initial_uniform=getattr(self, "selected_uniform_conformers", False),
                           initial_bump_penalty=getattr(self, "selected_bump_penalty", None),
                           initial_normalize=getattr(self, "selected_normalize", "none"),
                           library_ready=library_ready, library_catalog=library_catalog)
        if wd.exec_() != QDialog.Accepted:
            self.vs_button.setEnabled(True)
            return
        self.selected_weights = wd.get_weights()
        self.selected_bump_penalty = wd.get_bump_penalty()
        self.selected_normalize = wd.get_normalize()
        self.selected_cpus = wd.get_cpus()
        self.selected_num_conformers = wd.get_num_conformers()
        self.selected_regenerate_all = wd.get_regenerate_all()
        self.selected_uniform_conformers = wd.get_uniform_conformers()
        self.selected_conformer_mode = wd.get_conformer_mode_label()

        # create a new vs_result_N directory
        model_dir = os.path.dirname(self.model)
        if os.path.basename(model_dir).startswith("vs_result_"):
            # step out if already inside a vs_result_* folder
            original_model_dir = os.path.dirname(model_dir)
        else:
            original_model_dir = model_dir
        counter = 1
        while True:
            dest = os.path.join(original_model_dir, f"vs_result_{counter}")
            if not os.path.exists(dest):
                self.vs_result_dir = dest
                break
            counter += 1
        os.makedirs(self.vs_result_dir)

        # The 3D library goes to the prepared-library cache (prep_cache.py, 4 Nov 2026):
        # the preparation thread looks the library up by content and settings and either
        # reuses an entry or prepares a new one. The folder is the cache's, so the
        # `PreparedLibrary` handed to the results window is a borrowed one that
        # `release()` leaves alone. Without a cache (disabled, or its folder unwritable)
        # the library is prepared into a TEMPORARY folder of this run, as before: owned,
        # released by the results window on close or by every early exit below.
        cache = self._prep_cache()
        prepared_lib = None if cache is not None else PreparedLibrary()
        prepared_db_dir = None if cache is not None else prepared_lib.path
        self.prepared_lib = prepared_lib

        # Everything from here on has to wait for the preparation, which now runs on its
        # own thread, so the choices made above travel to `_on_prep_finished` instead of
        # living in this frame.
        self._vs_prep_context = {
            "prepared_db_dir": prepared_db_dir,
            "unchecked_labels": unchecked_labels,
            "unchecked_indices": unchecked_indices,
            "model_edited": model_edited,
            "filtered": filtered,
            "remodeling": remodeling,
        }

        # A catalogue prepared in place IS a prepared library: in keep mode the
        # preparation would read every file and copy it unchanged, so it is skipped and
        # the catalogue's own folder is screened. The counters the log reports are the
        # ones recorded when the catalogue was prepared. The folder is the catalogue's,
        # never deleted: a borrowed `PreparedLibrary`, like a cache entry.
        if screens_as_shipped(catalog, self.selected_db_path,
                              self.selected_regenerate_all, self.selected_uniform_conformers):
            self._on_prep_finished(self._catalog_as_shipped_result(catalog))
            return

        self.prep_runner = LibraryPreparationRunner(
            self.selected_db_path,
            prepared_db_dir,
            num_conformers=getattr(self, "selected_num_conformers", 10),
            regenerate_all=getattr(self, "selected_regenerate_all", False),
            uniform_conformers=getattr(self, "selected_uniform_conformers", False),
            cache=cache,
        )
        # The dialog owns the Cancel button; the runner owns the flag the preparation
        # polls. Connect BEFORE start(), or the first ticks of a fast run are lost.
        self.prep_progress = ProgressWindow(
            "Preparing 3D Ligands", parent=self, cancellable=True,
            progress_verb="Preparing molecules",
        )
        self.prep_progress.label.setText("Preparing ligand database...")
        self.prep_progress.cancelled.connect(self.prep_runner.request_cancel)
        self.prep_runner.progress.connect(self.prep_progress.set_progress)
        self.prep_runner.finished.connect(self._on_prep_finished)
        self.prep_runner.error.connect(self._on_prep_failed)
        self.prep_progress.show()
        self.prep_progress.raise_()
        self.prep_progress.activateWindow()
        self.prep_runner.start()

    def _catalog_as_shipped_result(self, catalog):
        """Stand in for the preparation thread on a catalogue prepared in place.

        Returns what `LibraryPreparationRunner` would have emitted — the counters recorded
        in the catalogue's manifest, tagged with the folder to screen — and leaves the
        window in the state `_continue_after_prep` expects: `prepared_lib` borrowed (the
        catalogue's folder, never deleted), the context pointing at it, no progress window.
        """
        self._release_prepared_lib()
        molecules_dir = str(catalog.molecules_dir)
        self.prepared_lib = PreparedLibrary.borrowed(molecules_dir)
        context = getattr(self, "_vs_prep_context", None)
        if context is not None:
            context["prepared_db_dir"] = molecules_dir
        self.prep_progress = None
        result = prep_cache.result_from_manifest(catalog.prepared["result"])
        LibraryPreparationRunner._tag(result, molecules_dir)
        result.catalog_ready = catalog
        print(f"[3D PREP] catalogue {catalog.id} is ready to screen "
              f"(prepared in place {catalog.prepared_on}): no preparation step")
        return result

    def _discard_empty_result_dir(self):
        """Remove this run's `vs_result_N` folder if the run never wrote anything into it.

        The folder is created before the preparation starts, so an aborted or cancelled run
        would otherwise leave an empty `vs_result_N` behind and push the next run's number
        up by one for nothing.
        """
        result_dir = getattr(self, "vs_result_dir", None)
        try:
            if result_dir and os.path.isdir(result_dir) and not os.listdir(result_dir):
                os.rmdir(result_dir)
                self.vs_result_dir = None
        except OSError:
            pass

    def _on_prep_failed(self, message):
        """The 3D preparation raised: nothing was screened, say so and let go of the temp."""
        if getattr(self, "prep_progress", None) is not None:
            self.prep_progress.force_close()
        self._release_prepared_lib()
        self._discard_empty_result_dir()
        QMessageBox.critical(
            self,
            "3D Ligand Preparation Failed",
            f"Failed to prepare the ligand database:\n{message}",
        )
        self.vs_button.setEnabled(True)

    def _on_prep_finished(self, result):
        """Slot for the preparation thread; keeps the Run button recoverable.

        Everything after the preparation now runs inside a signal handler, which the
        `run_virtual_screening` guard can no longer see. Without this an exception here
        would only print a traceback (PyMOL installs its own excepthook) and leave the Run
        button grey until PyMOL was restarted — the very failure that guard exists for.
        """
        try:
            self._continue_after_prep(result)
        except Exception as e:
            import traceback
            traceback.print_exc()
            if getattr(self, "prep_progress", None) is not None:
                self.prep_progress.force_close()
            self._release_prepared_lib()
            self.vs_button.setEnabled(True)
            QMessageBox.critical(
                self, "Virtual Screening Failed",
                f"Unexpected error after the 3D preparation:\n{e}",
            )

    def _continue_after_prep(self, result):
        """Continue the run once the library is prepared (or stop, if it was cancelled)."""
        if getattr(self, "prep_progress", None) is not None:
            self.prep_progress.force_close()

        context = getattr(self, "_vs_prep_context", {}) or {}
        # With the cache the thread chose the folder; without it, the temp made above.
        prepared_db_dir = getattr(result, "prepared_dir", None) or context.get("prepared_db_dir")
        cache_hit = bool(getattr(result, "cache_hit", False))
        cache_entry = getattr(result, "cache_entry", None)
        if cache_entry is not None:
            self.prepared_lib = PreparedLibrary.borrowed(prepared_db_dir)
        unchecked_labels = context.get("unchecked_labels", [])
        unchecked_indices = context.get("unchecked_indices", [])
        model_edited = context.get("model_edited", False)
        filtered = context.get("filtered", False)
        remodeling = context.get("remodeling", False)

        total, converted, failed_list, desalted = result
        failed = len(failed_list)
        self.prep_failures = failed_list  # (path, reason) — surfaced in results
        self.selected_db_path_for_screening = prepared_db_dir

        # Cancelling the PREPARATION aborts the run, unlike cancelling the screening,
        # which keeps the molecules already scored. Here the prepared library is only a
        # prefix of the input, so screening it would silently rank a subset and present
        # it as the whole library.
        if getattr(result, "cancelled", False):
            self._release_prepared_lib()
            self._discard_empty_result_dir()
            QMessageBox.information(
                self, "Preparation cancelled",
                f"The 3D preparation was cancelled after {total} molecule(s).\n\n"
                "Nothing was screened: a partly prepared library would rank only part of "
                "the input without saying so.",
            )
            self.vs_button.setEnabled(True)
            return

        stereo_expanded = getattr(result, "stereo_expanded", 0)
        topped_up = getattr(result, "topped_up", 0)
        truncated = getattr(result, "truncated", 0)
        top_up_failed = getattr(result, "top_up_failed", 0)
        repaired = getattr(result, "repaired", 0)
        copied_unparsed = getattr(result, "copied_unparsed", 0)
        prep_notes = list(getattr(result, "notes", []))
        print(f"[3D PREP] total={total}, converted={converted}, desalted={desalted}, "
              f"stereo_expanded={stereo_expanded}, topped_up={topped_up}, "
              f"truncated={truncated}, top_up_failed={top_up_failed}, repaired={repaired}, "
              f"kept_unparsed={copied_unparsed}, failed={failed}")
        if cache_entry is not None:
            print(f"[3D PREP] prepared library {'REUSED from cache' if cache_hit else 'kept in cache'}: "
                  f"prepared {cache_entry.created}, {cache_entry.n_molecules} molecules, "
                  f"{prep_cache.describe_bytes(cache_entry.bytes)}")
        print(f"[3D PREP] prepared database: {prepared_db_dir}")

        # Safety net: no screenable molecules -> abort instead of producing an
        # empty result CSV silently.
        if total == 0:
            self._release_prepared_lib()
            self._discard_empty_result_dir()
            QMessageBox.warning(
                self, "No molecules to screen",
                "No molecules were found in the selected library:\n"
                f"{self.selected_db_path}\n\nNothing to screen.",
            )
            self.vs_button.setEnabled(True)
            return

        # write a screening.log, listing removed feature labels and edit status
        from datetime import datetime
        log_path = os.path.join(self.vs_result_dir, "screening.log")
        with open(log_path, "w") as log_f:
            log_f.write("### Virtual Screening Log ###\n")
            log_f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            log_f.write(f"Source model: {self.model}\n")
            log_f.write(f"Receptor: {self.receptor_name} ({self.receptor_path})\n")
            log_f.write(f"Ligand:   {self.ligand_name} ({self.ligand_path})\n")
            if unchecked_labels:
                log_f.write(
                    f"Removed features ({len(unchecked_labels)}): "
                    + ", ".join(unchecked_labels)
                    + "\n"
                )
            elif model_edited:
                    log_f.write("Edited positions/radii will be applied.\n")
            else:
                    log_f.write("No features removed (using original model).\n")
            log_f.write("\n")
            log_f.write("3D ligand preparation:\n")
            log_f.write(f"  Input database: {self.selected_db_path}\n")
            cat = getattr(self, "selected_catalog", None)
            if cat is not None and str(cat.molecules_dir) == str(self.selected_db_path):
                log_f.write(f"  Catalogue: {cat.name} {cat.version} (id {cat.id}, "
                            f"{cat.total_molecules} molecules, {cat.conformers_label} conformer(s) "
                            f"each; license: {cat.license or 'not stated'})\n")
                if cat.source_url:
                    log_f.write(f"  Catalogue source: {cat.source_url}\n")
                if cat.citation:
                    log_f.write(f"  Catalogue citation: {cat.citation}\n")
            log_f.write(f"  Prepared database: {self.selected_db_path_for_screening}\n")
            # Whether these files were made now or taken from the cache: same files either
            # way (the preparation is seeded), but a reader comparing counts against a
            # library they have since changed needs to see the date the files are from.
            if cache_entry is not None:
                log_f.write("  Prepared library: "
                            + ("reused from cache" if cache_hit else "prepared now, kept in cache")
                            + f" (prepared {cache_entry.created}, {cache_entry.n_molecules} molecules, "
                              f"{prep_cache.describe_bytes(cache_entry.bytes)})\n")
            ready = getattr(result, "catalog_ready", None)
            if ready is not None:
                log_f.write("  Prepared library: the catalogue as shipped, prepared in place "
                            f"{ready.prepared_on or 'at build'} (no preparation step this run; "
                            "the counts below are from that preparation)\n")
            # NOTE(plugin, 2 Dec 2026): how the prepared records are charged. The scorer
            # ("ph" perception) recomputes the same state either way; this line says what
            # the files on disk hold.
            if ready is not None:
                charges = (ready.prepared or {}).get("charge_state") or "neutral (prepared before 2 Dec 2026)"
            else:
                from src.pmnet.scoring.prepare_ligands import charge_model_label
                charges = charge_model_label()
            log_f.write(f"  Charge state of the prepared records: {charges}\n")
            log_f.write(f"  Molecules prepared: {total}\n")
            log_f.write(f"  Converted 2D to 3D: {converted}\n")
            log_f.write(f"  Desalted (counterion/solvent removed): {desalted}\n")
            # Unspecified stereocentres are enumerated, so one input line can become
            # several rows: the log has to say so, or `Molecules prepared` looks wrong.
            log_f.write(f"  Split into stereoisomers (unspecified centres): {stereo_expanded}\n")
            # Records RDKit refused: repaired ones are back at full fidelity, kept ones
            # went through unparsed and were therefore NOT desalted.
            log_f.write(f"  Repaired (records RDKit refused): {repaired}\n")
            log_f.write(f"  Kept unparsed (already 3D, not desalted): {copied_unparsed}\n")
            # The conformer count is a sampling depth, not a denominator: the ranked
            # `score` is the best conformer's score, as in the PharmacoNet paper
            # (arXiv:2310.00681 §3.1), and the mean upstream's code returns is `mean_score`.
            # In top-up mode the three outcomes are logged apart, because a top-up that
            # FAILED leaves that molecule sampled less deeply than the others.
            log_f.write(f"  Conformer mode: {getattr(self, 'selected_conformer_mode', WeightsDialog.MODE_KEEP)}\n")
            log_f.write(f"  Conformers generated per molecule (where generated): "
                        f"{getattr(self, 'selected_num_conformers', 10)}\n")
            if getattr(self, "selected_uniform_conformers", False):
                log_f.write(f"  Supplier ensembles topped up: {topped_up}\n")
                log_f.write(f"  Supplier ensembles truncated: {truncated}\n")
                log_f.write(f"  Supplier ensembles NOT made uniform: {top_up_failed}"
                            + ("  <-- sampled on a different conformer count\n" if top_up_failed else "\n"))
            log_f.write("  Ranking statistic: best conformer (column `score`); "
                        "mean over conformers in `mean_score`\n")
            # Which engine scored: the perception default changed on 3 Nov 2026 and a
            # CSV read later must not have to guess (SCIENTIFIC_VALIDATION_2026-10-21.md).
            for line in engine_info():
                log_f.write(f"  {line}\n")
            bp = getattr(self, "selected_bump_penalty", None) or DEFAULT_BUMP_PENALTY
            pose_search = bool(getattr(bp, "pose_search", False))
            overlap = getattr(bp, "model", "count") == "overlap"
            log_f.write(f"  Bump check: ligand heavy atoms within {bp.threshold} A of a protein "
                        "heavy atom (ATOM records) on the "
                        + ("searched pose" if pose_search else "best-match pose")
                        + " -> columns `bumps`, `min_dist`\n")
            # NOTE(plugin, 2 Dec 2026): read back by read_screening_log; keep the wording.
            if overlap:
                log_f.write(f"  Clash model: overlap (E_half {bp.e_half:g} A^2, s {bp.radius_scale:g}, "
                            f"d_hb {bp.hbond_distance:g} A, protein {bp.flex}, orientation search "
                            f"{'on' if bp.rot_scan else 'off'}, relaxation top {int(bp.relax_top_k)} "
                            f"within {bp.relax_trust:g} A, covalent {'on' if bp.covalent else 'off'} "
                            f"below {bp.covalent_distance:g} A) -> pose key score x 0.5^(E/E_half); "
                            "columns `clash_E`, `clash_factor`\n")
            else:
                log_f.write("  Clash model: count (legacy rule)\n")
            if pose_search:
                log_f.write("  Pose search: ON -> every pairing of the run is posed and clash-checked; "
                            "the pose kept has the highest "
                            + ("score x 0.5^(E/E_half)" if overlap else "score x 0.5^bumps")
                            + " (column `pose_score` = its raw score); the best-match pose is often "
                            "backwards\n")
            else:
                log_f.write("  Pose search: off (pose = best-scoring pairing)\n")
            if bp.enabled:
                log_f.write(f"  Bump penalty: ON, mode `{bp.mode}`, free bumps {bp.free_bumps} -> "
                            "ranking on `adj_score` = "
                            + ("pose_score" if pose_search else "score")
                            + (" x 0.5^(E/E_half)" if overlap else " x factor")
                            + "; raw `score` kept\n")
            else:
                log_f.write("  Bump penalty: off (ranking on `score`)\n")
            if getattr(self, "selected_normalize", "none") != "none":
                log_f.write(f"  {norm_description(self.selected_normalize)}\n")
            log_f.write(f"  Failed: {failed}\n")
            for note in prep_notes:
                log_f.write(f"  note: {note}\n")
            log_f.write("\n")
            # Weights used
            log_f.write("Weights:\n")
            for k in ["Cation", "Anion", "Aromatic", "HBond_donor",
                    "HBond_acceptor", "Halogen", "Hydrophobic"]:
                log_f.write(f"  {k}: {self.selected_weights.get(k, DEFAULT_WEIGHTS[k])}\n")

        # --- Prepare the model to screen ---
        # Deselect / move / radius are applied DIRECTLY to the generated model at
        # node-granularity (no network re-inference), so they hit exactly the
        # intended features. The unedited nodes keep identical geometry.
        dest_model = os.path.join(self.vs_result_dir, os.path.basename(self.model))
        if remodeling:
            print(f"[INFO] Applying GUI edits to the model "
                  f"(filtered={filtered}, edited={model_edited}).")
            with open(self.model) as f:
                base_state = json.load(f)
            edited_state = build_edited_model_state(
                base_state,
                skip_indices=unchecked_indices,
                position_overrides=getattr(self, "hotspot_position_overrides", None),
                radius_overrides=getattr(self, "hotspot_radius_overrides", None),
            )
            with open(dest_model, "w") as f:
                json.dump(edited_state, f, indent=2)
            print(f"[INFO] Edited model written: {len(base_state['nodes'])} -> "
                  f"{len(edited_state['nodes'])} nodes -> {dest_model}")
        else:
            print("[INFO] No filtering and no edits — using original model.")
            shutil.copy(self.model, dest_model)
        self.start_virtual_screening()

    def start_virtual_screening(self):
        """
        Launch the virtual screening step once the model is ready.

        - Close any preparation dialogs.
        - Locate the filtered or copied model in vs_result.
        - Run VirtualScreeningRunner in background thread.
        """
        if hasattr(self, "preparation_dialog"):
            self.preparation_dialog.close()

        vs_result_dir = self.vs_result_dir

        # Look for .json in vs_result
        json_models = [f for f in os.listdir(vs_result_dir) if f.endswith(".json")]
        if not json_models:
            QMessageBox.warning(self, "Missing Model", "No .json model found in vs_result.")
            self.vs_button.setEnabled(True)
            return
            
        # Paths for model and output CSV
        self.filtered_model_path = os.path.join(vs_result_dir, json_models[0])
        result_csv_path = os.path.join(vs_result_dir, "vs_output.csv")

        # Start the actual screening runner
        self.vs_runner = VirtualScreeningRunner(
            model_path=self.filtered_model_path,
            library_path=getattr(self, "selected_db_path_for_screening", self.selected_db_path),
            result_path=result_csv_path,
            cpus=getattr(self, "selected_cpus", None) or workers.default_workers(),
            weights=self.selected_weights,  # <— qui
            prep_failures=getattr(self, "prep_failures", None),
            bump_penalty=getattr(self, "selected_bump_penalty", None),
            normalize=getattr(self, "selected_normalize", "none"),
        )
        self.vs_runner.finished.connect(self.on_screening_finished)
        self.vs_runner.error.connect(self.on_screening_failed)

        # The dialog owns the Cancel button; the runner owns the flag the pool polls.
        # Connect BEFORE start(), or the first progress ticks of a fast run are lost.
        self.progress_dialog = ProgressWindow(
            "Running Virtual Screening", parent=self, cancellable=True
        )
        self.progress_dialog.cancelled.connect(self.vs_runner.request_cancel)
        self.vs_runner.progress.connect(self.progress_dialog.set_progress)
        self.progress_dialog.show()
        self.vs_runner.start()

    def _prep_cache(self):
        """The prepared-library cache for this run, or None to prepare into a temp."""
        return open_prep_cache()

    def clear_prepared_cache(self):
        """Settings > Clear Prepared Library Cache…: say what is there, delete on a yes."""
        cache = self._prep_cache()
        if cache is None:
            QMessageBox.information(self, "Prepared library cache",
                                    "The prepared-library cache is disabled or unavailable.")
            return
        entries = cache.entries()
        if not entries:
            QMessageBox.information(self, "Prepared library cache",
                                    f"The cache is empty.\n\n{cache.root}")
            return
        total = sum(e.bytes for e in entries)
        newest_first = list(reversed(entries))[:8]
        lines = "\n".join(
            f"• {e.n_molecules} molecules, {prep_cache.describe_bytes(e.bytes)}, prepared {e.created}\n"
            f"   {e.source_label()}" for e in newest_first)
        if len(entries) > len(newest_first):
            lines += f"\n… and {len(entries) - len(newest_first)} more"
        reply = QMessageBox.question(
            self, "Clear prepared library cache",
            f"{len(entries)} prepared librar{'y' if len(entries) == 1 else 'ies'}, "
            f"{prep_cache.describe_bytes(total)}, in\n{cache.root}\n\n{lines}\n\n"
            "Delete them? The next screening of each library prepares it again; "
            "no result changes.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            n, size = cache.clear()
            print(f"[PyPMNet] prepared-library cache cleared: {n} librar(ies), "
                  f"{prep_cache.describe_bytes(size)}")

    def _release_prepared_lib(self):
        """Free this run's temporary 3D library, if we still own it. Idempotent."""
        lib = getattr(self, "prepared_lib", None)
        if lib is not None:
            lib.release()
        self.prepared_lib = None

    def on_screening_finished(self, result_csv_path, cancelled=False, n_scored=0):
        """
        Called when VirtualScreeningRunner finishes.
        Opens the results table and re-enables the Run button.

        A cancelled run still gets its table: the molecules already scored are written, so
        stopping a long run at 90% keeps that 90% instead of throwing it away. The user is
        told the ranking is partial, since the molecules never reached are simply absent —
        not low-scoring.
        """
        self.progress_dialog.force_close()
        if cancelled:
            QMessageBox.information(
                self, "Screening cancelled",
                f"The run was cancelled after scoring {n_scored} molecule(s).\n\n"
                "The results below cover only those: the remaining molecules were never "
                "scored, so this ranking is partial.",
            )
        # Ownership of the temp prepared library passes to the results window, which
        # releases it on close and meanwhile uses it for "Export". Drop our reference so
        # the two cannot both free it.
        lib = getattr(self, "prepared_lib", None)
        self.prepared_lib = None
        self.result_viewer = ResultTableWindow(
            result_csv_path,
            model_path=self.filtered_model_path,
            parent=self,
            prepared_lib=lib,
            weights=getattr(self, "selected_weights", None),
            bump_penalty=getattr(self, "selected_bump_penalty", None),
        )
        self.result_viewer.show()
        self._remember_recent(self.RECENT_RESULTS_KEY, result_csv_path)
        self.vs_button.setEnabled(True)

    def on_screening_failed(self, error_msg):
        """
        Called when VirtualScreeningRunner encounters an error.
        Displays error message and re-enables the Run button.
        """
        self.progress_dialog.force_close()
        self._release_prepared_lib()  # no results window will open
        QMessageBox.critical(self, "Virtual Screening Failed", error_msg)
        self.vs_button.setEnabled(True)


if __name__ == '__main__':
    import sys
    app = QApplication(sys.argv)
    win = PMNetGUI()
    win.show()
    sys.exit(app.exec_())


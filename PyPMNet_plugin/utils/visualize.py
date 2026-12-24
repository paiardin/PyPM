import contextlib
import functools
import inspect
import os
import argparse
import threading

import tempfile
import pymol
from pymol import cmd
import sys

sys.path.insert(0,os.path.abspath(os.path.dirname(os.path.dirname(__file__)))) #plugin_test
from src.pmnet import PharmacophoreModel

# NOTE(plugin): residue attribution of the features (plugin root), for the site view.
try:
    import residues as _residues
except Exception:  # the engine's own CLI without the plugin root on the path
    _residues = None


# NOTE(plugin): PyMOL's Undo recorder and the plugin's own scene building (16 Nov 2026).
_UNDO_ENABLED, _UNDO_PAUSED = 1, 3   # pymol.undo.UndoMode.Enable / .Pause (PyMOL >= 3.0)


def _undo_pause_state():
    """Pause bookkeeping shared by every copy of this module.

    The plugin imports this file twice (`PyPMNet_plugin.utils.visualize` from gui.py,
    `utils.visualize` from modeling.py), and the modeling runs in its own thread: module
    globals would give two counters that do not see each other. The state lives on the
    one `pymol.cmd` instead.
    """
    return cmd.__dict__.setdefault(
        "_pypmnet_undo_pause", {"lock": threading.RLock(), "depth": 0, "saved": None})


@contextlib.contextmanager
def pymol_undo_paused():
    """Pause PyMOL's Undo recorder while the plugin builds the scene; no-op without Undo.

    PyMOL 3 records commands for Edit > Undo. With the recorder on, deleting objects and
    creating others under the same names leaves objects in the object panel that the
    selector no longer knows ("Invalid selection name"), and `cmd.zoom` on such a name
    falls back to the default view, i.e. an empty viewer (PyMOL 3.1.4.1: 9 of 12 pose
    double clicks broken with Undo on, none with the drawing paused; a model scene built
    by `visualize_single` broke an object created before it). What the plugin draws (poses,
    model scenes, previews, temporary copies, feature edits driven by its own controls) is
    not a user edit to undo anyway: a Ctrl-Z on it would leave the plugin's controls
    describing something that is no longer on screen.

    Nested and concurrent blocks share one counter: the user's mode is saved by the first
    block in and restored by the last one out, and left alone when the recorder was not
    recording (disabled, or already paused, e.g. by PyMOL's own Contents panel). The
    user's undo history is kept; only what happens inside the block is not recorded.
    """
    if not hasattr(cmd, "undo_get_mode"):   # PyMOL without Undo (2.x, older open-source)
        yield
        return
    state = _undo_pause_state()
    with state["lock"]:
        if state["depth"] == 0:
            try:
                state["saved"] = cmd.undo_get_mode()
                if state["saved"] == _UNDO_ENABLED:
                    cmd.undo_mode(_UNDO_PAUSED)
            except Exception:                # the bookkeeping must never stop the drawing
                state["saved"] = None
        state["depth"] += 1
    try:
        yield
    finally:
        with state["lock"]:
            state["depth"] -= 1
            if state["depth"] == 0 and state["saved"] == _UNDO_ENABLED:
                try:
                    cmd.undo_mode(_UNDO_ENABLED)
                except Exception:
                    pass


def undo_paused(func):
    """Decorator: run `func` inside `pymol_undo_paused()`.

    Positional arguments beyond those `func` declares are dropped, as PyQt does for a slot
    connected to a signal with more arguments (`clicked(bool)` -> `def f(self)`). PyQt only
    drops them when the TypeError comes from the call itself, which a plain `*args`
    wrapper would hide, so without this the decorated slot would stop working.
    """
    params = inspect.signature(func).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        n_max = None
    else:
        n_max = sum(p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                               inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in params)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if n_max is not None:
            args = args[:n_max]
        with pymol_undo_paused():
            return func(*args, **kwargs)
    return wrapper

# NOTE(plugin): the active-site view (28 Oct 2026, request D). Only the residues
# near the binding site are drawn: within SITE_RADIUS_DEFAULT A of the reference
# ligand, or, without one, of the pharmacophore spheres themselves; plus every
# residue that carries a feature, whatever its distance, so the cutoff can never
# hide the residue behind a feature. The features are separate objects and are
# never touched by it.
SITE_RADIUS_DEFAULT = 5.0
# Labels: the node index on each pharmacophore sphere, the same number as in the
# plugin's list and in the object name (`…_point<index>`).
LABEL_SIZE = 18


class Visualize_ArgParser(argparse.ArgumentParser):
    def __init__(self):
        super().__init__('scoring')
        self.formatter_class = argparse.ArgumentDefaultsHelpFormatter
        self.add_argument('model', type=str, help='path to save pharmacophore model (.json | .pkl)')
        self.add_argument('-p', '--protein', type=str, help='path of protein file')
        self.add_argument('-l', '--ligand', type=str, help='path of reference ligand file')
        self.add_argument('-o', '--out', type=str, help='path of pymol session file (.pse)', required=True)
        self.add_argument('--prefix', type=str, help='prefix')


PHARMACOPHORE_COLOR_DICT = {
    'Hydrophobic': 'orange',
    'Aromatic': 'deeppurple',
    'Cation': 'blue',
    'Anion': 'red',
    'HBond_acceptor': 'magenta',
    'HBond_donor': 'cyan',
    'Halogen': 'yellow',
}

INTERACTION_COLOR_DICT = {
    'Hydrophobic': 'orange',
    'PiStacking_P': 'deeppurple',
    'PiStacking_T': 'deeppurple',
    'PiCation_lring': 'blue',
    'PiCation_pring': 'deeppurple',
    'HBond_ldon': 'magenta',
    'HBond_pdon': 'cyan',
    'SaltBridge_lneg': 'blue',
    'SaltBridge_pneg': 'red',
    'XBond': 'yellow',
}


def _residue_selection(protein_obj: str, ref) -> str:
    """PyMOL selection of one residue of `protein_obj` from a residues.ResidueRef."""
    resi = f"\\{ref.resi}" if ref.resi < 0 else str(ref.resi)
    parts = [protein_obj, f"resi {resi}{ref.icode}"]
    if ref.chain:
        parts.append(f"chain {ref.chain}")
    if ref.segi and ref.segi != ref.chain:
        parts.append(f"segi {ref.segi}")
    return "(" + " and ".join(parts) + ")"


def feature_residue_selection(protein_obj: str, model: PharmacophoreModel) -> str:
    """Selection of every residue that carries a feature of `model` ('' if unknown)."""
    if _residues is None:
        return ""
    try:
        refs = _residues.annotate_residues(model)
    except Exception:
        return ""
    seen, parts = set(), []
    for ref in refs.values():
        if ref.key in seen:
            continue
        seen.add(ref.key)
        parts.append(_residue_selection(protein_obj, ref))
    return " or ".join(parts)


# NOTE(plugin, 2 Dec 2026): display defaults asked by A. Paiardini.
#   - no hydrogen is drawn on the molecules the plugin shows (receptor site, reference
#     ligand, aligned hit); "Show hydrogens" in the feature panel puts back what was drawn
#     before: the polar hydrogens of the site, every hydrogen of the two ligands;
#   - the reference ligand as dark-grey lines and the aligned hit as sticks only, so the
#     hit stands out against the ligand the model came from. Set explicitly because the
#     user's own PyMOL settings decide what a newly loaded object shows (with
#     auto_show_lines on, a hit drawn with `show sticks` also kept its lines).
REFERENCE_LIGAND_COLOR = "grey40"
SHOW_HYDROGENS_DEFAULT = False


def _hydrogen_filter(selection: str, show_hydrogens: bool, polar_only: bool = False) -> str:
    """`selection` without the hydrogens that are not to be drawn."""
    if not show_hydrogens:
        return f"({selection}) and not hydro"
    if polar_only:
        return f"({selection}) and not (hydro and neighbor elem C)"
    return f"({selection})"


def style_reference_ligand(prefix: str, show_hydrogens: bool = SHOW_HYDROGENS_DEFAULT) -> bool:
    """Draw the reference ligand `<prefix>Ligand` as dark-grey lines.

    Returns False when the scene has no such object (a model built on a centre).
    """
    ligand = f"{prefix}Ligand"
    if ligand not in cmd.get_names("objects"):
        return False
    cmd.hide("everything", ligand)
    cmd.show("lines", _hydrogen_filter(ligand, show_hydrogens))
    cmd.color(REFERENCE_LIGAND_COLOR, ligand)
    return True


def style_aligned_hit(obj: str, show_hydrogens: bool = SHOW_HYDROGENS_DEFAULT) -> None:
    """Draw an aligned screening hit as sticks only, hydrogens per the switch."""
    cmd.hide("everything", obj)
    cmd.show("sticks", _hydrogen_filter(obj, show_hydrogens))


def site_selection(prefix: str, model: PharmacophoreModel, radius: float, has_ligand: bool) -> str:
    """The protein atoms the site view shows, as a PyMOL selection string.

    Residues within `radius` A of the ligand (`<prefix>Ligand`) or, without a
    ligand, of the pharmacophore spheres (`<prefix>point*`), united with every
    residue that carries a feature.
    """
    protein = f"{prefix}Protein"
    anchor = f"{prefix}Ligand" if has_ligand else f"{prefix}point*"
    near = f"byres (({protein}) within {float(radius):g} of ({anchor}))"
    carriers = feature_residue_selection(protein, model)
    return f"({near}) or ({carriers})" if carriers else near


def apply_site_view(
    prefix: str,
    model: PharmacophoreModel,
    radius: float,
    has_ligand: bool,
    show_hydrogens: bool = SHOW_HYDROGENS_DEFAULT,
) -> str:
    """Show only the site residues of `<prefix>Protein` as sticks; returns the selection used.

    Everything else of the protein object is hidden (the object stays, so the
    user can show more by hand). Hydrogens are not drawn, or only the polar ones
    when `show_hydrogens` is on (see SHOW_HYDROGENS_DEFAULT).
    """
    protein = f"{prefix}Protein"
    sel = site_selection(prefix, model, radius, has_ligand)
    cmd.hide('everything', protein)
    cmd.show('sticks', _hydrogen_filter(sel, show_hydrogens, polar_only=True))
    cmd.set('stick_transparency', 0.3, protein)
    return sel


def label_features(prefix: str, model: PharmacophoreModel):
    """Write each node's index on its pharmacophore sphere, as an ordinary label.

    The label is anchored to the sphere's pseudoatom and follows it; the only
    offset is along the viewing axis (`label_position` z, screen space), so the
    number sits on the front of its sphere instead of inside it, and never
    beside it.
    """
    for node in model.nodes:
        point_id = f'{prefix}point{node.index}'
        cmd.label(point_id, f'"{node.index}"')
        cmd.set('label_size', LABEL_SIZE, point_id)
        # White on the black background, outlined so it reads over a sphere too.
        cmd.set('label_color', 'white', point_id)
        cmd.set('label_outline_color', 'black', point_id)
        cmd.set('label_position', [0.0, 0.0, float(node.radius) + 1.0], point_id)


def disable_foreign_objects(prefix: str):
    """Switch off every object the model does not own (the user's own receptor,
    its ligand, anything else loaded), so the saved scene shows the site and the
    features alone. Nothing is deleted: the objects stay in the panel, disabled.
    """
    for name in cmd.get_names("objects"):
        if not name.startswith(prefix):
            cmd.disable(name)


def close_model_groups(prefix: str):
    """Fold the model's groups in PyMOL's object panel (the top group and its kinds)."""
    for name in cmd.get_names("group_objects"):
        if name.startswith(prefix) and not name.startswith(f"{prefix}NCI"):
            cmd.group(name, action='close')


@undo_paused
def visualize_single(
    model: PharmacophoreModel,
    protein_path: str | None,
    ligand_path: str | None,
    prefix: str,
    save_path: str,
    site_radius: float = SITE_RADIUS_DEFAULT,
):
    
    # pymol.pymol_argv = ['pymol', '-pcq']
    # # pymol.finish_launching(args=['pymol', '-pcq', '-K'])
    # pymol.cmd.reinitialize()
    # pymol.cmd.feedback('disable', 'all', 'everything')
    # from pymol import cmd
    prefix = f'{prefix}_' if prefix else ''

    # NOTE: Draw Molecule
    if protein_path:
        cmd.load(protein_path)
        print('[VISUALIZE] Protein PATH: '+ str(protein_path))
    else:
        with tempfile.TemporaryDirectory() as direc:
            protein_path = f'{direc}/pocket.pdb'
            with open(protein_path, 'w') as w:
                w.write(model.pocket_pdbblock)
            cmd.load(protein_path)
    cmd.set_name(os.path.splitext(os.path.basename(protein_path))[0], f'{prefix}Protein')
    # Strip het atoms from THIS protein copy only. An unqualified `remove('hetatm')`
    # applies to every object in the session: run from the plugin (where the user's
    # own structure is loaded) it silently deleted their ligands, ions and waters.
    cmd.remove(f'{prefix}Protein and hetatm')

    if ligand_path:
        cmd.load(ligand_path)
        print('[VISUALIZE] Ligand PATH: '+ str(ligand_path))
        cmd.set_name(os.path.splitext(os.path.basename(ligand_path))[0], f'{prefix}Ligand')

    # NOTE: Pharmacophore Model
    # Pre-create the group hierarchy so that every object lands in an existing
    # parent the moment it is added, avoiding "Invalid parent for rec" warnings
    # from PyMOL's object-panel model.
    interaction_types = dict.fromkeys(node.interaction_type for node in model.nodes)
    cmd.group(f'{prefix}Model')
    for interaction_type in interaction_types:
        cmd.group(f'{prefix}{interaction_type}')
        cmd.group(f'{prefix}Model', f'{prefix}{interaction_type}')
    for node in model.nodes:
        result_id = f'{prefix}NCI{node.index}'
        cmd.group(result_id)
        cmd.group(f'{prefix}{node.interaction_type}', result_id)

    nci_dict = {}
    for node in model.nodes:
        hotspot_color = INTERACTION_COLOR_DICT[node.interaction_type]
        pharmacophore_color = PHARMACOPHORE_COLOR_DICT[node.type]
        hotspot_id = f'{prefix}hotspot{node.index}'
        cmd.pseudoatom(hotspot_id, pos=node.hotspot_position, color=hotspot_color)
        cmd.set('sphere_color', hotspot_color, hotspot_id)

        pharmacophore_id = f'{prefix}point{node.index}'
        cmd.pseudoatom(pharmacophore_id, pos=node.center, color=hotspot_color)
        cmd.set('sphere_color', pharmacophore_color, pharmacophore_id)
        cmd.set('sphere_scale', node.radius, pharmacophore_id)

        interaction_id = f'{prefix}interaction{node.index}'
        cmd.distance(interaction_id, hotspot_id, pharmacophore_id)
        cmd.set('dash_color', pharmacophore_color, interaction_id)

        result_id = f'{prefix}NCI{node.index}'
        cmd.group(result_id, f'{hotspot_id} {pharmacophore_id} {interaction_id}')
        nci_dict.setdefault(node.interaction_type, []).append(result_id)

    for interaction_type, nci_list in nci_dict.items():
        cmd.group(f'{prefix}{interaction_type}', " ".join(nci_list))
        cmd.group(f'{prefix}Model', f'{prefix}{interaction_type}')

    cmd.set('cartoon_transparency', 0.6, f'{prefix}Protein')
    cmd.color('gray90', f'{prefix}Protein and (name C*)')

    cmd.set('sphere_scale', 0.3, '*hotspot*')
    cmd.set('sphere_transparency', 0.2, '*point*')
    cmd.set('dash_gap', 0.2, '*interaction*')
    cmd.set('dash_length', 0.4, '*interaction*')
    cmd.hide('label', '*interaction*')

    # NOTE(plugin): black background (Elisa, 4 Nov 2026), PyMOL's own default.
    cmd.bg_color('black')
    # NOTE(plugin): the site view instead of the whole protein as sticks, the
    # node index on every sphere, and the groups folded in the object panel.
    apply_site_view(prefix, model, site_radius, has_ligand=bool(ligand_path))
    style_reference_ligand(prefix)
    cmd.show('sphere', f'{prefix}Model')
    cmd.show('dash', f'{prefix}Model')
    label_features(prefix, model)
    cmd.disable(f'{prefix}Protein')
    cmd.enable(f'{prefix}Protein')
    # Run from the plugin, the session also holds the receptor the user loaded,
    # drawn whole: switch it (and anything else foreign) off, or the site view
    # is just drawn over the full protein.
    disable_foreign_objects(prefix)
    close_model_groups(prefix)

    cmd.save(save_path)


@undo_paused
def visualize_multiple(
    model_dict: dict[str, tuple[PharmacophoreModel, str]],
    protein_path: str,
    pdb: str,
    save_path: str,
):
    pymol.pymol_argv = ['pymol', '-pcq']
    pymol.finish_launching(args=['pymol', '-pcq', '-K'])
    cmd.reinitialize()
    cmd.feedback('disable', 'all', 'everything')

    # NOTE: Draw Molecule
    cmd.load(protein_path)
    cmd.set_name(os.path.splitext(os.path.basename(protein_path))[0], pdb)
    # Scoped like in visualize_single: harmless here (reinitialize() just emptied
    # the session) but it must not depend on that to be safe.
    cmd.remove(f'{pdb} and hetatm')

    for prefix, (model, ligand_path) in model_dict.items():
        if ligand_path:
            cmd.load(ligand_path)
            cmd.set_name(os.path.splitext(os.path.basename(ligand_path))[0], f'{prefix}_Ligand')

        # NOTE: Pharmacophore Model
        interaction_types = dict.fromkeys(node.interaction_type for node in model.nodes)
        cmd.group(f'{prefix}_Model')
        for interaction_type in interaction_types:
            cmd.group(f'{prefix}_{interaction_type}')
            cmd.group(f'{prefix}_Model', f'{prefix}_{interaction_type}')
        for node in model.nodes:
            result_id = f'{prefix}_NCI{node.index}'
            cmd.group(result_id)
            cmd.group(f'{prefix}_{node.interaction_type}', result_id)

        nci_dict = {}
        for node in model.nodes:
            hotspot_color = INTERACTION_COLOR_DICT[node.interaction_type]
            pharmacophore_color = PHARMACOPHORE_COLOR_DICT[node.type]
            hotspot_id = f'{prefix}_hotspot{node.index}'
            cmd.pseudoatom(hotspot_id, pos=node.hotspot_position, color=hotspot_color)
            cmd.set('sphere_color', hotspot_color, hotspot_id)

            pharmacophore_id = f'{prefix}_point{node.index}'
            cmd.pseudoatom(pharmacophore_id, pos=node.center, color=hotspot_color)
            cmd.set('sphere_color', pharmacophore_color, pharmacophore_id)
            cmd.set('sphere_scale', node.radius, pharmacophore_id)

            interaction_id = f'{prefix}_interaction{node.index}'
            cmd.distance(interaction_id, hotspot_id, pharmacophore_id)
            cmd.set('dash_color', pharmacophore_color, interaction_id)

            result_id = f'{prefix}_NCI{node.index}'
            cmd.group(result_id, f'{hotspot_id} {pharmacophore_id} {interaction_id}')
            nci_dict.setdefault(node.interaction_type, []).append(result_id)

        for interaction_type, nci_list in nci_dict.items():
            cmd.group(f'{prefix}_{interaction_type}', " ".join(nci_list))
            cmd.group(f'{prefix}_Model', f'{prefix}_{interaction_type}')
        cmd.group(prefix, f'{prefix}_Model {prefix}_Ligand')

    cmd.set('stick_transparency', 0.6, pdb)
    cmd.set('cartoon_transparency', 0.6, pdb)
    cmd.color('gray90', f'{pdb} and (name C*)')

    cmd.set('sphere_scale', 0.3, '*hotspot*')
    cmd.set('sphere_transparency', 0.2, '*point*')
    cmd.set('dash_gap', 0.2, '*interaction*')
    cmd.set('dash_length', 0.4, '*interaction*')
    cmd.hide('label', '*interaction*')

    cmd.bg_color('white')
    cmd.show('sphere', '*Model')
    cmd.show('dash', '*Model')
    cmd.show('sticks', f'({pdb}) and not hydro')
    for prefix in model_dict:  # NOTE(plugin, 2 Dec 2026): same display as visualize_single
        style_reference_ligand(f'{prefix}_')
    cmd.disable(pdb)
    cmd.enable(pdb)
    cmd.save(save_path)


if __name__ == '__main__':
    parser = Visualize_ArgParser()
    args = parser.parse_args()
    visualize_single(
        PharmacophoreModel.load(args.model),
        args.protein,
        args.ligand,
        args.prefix,
        args.out
    )

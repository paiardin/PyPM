"""Ranking of pharmacophore features and the default selection per residue. [PLUGIN]

Pure functions over model nodes, with no Qt and no PyMOL, so the rule can be
tested on its own and reused by the feature list (gui.py) and by anything that
writes a model for screening.

Decisions of 28 October 2026 (PLAN_2026-10-28_feature_list_redesign.md, section 5):

- Hierarchy (decision 2): salt bridge, H-bond acceptor, H-bond donor, parallel
  stacking, T-shaped stacking, cation-pi, halogen bond, hydrophobic.
- Within a residue (decision 3, revised by Elisa on 28 Oct 2026): the features
  the reference ligand actually makes (`ligand_status == "match"`) come first,
  then the hierarchy rank, then the network score; the node index last, so the
  order is total and stable.
- Default selection (decision 1): with a reference ligand, the first feature of
  every residue is selected and the rest are not (and, since one checkbox means
  both "shown in PyMOL" and "in the screened model", they are also left out of
  the screening until ticked). Without a reference ligand nothing is ranked away:
  every feature is selected, as before.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

# Interaction type -> rank (1 = highest priority). Both salt-bridge kinds share rank
# 1 and both cation-pi kinds rank 6: they are the same chemistry seen from either side.
RANK: dict[str, int] = {
    "SaltBridge_lneg": 1,
    "SaltBridge_pneg": 1,
    "HBond_pdon": 2,     # protein donor: the ligand brings the acceptor
    "HBond_ldon": 3,     # protein acceptor: the ligand brings the donor
    "PiStacking_P": 4,
    "PiStacking_T": 5,
    "PiCation_lring": 6,
    "PiCation_pring": 6,
    "XBond": 7,
    "Hydrophobic": 8,
}
UNRANKED = max(RANK.values()) + 1  # an interaction type this table does not know

# Short names for the rows of the feature list (gui.py); the key vocabulary is the
# engine's `interaction_type`.
INTERACTION_LABELS: dict[str, str] = {
    "SaltBridge_lneg": "salt bridge (ligand anion)",
    "SaltBridge_pneg": "salt bridge (ligand cation)",
    "HBond_pdon": "H-bond acceptor",
    "HBond_ldon": "H-bond donor",
    "PiStacking_P": "π-stacking, parallel",
    "PiStacking_T": "π-stacking, T-shaped",
    "PiCation_lring": "cation–π (ligand ring)",
    "PiCation_pring": "cation–π (ligand cation)",
    "XBond": "halogen bond",
    "Hydrophobic": "hydrophobic",
}


# NOTE(plugin, 2 Dec 2026): the "Select by interaction type" panel of the feature list
# (gui.py) groups the features by the LIGAND-side pharmacophore type (`node.type`): the
# type that colours the sphere in PyMOL and the swatch in the list. Panel order: charged
# first, then H-bonds, aromatic, halogen and hydrophobic, as in the hierarchy above. The
# engine's interaction types fall into them as follows: Cation = salt bridge and cation-pi
# with the ligand cation; Anion = salt bridge with the ligand anion; H-bond donor/acceptor =
# the ligand's side of the H-bond; Aromatic = both stackings and cation-pi on the ligand ring.
PHARMACOPHORE_TYPES: dict[str, str] = {
    "Cation": "Cation\u207a",
    "Anion": "Anion\u207b",
    "HBond_donor": "H-bond donor",
    "HBond_acceptor": "H-bond acceptor",
    "Aromatic": "Aromatic",
    "Halogen": "Halogen",
    "Hydrophobic": "Hydrophobic",
}


def _field(node: Any, name: str, default=None):
    if isinstance(node, dict):
        return node.get(name, default)
    return getattr(node, name, default)


def rank(node: Any) -> int:
    """The hierarchy rank of a node (or state dict); unknown types rank last."""
    return RANK.get(str(_field(node, "interaction_type")), UNRANKED)


def interaction_label(node: Any) -> str:
    kind = str(_field(node, "interaction_type"))
    return INTERACTION_LABELS.get(kind, kind)


def pharmacophore_type(node: Any) -> str:
    """The ligand-side pharmacophore type of a node (`type`), '' when it has none."""
    return str(_field(node, "type", "") or "")


def type_label(kind: str) -> str:
    """Panel label of a pharmacophore type; an unknown type shows as it is."""
    return PHARMACOPHORE_TYPES.get(kind, kind or "other")


def type_order(kind: str) -> int:
    """Position of a pharmacophore type in the panel; unknown types go last."""
    keys = list(PHARMACOPHORE_TYPES)
    return keys.index(kind) if kind in keys else len(keys)


def sort_key(node: Any) -> tuple[int, int, float, int]:
    """Order within a residue: ligand match first, then rank, score descending, index."""
    matched = 0 if _field(node, "ligand_status") == "match" else 1
    score = float(_field(node, "score", 0.0) or 0.0)
    return (matched, rank(node), -score, int(_field(node, "index")))


def order_nodes(nodes: Iterable[Any]) -> list:
    """The nodes of one residue in display order (best first)."""
    return sorted(nodes, key=sort_key)


def has_reference_ligand(nodes: Iterable[Any]) -> bool:
    """True when the model was tagged against a reference ligand (any node carries a status)."""
    return any(_field(node, "ligand_status") is not None for node in nodes)


def default_selection(
    nodes: Iterable[Any],
    residue_of: Mapping[int, Any],
    with_ligand: bool | None = None,
) -> set[int]:
    """Node indices selected by default.

    `residue_of` maps node index -> anything hashable that identifies the residue
    (a `residues.ResidueRef.key`, or the ResidueRef itself). A node absent from it
    has no residue and is always selected. `with_ligand` overrides the detection
    from the nodes' tags (None = detect).
    """
    nodes = list(nodes)
    if with_ligand is None:
        with_ligand = has_reference_ligand(nodes)
    all_indices = {int(_field(n, "index")) for n in nodes}
    if not with_ligand:
        return all_indices
    groups: dict[Any, list] = {}
    selected: set[int] = set()
    for node in nodes:
        index = int(_field(node, "index"))
        residue = residue_of.get(index)
        if residue is None:
            selected.add(index)
            continue
        key = getattr(residue, "key", residue)
        groups.setdefault(key, []).append(node)
    for members in groups.values():
        selected.add(int(_field(order_nodes(members)[0], "index")))
    return selected

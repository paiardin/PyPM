from __future__ import annotations

import json
import os
import pickle
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from openbabel import pybel

from .scoring.graph_match import GraphMatcher
from .scoring.ligand import Ligand
from .scoring.ligand_utils import get_pharmacophore_nodes
from .utils import protein_rings as PR

if TYPE_CHECKING:
    # NOTE(plugin): upstream imports this at module level, and `pmnet.typing` imports
    # torch. `HotspotInfo` is only used here as an annotation (this module has
    # `from __future__ import annotations`, so it is never evaluated): `create()` reads
    # the hotspot attributes by name and is called from `module.py`, which imports torch
    # itself. Keeping the import type-only means a screening worker never loads torch:
    # measured 4 Nov 2026 in PyMOL's python, a worker drops from 247 MB to 79 MB RSS and
    # its import from 1.9 s to 0.9 s, with identical scores. See `workers.WORKER_RSS_MB`.
    from .typing import HotspotInfo
from .utils.density_map import (
    DensityMapEdge,
    DensityMapGraph,
    DensityMapNode,
    DensityMapNodeCluster,
)

INTERACTION_TO_PHARMACOPHORE: dict[str, str] = {
    "Hydrophobic": "Hydrophobic",
    "PiStacking_P": "Aromatic",
    "PiStacking_T": "Aromatic",
    "PiCation_lring": "Aromatic",
    "PiCation_pring": "Cation",
    "HBond_pdon": "HBond_acceptor",
    "HBond_ldon": "HBond_donor",
    "SaltBridge_pneg": "Cation",
    "SaltBridge_lneg": "Anion",
    "XBond": "Halogen",
}


INTERACTION_TO_HOTSPOT: dict[str, str] = {
    "Hydrophobic": "Hydrophobic",
    "PiStacking_P": "Aromatic",
    "PiStacking_T": "Aromatic",
    "PiCation_lring": "Cation",
    "PiCation_pring": "Aromatic",
    "HBond_pdon": "HBond_donor",
    "HBond_ldon": "HBond_acceptor",
    "SaltBridge_pneg": "Anion",
    "SaltBridge_lneg": "Cation",
    "XBond": "Halogen",
}


class LigandRing:
    """One aromatic ring of the reference ligand: its atoms, centroid and plane normal."""

    __slots__ = ("coords", "centroid", "normal")

    def __init__(self, coords: NDArray):
        self.coords = np.asarray(coords, dtype=np.float32).reshape(-1, 3)
        centroid, normal = PR.ring_plane(self.coords)
        self.centroid = centroid.astype(np.float32)
        self.normal = normal

    def distance(self, pos: NDArray) -> float:
        """How close the ring comes to `pos`: its nearest atom, or its centroid if closer."""
        d_atoms = float(np.linalg.norm(self.coords - pos, axis=1).min())
        return min(d_atoms, float(np.linalg.norm(self.centroid - pos)))


def _read_ligand_features(
    ref_ligand_path: str | Path,
) -> tuple[NDArray[np.float32], dict[str, NDArray[np.float32]], list[LigandRing]]:
    """Reference-ligand geometry for non-destructive, type-aware tagging.

    Returns:
        heavy_coords: (M, 3) heavy-atom coordinates (Å) — ligand-occupancy check.
        feature_centers: {pharmacophore_type: (K, 3)} centers of the ligand's OWN
            pharmacophore features, keyed by the same 7-type vocabulary as ModelNode.type
            (Hydrophobic / Aromatic / Cation / Anion / HBond_donor / HBond_acceptor / Halogen).
        rings: the ligand's aromatic rings with atoms and plane normal (the
            "Aromatic" entry of feature_centers holds their centroids, in the same order).
    """
    extension = os.path.splitext(ref_ligand_path)[1]
    assert extension in [".sdf", ".pdb", ".mol2"], f"Unsupported ligand format: {extension}"
    pbmol = next(pybel.readfile(extension[1:], str(ref_ligand_path)))
    pbmol.removeh()
    heavy_coords = np.array([atom.coords for atom in pbmol.atoms], dtype=np.float32).reshape(-1, 3)
    feature_centers: dict[str, NDArray[np.float32]] = {}
    rings: list[LigandRing] = []
    if heavy_coords.shape[0] > 0:
        for typ, nodes in get_pharmacophore_nodes(pbmol).items():
            if nodes:
                feature_centers[typ] = np.array(
                    [node.get_center(heavy_coords) for node in nodes], dtype=np.float32
                )
                if typ == "Aromatic":
                    rings = [LigandRing(heavy_coords[list(node.atom_indices)]) for node in nodes]
    return heavy_coords, feature_centers, rings


# NOTE(plugin): orientation thresholds for ring-ring stacking, PLIP's (Salentin et al.
# 2015): parallel when the planes are within 30 degrees, T-shaped from 50 degrees up.
# Between the two the geometry is neither, and no stacking node is matched.
PARALLEL_MAX_ANGLE = 30.0
TSHAPED_MIN_ANGLE = 50.0


# NOTE: Pickle-Friendly Object
class PharmacophoreModel:
    def __init__(self):
        self.pdbblock: str
        self.nodes: list[ModelNode]
        self.edges: list[ModelEdge]
        self.node_dict: dict[str, list[ModelNode]]
        self.node_cluster_dict: dict[str, list[ModelNodeCluster]]
        self.node_clusters: list[ModelNodeCluster]

    def scoring_pbmol(
        self,
        ligand_pbmol: pybel.Molecule,
        atom_positions: list[NDArray[np.float32]] | NDArray[np.float32],
        conformer_axis: int | None = None,
        weights: dict[str, float] | None = None,
    ) -> float:
        """Scoring Function

        Args:
            ligand_pbmol: pybel.Molecule
            atom_positions: list[NDArray[np.float32]] | NDArray[np.float32] | None
            conformer_axis: int | None
            weights: dict[str, float] | None

            i) conformer_axis is 0 or None
                atom_positions: (N_conformers, N_atoms, 3)
            ii) conformer_axis is 1
                atom_positions: (N_atoms, N_conformers, 3)
        """
        ligand = Ligand(ligand_pbmol, atom_positions, conformer_axis)
        return self._scoring(ligand, weights)

    def scoring_file(
        self,
        ligand_file: str | Path,
        weights: dict[str, float] | None = None,
        num_conformers: int | None = None,
    ) -> float:
        ligand = Ligand.load_from_file(ligand_file, num_conformers)
        return self._scoring(ligand, weights)

    def scoring_file_detail(
        self,
        ligand_file: str | Path,
        weights: dict[str, float] | None = None,
        num_conformers: int | None = None,
    ):
        """Like `scoring_file`, but returns a `ScoreDetail` (mean, best, count, truncated).

        One tree run, two reductions: the extra numbers are essentially free, and they are
        what makes a ranking readable — the mean alone hides how many conformers it was
        divided by.
        """
        ligand = Ligand.load_from_file(ligand_file, num_conformers)
        return GraphMatcher(self, ligand, weights).run_detail()

    def scoring_file_detail_match(
        self,
        ligand_file: str | Path,
        weights: dict[str, float] | None = None,
        num_conformers: int | None = None,
    ):
        """`scoring_file_detail` plus the ligand and the winning pairing. [PLUGIN]

        Returns `(ligand, detail, match)` from ONE tree run: `detail` is the same
        `ScoreDetail`, `match` is what `GraphMatcher.run_detail_match` documents, and the
        `Ligand` is handed back so the caller can pose its conformer (the bump check in
        `pose.py`) without reading the file a second time.
        """
        ligand = Ligand.load_from_file(ligand_file, num_conformers)
        detail, match = GraphMatcher(self, ligand, weights).run_detail_match()
        return ligand, detail, match

    def scoring_file_detail_candidates(
        self,
        ligand_file: str | Path,
        weights: dict[str, float] | None = None,
        num_conformers: int | None = None,
    ):
        """`scoring_file_detail_match` plus every pairing of the run, for the pose search. [PLUGIN]

        Returns `(ligand, detail, match, candidates)`; see
        `GraphMatcher.run_detail_candidates`. `detail` and `match` are the same objects
        `scoring_file_detail_match` would return.
        """
        ligand = Ligand.load_from_file(ligand_file, num_conformers)
        detail, match, candidates = GraphMatcher(self, ligand, weights).run_detail_candidates()
        return ligand, detail, match, candidates

    def scoring_smiles(
        self,
        ligand_smiles: str,
        num_conformers: int,
        weights: dict[str, float] | None = None,
    ) -> float:
        ligand = Ligand.load_from_smiles(ligand_smiles, num_conformers)
        return self._scoring(ligand, weights)

    def _scoring(
        self,
        ligand: Ligand,
        weights: dict[str, float] | None = None,
    ) -> float:
        return GraphMatcher(self, ligand, weights).run()

    def best_alignment(self, ligand: Ligand, weights: dict[str, float] | None = None):
        """Best ligand->model cluster correspondence + conformer (for visualization).

        Returns (pairs, conformer_id, score) or None — see GraphMatcher.best_match.
        Use the SAME weights as the screening run for a pose faithful to the score.
        """
        return GraphMatcher(self, ligand, weights).best_match()

    def best_alignment_file(
        self,
        ligand_file: str | Path,
        weights: dict[str, float] | None = None,
        num_conformers: int | None = None,
    ):
        """Like best_alignment but from a file; returns (ligand, result)."""
        ligand = Ligand.load_from_file(ligand_file, num_conformers)
        return ligand, self.best_alignment(ligand, weights)

    @classmethod
    def create(
        cls,
        pdbblock: str,
        center: tuple[float, float, float] | NDArray,
        hotspot_infos: list[HotspotInfo],
        resolution: float = 0.5,
        size: int = 64,
    ):
        assert len(center) == 3
        if not isinstance(center, tuple):
            x, y, z = center.tolist()
            center = (x, y, z)
        graph = DensityMapGraph(center, resolution, size)
        provenance: dict[int, tuple[str | None, str | None]] = {}
        for node in hotspot_infos:
            x, y, z = node.position
            assert node.density_map is not None, "Density map must be provided for each hotspot."
            new_nodes = graph.add_node(
                node.nci_type,
                (x, y, z),
                float(node.score),
                node.density_map.numpy(),
            )
            # NOTE(plugin, 2 Dec 2026): carry "observed" (module.OBSERVED_RESCUE) to the nodes
            origin = getattr(node, "origin", None)
            if origin is not None:
                for new_node in new_nodes:
                    provenance[new_node.index] = (origin, getattr(node, "note", None))
        graph.setup()

        model = cls()
        model.pdbblock = pdbblock
        model.nodes = [ModelNode.create(model, node) for node in graph.nodes]
        for index, (origin, note) in provenance.items():
            model.nodes[index].origin = origin
            model.nodes[index].origin_note = note
        model.edges = [ModelEdge.create(model, edge) for edge in graph.edges]
        for node in model.nodes:
            node.setup()
        model.node_dict = {
            typ: [model.nodes[node.index] for node in node_list] for typ, node_list in graph.node_dict.items()
        }
        model.node_cluster_dict = {
            typ: [ModelNodeCluster.create(model, cluster) for cluster in cluster_list]
            for typ, cluster_list in graph.node_cluster_dict.items()
        }
        model.node_clusters = []
        for node_cluster_list in model.node_cluster_dict.values():
            model.node_clusters.extend(node_cluster_list)
        del graph
        return model

    # NOTE(plugin): non-destructive, opt-in ligand annotation. The model stays fully
    # structure-based (no node is removed and scoring is untouched); each node is only
    # labelled by its distance to the reference ligand. Tags are absent (None) unless a
    # reference ligand is supplied, i.e. they exist only when the user actually chooses one.
    #
    # The test is GEOMETRIC and per-node: the reach is the node's OWN radius (the ball drawn in
    # PyMOL, `point{index}`) plus a fixed skin, so a label always agrees with the picture — a
    # ball floating clear of the ligand can no longer read as "match". A flat tolerance could
    # not do that: the radii here are density-derived and vary 0.62-1.47 A (median 1.15) across
    # the 8 holo models in Results/, so one number is loose for the tight balls and tight for
    # the wide ones.
    #
    # SKIN = 0.5 A, i.e. the ball has to come within half an Angstrom of the feature rather than
    # strictly contain it. Zero skin is knife-edge at these radii: on 6oim/prova5 it turns a
    # pi-stacking node whose ring centroid sits 0.98 A away (ball 0.91) into "mismatch" over a
    # 0.07 A shortfall, and drops an H-bond acceptor node at 1.25 A (ball 0.94) by 0.24 A. Half
    # an Angstrom clears both without reaching the cases the ball plainly misses (the nearest
    # rejected node on that model is 1.55 A clear of its ball surface). The other direction --
    # letting the ball reach the ligand's van der Waals shell, ~+1.7 A -- is far too generous:
    # it puts 107/125 nodes on the ligand and re-admits exactly the floating balls this rule
    # exists to reject.
    def tag_nodes_by_ligand(
        self,
        ref_ligand_path: str | Path,
        skin: float = 0.5,
    ) -> PharmacophoreModel:
        """Non-destructive, type-aware ligand annotation (structure-based model unchanged).

        A node is "on the ligand" when the ball drawn for it in PyMOL (centre `node.center`,
        radius `node.radius`) touches the ligand, i.e. within `node.radius + skin` Å.

        For each node sets:
          - node.ligand_distance: Å to the nearest reference-ligand heavy atom.
          - node.ligand_status: one of
              "match"      -> the ball reaches a ligand feature of the SAME pharmacophore
                              type (the ligand actually satisfies this feature);
              "mismatch"   -> the ball reaches the ligand but only a non-matching group
                              (e.g. a phosphate under a hydrophobic point) — it does NOT
                              satisfy the feature;
              "unoccupied" -> the ball reaches no ligand atom at all (empty sub-pocket).
        Nothing is removed and scoring is untouched. node.type is already the ligand-side
        (complementary) type, so a same-name match is the correct chemical complementarity.

        Radius edits made in the GUI are applied before this runs, so the label follows the
        ball the user actually ends up seeing.

        Aromatic nodes (28 Oct 2026, request G). The ligand feature is a whole ring, not
        its centroid: the ball "reaches" a ring when it comes within `reach` of any ring
        ATOM (or of the centroid). For the two stacking kinds the orientation counts too,
        measured between the ligand ring plane and the plane of the protein ring behind the
        hotspot (rebuilt from `pdbblock`, utils/protein_rings.py):
          - PiStacking_P matches only a ring within PARALLEL_MAX_ANGLE (30 degrees) — a
            T-shaped or edge-to-face ring that reaches the ball is a "mismatch";
          - PiStacking_T, symmetrically, only a ring at TSHAPED_MIN_ANGLE (50 degrees) or more;
          - PiCation_lring (ligand ring against a protein cation) has no orientation rule.
        `node.ligand_ring_angle` keeps the angle (degrees, 0 = parallel) to the nearest ring
        that reaches the ball, or to the nearest ring at all when none does; None for every
        other node. If the protein ring cannot be rebuilt (hand-edited receptor), the
        orientation test is skipped and the reach test alone decides, as before.
        """
        heavy, feats, rings = _read_ligand_features(ref_ligand_path)
        if heavy.shape[0] == 0:
            return self
        protein_ring_list = PR.protein_rings(self.pdbblock or "") if rings else []
        for node in self.nodes:
            pos = np.asarray(node.center, dtype=np.float32)
            # How far the drawn ball reaches from its centre.
            reach = float(node.radius) + skin
            d_heavy = float(np.linalg.norm(heavy - pos, axis=1).min())
            node.ligand_distance = d_heavy
            node.ligand_ring_angle = None
            if node.type == "Aromatic":
                matched = self._aromatic_match(node, pos, reach, rings, protein_ring_list)
            else:
                same_type = feats.get(node.type)
                d_match = (
                    float(np.linalg.norm(same_type - pos, axis=1).min()) if same_type is not None else float("inf")
                )
                matched = d_match <= reach
            if matched:
                node.ligand_status = "match"
            elif d_heavy <= reach:
                node.ligand_status = "mismatch"
            else:
                node.ligand_status = "unoccupied"
        return self

    @staticmethod
    def _aromatic_match(node, pos, reach: float, rings: list[LigandRing], protein_ring_list) -> bool:
        """Reach + orientation test of one Aromatic node against the ligand's rings.

        Sets `node.ligand_ring_angle` as documented in `tag_nodes_by_ligand`.
        """
        if not rings:
            return False
        distances = [ring.distance(pos) for ring in rings]
        within = [i for i, d in enumerate(distances) if d <= reach]
        kind = node.interaction_type
        if kind not in ("PiStacking_P", "PiStacking_T"):
            return bool(within)
        protein_normal = PR.ring_normal_at(node.hotspot_position, protein_ring_list)
        if protein_normal is None:
            return bool(within)  # no plane to compare with: the reach test alone, as before
        angles = {i: PR.ring_angle(rings[i].normal, protein_normal) for i in range(len(rings))}
        if kind == "PiStacking_P":
            ok = [i for i in within if angles[i] <= PARALLEL_MAX_ANGLE]
            pick = min(within, key=angles.get) if within else int(np.argmin(distances))
        else:
            ok = [i for i in within if angles[i] >= TSHAPED_MIN_ANGLE]
            pick = max(within, key=angles.get) if within else int(np.argmin(distances))
        node.ligand_ring_angle = round(angles[pick], 1)
        return bool(ok)

    def save(self, save_path: str | Path):
        extension = os.path.splitext(save_path)[-1]
        state = self.__getstate__()
        if extension == ".pm":
            with open(save_path, "wb") as w:
                pickle.dump(state, w)
        elif extension == ".json":
            with open(save_path, "w") as w:
                json.dump(state, w, indent=2)
        else:
            raise NotImplementedError

    @classmethod
    def load(cls, save_path: str | Path):
        extension = os.path.splitext(save_path)[-1]
        if extension == ".pm":
            with open(save_path, "rb") as f:
                state = pickle.load(f)
        elif extension == ".json":
            with open(save_path) as f:
                state = json.load(f)
        else:
            raise NotImplementedError
        model = cls()
        model.__setstate__(state)
        return model

    def __getstate__(self):
        state = dict(
            pdbblock=self.pdbblock,
            nodes=[node.get_kwargs() for node in self.nodes],
            edges=[edge.get_kwargs() for edge in self.edges],
            node_cluster_dict={
                typ: [cluster.get_kwargs() for cluster in cluster_list]
                for typ, cluster_list in self.node_cluster_dict.items()
            },
            node_dict={typ: [node.index for node in nodes] for typ, nodes in self.node_dict.items()},
        )
        return state

    def __setstate__(self, state):
        self.pdbblock = state.get("pdbblock")
        self.nodes = [ModelNode(self, **kwargs) for kwargs in state["nodes"]]
        self.edges = [ModelEdge(self, **kwargs) for kwargs in state["edges"]]
        for node in self.nodes:
            node.setup()
        self.node_dict = {typ: [self.nodes[index] for index in indices] for typ, indices in state["node_dict"].items()}
        self.node_cluster_dict = {
            typ: [ModelNodeCluster(self, **kwargs) for kwargs in cluster_list]
            for typ, cluster_list in state["node_cluster_dict"].items()
        }
        self.node_clusters = []
        for node_cluster_list in self.node_cluster_dict.values():
            self.node_clusters.extend(node_cluster_list)


class ModelNodeCluster:
    def __init__(
        self,
        graph: PharmacophoreModel,
        cluster_type: str,
        node_indices: Iterable[int],
        node_types: Iterable[str],
        center: tuple[float, float, float],
        size: float,
    ):
        self.type: str = cluster_type
        self.nodes: set[ModelNode] = {graph.nodes[index] for index in node_indices}
        self.node_indices: set[int] = set(node_indices)
        self.node_types: set[str] = set(node_types)

        self.center: tuple[float, float, float] = center
        self.size: float = size

    @classmethod
    def create(cls, graph: PharmacophoreModel, cluster: DensityMapNodeCluster) -> ModelNodeCluster:
        return cls(
            graph,
            cluster.type,
            {node.index for node in cluster.nodes},
            {INTERACTION_TO_PHARMACOPHORE[node.type] for node in cluster.nodes},
            cluster.center,
            cluster.size,
        )

    def __repr__(self):
        return f"ModelCluster({self.type})[{self.nodes}]"

    def get_kwargs(self):
        return dict(
            cluster_type=self.type,
            node_indices=tuple(self.node_indices),
            node_types=tuple(self.node_types),
            center=self.center,
            size=self.size,
        )


class ModelNode:
    def __init__(
        self,
        graph: PharmacophoreModel,
        index: int,
        type: str,
        interaction_type: str,
        hotspot_position: tuple[float, float, float],
        score: float,
        center: tuple[float, float, float],
        radius: float,
        neighbor_edge_dict: dict[int, int],
        overlapped_nodes: list[int],
        ligand_status: str | None = None,
        ligand_distance: float | None = None,
        ligand_ring_angle: float | None = None,
        origin: str | None = None,
        origin_note: str | None = None,
    ):
        self.graph: PharmacophoreModel = graph
        self.index: int = index
        self.type: str = type
        self.interaction_type: str = interaction_type
        self.hotspot_position: tuple[float, float, float] = hotspot_position
        self.score: float = score
        self.center: tuple[float, float, float] = center
        self.radius: float = radius

        # NOTE(plugin): non-destructive ligand tags. None => no reference ligand was used.
        # ligand_status in {"match", "mismatch", "unoccupied"}. Pure metadata
        # (see PharmacophoreModel.tag_nodes_by_ligand); scoring ignores them.
        self.ligand_status: str | None = ligand_status
        self.ligand_distance: float | None = ligand_distance
        # Degrees between the ligand ring plane and the protein ring plane, for the
        # Aromatic nodes of a ligand-tagged model (see tag_nodes_by_ligand); else None.
        self.ligand_ring_angle: float | None = ligand_ring_angle
        # NOTE(plugin, 2 Dec 2026): "observed" when the node was added because the reference
        # ligand makes this interaction in the crystal (module.OBSERVED_RESCUE), with a
        # one-line note (residue, distance, network score, density source); None otherwise.
        # Pure metadata: scoring treats the node like any other of its type.
        self.origin: str | None = origin
        self.origin_note: str | None = origin_note

        self._neighbor_edge_dict: dict[int, int] = neighbor_edge_dict
        self._overlapped_nodes: list[int] = overlapped_nodes
        self.neighbor_edge_dict: dict[ModelNode, ModelEdge]
        self.overlapped_nodes: list[ModelNode]

    def setup(self):
        self.neighbor_edge_dict = {
            self.graph.nodes[int(node_index)]: self.graph.edges[
                edge_index
            ]  # json save key as str, so type conversion is needed.
            for node_index, edge_index in self._neighbor_edge_dict.items()
        }
        self.overlapped_nodes = [self.graph.nodes[node_index] for node_index in self._overlapped_nodes]

    @classmethod
    def create(cls, graph: PharmacophoreModel, node: DensityMapNode) -> ModelNode:
        x, y, z = node.center.tolist()
        center = (x, y, z)
        return cls(
            graph,
            node.index,
            INTERACTION_TO_PHARMACOPHORE[node.type],
            node.type,
            node.hotspot_position,
            node.score,
            center,
            node.radius,
            {neighbor.index: edge.index for neighbor, edge in node.neighbor_edge_dict.items()},
            [node.index for node in node.overlapped_nodes],
        )

    def __hash__(self):
        return self.index

    def get_kwargs(self):
        kwargs = dict(
            index=self.index,
            type=self.type,
            interaction_type=self.interaction_type,
            hotspot_position=self.hotspot_position,
            score=self.score,
            center=self.center,
            radius=self.radius,
            neighbor_edge_dict=self._neighbor_edge_dict,
            overlapped_nodes=self._overlapped_nodes,
        )
        # NOTE(plugin): only serialize ligand tags when present, so models built without a
        # reference ligand keep the exact upstream state format (regression-safe).
        if self.ligand_status is not None:
            kwargs["ligand_status"] = self.ligand_status
            kwargs["ligand_distance"] = self.ligand_distance
            if self.ligand_ring_angle is not None:
                kwargs["ligand_ring_angle"] = self.ligand_ring_angle
        if self.origin is not None:  # same rule: absent unless set
            kwargs["origin"] = self.origin
            kwargs["origin_note"] = self.origin_note
        return kwargs

    def __repr__(self):
        return f"ModelNode({self.index})[{self.type}]"


class ModelEdge:
    def __init__(
        self,
        graph: PharmacophoreModel,
        index: int,
        node_indices: tuple[int, int],
        edge_type: tuple[str, str],
        distance_mean: float,
        distance_std: float,
    ):
        self.graph: PharmacophoreModel = graph
        self.index: int = index
        self.nodes: tuple[ModelNode, ModelNode] = (
            self.graph.nodes[node_indices[0]],
            self.graph.nodes[node_indices[1]],
        )
        self.node_indices: tuple[int, int] = node_indices
        self.type: tuple[str, str] = edge_type
        self.distance_mean: float = distance_mean
        self.distance_std: float = distance_std

    @classmethod
    def create(cls, graph: PharmacophoreModel, edge: DensityMapEdge) -> ModelEdge:
        return cls(
            graph,
            edge.index,
            edge.node_indices,
            edge.type,
            edge.distance_mean,
            edge.distance_std,
        )

    def __hash__(self):
        return self.index

    def get_kwargs(self):
        return dict(
            index=self.index,
            node_indices=self.node_indices,
            edge_type=self.type,
            distance_mean=self.distance_mean,
            distance_std=self.distance_std,
        )

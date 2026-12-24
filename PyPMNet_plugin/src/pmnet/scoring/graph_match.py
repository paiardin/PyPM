from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .tree import ClusterMatchTreeRoot

# NOTE(plugin): which scoring kernel is in use, and why. [PLUGIN]
#
# Upstream wrote this as a bare `try/except Exception` with no message, so a missing numba
# silently downgraded every run to the numpy path. That is what happened in the PyMOL
# bundle, where numba is not installed: measured on 200 e-Drug3D molecules against the
# 1eve_E20 model, numpy took 75.8 ms per molecule against numba's 42.1 ms, a factor of
# 1.80, with 0/200 scores differing by more than 1e-3. A slowdown that announces nothing
# looks like the normal speed of the tool, which is why it went unnoticed for so long.
#
# The two kernels are numerically equivalent, so the fallback is correct; it is only slow.
# Nothing is printed at import time on purpose: `screening.py` spawns one worker process
# per CPU and every one of them would repeat the message. The caller logs `kernel_info()`
# once instead.
SCORING_KERNEL: str
SCORING_KERNEL_REASON: str | None
try:
    from .match_utils_numba import scoring_matching_pair, scoring_matching_self

    SCORING_KERNEL = "numba"
    SCORING_KERNEL_REASON = None
except Exception as _numba_import_error:  # pragma: no cover - depends on the interpreter
    from .match_utils import scoring_matching_pair, scoring_matching_self

    SCORING_KERNEL = "numpy"
    SCORING_KERNEL_REASON = f"{type(_numba_import_error).__name__}: {_numba_import_error}".strip()


def kernel_info() -> str:
    """One line naming the scoring kernel, for the screening log. [PLUGIN]"""
    if SCORING_KERNEL == "numba":
        return "Scoring kernel: numba (compiled)"
    return (
        "Scoring kernel: numpy FALLBACK - about 1.8x slower than numba, identical scores "
        f"({SCORING_KERNEL_REASON})"
    )


_PERCEPTION_WORDS = {
    "ph": "pH-dependent (plugin, 2 Dec 2026: charges of the ionisation state at pH {ph}, "
          "OpenBabel pH model + PyPMNet corrections, ionisation {version})",
    "legacy": "PharmacoNet original (PLIP's predicates; a guanine-like NH2 counts as a cation)",
    "corrected": "corrected (plugin, A18: aromatic amino-azines are not cations)",
    "refined": "refined (plugin, A18: as corrected, but basic diamino-azines keep the cation)",
}
_WEIGHT_WORDS = {
    "legacy": "PharmacoNet original (quadratic: a pair weighs the product of its two weights, "
              "doubling every weight multiplies the score by 4)",
    "linear": "linear (plugin, B3: a pair weighs the geometric mean of its two weights, "
              "doubling every weight doubles the score)",
}
_MATCH_WORDS = {
    "legacy": "PharmacoNet original (a model cluster may be matched by several ligand clusters)",
    "injective": "injective (plugin, B1: each model cluster is matched at most once per pairing)",
}
_SEARCH_WORDS = {
    "legacy": "PharmacoNet original (bounded; large ligands truncated)",
    "conformer_aware": "conformer-aware (plugin, A1a: upstream bound, no conformer left without a leaf)",
    "complete": "complete (plugin, A1a: every pairing explored, bounded by the node budget)",
}


def engine_info() -> list[str]:
    """The engine switches, one line each, for the screening log and the CLI. [PLUGIN]

    A CSV read months later must say which engine produced it: the validation of
    21 Oct 2026 showed the perception switch moving whole targets, and the default
    changed on 3 Nov 2026 (ligand_utils.PERCEPTION_MODE).
    """
    from . import ligand_utils, tree

    perception = ligand_utils.PERCEPTION_MODE
    search = tree.SEARCH_MODE
    words = _PERCEPTION_WORDS.get(perception, repr(perception) + " (unknown)")
    if perception == "ph":
        from . import ionization

        words = words.format(ph=ligand_utils.PERCEPTION_PH, version=ionization.IONIZATION_VERSION)
    elif perception in _PERCEPTION_WORDS:
        words += " -- typed on the neutral form"
    return [
        f"Ligand perception: {words}",
        f"Tree search: {_SEARCH_WORDS.get(search, repr(search) + ' (unknown)')}"
        + (f"; node budget {tree.NODE_BUDGET}" if search == "complete" else ""),
        f"Feature weights: {_WEIGHT_WORDS.get(WEIGHT_MODE, repr(WEIGHT_MODE) + ' (unknown, behaves as legacy)')}",
        f"Matching: {_MATCH_WORDS.get(tree.MATCH_MODE, repr(tree.MATCH_MODE) + ' (unknown, behaves as legacy)')}",
    ]


def engine_summary() -> str:
    """One short line for the settings dialog: which engine the run will use. [PLUGIN]"""
    from . import ligand_utils, tree

    perception = {"legacy": "PharmacoNet", "ph": f"pH {ligand_utils.PERCEPTION_PH:g}"}.get(
        ligand_utils.PERCEPTION_MODE, ligand_utils.PERCEPTION_MODE)
    search = {"legacy": "PharmacoNet"}.get(tree.SEARCH_MODE, tree.SEARCH_MODE)
    weights = "" if WEIGHT_MODE == "legacy" else f", {WEIGHT_MODE} weights"
    matching = "" if tree.MATCH_MODE == "legacy" else f", {tree.MATCH_MODE} matching"
    return f"{perception} ligand typing, {search} search{weights}{matching}"


if TYPE_CHECKING:
    from ..pharmacophore_model import (
        ModelNode,
        ModelNodeCluster,
        PharmacophoreModel,
    )

    from .ligand import Ligand, LigandGraph, LigandNode, LigandNodeCluster

    LigandClusterPair = tuple[LigandNodeCluster, LigandNodeCluster]
    ModelClusterPair = tuple[ModelNodeCluster, ModelNodeCluster]


# NOTE: Parameters
# --------------------------------------------------------------------------- #
# NOTE(plugin): how a feature weight enters the score (ledger B3)
# --------------------------------------------------------------------------- #
#
# The kernels (match_utils*.py) weight every pair of matched features by the PRODUCT of
# the two weights, and the normalisation that the code spells out (1/(W1*W2) times
# (W1*W2)/num_match) cancels, so the score is quadratic in the weights: doubling every
# weight multiplies the score by 4 (measured on 1iep_STI: 209.6 -> 838.6), and a user who
# doubles one weight quadruples the terms where that type sits at both ends. With the
# defaults a cation-cation distance therefore weighs 64 times a hydrophobic one, not 8.
#
#   "legacy"  upstream behaviour, bit-for-bit: the dialog's weights go to the kernels as
#             they are. Kept as the default until the DUD-E / DEKOIS benchmark has
#             measured the alternative; `tests/score_baseline.py --weight_mode`.
#   "linear"  the kernels receive the square root of each weight, so a pair weighs the
#             geometric mean of its two weights and the score is homogeneous of degree
#             one: doubling every weight doubles the score, and the defaults rank a
#             cation-cation distance 8 times a hydrophobic one, as the paper's "8 / 4 / 1"
#             reads. Changes every score, including the defaults' ranking; to be measured.
#
# The weights the caller passed stay in `GraphMatcher.weights` (logs, pose); only what
# reaches the kernels changes.
WEIGHT_MODE = "legacy"


def kernel_weights(weights: dict[str, float]) -> dict[str, float]:
    """The per-type weights as the kernels must see them under WEIGHT_MODE. [PLUGIN]"""
    if WEIGHT_MODE == "linear":
        return {k: math.sqrt(max(float(v), 0.0)) for k, v in weights.items()}
    return dict(weights)


DEFAULT_WEIGHTS: dict[str, float] = dict(
    Cation=8,
    Anion=8,
    Aromatic=4,
    HBond_donor=4,
    HBond_acceptor=4,
    Halogen=4,
    Hydrophobic=1,
)


def priority_fn(cluster: LigandNodeCluster):
    cluster_size_priority = -len(cluster.nodes)
    cluster_type = cluster.type
    atom_index = min(cluster.nodes[0].atom_indices)
    if cluster_type.startswith("Aromatic"):
        return (0, cluster_size_priority, 0, atom_index)
    elif cluster_type.startswith("Cation"):
        return (0, cluster_size_priority, 1, atom_index)
    elif cluster_type.startswith("Anion"):
        return (0, cluster_size_priority, 2, atom_index)
    elif cluster_type.startswith("HBond"):
        return (1, cluster_size_priority, 0, atom_index)
    elif cluster_type.startswith("Halogen"):
        return (1, cluster_size_priority, 1, atom_index)
    elif cluster_type.startswith("Hydrophobic"):
        return (1, cluster_size_priority, 2, atom_index)
    else:
        raise NotImplementedError


class ScoreDetail(NamedTuple):
    """What one scoring run can say about a molecule.

    `mean` is what upstream's `run()` returns, unchanged. `best` is the same per-conformer
    vector reduced with a maximum instead of a mean — the statistic the PharmacoNet paper
    reports using for screening ("the top graph matching score among the conformers",
    arXiv:2310.00681 §3.1), and the one the plugin ranks on. `num_conformers` is the
    ensemble size, and `truncated` says the search hit its node budget (see
    `tree.NODE_BUDGET`).
    """

    mean: float
    best: float
    num_conformers: int
    truncated: bool
    # [PLUGIN] ingredients of a size- or coverage-aware ranking (ranking.py, ledger B5/B6):
    # the heavy-atom count, the ligand clusters that entered the search (at most 20, B5),
    # the pairs of the best pairing, and the weighted fraction of the MODEL's clusters that
    # pairing matched. Defaults keep the four-field constructions valid.
    n_heavy: int = 0
    n_clusters: int = 0
    n_matched: int = 0
    coverage: float = 0.0


class GraphMatcher:
    def __init__(
        self,
        model: PharmacophoreModel,
        ligand: Ligand,
        weights: dict[str, float] | None = None,
    ):
        self.model_graph: PharmacophoreModel = model
        self.ligand_graph: LigandGraph = ligand.graph
        self.num_atoms = ligand.num_atoms
        self.num_rotatable_bonds = ligand.num_rotatable_bonds
        self.num_conformers = self.ligand_graph.num_conformers
        self.cluster_match_dict: dict[LigandNodeCluster, list[ModelNodeCluster]]
        self.ligand_cluster_list: list[LigandNodeCluster]
        self.node_match_dict: dict[
            tuple[LigandNodeCluster, ModelNodeCluster],
            list[tuple[LigandNode, list[ModelNode], NDArray[np.float32]]],
        ]
        self.weights: dict[str, float] = DEFAULT_WEIGHTS.copy()
        if weights is not None:
            self.weights.update(weights)
        self._kernel_weights: dict[str, float] = kernel_weights(self.weights)

    def setup(self):
        self.cluster_match_dict = self._get_cluster_match_dict()
        self.ligand_cluster_list = sorted(self.cluster_match_dict.keys(), key=priority_fn)
        self.ligand_cluster_list = self.ligand_cluster_list[:20]  # MAX DEPTH: 20
        self.node_match_dict = self._get_node_match_dict()
        self.matching_pair_scores_dict: dict[LigandClusterPair, dict[ModelClusterPair, tuple[float, ...]]] = (
            self._get_pair_scores()
        )

    def run(self) -> float:
        if len(self.ligand_graph.node_clusters) == 0:
            return 0
        self.setup()
        if len(self.ligand_cluster_list) == 0:
            return 0
        root_tree = self.run_tree()
        return self._run_average(root_tree)

    def run_detail(self) -> ScoreDetail:
        """Mean AND best conformer score, from ONE tree run.

        The two differ only in the final reduction over the same leaves, so reporting both
        costs a couple of comparisons rather than a second search. It matters because the
        mean is divided by the conformer count: a molecule that arrives with one conformer
        is scored on a single sample, one with ten on their average, and the two numbers
        are not comparable. The best-conformer score is not comparable either — it can
        only grow with sampling — but the two together, plus the count, say what the
        number actually rests on. `mean` stays bit-identical to `run()`.
        """
        return self.run_detail_match()[0]

    def run_detail_match(self):
        """`run_detail()` plus the pairing that produced `best`, from the SAME tree run.

        The scorer walks every leaf to reduce the per-conformer vector; `best_match()`
        walks the same leaves again, in a SECOND tree run, to keep the winning leaf instead
        of its number. Keeping it here costs one comparison per leaf and saves that second
        run — which is what makes a per-molecule pose, and the bump check built on it
        (`pose.py`), affordable during screening instead of only on double click.

        Returns `(ScoreDetail, match)`; `match` is `(pairs, conformer_id)` with `pairs` the
        `[(LigandNodeCluster, ModelNodeCluster), ...]` correspondence, or None when no leaf
        scores above zero. The numbers are exactly `run_detail`'s (same leaves, same
        reductions); the match is exactly `best_match`'s (first leaf in iteration order
        to reach the maximum, same strict `>` rule).
        """
        detail, match, _candidates = self._run_detail(collect=False)
        return detail, match

    def run_detail_candidates(self):
        """`run_detail_match()` plus EVERY positive (pairs, conformer, score) of the run. [PLUGIN]

        The pose search (`pose.pose_choice_report`) needs more than the winning leaf: the
        pairing that places the molecule the right way round is usually a lower-scoring
        one, since it matches fewer hotspots. This hands back all of them, in tree order,
        from the same single run — the scorer walks every leaf anyway, so collecting the
        pairings costs a list append per (leaf, conformer), nothing else. `detail` and
        `match` are bit-identical to `run_detail_match()`'s.

        Returns `(ScoreDetail, match, candidates)`; `candidates` is a list of
        `(pairs, conformer_id, score)` with `pairs` as in `match` (never empty, score > 0).
        """
        return self._run_detail(collect=True)

    def _run_detail(self, collect: bool):
        empty = ScoreDetail(0.0, 0.0, self.num_conformers, False, self.num_atoms, 0, 0, 0.0)
        if len(self.ligand_graph.node_clusters) == 0:
            return empty, None, []
        self.setup()
        if len(self.ligand_cluster_list) == 0:
            return empty, None, []
        root_tree = self.run_tree()
        scores = np.zeros(self.num_conformers)
        best_score, best_leaf, best_conformer = 0.0, None, None
        candidates = []
        for leaf in root_tree.iteration():
            leaf_pairs = None
            for conformer_id, _score in leaf.pair_scores.items():
                if _score > scores[conformer_id]:
                    scores[conformer_id] = _score
                if _score > best_score:
                    best_score, best_leaf, best_conformer = _score, leaf, conformer_id
                if collect and _score > 0:
                    if leaf_pairs is None:
                        leaf_pairs = [(lc, mc) for lc, mc in leaf.item.items() if mc is not None]
                    if leaf_pairs:
                        candidates.append((leaf_pairs, conformer_id, float(_score)))
        match = None
        pairs = []
        if best_leaf is not None:
            pairs = [(lc, mc) for lc, mc in best_leaf.item.items() if mc is not None]
            if pairs:
                match = (pairs, best_conformer)
        detail = ScoreDetail(
            float(np.mean(scores)),
            float(np.max(scores)),
            self.num_conformers,
            bool(getattr(root_tree, "truncated", False)),
            self.num_atoms,
            len(self.ligand_cluster_list),
            len(pairs),
            self.model_coverage([mc for _lc, mc in pairs]),
        )
        return detail, match, candidates

    def model_coverage(self, model_clusters) -> float:
        """Weighted fraction of the model's clusters among `model_clusters`. [PLUGIN]

        A cluster weighs the sum of its nodes' type weights (the caller's weights, not
        the kernel ones), so the hotspots the user asked to matter most count most. A
        cluster taken twice by a legacy pairing (tree.MATCH_MODE) counts once.
        """
        def weight(cluster) -> float:
            return sum(float(self.weights.get(node.type, 0.0)) for node in cluster.nodes)

        total = sum(weight(c) for c in self.model_graph.node_clusters)
        if total <= 0:
            return 0.0
        seen = {id(c) for c in model_clusters}
        return sum(weight(c) for c in self.model_graph.node_clusters if id(c) in seen) / total

    def _conformer_scores(self, root_tree):
        """Best match score per conformer: the vector every reduction starts from."""
        scores = np.zeros(self.num_conformers)
        for leaf in root_tree.iteration():
            for conformer_id, _score in leaf.pair_scores.items():
                if _score > scores[conformer_id]:
                    scores[conformer_id] = _score
        return scores

    def _run_average(self, root_tree) -> float:
        return float(np.mean(self._conformer_scores(root_tree)))

    def _run_max(self, root_tree) -> float:
        return max(leaf.max_score for leaf in root_tree.iteration())

    def run_tree(self) -> ClusterMatchTreeRoot:
        root_tree = ClusterMatchTreeRoot(
            self.ligand_cluster_list,
            self.cluster_match_dict,
            self.matching_pair_scores_dict,
            self.ligand_graph.num_conformers,
        )
        root_tree.run()
        return root_tree

    def best_match(self):
        """Return the single best (correspondence, conformer, score) for display.

        Mirrors run() but, instead of averaging the per-conformer best scores,
        finds the (leaf, conformer) with the highest match score and returns the
        ACTUAL ligand->model cluster correspondence that produced it.

        The correspondence is the same one the scorer explores, but the NUMBER is not the
        one in the results table: this is a maximum, the table shows a mean over
        conformers. The pose is therefore faithful to the molecule's BEST conformer, not
        to its average — which is what one wants to look at, but is worth knowing. The
        `best_conformer_score` column exists so the two can be compared instead of
        silently disagreeing. Returns None if there is no positive match.

        Returns:
            (pairs, conformer_id, score) where pairs is a list of
            (LigandNodeCluster, ModelNodeCluster), or None.
        """
        if len(self.ligand_graph.node_clusters) == 0:
            return None
        self.setup()
        if len(self.ligand_cluster_list) == 0:
            return None
        root_tree = self.run_tree()

        best_score, best_leaf, best_conformer = 0.0, None, None
        for leaf in root_tree.iteration():
            for conformer_id, score in leaf.pair_scores.items():
                if score > best_score:
                    best_score, best_leaf, best_conformer = score, leaf, conformer_id

        if best_leaf is None:
            return None
        pairs = [(lc, mc) for lc, mc in best_leaf.item.items() if mc is not None]
        if not pairs:
            return None
        return pairs, best_conformer, best_score

    def _get_cluster_match_dict(
        self,
    ) -> dict[LigandNodeCluster, list[ModelNodeCluster]]:
        cluster_match_dict: dict[LigandNodeCluster, list[ModelNodeCluster]] = {}
        ligand_graph, model_graph = self.ligand_graph, self.model_graph
        for ligand_cluster in ligand_graph.node_clusters:
            match_model_clusters = [
                model_cluster
                for model_cluster in model_graph.node_clusters
                if len(ligand_cluster.node_types.intersection(model_cluster.node_types)) > 0
            ]
            if len(match_model_clusters) > 0:
                cluster_match_dict[ligand_cluster] = match_model_clusters
        return cluster_match_dict

    def _get_node_match_dict(
        self,
    ) -> dict[
        tuple[LigandNodeCluster, ModelNodeCluster],
        list[tuple[LigandNode, list[ModelNode], NDArray[np.float32]]],
    ]:
        def __get_node_match(
            ligand_node: LigandNode, model_cluster: ModelNodeCluster
        ) -> tuple[LigandNode, list[ModelNode], NDArray[np.float32]]:
            match_model_nodes = [
                model_node for model_node in model_cluster.nodes if model_node.type in ligand_node.types
            ]
            weights = np.array(
                [self._kernel_weights[model_node.type] for model_node in match_model_nodes],
                dtype=np.float32,
            )
            return (ligand_node, match_model_nodes, weights)

        node_match_dict = {
            (ligand_cluster, model_cluster): [
                __get_node_match(ligand_node, model_cluster) for ligand_node in ligand_cluster.nodes
            ]
            for ligand_cluster, model_cluster_list in self.cluster_match_dict.items()
            for model_cluster in model_cluster_list
        }
        node_match_dict = {
            key: [
                (ligand_node, model_node_list, weights)
                for ligand_node, model_node_list, weights in node_matches
                if len(model_node_list) > 0
            ]
            for key, node_matches in node_match_dict.items()
        }
        return node_match_dict

    # NOTE: (Not Use) Code with Readability - same to _get_pair_scores().
    def _get_pair_scores_readability(
        self,
    ) -> dict[LigandClusterPair, dict[ModelClusterPair, tuple[float, ...]]]:
        matching_pair_scores_dict: dict[LigandClusterPair, dict[ModelClusterPair, tuple[float, ...]]] = {
            (ligand_cluster1, ligand_cluster2): {}
            for ligand_cluster1, ligand_cluster2 in itertools.combinations(self.ligand_cluster_list, 2)
        }

        NO_MATCH_SCORE = (-1,) * self.num_conformers
        for ligand_cluster1, ligand_cluster2 in itertools.combinations(self.ligand_cluster_list, 2):
            ligand_cluster_distance = np.linalg.norm(ligand_cluster1.center - ligand_cluster2.center, axis=-1)
            ligand_cluster_size = ligand_cluster1.size + ligand_cluster2.size

            model_cluster_list1, model_cluster_list2 = (
                self.cluster_match_dict[ligand_cluster1],
                self.cluster_match_dict[ligand_cluster2],
            )
            for model_cluster1, model_cluster2 in itertools.product(model_cluster_list1, model_cluster_list2):
                (x1, y1, z1), (x2, y2, z2) = (
                    model_cluster1.center,
                    model_cluster2.center,
                )
                model_cluster_distance = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
                model_cluster_size = model_cluster1.size + model_cluster2.size

                if (
                    min(np.abs(ligand_cluster_distance - model_cluster_distance) - ligand_cluster_size)
                    > model_cluster_size
                ):
                    pair_score = NO_MATCH_SCORE
                else:
                    node_match_list1 = self.node_match_dict[ligand_cluster1, model_cluster1]
                    node_match_list2 = self.node_match_dict[ligand_cluster2, model_cluster2]
                    pair_score = scoring_matching_pair(node_match_list1, node_match_list2, self.num_conformers)
                matching_pair_scores_dict[ligand_cluster1, ligand_cluster2][model_cluster1, model_cluster2] = pair_score

        for ligand_cluster in self.ligand_cluster_list:
            for model_cluster in self.cluster_match_dict[ligand_cluster]:
                node_match_list = self.node_match_dict[ligand_cluster, model_cluster]
                self_pair_score = scoring_matching_self(node_match_list, self.num_conformers)
                matching_pair_scores_dict[ligand_cluster, ligand_cluster][model_cluster, model_cluster] = (
                    self_pair_score
                )

        return matching_pair_scores_dict

    # NOTE: Efficient but bad-readable code
    def _get_pair_scores(
        self,
    ) -> dict[LigandClusterPair, dict[ModelClusterPair, tuple[float, ...]]]:
        NO_MATCH_SCORE = (-1,) * self.num_conformers

        def __get_score_dict_outer(
            ligand_cluster_pair: LigandClusterPair,
        ) -> dict[ModelClusterPair, tuple[float, ...]]:
            ligand_cluster1, ligand_cluster2 = ligand_cluster_pair
            if ligand_cluster1 is ligand_cluster2:
                return {
                    (model_cluster, model_cluster): scoring_matching_self(
                        self.node_match_dict[ligand_cluster1, model_cluster],
                        self.num_conformers,
                    )
                    for model_cluster in self.cluster_match_dict[ligand_cluster1]
                }
            else:
                ligand_cluster_distance = np.linalg.norm(ligand_cluster1.center - ligand_cluster2.center, axis=-1)
                ligand_cluster_size = ligand_cluster1.size + ligand_cluster2.size
                return {
                    model_cluster_pair: __get_score_dict_inner(
                        ligand_cluster_pair,
                        model_cluster_pair,
                        ligand_cluster_distance,
                        ligand_cluster_size,
                    )
                    for model_cluster_pair in itertools.product(
                        self.cluster_match_dict[ligand_cluster1],
                        self.cluster_match_dict[ligand_cluster2],
                    )
                }

        def __get_score_dict_inner(
            ligand_cluster_pair: LigandClusterPair,
            model_cluster_pair: ModelClusterPair,
            ligand_cluster_distance: NDArray[np.float32],
            ligand_cluster_size: NDArray[np.float32],
        ) -> tuple[float, ...]:
            ligand_cluster1, ligand_cluster2 = ligand_cluster_pair
            model_cluster1, model_cluster2 = model_cluster_pair
            (x1, y1, z1), (x2, y2, z2) = model_cluster1.center, model_cluster2.center
            model_cluster_distance = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
            model_cluster_size = model_cluster1.size + model_cluster2.size

            if min(np.abs(ligand_cluster_distance - model_cluster_distance) - ligand_cluster_size) > model_cluster_size:
                pair_score = NO_MATCH_SCORE
            else:
                node_match_list1 = self.node_match_dict[ligand_cluster1, model_cluster1]
                node_match_list2 = self.node_match_dict[ligand_cluster2, model_cluster2]
                pair_score = scoring_matching_pair(node_match_list1, node_match_list2, self.num_conformers)
            return pair_score

        matching_pair_scores_dict: dict[LigandClusterPair, dict[ModelClusterPair, tuple[float, ...]]] = {
            ligand_cluster_pair: __get_score_dict_outer(ligand_cluster_pair)
            for ligand_cluster_pair in itertools.combinations_with_replacement(self.ligand_cluster_list, 2)
        }
        return matching_pair_scores_dict

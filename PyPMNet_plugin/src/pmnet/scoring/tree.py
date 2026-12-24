from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

# --------------------------------------------------------------------------- #
# NOTE(plugin): how the «skip this ligand cluster» branch is decided
# --------------------------------------------------------------------------- #
#
# This is a deliberate departure from upstream PharmacoNet. With the default
# SEARCH_MODE the scores of larger ligands differ from upstream's; "legacy" is
# bit-for-bit upstream. See PyPMNet_Plugin_Description.md §10.
#
# The score is defined as a MAXIMUM over ligand->model assignments, so exploring only a
# subset of them can never overestimate it — it can only lose. Upstream bounded the search
# with `(self.num_matches + max_num_matches) < 5`: once a path had reached five matches,
# the alternative in which this cluster goes unmatched was not explored at all.
#
# `max_num_matches` is aggregated over ALL conformers, and that turns a bounding heuristic
# into two distinct defects, both measured:
#
#   1. Contamination. If ONE conformer reaches five matches along a path, the skip branch
#      is never created, and every conformer that needed it is left with no leaf at all —
#      so it scores exactly 0. Its score therefore depends on which OTHER conformers
#      happen to be in the file. Measured on imatinib over 10 conformers: nine of them
#      collapsed to 0.00 while scoring 45.9-111.5 when scored alone, and the mean fell
#      from 73.9 to 11.2.
#   2. Truncation. Even with a single conformer, a large ligand is scored on a fraction of
#      the assignments and misses much better ones. Measured with one conformer:
#      atorvastatin 66.4 -> 141.5 (+113%), an 8-mer peptide 134.7 -> 259.6 (+93%).
#
# Three modes, so the change is measurable instead of just asserted:
#
#   "legacy"          upstream behaviour, bit-for-bit. Kept for parity checks.
#   "conformer_aware" adds the skip branch whenever a conformer would otherwise be left
#                     without a leaf. Removes defect 1 and keeps the bounding heuristic.
#   "complete"        always adds it. Removes defect 2 as well, at the cost of a larger
#                     tree, and degrades to "conformer_aware" once NODE_BUDGET is spent.
#
# Molecules below ~23 heavy atoms are unaffected by any of this: verified bit-identical
# across 21 molecules and 5 models.
SEARCH_MODE = "complete"

# Nodes one molecule may create before "complete" degrades to "conformer_aware".
# Measured worst case in the reference set: a cyclic peptide at 104 288 nodes and 1.16 s.
# The budget leaves that intact and stops a pathological ligand from running away; when it
# bites, correctness is preserved (no conformer is left without a leaf) and the molecule is
# flagged as truncated instead of failing silently.
NODE_BUDGET = 200_000

# --------------------------------------------------------------------------- #
# NOTE(plugin): may two ligand clusters be matched to the SAME model cluster? (ledger B1)
# --------------------------------------------------------------------------- #
#
# Upstream never asks. When a path assigns model cluster M to a ligand cluster, the
# candidates of the remaining ligand clusters are filtered only by the validity of the
# pair score, so M stays available and is assigned again whenever two ligand clusters of
# the same type sit close together (two HBond groups, two aromatic rings...). Measured on
# 1iep_STI + imatinib: the winning leaf had two ligand HBond clusters on one model
# cluster, and 31 of 36 leaves were non-injective. The same hotspot is then counted
# twice, which favours molecules rich in repeated groups, and the pose built from the
# pairs (pose.py) receives two identical model points, so the Kabsch fit degenerates.
#
#   "legacy"     upstream behaviour, bit-for-bit. Default until the DUD-E / DEKOIS
#                benchmark has measured the alternative.
#   "injective"  a model cluster assigned on the path is removed from the candidates
#                of every deeper ligand cluster. The tree is a subset of the legacy one,
#                so no score can rise; molecules with no repeated groups are unchanged.
MATCH_MODE = "legacy"

if TYPE_CHECKING:
    from ..pharmacophore_model import ModelNodeCluster

    from .ligand import LigandNodeCluster

    LigandClusterPair = tuple[LigandNodeCluster, LigandNodeCluster]
    ModelClusterPair = tuple[ModelNodeCluster, ModelNodeCluster]


class ClusterMatchTree:
    def __init__(
        self,
        model_cluster: ModelNodeCluster | None,
        pair_scores: dict[int, float] | None,
        parent: ClusterMatchTree,
    ):
        self.level: int = parent.level + 1
        self.num_matches: int = parent.num_matches + (model_cluster is not None)
        self.parent: ClusterMatchTree = parent
        self.root: ClusterMatchTreeRoot = parent.root
        self.children: list[ClusterMatchTree] = []

        ligand_cluster: LigandNodeCluster = self.root.ligand_cluster_list[self.level]
        self.ligand_cluster: LigandNodeCluster = ligand_cluster
        self.model_cluster: ModelNodeCluster | None = model_cluster

        self.pair_scores: dict[int, float]
        if model_cluster is not None:
            assert pair_scores is not None
            self_pair_scores = self.root.matching_pair_scores_dict[ligand_cluster, ligand_cluster][
                model_cluster, model_cluster
            ]
            self.pair_scores = {
                conformer_id: parent.pair_scores[conformer_id] + self_pair_scores[conformer_id] + score
                for conformer_id, score in pair_scores.items()
            }
        else:
            self.pair_scores = parent.pair_scores

    @property
    def max_score(self) -> float:
        if self.num_matches == 0:
            return 0.0
        return max(self.pair_scores.values())

    @property
    def conformer_ids(self):
        return self.pair_scores.keys()

    def dfs_run(
        self,
        match_dict: dict[LigandNodeCluster, dict[ModelNodeCluster, dict[int, float]]],
    ) -> int:
        """recursive function

        Args:
            level: level of new node
            ligand_cluster: ligand cluster according to the level
            model_cluster_dict: candidate model cluster
                ModelCluster: {conformer_id: accumulate_score}
        """
        upd_match_dict: dict[LigandNodeCluster, dict[ModelNodeCluster, dict[int, float]]] = {}
        if self.model_cluster is not None:
            injective = self.root.match_mode == "injective"
            for ligand_cluster, model_cluster_dict in match_dict.items():
                upd_model_cluster_dict = {}
                matching_pair_scores_dict = self.root.matching_pair_scores_dict[self.ligand_cluster, ligand_cluster]
                for (
                    model_cluster,
                    conformer_pair_score_dict,
                ) in model_cluster_dict.items():
                    if injective and model_cluster is self.model_cluster:
                        continue  # NOTE(plugin, B1): taken on this path, see MATCH_MODE
                    pair_score_list: tuple[float, ...] = matching_pair_scores_dict[self.model_cluster, model_cluster]
                    # NOTE: Update Model Cluster list accoring to Validity of Pair (Use only Valid Conformer)
                    upd_conformer_pair_score_dict: dict[int, float] = {
                        conformer_id: total_score + pair_score_list[conformer_id]
                        for conformer_id, total_score in conformer_pair_score_dict.items()
                        if conformer_id in self.conformer_ids and pair_score_list[conformer_id] > 0
                    }
                    if len(upd_conformer_pair_score_dict) > 0:
                        upd_model_cluster_dict[model_cluster] = upd_conformer_pair_score_dict
                upd_match_dict[ligand_cluster] = upd_model_cluster_dict
        else:
            upd_match_dict = match_dict.copy()

        # NOTE: Add Child
        if self.level < len(self.root.ligand_cluster_list) - 1:
            child_ligand_cluster = self.root.ligand_cluster_list[self.level + 1]
            model_cluster_dict = upd_match_dict.pop(child_ligand_cluster)
            max_num_matches = 0
            covered: set[int] = set()
            for model_cluster, conformer_pair_score_dict in model_cluster_dict.items():
                child = self.add_child(model_cluster, conformer_pair_score_dict)
                num_matches = child.dfs_run(upd_match_dict)
                max_num_matches = max(num_matches, max_num_matches)
                # Which conformers this branch keeps alive. A conformer covered here
                # reaches a leaf by induction: a deeper level with nothing viable left for
                # it has an empty `model_cluster_dict`, which always gets a skip branch.
                covered |= set(conformer_pair_score_dict.keys())
            if self.add_skip_branch(model_cluster_dict, covered, max_num_matches):
                child = self.add_child(None, None)
                num_matches = child.dfs_run(upd_match_dict)
                max_num_matches = max(num_matches, max_num_matches)
            return max_num_matches + int(self.model_cluster is not None)
        else:
            return int(self.model_cluster is not None)

    def add_skip_branch(self, model_cluster_dict, covered: set[int], max_num_matches: int) -> bool:
        """Whether to explore leaving this ligand cluster unmatched. See SEARCH_MODE."""
        root = self.root
        if not model_cluster_dict:
            return True  # nothing to match: the skip branch is the only continuation
        if root.search_mode == "complete":
            if root.nodes_created < root.node_budget:
                return True
            root.truncated = True
        if root.search_mode in ("complete", "conformer_aware"):
            # A conformer alive here but kept by no branch would end up with no leaf, and
            # `_run_average` would read it as a hard 0.
            if set(self.conformer_ids) - covered:
                return True
        return (self.num_matches + max_num_matches) < 5

    def add_child(
        self,
        model_cluster: ModelNodeCluster | None,
        pair_score_dict: dict[int, float] | None,
    ):
        child = ClusterMatchTree(model_cluster, pair_score_dict, self)
        self.root.nodes_created += 1
        self.children.append(child)
        return child

    def delete(self):
        assert self.level >= 0
        self.parent.children.remove(self)
        del self

    @property
    def size(self) -> int:
        if len(self.children) == 0:
            return 1
        size = 0
        for node in self.children:
            size += node.size
        return size

    @property
    def key(self) -> list[ModelNodeCluster | None]:
        key = []
        node: ClusterMatchTree = self
        while node is not self.root:
            key.append(node.model_cluster)
            node = node.parent
        key.reverse()
        return key

    @property
    def item(self) -> dict[LigandNodeCluster, ModelNodeCluster | None]:
        node: ClusterMatchTree = self
        graph_match: dict[LigandNodeCluster, ModelNodeCluster | None] = {}
        while node is not self.root:
            graph_match[node.ligand_cluster] = node.model_cluster
            node = node.parent
        return graph_match

    def iteration(self, level: int | None = None) -> Iterator[ClusterMatchTree]:
        if level is not None:
            yield from self.iteration_level(level)
        else:
            yield from self.iteration_leaf()

    def iteration_level(self, level: int) -> Iterator[ClusterMatchTree]:
        assert self.level <= level
        if self.level < level:
            for node in self.children:
                yield from node.iteration_level(level)
        elif self.level == level:
            yield self

    def iteration_leaf(self) -> Iterator[ClusterMatchTree]:
        if len(self.children) > 0:
            for node in self.children:
                yield from node.iteration_leaf()
        else:
            yield self

    def __tree_repr__(self):
        repr = "  " * (self.level + 1) + f"- {self.model_cluster}"
        if len(self.children) > 0:
            repr += "  " * (self.level + 2)
            repr += f"(level {self.level + 1}) {self.children[0].ligand_cluster}\n"
            for child in self.children:
                repr += child.__tree_repr__()
            repr += "\n"
        return repr

    def __repr__(self):
        repr = ""
        tree = self
        while tree is not self.root:
            repr = f"({tree.ligand_cluster}, {tree.model_cluster})\n" + repr
            tree = tree.parent
        return repr


class ClusterMatchTreeRoot(ClusterMatchTree):
    def __init__(
        self,
        ligand_cluster_list: list[LigandNodeCluster],
        cluster_match_dict: dict[LigandNodeCluster, list[ModelNodeCluster]],
        matching_pair_score_dict: dict[LigandClusterPair, dict[ModelClusterPair, tuple[float, ...]]],
        num_conformers: int,
    ):
        self.root = self
        self.level: int = -1
        self.num_matches: int = 0
        self.num_conformers: int = num_conformers
        self.search_mode: str = SEARCH_MODE
        self.match_mode: str = MATCH_MODE
        self.node_budget: int = NODE_BUDGET
        self.nodes_created: int = 0
        # True when the budget ran out: the search was cut short, and saying so is the
        # whole point — the previous truncation was silent.
        self.truncated: bool = False
        self.children: list[ClusterMatchTree] = []
        self.ligand_cluster_list: list[LigandNodeCluster] = ligand_cluster_list
        self.cluster_match_dict: dict[LigandNodeCluster, list[ModelNodeCluster]] = cluster_match_dict
        self.matching_pair_scores_dict: dict[
            tuple[LigandNodeCluster, LigandNodeCluster],
            dict[tuple[ModelNodeCluster, ModelNodeCluster], tuple[float, ...]],
        ] = matching_pair_score_dict

        self.model_cluster = None
        self.pair_scores: dict[int, float] = {conformer_id: 0.0 for conformer_id in range(num_conformers)}

    def __repr__(self):
        repr = "Root\n"
        if len(self.children) > 0:
            repr += f"(level {self.level + 1}) {self.children[0].ligand_cluster}\n"
        for child in self.children:
            repr += child.__tree_repr__()
        return repr

    def run(self):
        match_dict = {
            ligand_cluster: {
                model_cluster: {conformer_id: 0.0 for conformer_id in range(self.num_conformers)}
                for model_cluster in self.cluster_match_dict[ligand_cluster]
            }
            for ligand_cluster in self.ligand_cluster_list
        }
        self.dfs_run(match_dict)

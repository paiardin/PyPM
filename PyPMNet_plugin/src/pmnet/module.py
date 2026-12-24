from __future__ import annotations

import logging
import os
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
import tqdm
from numpy.typing import NDArray
from omegaconf import OmegaConf
from openbabel import pybel
from torch import Tensor

from .data import constant as C
from .data import token_inference
from .data.objects import objects
from .data.parser import ProteinParser
from .network import build_model
from .network.detector import PharmacoNetModel
from .pharmacophore_model import (
    INTERACTION_TO_HOTSPOT,
    INTERACTION_TO_PHARMACOPHORE,
    PharmacophoreModel,
)
from .typing import HotspotInfo, MultiScaleFeature, PMNetAttr
from .utils.download_weight import download_pretrained_model
from .utils.smoothing import GaussianSmoothing

# NOTE(plugin): macOS only — belt-and-suspenders against the duplicate-OpenMP-runtime
# crash (pip torch's libiomp5 vs PyMOL's libomp). plugin.py sets OMP_NUM_THREADS=1
# before torch loads; this also caps torch's own intra-op pool in case the module is
# imported through a path that bypasses plugin.py. Single thread on CPU is slower but
# does not segfault. See plugin.py for the full note.
#
# This stays the default at import time on purpose: importing pmnet must never be the
# thing that makes PyMOL crash. The modeling raises it for the duration of one run via
# openmp_macos.modeling_threads() (see modeling.py), which only lifts the cap once dyld
# reports a single OpenMP runtime mapped in the running process.
if sys.platform == "darwin":
    torch.set_num_threads(1)

# NOTE(plugin): relative-score threshold for Hydrophobic hotspots (28 Oct 2026).
#
# Upstream keeps the top 15 % only (0.85, like H-bonds and halogen bonds), which on
# an aromatic gorge such as acetylcholinesterase (1eve) yields no hydrophobic
# feature at all, while stacking and salt bridges pass at 0.70. Elisa set 0.75.
#
#   0.85  upstream bit-for-bit (the extra pass below selects nothing)
#   0.75  default: carbons scoring in [0.75, 0.85) in the narrow cavity are added
#
# The extra hotspots are selected and segmented in a SEPARATE pass and appended
# after upstream's list (`_extra_hydrophobic_maps`), never merged into it: the
# mask head mixes the hotspots of one segmentation batch, so inserting them in
# token order (hydrophobic comes first) would re-batch and move every other node
# (measured: up to 1.06 A on 1eve). This way the upstream nodes stay identical
# and keep their indices, and the hydrophobic nodes take the indices after them.
HYDROPHOBIC_THRESHOLD = 0.75

# NOTE(plugin, 2 Dec 2026): observed polar interactions of the reference ligand.
#
# A network hotspot needs a top-30 % (salt bridge, cation-pi) or top-15 % (H-bond) score.
# On holo structures that drops interactions the crystal plainly shows: the bidentate
# ibuprofen-Arg120 salt bridge of 1EQG scores at the 43rd percentile and gets no sphere;
# over five holo models only 2/4 crystal salt bridges and 7/19 crystal H-bonds had a node.
# When the model is built from a reference ligand, the tokens it engages (`observed.py`,
# PLIP's criteria) are therefore added even below the threshold -- in a SEPARATE pass
# appended after the extra hydrophobic hotspots, like them, so every network node keeps
# its index. Each such node carries origin="observed" and a note naming the residue; the
# GUI marks it, and it can be unticked like any other feature. Its density is the
# network's own map when that map sits on the ligand group (within OBSERVED_MAX_SHIFT),
# else a sphere of OBSERVED_NODE_RADIUS on the ligand group itself.
# Default ON (user's choice, 2 Dec 2026). False reproduces the network-only model.
OBSERVED_RESCUE = True
OBSERVED_MAX_SHIFT = 1.5  # A, network density centre to the ligand group
OBSERVED_NODE_RADIUS = 1.0  # A, sphere used when the network density is empty or elsewhere

DEFAULT_FOCUS_THRESHOLD = 0.5
DEFAULT_BOX_THRESHOLD = 0.5
DEFAULT_SCORE_THRESHOLD = {
    "PiStacking_P": 0.7,  # Top 30%
    "PiStacking_T": 0.7,
    "SaltBridge_lneg": 0.7,
    "SaltBridge_pneg": 0.7,
    "PiCation_lring": 0.7,
    "PiCation_pring": 0.7,
    "XBond": 0.85,  # Top 15%
    "HBond_ldon": 0.85,
    "HBond_pdon": 0.85,
    "Hydrophobic": 0.85,
}


class PharmacoNet:
    def __init__(
        self,
        device: str | torch.device = "cpu",
        score_threshold: float | dict[str, float] | None = DEFAULT_SCORE_THRESHOLD,
        verbose: bool = True,
        molvoxel_library: str = "numba",
        weight_path: str | Path | None = None,
    ):
        """
        device: 'cpu' | 'cuda'
        score_threshold: float | dict[str, float] | None
            custom threshold to identify hotspots.
            For feature extraction, recommended value is '0.5'
        molvoxel_library: str
            If you want to use PharmacoNet in DL model training, recommend to use 'numpy'
        """
        # load parser
        assert molvoxel_library in ["numpy", "numba"]
        if molvoxel_library == "numba" and (not find_spec("numba")):
            molvoxel_library = "numpy"
        self.parser: ProteinParser = ProteinParser(molvoxel_library=molvoxel_library)

        # NOTE(plugin): default to the weights bundled with the plugin
        # (src/pmnet/weights/model.tar), so it works offline without a download.
        # Upstream 2.2.0 instead downloads to ~/.local/share/pmnet/pmnet.tar.
        if weight_path is None:
            weight_path = Path(__file__).parent / "weights" / "model.tar"
            if not weight_path.exists():
                download_pretrained_model(weight_path, verbose)
        else:
            weight_path = Path(weight_path)

        # build model
        # weights_only=False: this checkpoint is the plugin's own bundled,
        # trusted model.tar (or a download from the project's own release),
        # not arbitrary user input. It has to be False anyway -- the file
        # stores an OmegaConf config dict and score-distribution arrays
        # alongside the tensors, which torch's weights_only unpickler (the
        # default since torch 2.6) rejects. This is what removes the need for
        # the old torch<2.6 cap in dependencies.py (GPU detection fix, 28 Oct 2026).
        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
        config = OmegaConf.create(checkpoint["config"])
        model = build_model(config.MODEL)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        self.model: PharmacoNetModel = model.to(device)
        self.smoothing = GaussianSmoothing(kernel_size=5, sigma=0.5).to(device)
        self.score_distributions = {
            typ: np.array(distribution["focus"]) for typ, distribution in checkpoint["score_distributions"].items()
        }
        del checkpoint

        # thresholds
        self.focus_threshold: float = DEFAULT_FOCUS_THRESHOLD
        self.box_threshold: float = DEFAULT_BOX_THRESHOLD
        self.score_threshold: dict[str, float]
        if isinstance(score_threshold, dict):
            self.score_threshold = score_threshold
        elif isinstance(score_threshold, float):
            self.score_threshold = {typ: score_threshold for typ in C.INTERACTION_LIST}
        else:
            self.score_threshold = DEFAULT_SCORE_THRESHOLD

        if verbose:
            self.logger = logging.getLogger("PharmacoNet")
        else:
            self.logger = None

    @torch.no_grad()
    def run(
        self,
        protein_pdb_path: str | Path,
        ref_ligand_path: str | Path | None = None,
        center: tuple[float, float, float] | NDArray | None = None,
        skip_indices: list[int] | None = None,
        hotspot_position_overrides: dict[int, tuple[float, float, float]] | None = None,
        hotspot_radius_overrides: dict[int, float] | None = None,
        ligand_tag_skin: float | None = 0.5,
        observed_rescue: bool | None = None,
    ) -> PharmacophoreModel:
        # NOTE(plugin): extended with skip_indices / position & radius overrides so the
        # GUI can edit hotspots before building the model. With no overrides/skips this
        # is identical to upstream 2.2.0 run().
        assert (ref_ligand_path is not None) or (center is not None)
        center = self.get_center(ref_ligand_path, center)
        protein_data = self.parser.parse(protein_pdb_path, center=center)

        # No position overrides: original fast path (regression-safe vs upstream).
        if not hotspot_position_overrides:
            hotspot_infos = self.create_density_maps(protein_data)
            # NOTE(plugin): extra hydrophobic hotspots (HYDROPHOBIC_THRESHOLD),
            # segmented apart and appended, so upstream's nodes stay untouched.
            hotspot_infos = hotspot_infos + self._extra_hydrophobic_maps(protein_data)
            # NOTE(plugin, 2 Dec 2026): polar interactions the reference ligand makes in
            # the crystal, appended last (see OBSERVED_RESCUE).
            rescue = OBSERVED_RESCUE if observed_rescue is None else bool(observed_rescue)
            if rescue and ref_ligand_path is not None:
                hotspot_infos = hotspot_infos + self._observed_polar_maps(
                    protein_data, protein_pdb_path, ref_ligand_path, center, hotspot_infos
                )
            # NOTE(plugin): tryptophan pyrrole sites go here, after the maps and
            # before the GUI's skips, so the indices the GUI sees never include
            # them (objects.TRP_RING_MODE; "legacy" keeps every hotspot).
            hotspot_infos = objects.drop_trp_pyrrole_hotspots(hotspot_infos, protein_pdb_path)
            if skip_indices:
                hotspot_infos = [h for i, h in enumerate(hotspot_infos) if i not in skip_indices]
        # Position overrides present: refactored (slower) path that regenerates maps.
        else:
            hotspot_data = self._find_hotspots(protein_data)
            (hotspots, hotspot_pos, hotspot_features, rel_scores,
             multi_scale_features, cavity_narrow, cavity_wide, mask) = hotspot_data

            temp_hotspot_infos = []
            for i in range(len(rel_scores)):
                temp_hotspot_infos.append({
                    "hotspot_voxel": hotspots[i],
                    "hotspot_pos": hotspot_pos[i],
                    "hotspot_features": hotspot_features[i],
                    "rel_score": rel_scores[i],
                    "original_index": i,
                })

            for h_info in temp_hotspot_infos:
                original_idx = h_info["original_index"]
                if original_idx in hotspot_position_overrides:
                    new_pos_angstrom = hotspot_position_overrides[original_idx]
                    h_info["hotspot_pos"] = torch.tensor(new_pos_angstrom, dtype=torch.float, device=self.device)
                    new_voxel_coords = self._position_to_coords(
                        new_pos_angstrom, center, self.parser.resolution, self.parser.size
                    )
                    h_info["hotspot_voxel"][0:3] = torch.tensor(new_voxel_coords, dtype=torch.long, device=self.device)

            if skip_indices:
                temp_hotspot_infos = [h for h in temp_hotspot_infos if h["original_index"] not in skip_indices]

            if not temp_hotspot_infos:
                hotspot_infos = []
            else:
                hotspots = torch.stack([h["hotspot_voxel"] for h in temp_hotspot_infos])
                hotspot_pos = torch.stack([h["hotspot_pos"] for h in temp_hotspot_infos])
                hotspot_features = torch.stack([h["hotspot_features"] for h in temp_hotspot_infos])
                rel_scores = [h["rel_score"] for h in temp_hotspot_infos]
                hotspot_data = (hotspots, hotspot_pos, hotspot_features, rel_scores,
                                multi_scale_features, cavity_narrow, cavity_wide, mask)
                hotspot_infos = self._generate_maps_from_hotspots(hotspot_data)
                hotspot_infos = objects.drop_trp_pyrrole_hotspots(hotspot_infos, protein_pdb_path)

        with open(protein_pdb_path) as f:
            pdbblock: str = "\n".join(f.readlines())
        pharmacophore_model = PharmacophoreModel.create(pdbblock, center, hotspot_infos)

        # Overwrite radii if provided (robust to skipping).
        if hotspot_radius_overrides:
            node_idx_map = {node.index: node for node in pharmacophore_model.nodes}
            for original_idx, new_radius in hotspot_radius_overrides.items():
                if original_idx in node_idx_map:
                    node_idx_map[original_idx].radius = new_radius

        # NOTE(plugin): non-destructive ligand tagging. Only when a reference ligand was
        # actually supplied -> tags exist solely for ligand-based runs. Labels each node
        # on/off the ligand without changing the structure-based model or the screening.
        # `ligand_tag_skin` is the slack added to each node's own radius (the ball drawn in
        # PyMOL) to decide "touching"; None disables tagging entirely. Runs after the radius
        # overrides above, so the label follows the ball the GUI ends up drawing.
        if ref_ligand_path is not None and ligand_tag_skin is not None:
            pharmacophore_model.tag_nodes_by_ligand(ref_ligand_path, ligand_tag_skin)

        return pharmacophore_model

    @staticmethod
    def _position_to_coords(position, center, resolution, size):
        x_center, y_center, z_center = center
        x_pos, y_pos, z_pos = position
        x_origin = x_center - (resolution * (size - 1) / 2)
        y_origin = y_center - (resolution * (size - 1) / 2)
        z_origin = z_center - (resolution * (size - 1) / 2)
        x = int(round((x_pos - x_origin) / resolution))
        y = int(round((y_pos - y_origin) / resolution))
        z = int(round((z_pos - z_origin) / resolution))
        max_coord = size - 1
        x = max(0, min(x, max_coord))
        y = max(0, min(y, max_coord))
        z = max(0, min(z, max_coord))
        return (x, y, z)

    @torch.no_grad()
    def _find_hotspots(self, protein_data: tuple[Tensor, Tensor, Tensor, Tensor]):
        """First half of create_density_maps: select hotspots, WITHOUT generating
        density maps yet (so positions can be overridden in between)."""
        protein_image, mask, token_pos, tokens = protein_data
        protein_image = protein_image.to(device=self.device, dtype=torch.float)
        token_pos = token_pos.to(device=self.device, dtype=torch.float)
        tokens = tokens.to(device=self.device, dtype=torch.long)
        mask = mask.to(device=self.device, dtype=torch.bool)

        self.print_log("debug", f"Finding hotspots... (device: {self.device})")

        multi_scale_features = self.model.forward_feature(protein_image.unsqueeze(0))
        token_scores, token_features = self.model.forward_token_prediction(multi_scale_features[-1], [tokens])
        token_scores = token_scores[0].sigmoid()
        token_features = token_features[0]

        cavity_narrow, cavity_wide = self.model.forward_cavity_extraction(multi_scale_features[-1])
        cavity_narrow = cavity_narrow[0].sigmoid() > self.focus_threshold
        cavity_wide = cavity_wide[0].sigmoid() > self.focus_threshold

        num_tokens = tokens.shape[0]
        indices = []
        rel_scores = []
        for i in range(num_tokens):
            x, y, z, typ = tokens[i].tolist()
            absolute_score = token_scores[i].item()
            relative_score = float((self.score_distributions[C.INTERACTION_LIST[int(typ)]] < absolute_score).mean())

            if relative_score < self.score_threshold[C.INTERACTION_LIST[int(typ)]]:
                continue

            cavity_to_check = cavity_wide if typ in C.LONG_INTERACTION else cavity_narrow
            if not cavity_to_check[0, x, y, z]:
                continue

            indices.append(i)
            rel_scores.append(relative_score)

        selected_indices = torch.tensor(indices, device=self.device, dtype=torch.long)
        hotspots = tokens[selected_indices]
        hotspot_pos = token_pos[selected_indices]
        hotspot_features = token_features[selected_indices]

        return hotspots, hotspot_pos, hotspot_features, rel_scores, multi_scale_features, cavity_narrow, cavity_wide, mask

    @torch.no_grad()
    def _extra_hydrophobic_hotspots(self, protein_data: tuple[Tensor, Tensor, Tensor, Tensor]):
        """[PLUGIN] Hydrophobic tokens scoring in [HYDROPHOBIC_THRESHOLD, upstream
        threshold) inside the narrow cavity: the hotspots upstream leaves out.

        Returns the same tuple as `_find_hotspots`, holding only those tokens, or
        None when the threshold is not below upstream's (nothing to add).
        """
        upstream = float(self.score_threshold[C.INTERACTION_LIST[C.HYDROPHOBIC]])
        if HYDROPHOBIC_THRESHOLD >= upstream:
            return None
        protein_image, mask, token_pos, tokens = protein_data
        protein_image = protein_image.to(device=self.device, dtype=torch.float)
        token_pos = token_pos.to(device=self.device, dtype=torch.float)
        tokens = tokens.to(device=self.device, dtype=torch.long)
        mask = mask.to(device=self.device, dtype=torch.bool)

        multi_scale_features = self.model.forward_feature(protein_image.unsqueeze(0))
        token_scores, token_features = self.model.forward_token_prediction(multi_scale_features[-1], [tokens])
        token_scores = token_scores[0].sigmoid()
        token_features = token_features[0]
        cavity_narrow, cavity_wide = self.model.forward_cavity_extraction(multi_scale_features[-1])
        cavity_narrow = cavity_narrow[0].sigmoid() > self.focus_threshold
        cavity_wide = cavity_wide[0].sigmoid() > self.focus_threshold

        distribution = self.score_distributions["Hydrophobic"]
        indices, rel_scores = [], []
        for i in range(tokens.shape[0]):
            x, y, z, typ = tokens[i].tolist()
            if typ != C.HYDROPHOBIC:
                continue
            relative_score = float((distribution < token_scores[i].item()).mean())
            if not (HYDROPHOBIC_THRESHOLD <= relative_score < upstream):
                continue  # below the plugin's threshold, or already an upstream hotspot
            if not cavity_narrow[0, x, y, z]:
                continue
            indices.append(i)
            rel_scores.append(relative_score)
        selected = torch.tensor(indices, device=self.device, dtype=torch.long)
        return (tokens[selected], token_pos[selected], token_features[selected], rel_scores,
                multi_scale_features, cavity_narrow, cavity_wide, mask)

    def _extra_hydrophobic_maps(self, protein_data) -> list[HotspotInfo]:
        """[PLUGIN] Density maps of the extra hydrophobic hotspots, in their own batches."""
        extra = self._extra_hydrophobic_hotspots(protein_data)
        if extra is None or extra[0].shape[0] == 0:
            return []
        self.print_log("debug", f"Extra hydrophobic hotspots (threshold {HYDROPHOBIC_THRESHOLD}): {extra[0].shape[0]}")
        return self._generate_maps_from_hotspots(extra)

    @staticmethod
    def _components(density: np.ndarray):
        """Connected components (26-neighbourhood, >= 8 voxels: what DensityMapGraph keeps)."""
        from scipy import ndimage

        labels, n = ndimage.label(density > 0.0, structure=np.ones((3, 3, 3), dtype=bool))
        out = []
        for k in range(1, n + 1):
            voxels = np.argwhere(labels == k)
            if voxels.shape[0] >= 8:
                out.append((k, labels, voxels))
        return out

    @torch.no_grad()
    def _observed_polar_maps(
        self,
        protein_data,
        protein_pdb_path,
        ref_ligand_path,
        center,
        existing: list[HotspotInfo],
    ) -> list[HotspotInfo]:
        """[PLUGIN] Hotspots for the polar interactions the reference ligand makes in the
        complex and the network left out (see OBSERVED_RESCUE). Never raises: on any
        problem the model is the network's alone, with a line in the log."""
        try:
            from .observed import observed_polar_contacts

            protein_image, mask, token_pos, tokens = protein_data
            contacts = observed_polar_contacts(
                token_pos.cpu().numpy(), tokens[:, 3].cpu().numpy(), str(protein_pdb_path), str(ref_ligand_path)
            )
            # A token already drawn by the network (same type and site, with a component
            # big enough to become a node) needs nothing.
            drawn = set()
            for h in existing:
                if h.density_map is not None and self._components(h.density_map.numpy()):
                    drawn.add((h.nci_type, tuple(round(float(c), 3) for c in h.position)))
            todo = [
                c
                for c in contacts
                if (c.interaction_type, tuple(round(float(x), 3) for x in token_pos[c.token_index].tolist()))
                not in drawn
            ]
            if not todo:
                return []

            protein_image = protein_image.to(device=self.device, dtype=torch.float)
            tokens_d = tokens.to(device=self.device, dtype=torch.long)
            mask_d = mask.to(device=self.device, dtype=torch.bool)
            multi_scale_features = self.model.forward_feature(protein_image.unsqueeze(0))
            token_scores, token_features = self.model.forward_token_prediction(multi_scale_features[-1], [tokens_d])
            token_scores = token_scores[0].sigmoid()
            token_features = token_features[0]
            cavity_narrow, _cavity_wide = self.model.forward_cavity_extraction(multi_scale_features[-1])
            cavity_narrow = cavity_narrow[0].sigmoid() > self.focus_threshold

            index = torch.tensor([c.token_index for c in todo], device=self.device, dtype=torch.long)
            hotspots = tokens_d[index]
            features = token_features[index]
            # one token per segmentation call: the mask head mixes a batch (see the note on
            # HYDROPHOBIC_THRESHOLD), and these few tokens must not depend on each other
            maps = [
                self.model.forward_segmentation(multi_scale_features, [hotspots[k : k + 1]], [features[k : k + 1]])[0][0].sigmoid()
                for k in range(len(todo))
            ]
            density_maps = torch.cat(maps, dim=0)
            box_area = torch.from_numpy(token_inference.get_box_area(hotspots.cpu().numpy())).to(
                device=self.device, dtype=torch.bool
            )
            unavailable = ~(box_area & mask_d & cavity_narrow)
            density_maps.masked_fill_(unavailable, 0.0)
            density_maps = self.smoothing(density_maps)
            density_maps.masked_fill_(unavailable, 0.0)
            density_maps[density_maps < self.box_threshold] = 0.0
            density_maps = density_maps.cpu().numpy()

            resolution, size = self.parser.resolution, self.parser.size
            origin = np.asarray(center, dtype=np.float64) - resolution * (size - 1) / 2
            grid = None
            out: list[HotspotInfo] = []
            for k, c in enumerate(todo):
                point = np.asarray(c.ligand_point, dtype=np.float64)
                density = density_maps[k]
                chosen, best = None, None
                for label, labels, voxels in self._components(density):
                    weights = density[tuple(voxels.T)]
                    centre = origin + resolution * np.average(voxels, axis=0, weights=weights)
                    shift = float(np.linalg.norm(centre - point))
                    if best is None or shift < best:
                        best, chosen = shift, (label, labels)
                if chosen is not None and best <= OBSERVED_MAX_SHIFT:
                    label, labels = chosen
                    density = np.where(labels == label, density, 0.0).astype(np.float32)
                    source = f"network density {best:.1f} A from the ligand group"
                else:
                    if grid is None:
                        grid = origin + resolution * np.indices((size, size, size)).transpose(1, 2, 3, 0)
                    d = np.linalg.norm(grid - point, axis=-1)
                    sigma = OBSERVED_NODE_RADIUS / 2
                    density = np.where(d <= OBSERVED_NODE_RADIUS, np.exp(-(d**2) / (2 * sigma**2)), 0.0).astype(np.float32)
                    source = "density placed on the ligand group (network map empty or elsewhere)"
                typ = c.interaction_type
                rel = float((self.score_distributions[typ] < token_scores[c.token_index].item()).mean())
                out.append(
                    HotspotInfo(
                        type=INTERACTION_TO_HOTSPOT[typ],
                        features=features[k].cpu(),
                        position=tuple(token_pos[c.token_index].tolist()),
                        score=rel,
                        nci_type=typ,
                        density_type=INTERACTION_TO_PHARMACOPHORE[typ],
                        density_map=torch.from_numpy(density),
                        origin="observed",
                        note=f"{c.note}; network score {rel:.2f}; {source}",
                    )
                )
            self.print_log("debug", f"Observed polar interactions added: {len(out)}")
            return out
        except Exception as e:  # the model must still be built
            import traceback

            traceback.print_exc()
            print(f"[PharmacoNet] observed polar interactions skipped: {e}")
            return []

    @torch.no_grad()
    def _generate_maps_from_hotspots(self, hotspot_data) -> list[HotspotInfo]:
        """Second half of create_density_maps: density maps -> typed HotspotInfo."""
        (hotspots, hotspot_pos, hotspot_features, rel_scores,
         multi_scale_features, cavity_narrow, cavity_wide, mask) = hotspot_data

        self.print_log("debug", f"Generating density maps for {hotspots.size(0)} hotspots...")

        density_maps_list = []
        step = 4 if self.device == "cuda" else 1

        with tqdm.tqdm(desc="generating maps", total=hotspots.size(0), leave=False, disable=(self.logger is None)) as pbar:
            for idx in range(0, hotspots.size(0), step):
                _hotspots_batch = [hotspots[idx : idx + step]]
                _features_batch = [hotspot_features[idx : idx + step]]
                density_maps = self.model.forward_segmentation(multi_scale_features, _hotspots_batch, _features_batch)[0]
                density_maps = density_maps[0].sigmoid()
                density_maps_list.append(density_maps)
                pbar.update(len(_hotspots_batch[0]))

        if not density_maps_list:
            return []

        density_maps = torch.cat(density_maps_list, dim=0)

        box_area = token_inference.get_box_area(hotspots)
        box_area = torch.from_numpy(box_area).to(device=self.device, dtype=torch.bool)

        unavailable_area = ~(box_area & mask & cavity_narrow)

        density_maps.masked_fill_(unavailable_area, 0.0)
        density_maps = self.smoothing(density_maps)
        density_maps.masked_fill_(unavailable_area, 0.0)
        density_maps[density_maps < self.box_threshold] = 0.0

        hotspot_infos: list[HotspotInfo] = []
        for i in range(hotspots.size(0)):
            if torch.all(density_maps[i] < 1e-6):
                continue
            interaction_type = C.INTERACTION_LIST[int(hotspots[i, 3])]
            hotspot_infos.append(
                HotspotInfo(
                    type=INTERACTION_TO_HOTSPOT[interaction_type],
                    features=hotspot_features[i].cpu(),
                    position=tuple(hotspot_pos[i].tolist()),
                    score=rel_scores[i],
                    nci_type=interaction_type,
                    density_type=INTERACTION_TO_PHARMACOPHORE[interaction_type],
                    density_map=density_maps[i].cpu(),
                )
            )

        self.print_log("debug", f"Pharmacophore modeling finish (Total {len(hotspot_infos)} protein hotspots are detected)")
        return hotspot_infos

    @torch.no_grad()
    def feature_extraction(
        self,
        protein_pdb_path: str | Path,
        ref_ligand_path: str | Path | None = None,
        center: tuple[float, float, float] | NDArray | None = None,
    ) -> PMNetAttr:
        protein_data = self.parser.parse(protein_pdb_path, ref_ligand_path, center)
        return self.run_extraction(protein_data)

    @torch.no_grad()
    def run_extraction(self, protein_data: tuple[Tensor, Tensor, Tensor, Tensor]) -> PMNetAttr:
        protein_image, mask, token_pos, tokens = protein_data
        protein_image = protein_image.to(device=self.device)
        token_pos = token_pos.to(device=self.device)
        tokens = tokens.to(device=self.device)
        mask = mask.to(device=self.device)

        multi_scale_features: MultiScaleFeature = self.model.forward_feature(
            protein_image.unsqueeze(0)
        )  # List[[1, D, H, W, F]]
        token_scores, token_features = self.model.forward_token_prediction(multi_scale_features[-1], [tokens])
        token_scores = token_scores[0].sigmoid()  # [Ntoken,]
        token_features = token_features[0]  # [Ntoken, F]
        cavity_narrow, cavity_wide = self.model.forward_cavity_extraction(multi_scale_features[-1])
        cavity_narrow = cavity_narrow[0].sigmoid() > self.focus_threshold  # [1, D, H, W]
        cavity_wide = cavity_wide[0].sigmoid() > self.focus_threshold  # [1, D, H, W]

        indices = []
        rel_scores = []
        for i in range(tokens.shape[0]):
            x, y, z, typ = tokens[i].tolist()
            # NOTE: Check the token score
            absolute_score = token_scores[i].item()
            relative_score = float((self.score_distributions[C.INTERACTION_LIST[int(typ)]] < absolute_score).mean())
            if relative_score < self.score_threshold[C.INTERACTION_LIST[int(typ)]]:
                continue
            # NOTE: Check the token exists in cavity
            _cavity = cavity_wide if typ in C.LONG_INTERACTION else cavity_narrow
            if not _cavity[0, x, y, z]:
                continue
            indices.append(i)
            rel_scores.append(relative_score)
        hotspots = tokens[indices]  # [Ntoken',]
        hotpsot_pos = token_pos[indices]  # [Ntoken', 3]
        hotspot_features = token_features[indices]  # [Ntoken', F]
        del protein_image, mask, token_pos, tokens

        hotspot_infos: list[HotspotInfo] = []
        for hotspot, score, position, features in zip(hotspots, rel_scores, hotpsot_pos, hotspot_features, strict=True):
            interaction_type = C.INTERACTION_LIST[int(hotspot[3])]
            hotspot_infos.append(
                HotspotInfo(
                    type=INTERACTION_TO_HOTSPOT[interaction_type],
                    score=float(score),
                    features=features,
                    position=tuple(position.tolist()),
                    nci_type=interaction_type,
                    density_type=INTERACTION_TO_PHARMACOPHORE[interaction_type],
                )
            )
        return PMNetAttr(multi_scale_features, hotspot_infos)

    def print_log(self, level, log):
        if self.logger is None:
            return None
        if level == "debug":
            self.logger.debug(log)
        elif level == "info":
            self.logger.info(log)

    @staticmethod
    def get_center(
        ref_ligand_path: str | Path | None = None,
        center: tuple[float, float, float] | NDArray | None = None,
    ) -> tuple[float, float, float]:
        if center is not None:
            assert len(center) == 3
            x, y, z = center
        else:
            assert ref_ligand_path is not None
            extension = os.path.splitext(ref_ligand_path)[1]
            assert extension in [".sdf", ".pdb", ".mol2"]
            ref_ligand = next(pybel.readfile(extension[1:], str(ref_ligand_path)))
            center = np.mean([atom.coords for atom in ref_ligand.atoms], axis=0, dtype=np.float32)
            x, y, z = center.tolist()
        return float(x), float(y), float(z)

    @torch.no_grad()
    def create_density_maps(self, protein_data: tuple[Tensor, Tensor, Tensor, Tensor]):
        protein_image, mask, token_pos, tokens = protein_data
        protein_image = protein_image.to(device=self.device, dtype=torch.float)
        token_pos = token_pos.to(device=self.device, dtype=torch.float)
        tokens = tokens.to(device=self.device, dtype=torch.long)
        mask = mask.to(device=self.device, dtype=torch.bool)

        self.print_log(
            "debug",
            f"Protein-based Pharmacophore Modeling... (device: {self.device})",
        )
        multi_scale_features = self.model.forward_feature(protein_image.unsqueeze(0))  # List[[1, D, H, W, F]]
        token_scores, token_features = self.model.forward_token_prediction(multi_scale_features[-1], [tokens])
        token_scores = token_scores[0].sigmoid()  # [Ntoken,]
        token_features = token_features[0]  # [Ntoken, F]
        cavity_narrow, cavity_wide = self.model.forward_cavity_extraction(multi_scale_features[-1])
        cavity_narrow = cavity_narrow[0].sigmoid() > self.focus_threshold  # [1, D, H, W]
        cavity_wide = cavity_wide[0].sigmoid() > self.focus_threshold  # [1, D, H, W]

        num_tokens = tokens.shape[0]
        indices = []
        rel_scores = []
        for i in range(num_tokens):
            x, y, z, typ = tokens[i].tolist()
            # NOTE: Check the token score
            absolute_score = token_scores[i].item()
            relative_score = float((self.score_distributions[C.INTERACTION_LIST[int(typ)]] < absolute_score).mean())
            if relative_score < self.score_threshold[C.INTERACTION_LIST[int(typ)]]:
                continue
            # NOTE: Check the token exists in cavity
            if typ in C.LONG_INTERACTION:
                if not cavity_wide[0, x, y, z]:
                    continue
            else:
                if not cavity_narrow[0, x, y, z]:
                    continue
            indices.append(i)
            rel_scores.append(relative_score)
        selected_indices = torch.tensor(indices, device=self.device, dtype=torch.long)  # [Ntoken',]
        hotspots = tokens[selected_indices]  # [Ntoken',]
        hotpsot_pos = token_pos[selected_indices]  # [Ntoken', 3]
        hotspot_features = token_features[selected_indices]  # [Ntoken', F]
        del protein_image, tokens, token_pos, token_features

        density_maps_list = []
        if self.device == "cpu":
            step = 1
        else:
            step = 4
        with tqdm.tqdm(
            desc="hotspots",
            total=hotspots.size(0),
            leave=False,
            disable=(self.logger is None),
        ) as pbar:
            for idx in range(0, hotspots.size(0), step):
                _hotspots, _hotspot_features = [hotspots[idx : idx + step]], [hotspot_features[idx : idx + step]]
                density_maps = self.model.forward_segmentation(multi_scale_features, _hotspots, _hotspot_features)[0]
                density_maps = density_maps[0].sigmoid()  # [4, D, H, W]
                density_maps_list.append(density_maps)
                pbar.update(len(_hotspots))

        density_maps = torch.cat(density_maps_list, dim=0)  # [Ntoken', D, H, W]

        box_area = token_inference.get_box_area(hotspots)
        box_area = torch.from_numpy(box_area).to(device=self.device, dtype=torch.bool)  # [Ntoken', D, H, W]
        unavailable_area = ~(box_area & mask & cavity_narrow)  # [Ntoken', D, H, W]

        # NOTE: masking should be performed before smoothing - masked area is not trained.
        density_maps.masked_fill_(unavailable_area, 0.0)
        density_maps = self.smoothing(density_maps)
        density_maps.masked_fill_(unavailable_area, 0.0)
        density_maps[density_maps < self.box_threshold] = 0.0

        hotspot_infos = []
        for hotspot, score, position, features, map in zip(
            hotspots, rel_scores, hotpsot_pos, hotspot_features, density_maps, strict=True
        ):
            if torch.all(map < 1e-6):
                continue
            interaction_type = C.INTERACTION_LIST[int(hotspot[3])]
            hotspot_infos.append(
                HotspotInfo(
                    type=INTERACTION_TO_HOTSPOT[interaction_type],
                    features=features.cpu(),
                    position=tuple(position.tolist()),
                    score=score,
                    nci_type=interaction_type,
                    density_type=INTERACTION_TO_PHARMACOPHORE[interaction_type],
                    density_map=map.cpu(),
                )
            )
        self.print_log(
            "debug",
            f"Protein-based Pharmacophore Modeling finish (Total {len(hotspot_infos)} protein hotspots are detected)",
        )
        return hotspot_infos

    @property
    def device(self):
        return next(self.model.parameters()).device

    def to(self, device):
        self.model = self.model.to(device)

    def cuda(self):
        self.model = self.model.cuda()

    def cpu(self):
        self.model = self.model.cpu()

"""Cross-attention, local fragment recovery and graph-deletion occlusion."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Draw
from scipy.optimize import linear_sum_assignment
from torch_geometric.data import Batch

from .checkpoint import LoadedModel, load_models, resolve_device
from .chemistry import MoleculeData, smiles_to_graph
from .inference import prepare_graph_inputs
from .io import normalize_pairs, write_json, write_table


@dataclass(frozen=True)
class FragmentMatch:
    rank: int
    center_a: int
    center_b: int
    atoms_a: tuple[int, ...]
    atoms_b: tuple[int, ...]
    bonds_a: tuple[int, ...]
    bonds_b: tuple[int, ...]
    center_mutual_attention: float
    center_attention_std: float
    reciprocal_seed_fraction: float
    fragment_alignment: float
    attention_percentile: float = math.nan
    attention_group: str = "undetermined"
    size_match_id: int = 0
    boundary_bonds_a: int = 0
    boundary_bonds_b: int = 0


def mutual_attention(attention_ab, attention_ba):
    ab, ba = np.asarray(attention_ab, float), np.asarray(attention_ba, float)
    if ab.shape != ba.T.shape:
        raise ValueError("A→B and B→A attention matrices are incompatible")
    return np.sqrt(np.clip(ab, 0, None) * np.clip(ba.T, 0, None))


def explain_pair(models, graph_a, graph_b, device):
    batch_a, batch_b = Batch.from_data_list([graph_a]).to(device), Batch.from_data_list([graph_b]).to(device)
    logits, probabilities, ab_all, ba_all, mutual_all = [], [], [], [], []
    n_a, n_b = graph_a.x.size(0), graph_b.x.size(0)
    with torch.inference_mode():
        for loaded in models:
            logit, details = loaded.model(batch_a, batch_b, return_attention=True)
            value = float(logit[0].detach().cpu())
            ab = details["attention_ab"][0, :n_a, :n_b].detach().float().cpu().numpy()
            ba = details["attention_ba"][0, :n_b, :n_a].detach().float().cpu().numpy()
            logits.append(value)
            probabilities.append(float(torch.sigmoid(logit[0]).detach().cpu()))
            ab_all.append(ab); ba_all.append(ba); mutual_all.append(mutual_attention(ab, ba))
    return {"logits": np.asarray(logits), "probabilities": np.asarray(probabilities),
            "attention_ab": np.stack(ab_all), "attention_ba": np.stack(ba_all),
            "mutual_attention": np.stack(mutual_all)}


def atom_environment(molecule, center, radius):
    atoms, frontier = {int(center)}, {int(center)}
    for _ in range(radius):
        upcoming = {neighbor.GetIdx() for index in frontier
                    for neighbor in molecule.GetAtomWithIdx(index).GetNeighbors()} - atoms
        if not upcoming:
            break
        atoms.update(upcoming); frontier = upcoming
    bonds = {bond.GetIdx() for bond in molecule.GetBonds()
             if bond.GetBeginAtomIdx() in atoms and bond.GetEndAtomIdx() in atoms}
    return tuple(sorted(atoms)), tuple(sorted(bonds))


def _boundary_bond_count(molecule, atoms):
    selected = set(atoms)
    return sum((bond.GetBeginAtomIdx() in selected) != (bond.GetEndAtomIdx() in selected)
               for bond in molecule.GetBonds())


def _alignment(matrix, atoms_a, atoms_b):
    selected = matrix[np.ix_(atoms_a, atoms_b)]
    rows, columns = linear_sum_assignment(-selected)
    return float(selected[rows, columns].mean())


def _attention_candidates(molecule_a, molecule_b, explanation, radius):
    mutual_seed = explanation["mutual_attention"]
    mean, std = mutual_seed.mean(0), mutual_seed.std(0)
    percentiles = pd.Series(mean.ravel()).rank(method="average", pct=True).to_numpy().reshape(mean.shape)
    environments_a = [atom_environment(molecule_a, atom, radius)
                      for atom in range(mean.shape[0])]
    environments_b = [atom_environment(molecule_b, atom, radius)
                      for atom in range(mean.shape[1])]
    boundaries_a = [_boundary_bond_count(molecule_a, atoms)
                    for atoms, _ in environments_a]
    boundaries_b = [_boundary_bond_count(molecule_b, atoms)
                    for atoms, _ in environments_b]
    best_ab = np.argmax(explanation["attention_ab"], axis=2)
    best_ba = np.argmax(explanation["attention_ba"], axis=2)
    candidates = []
    for atom_a in range(mean.shape[0]):
        for atom_b in range(mean.shape[1]):
            reciprocal = np.mean(
                (best_ab[:, atom_a] == atom_b) & (best_ba[:, atom_b] == atom_a))
            atoms_a, bonds_a = environments_a[atom_a]
            atoms_b, bonds_b = environments_b[atom_b]
            candidates.append({
                "atom_a": atom_a, "atom_b": atom_b,
                "atoms_a": atoms_a, "atoms_b": atoms_b,
                "bonds_a": bonds_a, "bonds_b": bonds_b,
                "boundary_bonds_a": boundaries_a[atom_a],
                "boundary_bonds_b": boundaries_b[atom_b],
                "attention": float(mean[atom_a, atom_b]),
                "attention_std": float(std[atom_a, atom_b]),
                "attention_percentile": float(percentiles[atom_a, atom_b]),
                "reciprocal": float(reciprocal),
            })
    return candidates, mean


def _as_fragment(candidate, attention_matrix, rank, attention_group, size_match_id=0):
    return FragmentMatch(
        rank, candidate["atom_a"], candidate["atom_b"],
        candidate["atoms_a"], candidate["atoms_b"],
        candidate["bonds_a"], candidate["bonds_b"],
        candidate["attention"], candidate["attention_std"],
        candidate["reciprocal"],
        _alignment(attention_matrix, candidate["atoms_a"], candidate["atoms_b"]),
        candidate["attention_percentile"], attention_group, size_match_id,
        candidate["boundary_bonds_a"], candidate["boundary_bonds_b"],
    )


def _take_non_overlapping(candidates, maximum_fragments):
    output, covered_a, covered_b = [], set(), set()
    for candidate in candidates:
        if set(candidate["atoms_a"]) & covered_a or set(candidate["atoms_b"]) & covered_b:
            continue
        output.append(candidate)
        covered_a.update(candidate["atoms_a"]); covered_b.update(candidate["atoms_b"])
        if len(output) >= maximum_fragments:
            break
    return output


def select_fragment_matches(molecule_a, molecule_b, explanation, radius=2, maximum_fragments=3):
    """Legacy selection of the strongest non-overlapping correspondences."""
    candidates, attention_matrix = _attention_candidates(
        molecule_a, molecule_b, explanation, radius)
    candidates.sort(key=lambda item: (
        -(item["attention"] * (.5 + .5 * item["reciprocal"])),
        -item["reciprocal"], item["atom_a"], item["atom_b"]))
    selected = _take_non_overlapping(candidates, maximum_fragments)
    return [_as_fragment(item, attention_matrix, rank, "top")
            for rank, item in enumerate(selected, 1)]


def select_stratified_fragment_matches(
        molecule_a, molecule_b, explanation, radius=2, maximum_per_stratum=3,
        attention_low_quantile=.25, attention_high_quantile=.75):
    """Select size-matched high/low-attention candidate sets within a pair."""
    if not 0 <= attention_low_quantile < attention_high_quantile <= 1:
        raise ValueError("attention quantiles must satisfy 0 <= low < high <= 1")
    if maximum_per_stratum < 1:
        raise ValueError("maximum_per_stratum must be positive")
    candidates, attention_matrix = _attention_candidates(
        molecule_a, molecule_b, explanation, radius)
    high_pool = [item for item in candidates
                 if item["attention_percentile"] >= attention_high_quantile]
    low_pool = [item for item in candidates
                if item["attention_percentile"] <= attention_low_quantile]
    high_pool.sort(key=lambda item: (
        -(item["attention"] * (.5 + .5 * item["reciprocal"])),
        -item["reciprocal"], item["atom_a"], item["atom_b"]))
    selected_high = _take_non_overlapping(high_pool, maximum_per_stratum)

    selected_low, covered_a, covered_b, used = [], set(), set(), set()
    targets = selected_high or [None] * maximum_per_stratum
    for match_id, target in enumerate(targets, 1):
        eligible = [item for item in low_pool
                    if (item["atom_a"], item["atom_b"]) not in used
                    and not (set(item["atoms_a"]) & covered_a)
                    and not (set(item["atoms_b"]) & covered_b)]
        if not eligible:
            continue
        if target is None:
            key = lambda item: (item["attention"], item["reciprocal"],
                                item["atom_a"], item["atom_b"])
        else:
            key = lambda item: (
                abs(len(item["atoms_a"]) - len(target["atoms_a"]))
                + abs(len(item["atoms_b"]) - len(target["atoms_b"])),
                abs(item["boundary_bonds_a"] - target["boundary_bonds_a"])
                + abs(item["boundary_bonds_b"] - target["boundary_bonds_b"]),
                item["attention"], item["atom_a"], item["atom_b"])
        chosen = min(eligible, key=key)
        chosen = {**chosen, "size_match_id": match_id}
        selected_low.append(chosen)
        used.add((chosen["atom_a"], chosen["atom_b"]))
        covered_a.update(chosen["atoms_a"]); covered_b.update(chosen["atoms_b"])
        if len(selected_low) >= maximum_per_stratum:
            break

    output = [_as_fragment(item, attention_matrix, rank, "high", rank)
              for rank, item in enumerate(selected_high, 1)]
    start = len(output) + 1
    output.extend(_as_fragment(item, attention_matrix, start + offset, "low",
                               item["size_match_id"])
                  for offset, item in enumerate(selected_low))
    return output


def prune_graph(graph, removed_atoms):
    removed = sorted(set(map(int, removed_atoms)))
    keep = torch.ones(graph.x.size(0), dtype=torch.bool, device=graph.x.device)
    keep[torch.tensor(removed, dtype=torch.long, device=graph.x.device)] = False
    if not bool(keep.any()):
        return None
    mapping = torch.full((graph.x.size(0),), -1, dtype=torch.long, device=graph.x.device)
    mapping[keep] = torch.arange(int(keep.sum()), device=graph.x.device)
    source, destination = graph.edge_index
    keep_edge = keep[source] & keep[destination]
    old_edges = torch.nonzero(keep_edge, as_tuple=False).flatten()
    old_to_new = torch.full((graph.edge_index.size(1),), -1, dtype=torch.long, device=graph.x.device)
    old_to_new[old_edges] = torch.arange(len(old_edges), device=graph.x.device)
    reverse = old_to_new[graph.rev_edge_index[keep_edge]]
    return MoleculeData(x=graph.x[keep].clone(), edge_index=mapping[graph.edge_index[:, keep_edge]].clone(),
                        edge_attr=graph.edge_attr[keep_edge].clone(), rev_edge_index=reverse.clone(),
                        smiles=getattr(graph, "smiles", ""))


def _score(models, graph_a, graph_b, device):
    batch_a, batch_b = Batch.from_data_list([graph_a]).to(device), Batch.from_data_list([graph_b]).to(device)
    with torch.inference_mode():
        return np.asarray([float(item.model(batch_a, batch_b)[0].detach().cpu()) for item in models])


def occlusion_effects(models, graph_a, graph_b, fragment, original_logits, device):
    pruned_a, pruned_b = prune_graph(graph_a, fragment.atoms_a), prune_graph(graph_b, fragment.atoms_b)
    output = {}
    for name, left, right in (("a", pruned_a, graph_b), ("b", graph_a, pruned_b),
                              ("both", pruned_a, pruned_b)):
        if left is None or right is None:
            values = np.full(len(models), np.nan)
        else:
            values = _score(models, left, right, device)
        output[f"occluded_{name}_logits"] = values
        output[f"delta_{name}_logits"] = original_logits - values
    return output


def extract_fragment_molecule(molecule, atoms, add_attachment_dummies=True):
    """Recover a connected parent subgraph, optionally retaining cut sites."""
    selected = frozenset(map(int, atoms))
    if not selected:
        raise ValueError("Cannot extract an empty fragment")
    boundary = sorted(bond.GetIdx() for bond in molecule.GetBonds()
                      if (bond.GetBeginAtomIdx() in selected) != (bond.GetEndAtomIdx() in selected))
    fragmented = Chem.FragmentOnBonds(molecule, boundary, addDummies=add_attachment_dummies) if boundary else Chem.Mol(molecule)
    mappings = []
    fragments = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=False,
                                 fragsMolAtomMapping=mappings)
    for fragment, mapping in zip(fragments, mappings):
        if {index for index in mapping if index < molecule.GetNumAtoms()} == selected:
            for atom in fragment.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    atom.SetIsotope(0); atom.SetAtomMapNum(0)
            fragment.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(fragment)
            return fragment
    raise ValueError("Selected atoms do not form one connected extractable fragment")


def _fragment_smiles(molecule, atoms, attachments=False):
    fragment = extract_fragment_molecule(molecule, atoms, attachments)
    return Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=True)


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:100] or "pair"


def _write_sdf(records, path):
    path = Path(path); temporary = path.with_name(path.name + ".tmp")
    writer = Chem.SDWriter(str(temporary))
    try:
        for molecule, properties in records:
            item = Chem.Mol(molecule)
            # A radius-limited environment may cut an aromatic ring. Mol/SDF
            # writers attempt to kekulize such an open aromatic path and fail.
            # The parent atom indices remain the authoritative representation;
            # for the portable SDF copy, normalize only broken aromatic systems.
            ring_atoms = {index for ring in item.GetRingInfo().AtomRings() for index in ring}
            broken_aromatic = any(
                atom.GetIsAromatic() and atom.GetIdx() not in ring_atoms
                for atom in item.GetAtoms()
            )
            if broken_aromatic:
                for atom in item.GetAtoms():
                    atom.SetIsAromatic(False)
                for bond in item.GetBonds():
                    if bond.GetIsAromatic():
                        bond.SetIsAromatic(False)
                        bond.SetBondType(Chem.BondType.SINGLE)
                item.SetProp("sdf_aromaticity_normalized", "true")
            for name, value in properties.items():
                item.SetProp(str(name), str(value))
            writer.write(item)
    finally:
        writer.close()
    os.replace(temporary, path)


def _draw_pair(molecules, highlights, destination):
    """Draw two equal ligand panels on one white SVG canvas."""
    svg = Draw.MolsToGridImage(
        list(molecules), molsPerRow=2, subImgSize=(500, 400),
        legends=["Ligand A", "Ligand B"], useSVG=True, clearBackground=False,
        highlightAtomLists=[sorted(atoms) for atoms in highlights],
    )
    # Keep the background independent of RDKit's individual drawing panels.
    start = svg.index(">", svg.index("<svg")) + 1
    background = '\n<rect width="100%" height="100%" fill="#FFFFFF"/>'
    Path(destination).write_text(svg[:start] + background + svg[start:], encoding="utf-8")


def _classify_fragment_groups(frame, occlusion_low_quantile, occlusion_high_quantile):
    """Classify sampled fragments by attention and size-normalized occlusion."""
    if not 0 <= occlusion_low_quantile < occlusion_high_quantile <= 1:
        raise ValueError("occlusion quantiles must satisfy 0 <= low < high <= 1")
    result = frame.copy()
    if result.empty:
        numeric = ("fragment_atom_count_a", "fragment_atom_count_b",
                   "fragment_atom_count_total", "occlusion_effect_per_atom",
                   "occlusion_importance_per_atom", "size_match_atom_difference",
                   "size_match_boundary_difference")
        for column in numeric:
            result[column] = pd.Series(dtype="float64")
        for column in ("occlusion_direction", "occlusion_group",
                       "attention_occlusion_group", "relevance_label"):
            result[column] = pd.Series(dtype="object")
        return result, {
            "low": None, "high": None,
            "metric": "abs(delta_both_logit_mean)/fragment_atom_count_total",
        }
    result["fragment_atom_count_a"] = result["atoms_a_json"].map(
        lambda value: len(json.loads(value)))
    result["fragment_atom_count_b"] = result["atoms_b_json"].map(
        lambda value: len(json.loads(value)))
    result["fragment_atom_count_total"] = (
        result["fragment_atom_count_a"] + result["fragment_atom_count_b"])
    result["size_match_atom_difference"] = math.nan
    result["size_match_boundary_difference"] = math.nan
    matched = result[result["size_match_id"] > 0]
    for _, group in matched.groupby(["pair_id", "size_match_id"]):
        high = group[group["attention_group"] == "high"]
        low = group[group["attention_group"] == "low"]
        if high.empty or low.empty:
            continue
        reference, control = high.iloc[0], low.iloc[0]
        atom_difference = (
            abs(reference["fragment_atom_count_a"] - control["fragment_atom_count_a"])
            + abs(reference["fragment_atom_count_b"] - control["fragment_atom_count_b"]))
        boundary_difference = (
            abs(reference["boundary_bonds_a"] - control["boundary_bonds_a"])
            + abs(reference["boundary_bonds_b"] - control["boundary_bonds_b"]))
        result.loc[group.index, "size_match_atom_difference"] = atom_difference
        result.loc[group.index, "size_match_boundary_difference"] = boundary_difference
    result["occlusion_effect_per_atom"] = (
        result["delta_both_logit_mean"] / result["fragment_atom_count_total"])
    result["occlusion_importance_per_atom"] = result["occlusion_effect_per_atom"].abs()
    epsilon = 1e-12
    result["occlusion_direction"] = np.select(
        [result["delta_both_logit_mean"] > epsilon,
         result["delta_both_logit_mean"] < -epsilon],
        ["supports_positive", "opposes_positive"], default="neutral")
    finite = result["occlusion_importance_per_atom"].replace(
        [np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        low_threshold = high_threshold = math.nan
    else:
        low_threshold = float(finite.quantile(occlusion_low_quantile))
        high_threshold = float(finite.quantile(occlusion_high_quantile))
    result["occlusion_group"] = "intermediate"
    if (math.isfinite(low_threshold) and math.isfinite(high_threshold)
            and high_threshold > low_threshold):
        result.loc[
            result["occlusion_importance_per_atom"] <= low_threshold,
            "occlusion_group"] = "low"
        result.loc[
            result["occlusion_importance_per_atom"] >= high_threshold,
            "occlusion_group"] = "high"
    result["attention_occlusion_group"] = "intermediate"
    for attention in ("high", "low"):
        for occlusion in ("high", "low"):
            mask = ((result["attention_group"] == attention)
                    & (result["occlusion_group"] == occlusion))
            result.loc[mask, "attention_occlusion_group"] = (
                f"{attention}_attention_{occlusion}_occlusion")
    result["relevance_label"] = "not_selected"
    mixed = result["attention_occlusion_group"].isin([
        "high_attention_low_occlusion", "low_attention_high_occlusion"])
    result.loc[mixed, "relevance_label"] = "mixed_control"
    positive = (
        (result["attention_occlusion_group"] == "high_attention_high_occlusion")
        & (result["occlusion_direction"] == "supports_positive"))
    negative = (
        result["attention_occlusion_group"] == "low_attention_low_occlusion")
    result.loc[positive, "relevance_label"] = "positive_relevant"
    result.loc[negative, "relevance_label"] = "negative_relevant"
    inhibitory = (
        (result["attention_occlusion_group"] == "high_attention_high_occlusion")
        & (result["occlusion_direction"] == "opposes_positive"))
    result.loc[inhibitory, "relevance_label"] = "high_high_inhibitory"
    return result, {
        "low": None if not math.isfinite(low_threshold) else low_threshold,
        "high": None if not math.isfinite(high_threshold) else high_threshold,
        "low_quantile": occlusion_low_quantile,
        "high_quantile": occlusion_high_quantile,
        "metric": "abs(delta_both_logit_mean)/fragment_atom_count_total",
        "scope": "all sampled fragments in this explanation run",
    }


def explain_pairs(frame: pd.DataFrame, models, output_dir, *, device="auto", radius=2,
                  top_fragments=3, skip_invalid=False, save_full_attention=False,
                  draw=False, selection_mode="stratified",
                  attention_low_quantile=.25, attention_high_quantile=.75,
                  occlusion_low_quantile=.25, occlusion_high_quantile=.75):
    if selection_mode not in {"stratified", "top"}:
        raise ValueError("selection_mode must be 'stratified' or 'top'")
    if top_fragments < 1:
        raise ValueError("top_fragments must be positive")
    if (selection_mode == "stratified"
            and not 0 <= attention_low_quantile < attention_high_quantile <= 1):
        raise ValueError("attention quantiles must satisfy 0 <= low < high <= 1")
    if not 0 <= occlusion_low_quantile < occlusion_high_quantile <= 1:
        raise ValueError("occlusion quantiles must satisfy 0 <= low < high <= 1")
    pairs = normalize_pairs(frame, labeled="label" in frame.columns)
    loaded = load_models(models, device) if not isinstance(models, (list, tuple)) else list(models)
    if not loaded or not isinstance(loaded[0], LoadedModel):
        raise TypeError("models must be a checkpoint path or LoadedModel sequence")
    target = resolve_device(device)
    valid, invalid, graph_store = prepare_graph_inputs(pairs, skip_invalid)
    output = Path(output_dir).expanduser().resolve(); output.mkdir(parents=True, exist_ok=True)
    attention_dir = output / "attention"; figure_dir = output / "figures"
    if save_full_attention: attention_dir.mkdir(exist_ok=True)
    if draw: figure_dir.mkdir(exist_ok=True)
    pair_rows, atom_rows, fragment_rows, sdf_records = [], [], [], []
    for _, row in valid.iterrows():
        pair_id = str(row.pair_id)
        molecule_a, molecule_b = Chem.MolFromSmiles(row.smiles_1), Chem.MolFromSmiles(row.smiles_2)
        graph_a, graph_b = graph_store[row.smiles_1], graph_store[row.smiles_2]
        explanation = explain_pair(loaded, graph_a, graph_b, target)
        if selection_mode == "stratified":
            fragments = select_stratified_fragment_matches(
                molecule_a, molecule_b, explanation, radius, top_fragments,
                attention_low_quantile, attention_high_quantile)
            # Uniform attention has no defensible high/low strata. Preserve a
            # basic explanation without manufacturing extreme groups.
            if not fragments:
                fragments = select_fragment_matches(
                    molecule_a, molecule_b, explanation, radius, top_fragments)
        elif selection_mode == "top":
            fragments = select_fragment_matches(
                molecule_a, molecule_b, explanation, radius, top_fragments)
        pair_rows.append({**row.to_dict(), "logit": explanation["logits"].mean(),
                          "score": explanation["probabilities"].mean(),
                          "score_std": explanation["probabilities"].std(),
                          "fragment_count": len(fragments), "status": "ok"})
        mean_mutual, std_mutual = explanation["mutual_attention"].mean(0), explanation["mutual_attention"].std(0)
        selected_centers = {(item.center_a, item.center_b): item.rank for item in fragments}
        for atom_a in range(molecule_a.GetNumAtoms()):
            for atom_b in range(molecule_b.GetNumAtoms()):
                atom_rows.append({"pair_id": pair_id, "atom_a": atom_a, "atom_b": atom_b,
                                  "element_a": molecule_a.GetAtomWithIdx(atom_a).GetSymbol(),
                                  "element_b": molecule_b.GetAtomWithIdx(atom_b).GetSymbol(),
                                  "mutual_attention_mean": mean_mutual[atom_a, atom_b],
                                  "mutual_attention_std": std_mutual[atom_a, atom_b],
                                  "selected_fragment_rank": selected_centers.get((atom_a, atom_b), 0)})
        baseline = 1 / math.sqrt(molecule_a.GetNumAtoms() * molecule_b.GetNumAtoms())
        for fragment in fragments:
            effects = occlusion_effects(loaded, graph_a, graph_b, fragment,
                                        explanation["logits"], target)
            record = {"pair_id": pair_id,
                "protein_id": row.get("protein_id", None),
                "molecule_1_id": row.get("molecule_1_id", None),
                "molecule_2_id": row.get("molecule_2_id", None),
                "smiles_1": row.smiles_1, "smiles_2": row.smiles_2,
                "label": row.get("label", None),
                "fragment_rank": fragment.rank,
                "center_a": fragment.center_a, "center_b": fragment.center_b,
                "atoms_a_json": json.dumps(fragment.atoms_a), "atoms_b_json": json.dumps(fragment.atoms_b),
                "bonds_a_json": json.dumps(fragment.bonds_a), "bonds_b_json": json.dumps(fragment.bonds_b),
                "fragment_smiles_a": _fragment_smiles(molecule_a, fragment.atoms_a),
                "fragment_smiles_b": _fragment_smiles(molecule_b, fragment.atoms_b),
                "attachment_smiles_a": _fragment_smiles(molecule_a, fragment.atoms_a, True),
                "attachment_smiles_b": _fragment_smiles(molecule_b, fragment.atoms_b, True),
                "center_mutual_attention": fragment.center_mutual_attention,
                "attention_enrichment": fragment.center_mutual_attention / baseline,
                "attention_percentile_within_pair": fragment.attention_percentile,
                "attention_group": fragment.attention_group,
                "size_match_id": fragment.size_match_id,
                "boundary_bonds_a": fragment.boundary_bonds_a,
                "boundary_bonds_b": fragment.boundary_bonds_b,
                "center_attention_std": fragment.center_attention_std,
                "reciprocal_seed_fraction": fragment.reciprocal_seed_fraction,
                "fragment_alignment": fragment.fragment_alignment,
                "original_logit_mean": explanation["logits"].mean(),
                "score": explanation["probabilities"].mean()}
            for name in ("a", "b", "both"):
                delta = effects[f"delta_{name}_logits"]
                finite = delta[np.isfinite(delta)]
                record[f"delta_{name}_logit_mean"] = (
                    float(finite.mean()) if len(finite) else math.nan
                )
                record[f"delta_{name}_logit_std"] = (
                    float(finite.std()) if len(finite) else math.nan
                )
            fragment_rows.append(record)
            for side, molecule, atoms in (("A", molecule_a, fragment.atoms_a),
                                           ("B", molecule_b, fragment.atoms_b)):
                extracted = extract_fragment_molecule(molecule, atoms, True)
                sdf_records.append((extracted, {"pair_id": pair_id, "side": side,
                    "fragment_rank": fragment.rank, "parent_atom_indices": json.dumps(atoms),
                    "center_mutual_attention": fragment.center_mutual_attention,
                    "delta_logit": record[f"delta_{side.lower()}_logit_mean"]}))
        if save_full_attention:
            np.savez_compressed(attention_dir / f"{_safe_name(pair_id)}.npz",
                                attention_ab=explanation["attention_ab"],
                                attention_ba=explanation["attention_ba"],
                                mutual_attention=explanation["mutual_attention"],
                                seeds=np.asarray([item.seed for item in loaded]))
        if draw:
            highlights = (
                {atom for fragment in fragments for atom in fragment.atoms_a},
                {atom for fragment in fragments for atom in fragment.atoms_b},
            )
            _draw_pair((molecule_a, molecule_b), highlights, figure_dir / f"{_safe_name(pair_id)}.svg")
        print(f"[EXPLAIN] {pair_id}: score={explanation['probabilities'].mean():.4f}, fragments={len(fragments)}", flush=True)
    pair_frame, atom_frame, fragment_frame = map(pd.DataFrame, (pair_rows, atom_rows, fragment_rows))
    fragment_frame, occlusion_thresholds = _classify_fragment_groups(
        fragment_frame, occlusion_low_quantile, occlusion_high_quantile)
    group_frame = fragment_frame[
        fragment_frame["attention_occlusion_group"] != "intermediate"].copy()
    positive_frame = fragment_frame[
        fragment_frame["relevance_label"] == "positive_relevant"].copy()
    negative_frame = fragment_frame[
        fragment_frame["relevance_label"] == "negative_relevant"].copy()
    if fragment_frame.empty:
        group_summary = pd.DataFrame(columns=[
            "attention_occlusion_group", "relevance_label", "fragment_count",
            "pair_count", "mean_attention_enrichment",
            "mean_occlusion_importance_per_atom"])
    else:
        group_summary = (fragment_frame.groupby(
            ["attention_occlusion_group", "relevance_label"], dropna=False)
            .agg(fragment_count=("pair_id", "size"), pair_count=("pair_id", "nunique"),
                 mean_attention_enrichment=("attention_enrichment", "mean"),
                 mean_occlusion_importance_per_atom=("occlusion_importance_per_atom", "mean"))
            .reset_index())
    group_lookup = {
        (str(row.pair_id), int(row.fragment_rank)): (
            row.attention_occlusion_group, row.relevance_label)
        for row in fragment_frame.itertuples(index=False)}
    for _, properties in sdf_records:
        group, relevance = group_lookup[
            (str(properties["pair_id"]), int(properties["fragment_rank"]))]
        properties["attention_occlusion_group"] = group
        properties["relevance_label"] = relevance
    write_table(pair_frame, output / "pair_predictions.parquet")
    write_table(atom_frame, output / "atom_correspondences.parquet")
    write_table(fragment_frame, output / "fragment_correspondences.parquet")
    write_table(fragment_frame, output / "fragment_correspondences.tsv")
    write_table(group_frame, output / "four_group_fragments.parquet")
    write_table(group_frame, output / "four_group_fragments.tsv")
    write_table(positive_frame, output / "positive_relevant_fragments.parquet")
    write_table(positive_frame, output / "positive_relevant_fragments.tsv")
    write_table(negative_frame, output / "negative_relevant_fragments.parquet")
    write_table(negative_frame, output / "negative_relevant_fragments.tsv")
    write_table(group_summary, output / "fragment_group_summary.tsv")
    if not invalid.empty: write_table(invalid, output / "invalid_rows.tsv")
    _write_sdf(sdf_records, output / "fragments.sdf")
    _write_sdf([item for item in sdf_records
                if item[1]["relevance_label"] == "positive_relevant"],
               output / "positive_relevant_fragments.sdf")
    _write_sdf([item for item in sdf_records
                if item[1]["relevance_label"] == "negative_relevant"],
               output / "negative_relevant_fragments.sdf")
    write_json({"status": "complete", "pairs": len(pair_frame), "invalid_pairs": len(invalid),
                "fragment_relations": len(fragment_frame), "radius": radius,
                "top_fragments_per_attention_stratum": top_fragments,
                "selection_mode": selection_mode,
                "attention_quantiles": {"low": attention_low_quantile,
                                        "high": attention_high_quantile,
                                        "scope": "within each molecular pair"},
                "occlusion_thresholds": occlusion_thresholds,
                "group_counts": group_frame[
                    "attention_occlusion_group"].value_counts().to_dict(),
                "positive_relevant_fragments": len(positive_frame),
                "negative_relevant_fragments": len(negative_frame),
                "seeds": [item.seed for item in loaded],
                "interpretation": "Model explanation, not proof of a pharmacophore or binding mode."},
               output / "run_manifest.json")
    return pair_frame, atom_frame, fragment_frame, invalid

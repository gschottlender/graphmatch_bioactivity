"""Consensus of GraphMatch fragments for one anchor ligand across true positives."""
from __future__ import annotations

from itertools import combinations
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Scaffolds import MurckoScaffold


def atom_set(value) -> frozenset[int]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("Fragment atom indices must be a JSON list")
    result = frozenset(int(index) for index in parsed)
    if not result or min(result) < 0:
        raise ValueError("Fragment atom indices must be non-empty and non-negative")
    return result


def atoms_json(values: Iterable[int]) -> str:
    return json.dumps(sorted(int(value) for value in values))


def jaccard(left: Iterable[int], right: Iterable[int]) -> float:
    left, right = frozenset(left), frozenset(right)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _required(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def orient_fragment_records(
    selected_pairs: pd.DataFrame, fragments: pd.DataFrame
) -> pd.DataFrame:
    """Represent each pair twice so either ligand can be the fixed anchor."""
    _required(
        selected_pairs,
        {
            "pair_id", "label", "score", "selection_threshold",
            "molecule_1_id", "molecule_2_id", "canonical_smiles_1",
            "canonical_smiles_2",
        },
        "selected_pairs",
    )
    _required(
        fragments,
        {
            "pair_id", "fragment_rank", "atoms_a_json", "atoms_b_json",
            "fragment_alignment", "center_mutual_attention",
            "reciprocal_seed_fraction", "delta_a_logit_mean",
            "delta_b_logit_mean", "delta_both_logit_mean",
        },
        "fragment_correspondences",
    )
    if selected_pairs["pair_id"].duplicated().any():
        raise ValueError("selected_pairs must contain unique pair IDs")
    if not selected_pairs["label"].astype(int).eq(1).all():
        raise ValueError("Anchor consensus accepts only experimental positives")
    if not selected_pairs["score"].ge(selected_pairs["selection_threshold"]).all():
        raise ValueError("Anchor consensus accepts only correctly predicted positives")
    # Script 3 deliberately stores pair identity in both tables.  Validate all
    # duplicated fields before removing the fragment-table copy; otherwise
    # pandas appends _x/_y and the canonical molecule orientation disappears.
    shared = sorted((set(selected_pairs.columns) & set(fragments.columns)) - {"pair_id"})
    if shared:
        identity = fragments[["pair_id", *shared]].merge(
            selected_pairs[["pair_id", *shared]],
            on="pair_id",
            how="left",
            suffixes=("_fragment", "_selected"),
            validate="many_to_one",
        )
        for column in shared:
            left = identity[f"{column}_fragment"]
            right = identity[f"{column}_selected"]
            agrees = left.eq(right) | (left.isna() & right.isna())
            if not agrees.all():
                raise ValueError(
                    f"Fragment table disagrees with selected_pairs for {column}"
                )
        fragments = fragments.drop(columns=shared)
    merged = fragments.merge(
        selected_pairs[
            [
                "pair_id", "score", "selection_threshold", "molecule_1_id",
                "molecule_2_id", "canonical_smiles_1", "canonical_smiles_2",
            ]
        ],
        on="pair_id",
        how="inner",
        validate="many_to_one",
    )
    if len(merged) != len(fragments):
        raise ValueError("Some fragment rows do not refer to a selected TP pair")

    records: list[dict] = []
    for row in merged.itertuples(index=False):
        common = {
            "pair_id": str(row.pair_id),
            "score": float(row.score),
            "selection_threshold": float(row.selection_threshold),
            "fragment_rank": int(row.fragment_rank),
            "fragment_alignment": float(row.fragment_alignment),
            "center_mutual_attention": float(row.center_mutual_attention),
            "reciprocal_seed_fraction": float(row.reciprocal_seed_fraction),
            "delta_both_logit_mean": float(row.delta_both_logit_mean),
        }
        for column in (
            "attention_enrichment",
            "attention_log2_enrichment",
            "occlusion_excess_vs_matched",
            "occlusion_robust_z",
            "observed_null_percentile",
            "empirical_p_greater",
            "controls_valid",
        ):
            if hasattr(row, column):
                common[column] = float(getattr(row, column))
        for side in ("a", "b"):
            anchor_is_a = side == "a"
            records.append(
                {
                    **common,
                    "anchor_id": str(row.molecule_1_id if anchor_is_a else row.molecule_2_id),
                    "partner_id": str(row.molecule_2_id if anchor_is_a else row.molecule_1_id),
                    "anchor_side": side,
                    "anchor_smiles": str(row.canonical_smiles_1 if anchor_is_a else row.canonical_smiles_2),
                    "partner_smiles": str(row.canonical_smiles_2 if anchor_is_a else row.canonical_smiles_1),
                    "anchor_atoms_json": row.atoms_a_json if anchor_is_a else row.atoms_b_json,
                    "partner_atoms_json": row.atoms_b_json if anchor_is_a else row.atoms_a_json,
                    "delta_anchor_logit_mean": float(
                        row.delta_a_logit_mean if anchor_is_a else row.delta_b_logit_mean
                    ),
                    "delta_partner_logit_mean": float(
                        row.delta_b_logit_mean if anchor_is_a else row.delta_a_logit_mean
                    ),
                }
            )
    oriented = pd.DataFrame(records)
    if oriented.duplicated(["anchor_id", "pair_id", "fragment_rank"]).any():
        raise ValueError("Duplicate oriented fragment rank within an anchor/pair")
    return oriented


def select_joint_pair_fragments(
    oriented: pd.DataFrame,
    minimum_attention_enrichment: float = 1.0,
    minimum_occlusion_excess: float = 0.0,
    minimum_occlusion_percentile: float = 0.75,
    minimum_controls: int = 10,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Select one fragment per oriented pair that is high by both criteria.

    Attention and matched-occlusion percentiles are calculated within the held-out
    protein.  The conservative joint score is their minimum, so one very strong
    signal cannot compensate for a weak signal in the other modality.
    """
    _required(
        oriented,
        {
            "anchor_id", "partner_id", "pair_id", "fragment_rank",
            "anchor_smiles", "partner_smiles", "anchor_atoms_json",
            "partner_atoms_json", "attention_enrichment",
            "occlusion_excess_vs_matched", "observed_null_percentile",
            "controls_valid", "delta_anchor_logit_mean", "score",
            "selection_threshold",
        },
        "oriented matched-occlusion fragments",
    )
    work = oriented.copy()
    numeric = [
        "attention_enrichment", "occlusion_excess_vs_matched",
        "observed_null_percentile", "controls_valid",
    ]
    for column in numeric:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    finite = np.isfinite(work[numeric]).all(axis=1)
    controlled = finite & work["controls_valid"].ge(minimum_controls)
    reference = work.loc[controlled].copy()
    reference["joint_attention_percentile"] = reference["attention_enrichment"].rank(
        pct=True, method="average"
    )
    reference["joint_occlusion_rank_percentile"] = reference[
        "occlusion_excess_vs_matched"
    ].rank(pct=True, method="average")
    reference["joint_selection_score"] = np.minimum(
        reference["joint_attention_percentile"],
        reference["joint_occlusion_rank_percentile"],
    )
    eligible_mask = (
        reference["attention_enrichment"].gt(minimum_attention_enrichment)
        & reference["occlusion_excess_vs_matched"].gt(minimum_occlusion_excess)
        & reference["observed_null_percentile"].ge(minimum_occlusion_percentile)
    )
    eligible = reference.loc[eligible_mask].copy()
    selected_rows = []
    for (_, _), group in eligible.groupby(["anchor_id", "pair_id"], sort=True):
        chosen = group.sort_values(
            ["joint_selection_score", "attention_enrichment",
             "occlusion_excess_vs_matched", "fragment_rank"],
            ascending=[False, False, False, True],
            kind="mergesort",
        ).iloc[0]
        selected_rows.append(
            {
                "anchor_id": str(chosen["anchor_id"]),
                "pair_id": str(chosen["pair_id"]),
                "partner_id": str(chosen["partner_id"]),
                "score": float(chosen["score"]),
                "selection_threshold": float(chosen["selection_threshold"]),
                "anchor_smiles": str(chosen["anchor_smiles"]),
                "partner_smiles": str(chosen["partner_smiles"]),
                "joint_fragment_rank": int(chosen["fragment_rank"]),
                "joint_anchor_atoms_json": atoms_json(atom_set(chosen["anchor_atoms_json"])),
                "joint_partner_atoms_json": atoms_json(atom_set(chosen["partner_atoms_json"])),
                "joint_attention_enrichment": float(chosen["attention_enrichment"]),
                "joint_attention_percentile": float(chosen["joint_attention_percentile"]),
                "joint_occlusion_excess_vs_matched": float(
                    chosen["occlusion_excess_vs_matched"]
                ),
                "joint_occlusion_rank_percentile": float(
                    chosen["joint_occlusion_rank_percentile"]
                ),
                "joint_observed_null_percentile": float(chosen["observed_null_percentile"]),
                "joint_empirical_p_greater": float(chosen.get("empirical_p_greater", math.nan)),
                "joint_selection_score": float(chosen["joint_selection_score"]),
                "joint_delta_anchor_logit": float(chosen["delta_anchor_logit_mean"]),
            }
        )
    selected = pd.DataFrame(selected_rows)
    audit = {
        "input_oriented_fragment_rows": int(len(work)),
        "input_molecular_pairs": int(work["pair_id"].nunique()),
        "rows_with_matched_controls": int(controlled.sum()),
        "rows_passing_joint_filter": int(len(eligible)),
        "molecular_pairs_passing_joint_filter": int(eligible["pair_id"].nunique()),
        "oriented_anchor_pair_rows_selected": int(len(selected)),
        "minimum_attention_enrichment": float(minimum_attention_enrichment),
        "minimum_occlusion_excess": float(minimum_occlusion_excess),
        "minimum_occlusion_percentile": float(minimum_occlusion_percentile),
        "minimum_controls": int(minimum_controls),
    }
    return selected, audit


def select_pair_fragments(oriented: pd.DataFrame) -> pd.DataFrame:
    """Select the top-attention and strongest anchor-occlusion relation per pair."""
    records: list[dict] = []
    for (anchor, pair), group in oriented.groupby(["anchor_id", "pair_id"], sort=True):
        group = group.sort_values(["fragment_rank", "partner_id"], kind="mergesort")
        attention = group.iloc[0]
        finite = group.loc[np.isfinite(group["delta_anchor_logit_mean"])]
        occlusion = (
            finite.sort_values(
                ["delta_anchor_logit_mean", "fragment_rank"],
                ascending=[False, True],
                kind="mergesort",
            ).iloc[0]
            if not finite.empty
            else attention
        )
        attention_atoms = atom_set(attention["anchor_atoms_json"])
        occlusion_atoms = atom_set(occlusion["anchor_atoms_json"])
        records.append(
            {
                "anchor_id": str(anchor),
                "pair_id": str(pair),
                "partner_id": str(attention["partner_id"]),
                "score": float(attention["score"]),
                "selection_threshold": float(attention["selection_threshold"]),
                "anchor_smiles": str(attention["anchor_smiles"]),
                "partner_smiles": str(attention["partner_smiles"]),
                "attention_fragment_rank": int(attention["fragment_rank"]),
                "attention_anchor_atoms_json": atoms_json(attention_atoms),
                "attention_partner_atoms_json": atoms_json(atom_set(attention["partner_atoms_json"])),
                "attention_fragment_alignment": float(attention["fragment_alignment"]),
                "attention_center_mutual": float(attention["center_mutual_attention"]),
                "attention_reciprocal_seed_fraction": float(attention["reciprocal_seed_fraction"]),
                "attention_delta_anchor_logit": float(attention["delta_anchor_logit_mean"]),
                "occlusion_fragment_rank": int(occlusion["fragment_rank"]),
                "occlusion_anchor_atoms_json": atoms_json(occlusion_atoms),
                "occlusion_partner_atoms_json": atoms_json(atom_set(occlusion["partner_atoms_json"])),
                "occlusion_delta_anchor_logit": float(occlusion["delta_anchor_logit_mean"]),
                "attention_occlusion_jaccard": jaccard(attention_atoms, occlusion_atoms),
            }
        )
    return pd.DataFrame(records)


def _medoid(sets: list[frozenset[int]]) -> tuple[int, np.ndarray]:
    matrix = np.asarray([[jaccard(a, b) for b in sets] for a in sets], dtype=float)
    means = matrix.mean(axis=1)
    candidates = np.flatnonzero(np.isclose(means, means.max()))
    index = min(candidates, key=lambda value: tuple(sorted(sets[int(value)])))
    return int(index), matrix


def _connected_random_set(molecule: Chem.Mol, size: int, rng: np.random.Generator) -> frozenset[int]:
    components = [tuple(component) for component in Chem.GetMolFrags(molecule) if len(component) >= size]
    if not components:
        raise ValueError("Cannot sample a size-matched connected fragment")
    component = components[int(rng.integers(len(components)))]
    chosen = {int(component[int(rng.integers(len(component)))])}
    component_set = set(component)
    while len(chosen) < size:
        frontier = sorted(
            {
                neighbor.GetIdx()
                for atom_index in chosen
                for neighbor in molecule.GetAtomWithIdx(atom_index).GetNeighbors()
                if neighbor.GetIdx() in component_set and neighbor.GetIdx() not in chosen
            }
        )
        if not frontier:  # pragma: no cover - connected components guarantee growth
            raise RuntimeError("Connected-fragment sampling exhausted its frontier")
        chosen.add(int(frontier[int(rng.integers(len(frontier)))]))
    return frozenset(chosen)


def _null_overlap(
    molecule: Chem.Mol,
    sizes: list[int],
    observed: float,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    values = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        sampled = [_connected_random_set(molecule, size, rng) for size in sizes]
        values[replicate] = np.mean(
            [jaccard(sampled[left], sampled[right]) for left, right in combinations(range(len(sampled)), 2)]
        )
    return {
        "null_mean": float(values.mean()),
        "null_std": float(values.std()),
        "excess_over_null": float(observed - values.mean()),
        "empirical_p_upper": float((1 + np.count_nonzero(values >= observed)) / (replicates + 1)),
    }


def _scaffold(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return ""
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(molecule), canonical=True)


def summarize_anchors(
    pair_fragments: pd.DataFrame,
    minimum_partners: int = 3,
    overlap_threshold: float = 0.5,
    null_replicates: int = 1000,
    seed: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return anchor summaries, pairwise overlaps, atom frequencies and eligible pairs."""
    if minimum_partners < 2 or null_replicates < 1:
        raise ValueError("minimum_partners must be >=2 and null_replicates positive")
    summaries, overlaps, atom_rows, eligible_rows = [], [], [], []
    for anchor, raw_group in pair_fragments.groupby("anchor_id", sort=True):
        group = raw_group.drop_duplicates("partner_id").sort_values(
            ["score", "partner_id"], ascending=[False, True], kind="mergesort"
        )
        if len(group) < minimum_partners:
            continue
        smiles_values = group["anchor_smiles"].unique()
        if len(smiles_values) != 1:
            raise ValueError(f"Anchor {anchor} has inconsistent structures")
        molecule = Chem.MolFromSmiles(str(smiles_values[0]))
        if molecule is None:
            continue
        attention_sets = [atom_set(value) for value in group["attention_anchor_atoms_json"]]
        occlusion_sets = [atom_set(value) for value in group["occlusion_anchor_atoms_json"]]
        if max(max(values) for values in attention_sets + occlusion_sets) >= molecule.GetNumAtoms():
            raise ValueError(f"Fragment atom index exceeds anchor {anchor}")
        att_medoid_index, att_matrix = _medoid(attention_sets)
        occ_medoid_index, occ_matrix = _medoid(occlusion_sets)
        partner_scaffolds = group["partner_smiles"].map(_scaffold).tolist()
        att_values, occ_values = [], []
        att_cross_scaffold, occ_cross_scaffold = [], []
        for left, right in combinations(range(len(group)), 2):
            att_value = float(att_matrix[left, right])
            occ_value = float(occ_matrix[left, right])
            att_values.append(att_value)
            occ_values.append(occ_value)
            same_scaffold = partner_scaffolds[left] == partner_scaffolds[right]
            if not same_scaffold:
                att_cross_scaffold.append(att_value)
                occ_cross_scaffold.append(occ_value)
            overlaps.append(
                {
                    "anchor_id": anchor,
                    "partner_id_1": str(group.iloc[left]["partner_id"]),
                    "partner_id_2": str(group.iloc[right]["partner_id"]),
                    "attention_jaccard": att_value,
                    "occlusion_jaccard": occ_value,
                    "same_partner_scaffold": int(same_scaffold),
                }
            )
        att_mean, occ_mean = float(np.mean(att_values)), float(np.mean(occ_values))
        digest = hashlib.sha256(f"{seed}|{anchor}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big") % (2**32))
        att_null = _null_overlap(
            molecule, [len(value) for value in attention_sets], att_mean, null_replicates, rng
        )
        occ_null = _null_overlap(
            molecule, [len(value) for value in occlusion_sets], occ_mean, null_replicates, rng
        )
        att_medoid, occ_medoid = attention_sets[att_medoid_index], occlusion_sets[occ_medoid_index]
        att_support = np.asarray([jaccard(value, att_medoid) for value in attention_sets])
        occ_support = np.asarray([jaccard(value, occ_medoid) for value in occlusion_sets])
        for atom in molecule.GetAtoms():
            index = atom.GetIdx()
            atom_rows.append(
                {
                    "anchor_id": anchor,
                    "atom_index": index,
                    "element": atom.GetSymbol(),
                    "attention_top_frequency": float(np.mean([index in value for value in attention_sets])),
                    "occlusion_top_frequency": float(np.mean([index in value for value in occlusion_sets])),
                    "attention_consensus_medoid": int(index in att_medoid),
                    "occlusion_consensus_medoid": int(index in occ_medoid),
                }
            )
        summaries.append(
            {
                "anchor_id": anchor,
                "n_tp_partners": int(len(group)),
                "n_partner_scaffolds": int(len(set(partner_scaffolds))),
                "n_anchor_atoms": int(molecule.GetNumAtoms()),
                "attention_mean_pairwise_jaccard": att_mean,
                "attention_median_pairwise_jaccard": float(np.median(att_values)),
                "attention_cross_scaffold_mean_jaccard": (
                    float(np.mean(att_cross_scaffold)) if att_cross_scaffold else math.nan
                ),
                "attention_consensus_atoms_json": atoms_json(att_medoid),
                "attention_consensus_support_fraction": float(np.mean(att_support >= overlap_threshold)),
                "attention_exact_reuse_fraction": float(np.mean([value == att_medoid for value in attention_sets])),
                "attention_top_positive_occlusion_fraction": float(group["attention_delta_anchor_logit"].gt(0).mean()),
                "attention_top_median_occlusion_delta": float(group["attention_delta_anchor_logit"].median()),
                "attention_occlusion_mean_within_pair_jaccard": float(group["attention_occlusion_jaccard"].mean()),
                "occlusion_mean_pairwise_jaccard": occ_mean,
                "occlusion_median_pairwise_jaccard": float(np.median(occ_values)),
                "occlusion_cross_scaffold_mean_jaccard": (
                    float(np.mean(occ_cross_scaffold)) if occ_cross_scaffold else math.nan
                ),
                "occlusion_consensus_atoms_json": atoms_json(occ_medoid),
                "occlusion_consensus_support_fraction": float(np.mean(occ_support >= overlap_threshold)),
                "occlusion_exact_reuse_fraction": float(np.mean([value == occ_medoid for value in occlusion_sets])),
                "occlusion_top_positive_fraction": float(group["occlusion_delta_anchor_logit"].gt(0).mean()),
                **{f"attention_{key}": value for key, value in att_null.items()},
                **{f"occlusion_{key}": value for key, value in occ_null.items()},
            }
        )
        eligible_rows.append(group)
    return (
        pd.DataFrame(summaries),
        pd.DataFrame(overlaps),
        pd.DataFrame(atom_rows),
        pd.concat(eligible_rows, ignore_index=True) if eligible_rows else pair_fragments.iloc[0:0].copy(),
    )


def summarize_joint_anchors(
    pair_fragments: pd.DataFrame,
    minimum_partners: int = 3,
    minimum_partner_scaffolds: int = 2,
    overlap_threshold: float = 0.5,
    null_replicates: int = 200,
    maximum_anchors: int = 20,
    seed: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Measure reuse of fragments preselected jointly by attention and occlusion.

    The maximum-anchor cap is applied before pairwise/null calculations and is
    ranked only by partner count and joint evidence, never by the overlap outcome.
    """
    if minimum_partners < 2 or minimum_partner_scaffolds < 1:
        raise ValueError("minimum_partners must be >=2 and minimum_partner_scaffolds positive")
    if null_replicates < 1 or maximum_anchors < 0:
        raise ValueError("null_replicates must be positive and maximum_anchors non-negative")
    _required(
        pair_fragments,
        {
            "anchor_id", "pair_id", "partner_id", "anchor_smiles",
            "partner_smiles", "joint_anchor_atoms_json",
            "joint_partner_atoms_json", "joint_attention_enrichment",
            "joint_occlusion_excess_vs_matched", "joint_observed_null_percentile",
            "joint_selection_score", "joint_delta_anchor_logit",
        },
        "joint pair fragments",
    )

    candidates = []
    anchors_with_partners = 0
    anchors_with_scaffolds = 0
    for anchor, raw_group in pair_fragments.groupby("anchor_id", sort=True):
        group = raw_group.drop_duplicates("partner_id").sort_values(
            ["score", "partner_id"], ascending=[False, True], kind="mergesort"
        )
        if len(group) < minimum_partners:
            continue
        anchors_with_partners += 1
        smiles_values = group["anchor_smiles"].unique()
        if len(smiles_values) != 1:
            raise ValueError(f"Anchor {anchor} has inconsistent structures")
        molecule = Chem.MolFromSmiles(str(smiles_values[0]))
        if molecule is None:
            continue
        partner_scaffolds = group["partner_smiles"].map(_scaffold).tolist()
        if len(set(partner_scaffolds)) < minimum_partner_scaffolds:
            continue
        anchors_with_scaffolds += 1
        candidates.append(
            {
                "anchor_id": str(anchor),
                "group": group,
                "molecule": molecule,
                "partner_scaffolds": partner_scaffolds,
                "n_tp_partners": int(len(group)),
                "joint_strength": float(group["joint_selection_score"].mean()),
            }
        )
    candidates.sort(
        key=lambda item: (-item["n_tp_partners"], -item["joint_strength"], item["anchor_id"])
    )
    if maximum_anchors:
        candidates = candidates[:maximum_anchors]

    summaries, overlaps, atom_rows, eligible_rows = [], [], [], []
    for candidate in candidates:
        anchor = candidate["anchor_id"]
        group = candidate["group"]
        molecule = candidate["molecule"]
        partner_scaffolds = candidate["partner_scaffolds"]
        joint_sets = [atom_set(value) for value in group["joint_anchor_atoms_json"]]
        if max(max(values) for values in joint_sets) >= molecule.GetNumAtoms():
            raise ValueError(f"Fragment atom index exceeds anchor {anchor}")
        medoid_index, matrix = _medoid(joint_sets)
        values, cross_scaffold = [], []
        for left, right in combinations(range(len(group)), 2):
            value = float(matrix[left, right])
            values.append(value)
            same_scaffold = partner_scaffolds[left] == partner_scaffolds[right]
            if not same_scaffold:
                cross_scaffold.append(value)
            overlaps.append(
                {
                    "anchor_id": anchor,
                    "partner_id_1": str(group.iloc[left]["partner_id"]),
                    "partner_id_2": str(group.iloc[right]["partner_id"]),
                    "joint_fragment_jaccard": value,
                    "same_partner_scaffold": int(same_scaffold),
                }
            )
        observed = float(np.mean(values))
        digest = hashlib.sha256(f"joint|{seed}|{anchor}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big") % (2**32))
        null = _null_overlap(
            molecule,
            [len(value) for value in joint_sets],
            observed,
            null_replicates,
            rng,
        )
        medoid = joint_sets[medoid_index]
        support = np.asarray([jaccard(value, medoid) for value in joint_sets])
        for atom in molecule.GetAtoms():
            atom_index = atom.GetIdx()
            atom_rows.append(
                {
                    "anchor_id": anchor,
                    "atom_index": atom_index,
                    "element": atom.GetSymbol(),
                    "joint_top_frequency": float(
                        np.mean([atom_index in value for value in joint_sets])
                    ),
                    "joint_consensus_medoid": int(atom_index in medoid),
                }
            )
        summaries.append(
            {
                "anchor_id": anchor,
                "n_tp_partners": int(len(group)),
                "n_partner_scaffolds": int(len(set(partner_scaffolds))),
                "n_anchor_atoms": int(molecule.GetNumAtoms()),
                "joint_mean_pairwise_jaccard": observed,
                "joint_median_pairwise_jaccard": float(np.median(values)),
                "joint_cross_scaffold_mean_jaccard": (
                    float(np.mean(cross_scaffold)) if cross_scaffold else math.nan
                ),
                "joint_consensus_atoms_json": atoms_json(medoid),
                "joint_consensus_support_fraction": float(
                    np.mean(support >= overlap_threshold)
                ),
                "joint_exact_reuse_fraction": float(
                    np.mean([value == medoid for value in joint_sets])
                ),
                "joint_attention_enrichment_mean": float(
                    group["joint_attention_enrichment"].mean()
                ),
                "joint_attention_enrichment_median": float(
                    group["joint_attention_enrichment"].median()
                ),
                "joint_occlusion_excess_mean": float(
                    group["joint_occlusion_excess_vs_matched"].mean()
                ),
                "joint_occlusion_excess_median": float(
                    group["joint_occlusion_excess_vs_matched"].median()
                ),
                "joint_observed_null_percentile_mean": float(
                    group["joint_observed_null_percentile"].mean()
                ),
                "joint_selection_score_mean": float(group["joint_selection_score"].mean()),
                "joint_selection_score_median": float(
                    group["joint_selection_score"].median()
                ),
                "joint_positive_anchor_occlusion_fraction": float(
                    group["joint_delta_anchor_logit"].gt(0).mean()
                ),
                **{f"joint_{key}": value for key, value in null.items()},
            }
        )
        eligible_rows.append(group)
    audit = {
        "anchors_with_minimum_partners": int(anchors_with_partners),
        "anchors_with_minimum_partner_scaffolds": int(anchors_with_scaffolds),
        "anchors_selected_before_null": int(len(candidates)),
    }
    return (
        pd.DataFrame(summaries),
        pd.DataFrame(overlaps),
        pd.DataFrame(atom_rows),
        pd.concat(eligible_rows, ignore_index=True)
        if eligible_rows
        else pair_fragments.iloc[0:0].copy(),
        audit,
    )


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    suffix = hashlib.sha256(str(value).encode()).hexdigest()[:8]
    return f"{(cleaned or 'anchor')[:60]}_{suffix}"


def _frequency_image(molecule: Chem.Mol, frequencies: dict[int, float], legend: str):
    from matplotlib import colormaps

    colors = {
        index: tuple(float(value) for value in colormaps["YlOrRd"](0.15 + 0.85 * frequency)[:3])
        for index, frequency in frequencies.items()
        if frequency > 0
    }
    return Draw.MolToImage(
        molecule,
        size=(700, 500),
        legend=legend,
        highlightAtoms=sorted(colors),
        highlightAtomColors=colors,
        highlightAtomRadii={index: 0.45 for index in colors},
    )


def write_anchor_figures(
    summary: pd.DataFrame,
    pair_fragments: pd.DataFrame,
    atom_consensus: pd.DataFrame,
    destination: Path,
    example_partners: int = 5,
    maximum_heatmap_partners: int = 40,
    dpi: int = 300,
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    examples = destination / "examples"
    examples.mkdir(exist_ok=True)
    invalid_formats = set(formats) - {"png", "svg", "pdf"}
    if invalid_formats or not formats:
        raise ValueError(f"Unsupported or empty figure formats: {sorted(invalid_formats)}")
    written: list[Path] = []
    joint_mode = "joint_mean_pairwise_jaccard" in summary.columns
    sort_column = (
        "joint_selection_score_mean"
        if joint_mode
        else "attention_mean_pairwise_jaccard"
    )
    for record in summary.sort_values(
        [sort_column, "n_tp_partners"], ascending=False
    ).itertuples(index=False):
        anchor = str(record.anchor_id)
        group = pair_fragments.loc[pair_fragments["anchor_id"].eq(anchor)].head(maximum_heatmap_partners)
        atoms = atom_consensus.loc[atom_consensus["anchor_id"].eq(anchor)].sort_values("atom_index")
        molecule = Chem.MolFromSmiles(str(group["anchor_smiles"].iloc[0]))
        if molecule is None:
            continue
        if joint_mode:
            frequency = dict(zip(atoms["atom_index"], atoms["joint_top_frequency"]))
            consensus = dict(zip(atoms["atom_index"], atoms["joint_consensus_medoid"]))
            first_image = _frequency_image(
                molecule, frequency, "High attention and high occlusion frequency"
            )
            second_image = _frequency_image(
                molecule, consensus, "Consensus fragment (medoid)"
            )
            atom_column = "joint_anchor_atoms_json"
            partner_atom_column = "joint_partner_atoms_json"
            matrix_title = "Jointly selected fragment per comparison"
            overlap_title = "Jaccard overlap of jointly selected fragments"
            first_title, second_title = "Selection frequency", "Consensus region"
        else:
            attention_frequency = dict(
                zip(atoms["atom_index"], atoms["attention_top_frequency"])
            )
            occlusion_frequency = dict(
                zip(atoms["atom_index"], atoms["occlusion_top_frequency"])
            )
            first_image = _frequency_image(
                molecule, attention_frequency, "Frequency in the highest-attention fragment"
            )
            second_image = _frequency_image(
                molecule, occlusion_frequency, "Frequency in the highest-occlusion fragment"
            )
            atom_column = "attention_anchor_atoms_json"
            partner_atom_column = "attention_partner_atoms_json"
            matrix_title = "Highest-attention fragment per comparison"
            overlap_title = "Jaccard overlap of highest-attention fragments"
            first_title, second_title = "Attention consensus", "Occlusion consensus"
        inclusion_matrix = np.asarray(
            [[index in atom_set(value) for index in atoms["atom_index"]] for value in group[atom_column]],
            dtype=float,
        )
        overlap = np.asarray(
            [[jaccard(atom_set(a), atom_set(b)) for b in group[atom_column]]
             for a in group[atom_column]],
            dtype=float,
        )
        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        axes[0, 0].imshow(first_image); axes[0, 0].axis("off"); axes[0, 0].set_title(first_title)
        axes[0, 1].imshow(second_image); axes[0, 1].axis("off"); axes[0, 1].set_title(second_title)
        image = axes[1, 0].imshow(inclusion_matrix, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        axes[1, 0].set(xlabel="Anchor atom", ylabel="True-positive partner", title=matrix_title)
        axes[1, 0].set_yticks(range(len(group)), [str(value)[:18] for value in group["partner_id"]], fontsize=7)
        axes[1, 0].set_xticks(range(len(atoms)), atoms["atom_index"], fontsize=7)
        fig.colorbar(image, ax=axes[1, 0], fraction=0.04)
        image = axes[1, 1].imshow(overlap, cmap="viridis", vmin=0, vmax=1)
        axes[1, 1].set(xlabel="True-positive partner", ylabel="True-positive partner", title=overlap_title)
        fig.colorbar(image, ax=axes[1, 1], fraction=0.04)
        fig.suptitle(
            f"Fragment consensus · anchor {anchor} · {int(record.n_tp_partners)} TP",
            fontsize=16,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        stem = safe_name(anchor)
        for suffix in formats:
            path = destination / f"anchor_{stem}.{suffix}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

        example_group = group.head(example_partners)
        molecules, legends, highlights = [], [], []
        for row in example_group.itertuples(index=False):
            partner = Chem.MolFromSmiles(str(row.partner_smiles))
            if partner is None:
                continue
            molecules.extend([molecule, partner])
            if joint_mode:
                detail = (
                    f"TP={float(row.score):.3f}  A={float(row.joint_attention_enrichment):.2f}  "
                    f"Δocc={float(row.joint_occlusion_excess_vs_matched):.2f}"
                )
            else:
                detail = (
                    f"TP score={float(row.score):.3f}  "
                    f"Δlogit={float(row.attention_delta_anchor_logit):.3f}"
                )
            legends.extend([f"Anchor vs {str(row.partner_id)[:16]}", detail])
            highlights.extend([
                sorted(atom_set(getattr(row, atom_column))),
                sorted(atom_set(getattr(row, partner_atom_column))),
            ])
        if molecules:
            grid = Draw.MolsToGridImage(
                molecules,
                molsPerRow=2,
                subImgSize=(500, 360),
                legends=legends,
                highlightAtomLists=highlights,
                useSVG=False,
            )
            path = examples / f"anchor_{stem}_correspondences.png"
            grid.save(path)
            written.append(path)
    return written

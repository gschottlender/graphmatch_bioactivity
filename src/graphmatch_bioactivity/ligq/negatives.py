"""Study dataset routines adapted from 02_recopilar_ligandos_negativos.py."""
from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.spatial import cKDTree

from .positives import normalize_pfam_id, require_columns


KNOWN_REQUIRED_COLUMNS = {
    "uniprot_id",
    "chem_comp_id",
    "source",
    "binding_sites",
    "pchembl",
    "smiles",
}


POSITIVE_REQUIRED_COLUMNS = {
    "uniprot_id",
    "protein_sequence",
    "pfam_id",
    "chem_comp_id",
    "smiles",
    "canonical_smiles",
}


DESCRIPTOR_COLUMNS = (
    "mol_wt",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
    "fraction_csp3",
    "formal_charge",
)


OUTPUT_COLUMNS = (
    "uniprot_id",
    "protein_sequence",
    "pfam_id",
    "chem_comp_id",
    "smiles",
    "canonical_smiles",
    "source",
    "pchembl",
    "origin_uniprot_id",
    "origin_pfam_id",
    "origin_uniprot_ids",
    "origin_pfam_ids",
    "origin_target_count",
    "scaffold_smiles",
    *DESCRIPTOR_COLUMNS,
    "matched_positive_chem_comp_id",
    "matched_positive_canonical_smiles",
    "descriptor_distance",
    "max_tanimoto_to_target_positives",
    "max_tanimoto_to_selected_negatives",
    "selection_rank",
    "selection_constraint_level",
)


def _normalized_sites(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        values = value
    else:
        values = (value,)
    return sorted({site for item in values if (site := normalize_pfam_id(item))})


def _contains_family(value: Any, pfam_id: str) -> bool:
    return normalize_pfam_id(pfam_id) in _normalized_sites(value)


def _json_sorted(values: Iterable[Any]) -> str:
    cleaned = sorted(
        {
            str(value)
            for value in values
            if value is not None
            and not (isinstance(value, float) and np.isnan(value))
            and str(value)
        }
    )
    return json.dumps(cleaned, ensure_ascii=False)


def _json_sites(values: Iterable[Any]) -> str:
    sites: set[str] = set()
    for value in values:
        sites.update(_normalized_sites(value))
    return json.dumps(sorted(sites), ensure_ascii=False)


def molecule_descriptors(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(
        [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Lipinski.NumRotatableBonds(mol),
            Lipinski.RingCount(mol),
            Lipinski.FractionCSP3(mol),
            sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
        ],
        dtype=np.float64,
    )


def scaffold_smiles(mol: Chem.Mol, canonical_smiles: str) -> str:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    value = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    # Acyclic molecules have an empty Murcko scaffold. Treat their complete
    # canonical structures as distinct scaffold keys instead of collapsing all.
    return value if value else f"ACYCLIC::{canonical_smiles}"


def parse_structures(
    smiles_values: Iterable[Any],
    radius: int,
    n_bits: int,
    compute_features: bool = True,
    progress_label: str = "structures",
) -> tuple[dict[str, str], dict[str, dict[str, Any]], list[str]]:
    """Parse unique SMILES and return raw-to-canonical plus canonical features."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    raw_to_canonical: dict[str, str] = {}
    features: dict[str, dict[str, Any]] = {}
    invalid: list[str] = []
    unique_smiles = pd.Series(smiles_values, dtype="object").dropna().astype(str).unique()

    for index, raw_smiles in enumerate(unique_smiles, start=1):
        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None:
            invalid.append(raw_smiles)
            continue
        seen: set[str] = set()
        canonical = str(raw_smiles)
        canonical_mol = mol
        for _ in range(8):
            next_value = Chem.MolToSmiles(
                canonical_mol, canonical=True, isomericSmiles=True
            )
            if next_value == canonical:
                break
            if next_value in seen:
                canonical_mol = None
                break
            seen.add(canonical)
            canonical = next_value
            canonical_mol = Chem.MolFromSmiles(canonical)
            if canonical_mol is None:
                break
        else:
            canonical_mol = None
        if canonical_mol is None:
            invalid.append(raw_smiles)
            continue
        raw_to_canonical[raw_smiles] = canonical
        if compute_features and canonical not in features:
            features[canonical] = {
                "fingerprint": generator.GetFingerprint(canonical_mol),
                "descriptors": molecule_descriptors(canonical_mol),
                "scaffold_smiles": scaffold_smiles(canonical_mol, canonical),
            }
        if index % 50_000 == 0:
            print(
                f"[INFO] Parsed {index:,}/{len(unique_smiles):,} unique "
                f"{progress_label}"
            )
    return raw_to_canonical, features, invalid


def build_candidate_pool(
    known_binding: pd.DataFrame,
    pfam_id: str,
    minimum_pchembl: float = 6.5,
    radius: int = 2,
    n_bits: int = 1024,
) -> tuple[pd.DataFrame, list[Any], dict[str, Any]]:
    """Build strong ChEMBL bioactive candidates with no known target-Pfam link."""
    require_columns(known_binding, KNOWN_REQUIRED_COLUMNS, "known_binding_data.parquet")
    target = normalize_pfam_id(pfam_id)
    frame = known_binding.loc[:, sorted(KNOWN_REQUIRED_COLUMNS)].copy()
    frame["uniprot_id"] = frame["uniprot_id"].astype(str)
    frame["chem_comp_id"] = frame["chem_comp_id"].astype(str)
    frame["pchembl"] = pd.to_numeric(frame["pchembl"], errors="coerce")
    frame["_has_target_family"] = frame["binding_sites"].map(
        lambda value: _contains_family(value, target)
    )

    family_raw_smiles = frame.loc[frame["_has_target_family"], "smiles"]
    family_raw_to_canonical, _, invalid_family = parse_structures(
        family_raw_smiles,
        radius=radius,
        n_bits=n_bits,
        compute_features=False,
        progress_label=f"{target} exclusion structures",
    )
    excluded_canonical = set(family_raw_to_canonical.values())

    strong_outside = frame.loc[
        frame["source"].fillna("").astype(str).str.lower().eq("chembl")
        & frame["pchembl"].ge(minimum_pchembl)
        & ~frame["_has_target_family"]
    ].copy()
    raw_to_canonical, structure_features, invalid_candidates = parse_structures(
        strong_outside["smiles"],
        radius=radius,
        n_bits=n_bits,
        compute_features=True,
        progress_label="outside-Pfam bioactives",
    )
    strong_outside["canonical_smiles"] = strong_outside["smiles"].astype(str).map(
        raw_to_canonical
    )
    strong_outside = strong_outside.dropna(subset=["canonical_smiles"])
    strong_outside = strong_outside.loc[
        ~strong_outside["canonical_smiles"].isin(excluded_canonical)
    ].copy()
    if strong_outside.empty:
        raise ValueError(
            f"No strong ChEMBL bioactives outside {target} remained after filtering"
        )

    strong_outside["_origin_pfam"] = strong_outside["binding_sites"].map(
        lambda value: next(iter(_normalized_sites(value)), "UNASSIGNED")
    )
    ordered = strong_outside.sort_values(
        ["pchembl", "chem_comp_id", "uniprot_id"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    best = ordered.drop_duplicates("canonical_smiles", keep="first").copy()
    best = best.rename(
        columns={
            "uniprot_id": "origin_uniprot_id",
            "_origin_pfam": "origin_pfam_id",
        }
    )

    descriptor_matrix = np.vstack(
        [structure_features[value]["descriptors"] for value in best["canonical_smiles"]]
    )
    for column_index, column in enumerate(DESCRIPTOR_COLUMNS):
        best[column] = descriptor_matrix[:, column_index]
    best["scaffold_smiles"] = best["canonical_smiles"].map(
        lambda value: structure_features[value]["scaffold_smiles"]
    )
    best = best.loc[
        :,
        [
            "chem_comp_id",
            "smiles",
            "canonical_smiles",
            "source",
            "pchembl",
            "origin_uniprot_id",
            "origin_pfam_id",
            "scaffold_smiles",
            *DESCRIPTOR_COLUMNS,
        ],
    ].reset_index(drop=True)
    fingerprints = [
        structure_features[value]["fingerprint"] for value in best["canonical_smiles"]
    ]

    # Aggregate complete origin provenance only for structures that can be
    # selected. This remains independent of per-protein matching.
    grouped = strong_outside.groupby("canonical_smiles", sort=False)
    origin_uniprots = grouped["uniprot_id"].agg(_json_sorted)
    origin_pfams = grouped["binding_sites"].agg(_json_sites)
    origin_counts = grouped["uniprot_id"].nunique()
    best["origin_uniprot_ids"] = best["canonical_smiles"].map(origin_uniprots)
    best["origin_pfam_ids"] = best["canonical_smiles"].map(origin_pfams)
    best["origin_target_count"] = (
        best["canonical_smiles"].map(origin_counts).fillna(1).astype(int)
    )

    stats = {
        "strong_outside_rows": int(len(strong_outside)),
        "candidate_structures": int(len(best)),
        "excluded_target_family_structures": int(len(excluded_canonical)),
        "invalid_target_family_smiles": int(len(invalid_family)),
        "invalid_candidate_smiles": int(len(invalid_candidates)),
    }
    return best, fingerprints, stats


def prepare_positive_features(
    positives: pd.DataFrame,
    radius: int,
    n_bits: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    require_columns(positives, POSITIVE_REQUIRED_COLUMNS, "positive_ligands.parquet")
    frame = positives.copy()
    frame["uniprot_id"] = frame["uniprot_id"].astype(str)
    raw_to_canonical, features, invalid = parse_structures(
        frame["canonical_smiles"],
        radius=radius,
        n_bits=n_bits,
        compute_features=True,
        progress_label="positive structures",
    )
    if invalid:
        raise ValueError(
            f"The positive catalogue contains {len(invalid)} invalid canonical SMILES"
        )
    parsed_canonical = frame["canonical_smiles"].astype(str).map(raw_to_canonical)
    mismatch = frame.loc[parsed_canonical != frame["canonical_smiles"].astype(str)]
    if not mismatch.empty:
        frame["canonical_smiles"] = parsed_canonical

    descriptor_matrix = np.vstack(
        [features[value]["descriptors"] for value in frame["canonical_smiles"]]
    )
    for column_index, column in enumerate(DESCRIPTOR_COLUMNS):
        frame[column] = descriptor_matrix[:, column_index]
    frame["_fingerprint"] = frame["canonical_smiles"].map(
        lambda value: features[value]["fingerprint"]
    )
    return frame, features


def robust_scale_fit(candidate_descriptors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(candidate_descriptors, axis=0)
    q25 = np.quantile(candidate_descriptors, 0.25, axis=0)
    q75 = np.quantile(candidate_descriptors, 0.75, axis=0)
    scale = q75 - q25
    standard_deviation = np.std(candidate_descriptors, axis=0)
    scale = np.where(scale > 1e-12, scale, standard_deviation)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return center, scale


def _constraint_level(
    row: pd.Series,
    used_scaffolds: set[str],
    origin_protein_counts: Counter[str],
    origin_pfam_counts: Counter[str],
    max_per_origin_protein: int,
    max_per_origin_pfam: int,
) -> int:
    scaffold_new = str(row["scaffold_smiles"]) not in used_scaffolds
    protein_ok = origin_protein_counts[str(row["origin_uniprot_id"])] < max_per_origin_protein
    pfam_ok = origin_pfam_counts[str(row["origin_pfam_id"])] < max_per_origin_pfam
    if scaffold_new and protein_ok and pfam_ok:
        return 0
    if scaffold_new and protein_ok:
        return 1
    if scaffold_new:
        return 2
    return 3


def select_diverse_negatives(
    positives: pd.DataFrame,
    candidates: pd.DataFrame,
    candidate_fingerprints: list[Any],
    tanimoto_threshold: float = 0.4,
    negatives_per_positive: float = 1.0,
    candidate_neighbors: int = 4096,
    max_per_origin_protein: int = 2,
    max_origin_pfam_fraction: float = 0.05,
    initial_negatives: pd.DataFrame | None = None,
    reserved_smiles: Iterable[str] = (),
    reference_positives: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Select globally unique, target-specific diverse matched negatives."""
    if not 0.0 < tanimoto_threshold <= 1.0:
        raise ValueError("tanimoto_threshold must be in (0, 1]")
    if negatives_per_positive <= 0:
        raise ValueError("negatives_per_positive must be positive")
    if candidate_neighbors < 1 or max_per_origin_protein < 1:
        raise ValueError("candidate_neighbors and max_per_origin_protein must be positive")
    if not 0.0 < max_origin_pfam_fraction <= 1.0:
        raise ValueError("max_origin_pfam_fraction must be in (0, 1]")

    candidate_descriptor_matrix = candidates.loc[:, DESCRIPTOR_COLUMNS].to_numpy(float)
    center, scale = robust_scale_fit(candidate_descriptor_matrix)
    candidate_scaled = (candidate_descriptor_matrix - center) / scale
    tree = cKDTree(candidate_scaled)
    query_k = min(candidate_neighbors, len(candidates))

    used_global_canonical: set[str] = set(reserved_smiles)
    selected_rows: list[dict[str, Any]] = []
    initial = initial_negatives if initial_negatives is not None else pd.DataFrame()
    if not initial.empty:
        selected_rows = initial.to_dict("records")
        used_global_canonical.update(initial["canonical_smiles"].astype(str))
    fingerprints_by_smiles = dict(zip(candidates["canonical_smiles"], candidate_fingerprints))
    summary_rows: list[dict[str, Any]] = []
    constraint_names = {
        0: "strict",
        1: "relaxed_origin_pfam",
        2: "relaxed_origin_protein",
        3: "relaxed_scaffold",
    }

    protein_groups = list(positives.groupby("uniprot_id", sort=True))
    protein_groups.sort(key=lambda item: (-len(item[1]), str(item[0])))
    for protein_index, (uniprot_id, protein_positives) in enumerate(
        protein_groups, start=1
    ):
        protein_positives = protein_positives.sort_values(
            ["selection_rank", "chem_comp_id"]
            if "selection_rank" in protein_positives.columns
            else ["chem_comp_id"],
            kind="mergesort",
        ).reset_index(drop=True)
        positive_fingerprints = protein_positives["_fingerprint"].tolist()
        if reference_positives is not None:
            positive_fingerprints = reference_positives.loc[
                reference_positives["uniprot_id"].eq(uniprot_id), "_fingerprint"
            ].tolist()
            if not positive_fingerprints:
                raise ValueError(f"Missing reference positives for {uniprot_id}")
        target_count = int(math.ceil(len(protein_positives) * negatives_per_positive))
        max_per_origin_pfam = max(
            2, int(math.ceil(target_count * max_origin_pfam_fraction))
        )
        selected_negative_fps: list[Any] = []
        used_scaffolds: set[str] = set()
        origin_protein_counts: Counter[str] = Counter()
        origin_pfam_counts: Counter[str] = Counter()
        selected_for_protein = 0
        constraints_used: Counter[str] = Counter()
        if not initial.empty:
            for row in initial.loc[initial["uniprot_id"].eq(uniprot_id)].to_dict("records"):
                selected_negative_fps.append(fingerprints_by_smiles[row["canonical_smiles"]])
                used_scaffolds.add(str(row["scaffold_smiles"]))
                origin_protein_counts[str(row["origin_uniprot_id"])] += 1
                origin_pfam_counts[str(row["origin_pfam_id"])] += 1
                constraints_used[str(row["selection_constraint_level"])] += 1
                selected_for_protein += 1

        for match_index in range(selected_for_protein, target_count):
            positive = protein_positives.iloc[match_index % len(protein_positives)]
            positive_descriptor = positive.loc[list(DESCRIPTOR_COLUMNS)].to_numpy(float)
            positive_scaled = (positive_descriptor - center) / scale
            distances, indices = tree.query(positive_scaled, k=query_k)
            distances = np.atleast_1d(distances)
            indices = np.atleast_1d(indices).astype(int)

            fallback: dict[int, tuple[int, float, float, float]] = {}
            for candidate_index, descriptor_distance in zip(indices, distances):
                row = candidates.iloc[candidate_index]
                canonical = str(row["canonical_smiles"])
                if canonical in used_global_canonical:
                    continue
                fingerprint = candidate_fingerprints[candidate_index]
                similarities_to_positives = DataStructs.BulkTanimotoSimilarity(
                    fingerprint, positive_fingerprints
                )
                max_to_positives = float(max(similarities_to_positives))
                if max_to_positives >= tanimoto_threshold:
                    continue
                if selected_negative_fps:
                    similarities_to_negatives = DataStructs.BulkTanimotoSimilarity(
                        fingerprint, selected_negative_fps
                    )
                    max_to_negatives = float(max(similarities_to_negatives))
                    if max_to_negatives >= tanimoto_threshold:
                        continue
                else:
                    max_to_negatives = float("nan")

                level = _constraint_level(
                    row,
                    used_scaffolds,
                    origin_protein_counts,
                    origin_pfam_counts,
                    max_per_origin_protein=max_per_origin_protein,
                    max_per_origin_pfam=max_per_origin_pfam,
                )
                fallback.setdefault(
                    level,
                    (
                        int(candidate_index),
                        float(descriptor_distance),
                        max_to_positives,
                        max_to_negatives,
                    ),
                )
                if level == 0:
                    break

            if not fallback:
                break
            selected_level = min(fallback)
            candidate_index, distance, max_to_positives, max_to_negatives = fallback[
                selected_level
            ]
            candidate = candidates.iloc[candidate_index]
            fingerprint = candidate_fingerprints[candidate_index]
            canonical = str(candidate["canonical_smiles"])
            used_global_canonical.add(canonical)
            selected_negative_fps.append(fingerprint)
            used_scaffolds.add(str(candidate["scaffold_smiles"]))
            origin_protein_counts[str(candidate["origin_uniprot_id"])] += 1
            origin_pfam_counts[str(candidate["origin_pfam_id"])] += 1
            selected_for_protein += 1
            constraint_name = constraint_names[selected_level]
            constraints_used[constraint_name] += 1

            output = candidate.to_dict()
            output.update(
                {
                    "uniprot_id": str(uniprot_id),
                    "protein_sequence": positive["protein_sequence"],
                    "pfam_id": normalize_pfam_id(positive["pfam_id"]),
                    "matched_positive_chem_comp_id": str(positive["chem_comp_id"]),
                    "matched_positive_canonical_smiles": str(
                        positive["canonical_smiles"]
                    ),
                    "descriptor_distance": distance,
                    "max_tanimoto_to_target_positives": max_to_positives,
                    "max_tanimoto_to_selected_negatives": max_to_negatives,
                    "selection_rank": selected_for_protein,
                    "selection_constraint_level": constraint_name,
                }
            )
            selected_rows.append(output)

        summary_rows.append(
            {
                "uniprot_id": str(uniprot_id),
                "pfam_id": normalize_pfam_id(protein_positives.iloc[0]["pfam_id"]),
                "n_positives": int(len(protein_positives)),
                "target_negatives": target_count,
                "selected_negatives": selected_for_protein,
                "complete": selected_for_protein == target_count,
                "strict_selections": constraints_used["strict"],
                "relaxed_origin_pfam": constraints_used["relaxed_origin_pfam"],
                "relaxed_origin_protein": constraints_used["relaxed_origin_protein"],
                "relaxed_scaffold": constraints_used["relaxed_scaffold"],
                "unique_origin_proteins": len(origin_protein_counts),
                "unique_origin_pfams": len(origin_pfam_counts),
                "unique_scaffolds": len(used_scaffolds),
            }
        )
        if protein_index % 25 == 0 or protein_index == len(protein_groups):
            print(
                f"[INFO] Selected negatives for {protein_index:,}/"
                f"{len(protein_groups):,} proteins"
            )

    selected = pd.DataFrame(selected_rows)
    if selected.empty:
        selected = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        selected = selected.loc[:, list(OUTPUT_COLUMNS)].sort_values(
            ["uniprot_id", "selection_rank"], kind="mergesort"
        ).reset_index(drop=True)
    summary = pd.DataFrame(summary_rows).sort_values("uniprot_id").reset_index(drop=True)
    stats = {
        "proteins": int(len(summary)),
        "complete_proteins": int(summary["complete"].sum()),
        "target_negatives": int(summary["target_negatives"].sum()),
        "selected_negatives": int(len(selected)),
        "globally_unique_negative_structures": int(selected["canonical_smiles"].nunique()),
        "constraint_levels": (
            selected["selection_constraint_level"].value_counts().sort_index().to_dict()
            if not selected.empty
            else {}
        ),
        "descriptor_scaling_center": dict(zip(DESCRIPTOR_COLUMNS, center.tolist())),
        "descriptor_scaling_scale": dict(zip(DESCRIPTOR_COLUMNS, scale.tolist())),
    }
    return selected, summary, stats

"""Study dataset routines adapted from 01_recopilar_ligandos_positivos.py."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


DEFAULT_HF_REPO = "gschottlender/LigQ_2"


KNOWN_REQUIRED_COLUMNS = {
    "uniprot_id",
    "chem_comp_id",
    "binding_sites",
    "smiles",
}


KNOWN_OPTIONAL_COLUMNS = (
    "source",
    "pdb_ids",
    "pchembl",
    "mechanism",
    "activity_comment",
    "curation_method",
)


DOMAIN_REQUIRED_COLUMNS = {"uniprot_id", "pfam_id"}


OUTPUT_COLUMNS = (
    "uniprot_id",
    "protein_sequence",
    "pfam_id",
    "chem_comp_id",
    "smiles",
    "canonical_smiles",
    "source",
    "pchembl",
    "mechanism",
    "activity_comment",
    "curation_method",
    "pdb_ids",
    "all_chem_comp_ids",
    "all_sources",
    "duplicate_record_count",
    "selection_rank",
    "max_tanimoto_to_previous",
)


def normalize_pfam_id(value: Any) -> str:
    """Normalize a Pfam accession, removing an optional version suffix."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().upper().split(".", 1)[0]


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def parse_fasta(path: Path) -> dict[str, str]:
    """Read LigQ_2 target FASTA into a UniProt-to-sequence mapping."""
    sequences: dict[str, str] = {}
    current_id: str | None = None
    chunks: list[str] = []

    def commit() -> None:
        if current_id is None:
            return
        sequence = "".join(chunks).replace(" ", "").upper()
        if not sequence:
            raise ValueError(f"Empty FASTA sequence for {current_id} in {path}")
        previous = sequences.get(current_id)
        if previous is not None and previous != sequence:
            raise ValueError(f"Conflicting FASTA sequences for {current_id} in {path}")
        sequences[current_id] = sequence

    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                commit()
                token = line[1:].split(maxsplit=1)[0]
                pipe_parts = token.split("|")
                if len(pipe_parts) >= 2 and pipe_parts[0].lower() in {"sp", "tr"}:
                    token = pipe_parts[1]
                current_id = token
                chunks = []
            else:
                if current_id is None:
                    raise ValueError(f"Sequence found before the first FASTA header in {path}")
                chunks.append(line)
    commit()

    if not sequences:
        raise ValueError(f"No sequences found in FASTA file: {path}")
    return sequences


def _as_flat_strings(values: Iterable[Any]) -> list[str]:
    flattened: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        if isinstance(value, (list, tuple, set, np.ndarray)):
            items = value
        else:
            items = (value,)
        for item in items:
            if item is None or (isinstance(item, float) and np.isnan(item)):
                continue
            text = str(item)
            if text and text not in seen:
                seen.add(text)
                flattened.append(text)
    return sorted(flattened)


def _json_strings(values: Iterable[Any]) -> str:
    return json.dumps(_as_flat_strings(values), ensure_ascii=False)


def filter_family_rows(
    known_binding: pd.DataFrame,
    protein_domains: pd.DataFrame,
    pfam_id: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Filter ligand rows by their binding site and validate domain membership."""
    require_columns(known_binding, KNOWN_REQUIRED_COLUMNS, "known_binding_data.parquet")
    require_columns(protein_domains, DOMAIN_REQUIRED_COLUMNS, "protein_domains.parquet")

    target = normalize_pfam_id(pfam_id)
    if not target:
        raise ValueError("The requested Pfam identifier is empty")

    domains = protein_domains.loc[:, ["uniprot_id", "pfam_id"]].copy()
    domains["uniprot_id"] = domains["uniprot_id"].astype(str)
    domains["_normalized_pfam"] = domains["pfam_id"].map(normalize_pfam_id)
    family_proteins = sorted(
        domains.loc[domains["_normalized_pfam"] == target, "uniprot_id"].unique()
    )
    if not family_proteins:
        raise ValueError(f"Pfam family {target} was not found in protein_domains.parquet")

    frame = known_binding.copy()
    for column in KNOWN_OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame["uniprot_id"] = frame["uniprot_id"].astype(str)
    frame["_record_order"] = np.arange(len(frame), dtype=np.int64)

    exploded = frame.loc[:, ["_record_order", "uniprot_id", "binding_sites"]].explode(
        "binding_sites"
    )
    exploded["_normalized_binding_site"] = exploded["binding_sites"].map(
        normalize_pfam_id
    )
    matching_orders = exploded.loc[
        exploded["_normalized_binding_site"] == target, "_record_order"
    ].unique()
    family_rows = frame.loc[frame["_record_order"].isin(matching_orders)].copy()

    unexpected = sorted(set(family_rows["uniprot_id"]).difference(family_proteins))
    if unexpected:
        preview = ", ".join(unexpected[:10])
        raise ValueError(
            f"Found {len(unexpected)} ligand-bearing proteins for {target} that are "
            "absent from protein_domains.parquet. Examples: " + preview
        )

    family_rows["pfam_id"] = target
    return family_rows.reset_index(drop=True), family_proteins


def _build_structure_lookup(
    smiles_values: Iterable[Any], radius: int, n_bits: int
) -> tuple[dict[str, tuple[str, Any]], list[str]]:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    lookup: dict[str, tuple[str, Any]] = {}
    invalid: list[str] = []

    unique_smiles = pd.Series(smiles_values, dtype="object").dropna().astype(str).unique()
    for index, smiles in enumerate(unique_smiles, start=1):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid.append(smiles)
            continue
        seen: set[str] = set()
        canonical = str(smiles)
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
            invalid.append(smiles)
            continue
        lookup[smiles] = (canonical, generator.GetFingerprint(canonical_mol))
        if index % 25_000 == 0:
            print(f"[INFO] Parsed {index:,}/{len(unique_smiles):,} unique SMILES")
    return lookup, invalid


def _prepare_unique_candidates(
    family_rows: pd.DataFrame,
    radius: int,
    n_bits: int,
) -> tuple[pd.DataFrame, dict[str, Any], int]:
    structure_lookup, invalid_smiles = _build_structure_lookup(
        family_rows["smiles"], radius=radius, n_bits=n_bits
    )
    if invalid_smiles:
        print(f"[WARN] Dropping {len(invalid_smiles):,} unparsable unique SMILES")

    frame = family_rows.loc[family_rows["smiles"].astype(str).isin(structure_lookup)].copy()
    frame["canonical_smiles"] = frame["smiles"].astype(str).map(
        lambda value: structure_lookup[value][0]
    )
    frame["pchembl"] = pd.to_numeric(frame["pchembl"], errors="coerce")
    frame["_has_pchembl"] = frame["pchembl"].notna().astype(np.int8)
    frame["_is_pdb"] = frame["source"].fillna("").astype(str).str.lower().eq("pdb").astype(np.int8)
    frame["_is_explicit_active"] = (
        frame["activity_comment"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("active")
        .astype(np.int8)
    )
    frame["_has_mechanism"] = frame["mechanism"].notna().astype(np.int8)
    frame["chem_comp_id"] = frame["chem_comp_id"].astype(str)

    frame = frame.sort_values(
        [
            "uniprot_id",
            "_has_pchembl",
            "pchembl",
            "_is_pdb",
            "_is_explicit_active",
            "_has_mechanism",
            "chem_comp_id",
            "_record_order",
        ],
        ascending=[True, False, False, False, False, False, True, True],
        na_position="last",
        kind="mergesort",
    )

    aggregate_rows: list[dict[str, Any]] = []
    fingerprint_by_canonical: dict[str, Any] = {}
    for (_, canonical), group in frame.groupby(
        ["uniprot_id", "canonical_smiles"], sort=False, dropna=False
    ):
        best = group.iloc[0]
        original_smiles = str(best["smiles"])
        fingerprint_by_canonical[str(canonical)] = structure_lookup[original_smiles][1]
        aggregate_rows.append(
            {
                "uniprot_id": str(best["uniprot_id"]),
                "pfam_id": str(best["pfam_id"]),
                "chem_comp_id": str(best["chem_comp_id"]),
                "smiles": original_smiles,
                "canonical_smiles": str(canonical),
                "source": best["source"],
                "pchembl": best["pchembl"],
                "mechanism": best["mechanism"],
                "activity_comment": best["activity_comment"],
                "curation_method": best["curation_method"],
                "pdb_ids": _json_strings(group["pdb_ids"]),
                "all_chem_comp_ids": _json_strings(group["chem_comp_id"]),
                "all_sources": _json_strings(group["source"]),
                "duplicate_record_count": int(len(group)),
                "_has_pchembl": int(best["_has_pchembl"]),
                "_is_pdb": int(best["_is_pdb"]),
                "_is_explicit_active": int(best["_is_explicit_active"]),
                "_has_mechanism": int(best["_has_mechanism"]),
            }
        )

    candidates = pd.DataFrame(aggregate_rows)
    if not candidates.empty:
        candidates = candidates.sort_values(
            [
                "uniprot_id",
                "_has_pchembl",
                "pchembl",
                "_is_pdb",
                "_is_explicit_active",
                "_has_mechanism",
                "chem_comp_id",
            ],
            ascending=[True, False, False, False, False, False, True],
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
    return candidates, fingerprint_by_canonical, len(invalid_smiles)


def select_diverse_candidates(
    candidates: pd.DataFrame,
    fingerprint_by_canonical: dict[str, Any],
    tanimoto_threshold: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Greedily keep evidence-ranked ligands under a strict Tanimoto cutoff."""
    selected_rows: list[dict[str, Any]] = []
    removed_by_protein: dict[str, int] = {}

    for protein_index, (uniprot_id, group) in enumerate(
        candidates.groupby("uniprot_id", sort=True), start=1
    ):
        selected_fingerprints: list[Any] = []
        removed = 0
        for row in group.to_dict(orient="records"):
            fingerprint = fingerprint_by_canonical[row["canonical_smiles"]]
            if selected_fingerprints:
                similarities = DataStructs.BulkTanimotoSimilarity(
                    fingerprint, selected_fingerprints
                )
                maximum = float(max(similarities))
            else:
                maximum = float("nan")

            if not selected_fingerprints or maximum < tanimoto_threshold:
                row["selection_rank"] = len(selected_fingerprints) + 1
                row["max_tanimoto_to_previous"] = maximum
                selected_rows.append(row)
                selected_fingerprints.append(fingerprint)
            else:
                removed += 1
        removed_by_protein[str(uniprot_id)] = removed

        if protein_index % 50 == 0:
            print(f"[INFO] Applied diversity filter to {protein_index:,} proteins")

    selected = pd.DataFrame(selected_rows)
    return selected, removed_by_protein


def build_catalogue(
    known_binding: pd.DataFrame,
    protein_domains: pd.DataFrame,
    sequences: dict[str, str],
    pfam_id: str = "PF00069",
    tanimoto_threshold: float = 0.4,
    min_ligands_per_protein: int = 2,
    radius: int = 2,
    n_bits: int = 1024,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build the final ligand catalogue and a complete per-protein summary."""
    if not 0.0 <= tanimoto_threshold <= 1.0:
        raise ValueError("tanimoto_threshold must be between 0 and 1")
    if min_ligands_per_protein < 1:
        raise ValueError("min_ligands_per_protein must be at least 1")
    if radius < 1 or n_bits < 1:
        raise ValueError("radius and n_bits must be positive integers")

    target = normalize_pfam_id(pfam_id)
    family_rows, family_proteins = filter_family_rows(
        known_binding, protein_domains, target
    )
    raw_counts = family_rows.groupby("uniprot_id").size().to_dict()

    candidates, fingerprints, invalid_unique_smiles = _prepare_unique_candidates(
        family_rows, radius=radius, n_bits=n_bits
    )
    unique_counts = candidates.groupby("uniprot_id").size().to_dict()
    selected, removed_by_protein = select_diverse_candidates(
        candidates,
        fingerprint_by_canonical=fingerprints,
        tanimoto_threshold=tanimoto_threshold,
    )
    selected_counts_before_minimum = selected.groupby("uniprot_id").size().to_dict()

    missing_selected_sequences = sorted(
        set(selected["uniprot_id"].astype(str)).difference(sequences)
        if not selected.empty
        else set()
    )
    if missing_selected_sequences:
        preview = ", ".join(missing_selected_sequences[:10])
        raise ValueError(
            f"Missing protein sequences for {len(missing_selected_sequences)} selected "
            f"proteins. Examples: {preview}"
        )

    eligible_proteins = {
        protein
        for protein, count in selected_counts_before_minimum.items()
        if count >= min_ligands_per_protein
    }
    if selected.empty:
        catalogue = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        catalogue = selected.loc[selected["uniprot_id"].isin(eligible_proteins)].copy()
        catalogue["protein_sequence"] = catalogue["uniprot_id"].map(sequences)
        catalogue = catalogue.loc[:, list(OUTPUT_COLUMNS)].sort_values(
            ["uniprot_id", "selection_rank"], kind="mergesort"
        ).reset_index(drop=True)

    summary_rows: list[dict[str, Any]] = []
    for protein in family_proteins:
        n_raw = int(raw_counts.get(protein, 0))
        n_unique = int(unique_counts.get(protein, 0))
        n_selected = int(selected_counts_before_minimum.get(protein, 0))
        has_sequence = protein in sequences
        if n_selected >= min_ligands_per_protein:
            status = "included"
        elif n_raw == 0:
            status = "no_known_ligands"
        elif n_unique == 0:
            status = "no_valid_smiles"
        elif not has_sequence:
            status = "missing_sequence"
        else:
            status = "below_min_ligands"
        summary_rows.append(
            {
                "uniprot_id": protein,
                "pfam_id": target,
                "has_sequence": has_sequence,
                "n_raw_records": n_raw,
                "n_valid_unique_structures": n_unique,
                "n_selected_before_minimum": n_selected,
                "n_removed_by_similarity": int(removed_by_protein.get(protein, 0)),
                "included": status == "included",
                "status": status,
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("uniprot_id").reset_index(drop=True)

    statistics = {
        "pfam_id": target,
        "family_proteins": len(family_proteins),
        "raw_family_records": int(len(family_rows)),
        "invalid_unique_smiles": int(invalid_unique_smiles),
        "valid_unique_protein_structures": int(len(candidates)),
        "selected_before_minimum": int(len(selected)),
        "included_proteins": int(len(eligible_proteins)),
        "catalogue_rows": int(len(catalogue)),
    }
    return catalogue, summary, statistics

"""Study dataset routines adapted from 03_consolidar_datasets_lopo.py."""
from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from ..data import stable_seed
from .positives import normalize_pfam_id, require_columns


POSITIVE_REQUIRED_COLUMNS = {
    "uniprot_id",
    "protein_sequence",
    "pfam_id",
    "chem_comp_id",
    "canonical_smiles",
    "selection_rank",
}


NEGATIVE_REQUIRED_COLUMNS = {
    "uniprot_id",
    "protein_sequence",
    "pfam_id",
    "chem_comp_id",
    "canonical_smiles",
    "matched_positive_chem_comp_id",
    "matched_positive_canonical_smiles",
    "selection_rank",
}


PAIR_COLUMNS = (
    "fold_test_uniprot_id",
    "split",
    "pair_id",
    "uniprot_id",
    "pfam_id",
    "molecule_1_id",
    "molecule_2_id",
    "chem_comp_id_1",
    "chem_comp_id_2",
    "canonical_smiles_1",
    "canonical_smiles_2",
    "role_1",
    "role_2",
    "tanimoto",
    "label",
)


def molecule_id(canonical_smiles: str) -> str:
    digest = hashlib.sha256(str(canonical_smiles).encode("utf-8")).hexdigest()
    return f"MOL_{digest[:20]}"


def canonicalize_smiles_or_none(smiles: Any, maximum_rounds: int = 8) -> str | None:
    """Return an idempotent RDKit spelling, or None for invalid/cycling input."""
    current = str(smiles)
    seen: set[str] = set()
    for _ in range(maximum_rounds):
        mol = Chem.MolFromSmiles(current)
        if mol is None:
            return None
        next_value = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if next_value == current:
            return current
        if next_value in seen:
            return None
        seen.add(current)
        current = next_value
    return None


def _validate_catalogues(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    pfam_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(positives, POSITIVE_REQUIRED_COLUMNS, "positive_ligands.parquet")
    require_columns(negatives, NEGATIVE_REQUIRED_COLUMNS, "negative_ligands.parquet")
    if positives.empty or negatives.empty:
        raise ValueError("Positive and negative catalogues must not be empty")

    target = normalize_pfam_id(pfam_id)
    positive = positives.copy()
    negative = negatives.copy()
    for frame in (positive, negative):
        frame["uniprot_id"] = frame["uniprot_id"].astype(str)
        frame["pfam_id"] = frame["pfam_id"].map(normalize_pfam_id)
        frame["chem_comp_id"] = frame["chem_comp_id"].astype(str)
        frame["selection_rank"] = pd.to_numeric(
            frame["selection_rank"], errors="raise"
        ).astype(int)
        observed = set(frame["pfam_id"].unique())
        if observed != {target}:
            raise ValueError(
                f"Catalogue Pfam IDs {sorted(observed)} do not match {target}"
            )

    # Old catalogues may have been written by another RDKit release.  Most
    # spellings can simply be normalized, but a few valid-looking molecules
    # alternate between two serializations when parsed repeatedly.  Such a
    # molecule cannot be used as a stable dataset identifier.  Remove it and
    # its matched partner; downstream ranked selection will refill the quota
    # from the next eligible ligand instead of aborting the whole family.
    positive["_stable_canonical_smiles"] = positive["canonical_smiles"].map(
        canonicalize_smiles_or_none
    )
    negative["_stable_canonical_smiles"] = negative["canonical_smiles"].map(
        canonicalize_smiles_or_none
    )
    dropped_bad_positive = int(positive["_stable_canonical_smiles"].isna().sum())
    dropped_bad_negative = int(negative["_stable_canonical_smiles"].isna().sum())
    positive = positive.dropna(subset=["_stable_canonical_smiles"]).copy()
    negative = negative.dropna(subset=["_stable_canonical_smiles"]).copy()
    positive["canonical_smiles"] = positive.pop("_stable_canonical_smiles")
    negative["canonical_smiles"] = negative.pop("_stable_canonical_smiles")
    negative["matched_positive_chem_comp_id"] = negative[
        "matched_positive_chem_comp_id"
    ].astype(str)

    if positive.duplicated(["uniprot_id", "chem_comp_id"]).any():
        raise ValueError("Positive catalogue has duplicate compound IDs within a protein")

    positive = (
        positive.sort_values(
            ["uniprot_id", "selection_rank", "chem_comp_id"], kind="mergesort"
        )
        .drop_duplicates(["uniprot_id", "canonical_smiles"], keep="first")
        .reset_index(drop=True)
    )

    positive_by_id = {
        (str(row.uniprot_id), str(row.chem_comp_id)): str(row.canonical_smiles)
        for row in positive[
            ["uniprot_id", "chem_comp_id", "canonical_smiles"]
        ].itertuples(index=False)
    }
    reference_keys = list(
        zip(negative["uniprot_id"], negative["matched_positive_chem_comp_id"])
    )
    reference_is_valid = pd.Series(
        [key in positive_by_id for key in reference_keys], index=negative.index
    )
    dropped_orphan_negative = int((~reference_is_valid).sum())
    negative = negative.loc[reference_is_valid].copy()
    negative["matched_positive_canonical_smiles"] = [
        positive_by_id[key]
        for key in zip(
            negative["uniprot_id"], negative["matched_positive_chem_comp_id"]
        )
    ]
    negative = (
        negative.sort_values(
            ["uniprot_id", "selection_rank", "chem_comp_id"], kind="mergesort"
        )
        .drop_duplicates(["uniprot_id", "canonical_smiles"], keep="first")
        .drop_duplicates(
            ["uniprot_id", "matched_positive_chem_comp_id"], keep="first"
        )
        .reset_index(drop=True)
    )

    matched_positive_ids = set(
        zip(negative["uniprot_id"], negative["matched_positive_chem_comp_id"])
    )
    positive_is_matched = pd.Series(
        [
            (protein, compound) in matched_positive_ids
            for protein, compound in zip(
                positive["uniprot_id"], positive["chem_comp_id"]
            )
        ],
        index=positive.index,
    )
    dropped_unmatched_positive = int((~positive_is_matched).sum())
    positive = positive.loc[positive_is_matched].copy()

    # Keep ranks deterministic and contiguous after filtering.  This lets
    # head(maximum_ligands) transparently choose replacement molecules.
    for frame in (positive, negative):
        frame.sort_values(
            ["uniprot_id", "selection_rank", "chem_comp_id"],
            kind="mergesort",
            inplace=True,
        )
        frame["selection_rank"] = frame.groupby("uniprot_id").cumcount() + 1
        frame.reset_index(drop=True, inplace=True)

    if positive.empty or negative.empty:
        raise ValueError(
            "No valid matched positive/negative ligands remain after structure filtering"
        )
    total_dropped = (
        dropped_bad_positive
        + dropped_bad_negative
        + dropped_orphan_negative
        + dropped_unmatched_positive
    )
    if total_dropped:
        print(
            "[WARN] Structure filtering removed "
            f"{dropped_bad_positive} invalid/unstable positives, "
            f"{dropped_bad_negative} invalid/unstable negatives, "
            f"{dropped_orphan_negative} negatives without a valid positive, and "
            f"{dropped_unmatched_positive} positives without a valid negative; "
            "ranked selection will use the next eligible molecules.",
            flush=True,
        )
    return positive, negative


def build_fingerprint_cache(
    smiles_values: Iterable[str], radius: int, n_bits: int
) -> dict[str, Any]:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    cache: dict[str, Any] = {}
    invalid: list[str] = []
    for smiles in sorted(set(str(value) for value in smiles_values)):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid.append(smiles)
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if canonical != smiles:
            raise ValueError(
                "Input canonical SMILES changed after RDKit parsing: "
                f"{smiles!r} -> {canonical!r}"
            )
        cache[smiles] = generator.GetFingerprint(mol)
    if invalid:
        raise ValueError(f"Invalid canonical SMILES found: {invalid[:5]}")
    return cache


def select_matched_ligands(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    uniprot_id: str,
    maximum_ligands: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose evidence-ranked positives and their one-to-one matched negatives."""
    if maximum_ligands < 2:
        raise ValueError("maximum_ligands must be at least 2")
    positive = positives.loc[positives["uniprot_id"].eq(uniprot_id)].sort_values(
        ["selection_rank", "chem_comp_id"], kind="mergesort"
    )
    negative = negatives.loc[negatives["uniprot_id"].eq(uniprot_id)].copy()
    negative = negative.set_index("matched_positive_canonical_smiles", drop=False)
    available = positive["canonical_smiles"].isin(negative.index)
    positive = positive.loc[available].head(maximum_ligands).reset_index(drop=True)
    if positive.empty:
        return positive, negatives.iloc[0:0].copy()
    negative = negative.loc[positive["canonical_smiles"].tolist()].reset_index(drop=True)
    if len(positive) != len(negative):  # pragma: no cover - guarded by validation
        raise RuntimeError("Positive/negative matching produced unequal ligand counts")
    return positive, negative


def _pair_histogram(values: np.ndarray, threshold: float, width: float) -> list[int]:
    n_bins = int(math.ceil(threshold / width))
    indices = np.floor(values / width).astype(int)
    indices = np.clip(indices, 0, n_bins - 1)
    return np.bincount(indices, minlength=n_bins).astype(int).tolist()


def _sample_histogram_matched_negatives(
    positive_tanimoto: np.ndarray,
    negative_tanimoto: np.ndarray,
    target_count: int,
    threshold: float,
    bin_width: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    eligible = np.flatnonzero(negative_tanimoto < threshold)
    if len(eligible) < target_count:
        raise ValueError(
            f"Only {len(eligible)} negative pairs satisfy Tanimoto < {threshold}, "
            f"but {target_count} are needed"
        )
    n_bins = int(math.ceil(threshold / bin_width))
    positive_bins = np.clip(
        np.floor(positive_tanimoto / bin_width).astype(int), 0, n_bins - 1
    )
    negative_bins = np.clip(
        np.floor(negative_tanimoto / bin_width).astype(int), 0, n_bins - 1
    )
    desired = np.bincount(positive_bins, minlength=n_bins)
    selected: list[int] = []
    selected_mask = np.zeros(len(negative_tanimoto), dtype=bool)
    shortages = np.zeros(n_bins, dtype=int)

    for bin_index in range(n_bins):
        candidates = eligible[negative_bins[eligible] == bin_index]
        take = min(int(desired[bin_index]), len(candidates))
        if take:
            chosen = rng.choice(candidates, size=take, replace=False)
            selected.extend(chosen.tolist())
            selected_mask[chosen] = True
        shortages[bin_index] = int(desired[bin_index]) - take

    # Fill unsupported bins from the closest remaining bins while preserving
    # the exact class count required for a uniform test.
    for requested_bin, shortage in enumerate(shortages):
        if shortage <= 0:
            continue
        remaining = eligible[~selected_mask[eligible]]
        distances = np.abs(negative_bins[remaining] - requested_bin)
        jitter = rng.random(len(remaining))
        ordered = remaining[np.lexsort((jitter, distances))]
        chosen = ordered[:shortage]
        selected.extend(chosen.tolist())
        selected_mask[chosen] = True

    if len(selected) != target_count:
        raise RuntimeError(
            f"Negative sampling selected {len(selected)} pairs instead of {target_count}"
        )
    selected_array = np.asarray(selected, dtype=int)
    rng.shuffle(selected_array)
    selected_hist = np.asarray(
        _pair_histogram(negative_tanimoto[selected_array], threshold, bin_width)
    )
    desired_hist = np.asarray(desired, dtype=int)
    total_variation = float(
        0.5
        * np.abs(selected_hist / selected_hist.sum() - desired_hist / desired_hist.sum()).sum()
    )
    stats = {
        "bin_width": float(bin_width),
        "positive_histogram": desired_hist.tolist(),
        "negative_candidate_histogram": _pair_histogram(
            negative_tanimoto[eligible], threshold, bin_width
        ),
        "negative_selected_histogram": selected_hist.tolist(),
        "unsupported_positive_pairs_by_bin": shortages.tolist(),
        "histogram_total_variation": total_variation,
    }
    return selected_array, stats


def build_balanced_pairs(
    positive_ligands: pd.DataFrame,
    negative_ligands: pd.DataFrame,
    fingerprint_cache: dict[str, Any],
    fold_test_uniprot_id: str,
    split: str,
    pfam_id: str,
    tanimoto_threshold: float = 0.4,
    tanimoto_bin_width: float = 0.05,
    seed: int = 10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build all positive pairs and an equally-sized, matched negative sample."""
    n_positive = len(positive_ligands)
    if n_positive != len(negative_ligands) or n_positive < 2:
        raise ValueError("Equal positive/negative ligand sets with at least 2 rows are required")
    if not 0.0 < tanimoto_threshold <= 1.0:
        raise ValueError("tanimoto_threshold must be in (0, 1]")
    if not 0.0 < tanimoto_bin_width <= tanimoto_threshold:
        raise ValueError("tanimoto_bin_width must be in (0, tanimoto_threshold]")

    pos_smiles = positive_ligands["canonical_smiles"].astype(str).tolist()
    neg_smiles = negative_ligands["canonical_smiles"].astype(str).tolist()
    pos_fps = [fingerprint_cache[value] for value in pos_smiles]
    neg_fps = [fingerprint_cache[value] for value in neg_smiles]

    pos_i, pos_j = np.triu_indices(n_positive, k=1)
    positive_tanimoto = np.fromiter(
        (
            DataStructs.TanimotoSimilarity(pos_fps[left], pos_fps[right])
            for left, right in zip(pos_i, pos_j)
        ),
        dtype=np.float64,
        count=len(pos_i),
    )
    if len(positive_tanimoto) and positive_tanimoto.max() >= tanimoto_threshold:
        raise ValueError(
            f"Positive pair violates Tanimoto < {tanimoto_threshold}: "
            f"{positive_tanimoto.max():.6f}"
        )

    neg_i = np.repeat(np.arange(n_positive, dtype=int), len(negative_ligands))
    neg_j = np.tile(np.arange(len(negative_ligands), dtype=int), n_positive)
    negative_tanimoto = np.concatenate(
        [
            np.asarray(DataStructs.BulkTanimotoSimilarity(fp, neg_fps), dtype=float)
            for fp in pos_fps
        ]
    )
    rng = np.random.default_rng(
        stable_seed(seed, fold_test_uniprot_id, split, positive_ligands.iloc[0]["uniprot_id"])
    )
    selected_negative, histogram_stats = _sample_histogram_matched_negatives(
        positive_tanimoto=positive_tanimoto,
        negative_tanimoto=negative_tanimoto,
        target_count=len(pos_i),
        threshold=tanimoto_threshold,
        bin_width=tanimoto_bin_width,
        rng=rng,
    )

    protein = str(positive_ligands.iloc[0]["uniprot_id"])
    pair_prefix = f"{split}:{protein}"
    positive_frame = pd.DataFrame(
        {
            "fold_test_uniprot_id": fold_test_uniprot_id,
            "split": split,
            "pair_id": [f"{pair_prefix}:S:{index:06d}" for index in range(len(pos_i))],
            "uniprot_id": protein,
            "pfam_id": normalize_pfam_id(pfam_id),
            "molecule_1_id": [molecule_id(pos_smiles[index]) for index in pos_i],
            "molecule_2_id": [molecule_id(pos_smiles[index]) for index in pos_j],
            "chem_comp_id_1": positive_ligands.iloc[pos_i]["chem_comp_id"].astype(str).to_numpy(),
            "chem_comp_id_2": positive_ligands.iloc[pos_j]["chem_comp_id"].astype(str).to_numpy(),
            "canonical_smiles_1": np.asarray(pos_smiles, dtype=object)[pos_i],
            "canonical_smiles_2": np.asarray(pos_smiles, dtype=object)[pos_j],
            "role_1": "positive",
            "role_2": "positive",
            "tanimoto": positive_tanimoto.astype(np.float32),
            "label": np.ones(len(pos_i), dtype=np.int8),
        }
    )
    chosen_i = neg_i[selected_negative]
    chosen_j = neg_j[selected_negative]
    negative_frame = pd.DataFrame(
        {
            "fold_test_uniprot_id": fold_test_uniprot_id,
            "split": split,
            "pair_id": [
                f"{pair_prefix}:N:{index:06d}" for index in range(len(selected_negative))
            ],
            "uniprot_id": protein,
            "pfam_id": normalize_pfam_id(pfam_id),
            "molecule_1_id": [molecule_id(pos_smiles[index]) for index in chosen_i],
            "molecule_2_id": [molecule_id(neg_smiles[index]) for index in chosen_j],
            "chem_comp_id_1": positive_ligands.iloc[chosen_i]["chem_comp_id"].astype(str).to_numpy(),
            "chem_comp_id_2": negative_ligands.iloc[chosen_j]["chem_comp_id"].astype(str).to_numpy(),
            "canonical_smiles_1": np.asarray(pos_smiles, dtype=object)[chosen_i],
            "canonical_smiles_2": np.asarray(neg_smiles, dtype=object)[chosen_j],
            "role_1": "positive",
            "role_2": "negative",
            "tanimoto": negative_tanimoto[selected_negative].astype(np.float32),
            "label": np.zeros(len(selected_negative), dtype=np.int8),
        }
    )
    pairs = pd.concat([positive_frame, negative_frame], ignore_index=True)
    pairs = pairs.loc[:, list(PAIR_COLUMNS)]
    pairs = pairs.iloc[rng.permutation(len(pairs))].reset_index(drop=True)

    positive_degree = np.bincount(chosen_i, minlength=n_positive)
    negative_degree = np.bincount(chosen_j, minlength=len(negative_ligands))
    stats = {
        "uniprot_id": protein,
        "n_positive_ligands": int(n_positive),
        "n_negative_ligands": int(len(negative_ligands)),
        "n_positive_pairs": int(len(positive_frame)),
        "n_negative_pairs": int(len(negative_frame)),
        "max_positive_pair_tanimoto": float(positive_tanimoto.max()),
        "max_negative_pair_tanimoto": float(
            negative_tanimoto[selected_negative].max()
        ),
        "negative_positive_ligand_degree_min": int(positive_degree.min()),
        "negative_positive_ligand_degree_max": int(positive_degree.max()),
        "negative_ligand_degree_min": int(negative_degree.min()),
        "negative_ligand_degree_max": int(negative_degree.max()),
        **histogram_stats,
    }
    return pairs, stats


def select_validation_proteins(
    pairs: pd.DataFrame,
    fraction: float,
    min_proteins: int,
    seed: int,
) -> list[str]:
    """Select validation proteins across pair-count quartiles."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("validation fraction must be in (0, 1)")
    counts = pairs.groupby("uniprot_id").size().sort_index()
    if len(counts) < 3:
        raise ValueError("At least three training proteins are needed for validation")
    target = min(
        len(counts) - 1,
        max(int(min_proteins), int(math.ceil(len(counts) * fraction))),
    )
    ranks = counts.rank(method="first")
    n_bins = min(4, len(counts))
    bins = pd.qcut(ranks, q=n_bins, labels=False, duplicates="drop")
    rng = np.random.default_rng(seed)
    selected: list[str] = []
    for bin_index in sorted(pd.unique(bins)):
        # Pandas 3 exposes Index-backed arrays as read-only under mandatory
        # Copy-on-Write.  NumPy's in-place shuffle therefore needs an owned
        # mutable copy (Pandas 2 often returned a writable view here).
        proteins = counts.index[bins.eq(bin_index)].to_numpy(
            dtype=object, copy=True
        )
        rng.shuffle(proteins)
        take = max(1, int(round(target * len(proteins) / len(counts))))
        selected.extend(str(value) for value in proteins[:take])
    if len(selected) > target:
        rng.shuffle(selected)
        selected = selected[:target]
    elif len(selected) < target:
        remaining = [value for value in counts.index if value not in set(selected)]
        rng.shuffle(remaining)
        selected.extend(str(value) for value in remaining[: target - len(selected)])
    return sorted(selected)


def stratified_pair_sample(
    frame: pd.DataFrame,
    maximum_rows: int | None,
    seed: int,
) -> pd.DataFrame:
    """Cap rows while representing every protein/class group when possible."""
    frame = frame.reset_index(drop=True)
    if maximum_rows is None or maximum_rows <= 0 or len(frame) <= maximum_rows:
        return frame
    groups = list(frame.groupby(["uniprot_id", "label"], sort=True))
    if maximum_rows < len(groups):
        raise ValueError(
            f"maximum_rows={maximum_rows} is smaller than the {len(groups)} "
            "protein/class strata"
        )
    base = maximum_rows // len(groups)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    leftovers: list[int] = []
    for (protein, label), group in groups:
        # Always own the array before an in-place shuffle.  Arrow-backed
        # Parquet frames and Pandas >= 3 can return read-only NumPy views.
        indices = group.index.to_numpy(dtype=int, copy=True)
        rng.shuffle(indices)
        take = min(base, len(indices))
        selected.extend(indices[:take].tolist())
        leftovers.extend(indices[take:].tolist())
    remaining = maximum_rows - len(selected)
    if remaining:
        leftovers_array = np.asarray(leftovers, dtype=int)
        rng.shuffle(leftovers_array)
        selected.extend(leftovers_array[:remaining].tolist())
    selected_array = np.asarray(selected, dtype=int)
    rng.shuffle(selected_array)
    return frame.loc[selected_array].reset_index(drop=True)

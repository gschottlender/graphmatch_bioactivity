"""Input normalization, validation and atomic output helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd


ALIASES = {
    "uniprot_id": "protein_id",
    "canonical_smiles_1": "smiles_1",
    "canonical_smiles_2": "smiles_2",
}
PREDICTION_COLUMNS = {"pair_id", "smiles_1", "smiles_2"}
TRAINING_COLUMNS = PREDICTION_COLUMNS | {
    "protein_id", "molecule_1_id", "molecule_2_id", "label"
}


def read_table(path) -> pd.DataFrame:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table format: {path.suffix}")


def write_table(frame: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        if path.suffix.lower() in {".parquet", ".pq"}:
            frame.to_parquet(temporary, index=False, compression="zstd")
        elif path.suffix.lower() in {".tsv", ".txt"}:
            frame.to_csv(temporary, sep="\t", index=False)
        elif path.suffix.lower() == ".csv":
            frame.to_csv(temporary, index=False)
        else:
            raise ValueError(f"Unsupported table format: {path.suffix}")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def write_json(payload, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_pairs(frame: pd.DataFrame, *, labeled=False) -> pd.DataFrame:
    result = frame.copy()
    for source, destination in ALIASES.items():
        if destination not in result and source in result:
            result = result.rename(columns={source: destination})
    required = TRAINING_COLUMNS if labeled else PREDICTION_COLUMNS
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"Pair table lacks required columns: {missing}")
    if result["pair_id"].astype(str).duplicated().any():
        raise ValueError("pair_id must be unique")
    for column in ("pair_id", "smiles_1", "smiles_2"):
        if result[column].isna().any():
            raise ValueError(f"{column} contains missing values")
        result[column] = result[column].astype(str)
    if labeled:
        result["label"] = pd.to_numeric(result["label"], errors="raise").astype(int)
        if not set(result["label"]).issubset({0, 1}):
            raise ValueError("label must contain only 0 and 1")
        for column in ("protein_id", "molecule_1_id", "molecule_2_id"):
            if result[column].isna().any():
                raise ValueError(f"{column} contains missing values")
            result[column] = result[column].astype(str)
    return result.reset_index(drop=True)


def input_record(path):
    path = Path(path).expanduser().resolve()
    return {"path": str(path), "sha256": file_sha256(path)}


"""SMILES-list parsing and molecular pair generation."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .data import stable_seed
from .inference import predict_pairs
from .io import input_record, write_json, write_table
from .ligq.pairs import canonicalize_smiles_or_none, molecule_id

PAIR_COLUMNS = ("pair_id", "molecule_1_id", "molecule_2_id", "input_id_1",
                "input_id_2", "smiles_1", "smiles_2", "tanimoto")


@dataclass
class Ligand:
    smiles: str
    identifier: str
    fingerprint: object


def read_smi(path):
    """Read plain SMILES and an optional title. Keep the first title per structure."""
    ligands, rejected = {}, []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            fields = line.strip().split(maxsplit=1)
            if not fields or fields[0].startswith("#"):
                continue
            smiles = canonicalize_smiles_or_none(fields[0])
            identifier = fields[1] if len(fields) == 2 else f"line_{number}"
            if smiles is None:
                rejected.append((number, identifier, fields[0], "invalid_or_unstable_smiles"))
                continue
            if smiles in ligands:
                rejected.append((number, identifier, fields[0], "duplicate_structure"))
                continue
            fingerprint = generator.GetFingerprint(Chem.MolFromSmiles(smiles))
            ligands[smiles] = Ligand(smiles, identifier, fingerprint)
    audit = pd.DataFrame(rejected, columns=["line", "input_id", "smiles", "reason"])
    return list(ligands.values()), audit


def check_cutoff(cutoff):
    if cutoff is not None and not 0 < cutoff <= 1:
        raise ValueError("Maximum Tanimoto must be in (0, 1]")


def pair_rows(pairs, cutoff):
    check_cutoff(cutoff)
    for left, right in pairs:
        tanimoto = DataStructs.TanimotoSimilarity(left.fingerprint, right.fingerprint)
        if cutoff is not None and tanimoto >= cutoff:
            continue
        a, b = molecule_id(left.smiles), molecule_id(right.smiles)
        pair_id = "__".join(sorted((a, b)))
        yield pair_id, a, b, left.identifier, right.identifier, left.smiles, right.smiles, tanimoto


def predict_smi(source, output, score_pairs, *, max_tanimoto=None, batch_size=128,
                skip_invalid=False, **prediction_options):
    """Stream pair features and predictions to an atomic Parquet/CSV/TSV output."""
    from itertools import islice

    check_cutoff(max_tanimoto)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output = Path(output)
    if output.suffix.lower() not in {".parquet", ".pq", ".csv", ".tsv", ".txt"}:
        raise ValueError("Prediction output must be Parquet, CSV or TSV")
    if Path(source).resolve() == output.resolve():
        raise ValueError("Prediction output must differ from the input list")
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path = output.with_name(output.name + ".input_audit.tsv")
    ligands, audit = read_smi(source)
    write_table(audit, audit_path)
    if audit.reason.eq("invalid_or_unstable_smiles").any() and not skip_invalid:
        raise ValueError(f"Invalid SMILES listed in {audit_path}; use --skip-invalid to continue")
    rows = pair_rows(combinations(ligands, 2), max_tanimoto)
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    writer = None
    graph_store = {}
    count = 0
    try:
        while chunk := list(islice(rows, batch_size * 4)):
            frame = pd.DataFrame.from_records(chunk, columns=PAIR_COLUMNS)
            predictions, _, _ = predict_pairs(frame, score_pairs, batch_size=batch_size,
                                               graph_store=graph_store,
                                               **prediction_options)
            if output.suffix.lower() in {".parquet", ".pq"}:
                table = pa.Table.from_pandas(predictions, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
            else:
                predictions.to_csv(temporary, sep="," if output.suffix.lower() == ".csv" else "\t",
                                   mode="a" if count else "w", header=not count, index=False)
            count += len(predictions)
        if not count:
            raise ValueError("No distinct molecular pairs passed the input and Tanimoto filters")
        if writer is not None:
            writer.close()
            writer = None
        os.replace(temporary, output)
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    return count


def _split(ligands, seed):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(ligands))
    validation_count = int(np.ceil(len(ligands) * .20))
    return ([ligands[i] for i in shuffled[validation_count:]],
            [ligands[i] for i in shuffled[:validation_count]])


def _reservoir(rows, limit, rng):
    if limit == 0:
        return []
    sample = []
    for index, row in enumerate(rows):
        if index < limit:
            sample.append(row)
        else:
            position = int(rng.integers(index + 1))
            if position < limit:
                sample[position] = row
    return sample


def prepare_smi_training(positives, negatives, output, *, seed=10, max_tanimoto=.40):
    from itertools import product

    output = Path(output)
    active, audit_active = read_smi(positives)
    controls, audit_controls = read_smi(negatives)
    write_table(pd.concat([audit_active.assign(input_class="positive"),
                           audit_controls.assign(input_class="negative")]),
                output / "input_audit.tsv")
    shared = {ligand.smiles for ligand in active} & {ligand.smiles for ligand in controls}
    if shared:
        raise ValueError(f"{len(shared)} canonical structures occur in both training classes")
    active_splits = _split(active, stable_seed(seed, "active"))
    control_splits = _split(controls, stable_seed(seed, "control"))
    frames, summary = [], {}
    for name, pos, neg, limit in zip(("train", "validation"), active_splits, control_splits,
                                     (100_000, 25_000)):
        rng = np.random.default_rng(stable_seed(seed, name))
        positive = _reservoir(pair_rows(combinations(pos, 2), max_tanimoto), limit, rng)
        negative = _reservoir(pair_rows(product(pos, neg), max_tanimoto), len(positive), rng)
        keep = len(negative)
        if keep == 0:
            raise ValueError(f"The {name} split cannot produce both pair classes. "
                             "Supply more ligands or adjust the Tanimoto filter.")
        indices = rng.choice(len(positive), keep, replace=False)
        table = pd.DataFrame.from_records([positive[i] for i in indices] + negative,
                                          columns=PAIR_COLUMNS)
        table["label"] = [1] * keep + [0] * keep
        table["protein_id"] = "custom_target"
        table = table.iloc[rng.permutation(len(table))].reset_index(drop=True)
        frames.append(table)
        summary[name] = {"active_ligands": len(pos), "control_ligands": len(neg),
                         "positive_pairs": keep, "negative_pairs": keep}
    for name, frame in zip(("train", "validation"), frames):
        write_table(frame, output / f"{name}_pairs.parquet")
    write_json({"inputs": [input_record(positives), input_record(negatives)],
                "seed": seed, "max_tanimoto": max_tanimoto, "splits": summary},
               output / "dataset_manifest.json")
    return tuple(frames)

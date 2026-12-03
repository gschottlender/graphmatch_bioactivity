"""Pair datasets, balancing, deterministic seeds and leakage audits."""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .chemistry import build_graph_store


def stable_seed(seed, *parts):
    digest = hashlib.sha256("|".join(map(str, (seed, *parts))).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def set_global_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


class GraphPairDataset(Dataset):
    def __init__(self, frame, graph_store=None):
        self.frame = frame.reset_index(drop=True)
        if graph_store is None:
            graph_store = build_graph_store(pd.concat([
                self.frame["smiles_1"], self.frame["smiles_2"]
            ], ignore_index=True))
        self.graph_store = graph_store
        self.has_labels = "label" in self.frame

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        label = float(row["label"]) if self.has_labels else 0.0
        return (self.graph_store[row["smiles_1"]], self.graph_store[row["smiles_2"]],
                torch.tensor(label, dtype=torch.float32), torch.tensor(index, dtype=torch.long))


def shared_graph_store(*frames):
    values = []
    for frame in frames:
        if frame is not None:
            values.extend(frame["smiles_1"].astype(str))
            values.extend(frame["smiles_2"].astype(str))
    return build_graph_store(values)


def balance_pairs(frame, policy, seed):
    if policy == "as-provided":
        return frame.reset_index(drop=True)
    keys = ["protein_id"] if policy == "protein-class-balanced" else []
    groups = frame.groupby(keys, sort=True) if keys else [("ALL", frame)]
    chunks = []
    for identity, group in groups:
        positive, negative = group[group.label.eq(1)], group[group.label.eq(0)]
        keep = min(len(positive), len(negative))
        if keep:
            value = stable_seed(seed, identity, "balance")
            chunks.extend([positive.sample(keep, random_state=value),
                           negative.sample(keep, random_state=value)])
    if not chunks:
        raise ValueError("No group with both labels remained after balancing")
    result = pd.concat(chunks, ignore_index=True)
    return result.sample(frac=1, random_state=seed).reset_index(drop=True)


def audit_splits(train, validation, test=None, allow_protein_overlap=False,
                 allow_ligand_overlap=False):
    frames = {"train": train, "validation": validation}
    if test is not None:
        frames["test"] = test
    audit = {name: {"rows": len(frame), "proteins": frame.protein_id.nunique(),
                    "positive_fraction": float(frame.label.mean())}
             for name, frame in frames.items()}
    errors = []
    names = list(frames)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1:]:
            left, right = frames[left_name], frames[right_name]
            proteins = set(left.protein_id) & set(right.protein_id)
            left_ligands = set(left.molecule_1_id) | set(left.molecule_2_id)
            right_ligands = set(right.molecule_1_id) | set(right.molecule_2_id)
            ligands = left_ligands & right_ligands
            pairs = set(left.pair_id) & set(right.pair_id)
            audit[f"{left_name}_vs_{right_name}"] = {
                "protein_overlap": len(proteins), "ligand_overlap": len(ligands),
                "pair_overlap": len(pairs),
            }
            if pairs:
                errors.append(f"{left_name}/{right_name}: {len(pairs)} repeated pair IDs")
            if proteins and not allow_protein_overlap:
                errors.append(f"{left_name}/{right_name}: {len(proteins)} overlapping proteins")
            if ligands and not allow_ligand_overlap:
                errors.append(f"{left_name}/{right_name}: {len(ligands)} overlapping ligands")
    if errors:
        raise ValueError("Split leakage audit failed: " + "; ".join(errors))
    return audit


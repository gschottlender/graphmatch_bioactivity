"""Rank each ligand's unique local neighborhoods in the context of a pair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from scipy.stats import rankdata

from .checkpoint import resolve_device
from .inference import prepare_graph_inputs
from .interpretation import (
    _fragment_smiles, _safe_name, _score, _write_sdf, atom_environment,
    explain_pair, extract_fragment_molecule, prune_graph,
)
from .io import normalize_pairs, write_json, write_table

COLUMNS = (
    "pair_id", "side", "rank", "parent_smiles", "parent_atom_indices",
    "fragment_smiles", "attention_mean", "delta_logit", "delta_logit_per_atom",
    "attention_rank", "occlusion_rank", "combined_rank", "rank_by",
)


def _percentiles(values):
    return (rankdata(values, method="average") - 1) / max(len(values) - 1, 1)


def _rank_side(molecule, graphs, side, atom_attention, base_logits, models, device, radius, rank_by):
    neighborhoods = [atom_environment(molecule, i, radius)[0]
                     for i in range(molecule.GetNumAtoms())]
    records = []
    for atoms in sorted(set(neighborhoods)):
        reduced = prune_graph(graphs[side], atoms)
        if reduced is None:
            continue
        left, right = (reduced, graphs[1]) if side == 0 else (graphs[0], reduced)
        delta = float((base_logits - _score(models, left, right, device)).mean())
        records.append({"parent_atom_indices": json.dumps(atoms),
                        "attention_mean": float(atom_attention[list(atoms)].mean()),
                        "delta_logit": delta, "delta_logit_per_atom": delta / len(atoms)})
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame["attention_rank"] = _percentiles(frame.attention_mean)
    frame["occlusion_rank"] = _percentiles(frame.delta_logit_per_atom.abs())
    frame["combined_rank"] = (frame.attention_rank + frame.occlusion_rank) / 2
    return frame.sort_values([f"{rank_by}_rank", "parent_atom_indices"],
                             ascending=[False, True], kind="stable")


def explain_ranked_neighborhoods(frame, models, output_dir, *, device="auto", radius=2,
                                 limit=3, rank_by="combined", skip_invalid=False,
                                 save_full_attention=False, draw=False):
    if rank_by not in {"occlusion", "combined"} or limit < 1 or radius < 0:
        raise ValueError("Use occlusion or combined ranking with a positive limit and valid radius")
    pairs, invalid, graph_store = prepare_graph_inputs(normalize_pairs(frame), skip_invalid)
    target = resolve_device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records, sdf, statuses = [], [], []
    for pair in pairs.itertuples(index=False):
        parent_smiles = (pair.smiles_1, pair.smiles_2)
        molecules = tuple(Chem.MolFromSmiles(s) for s in parent_smiles)
        graphs = tuple(graph_store[s] for s in parent_smiles)
        explanation = explain_pair(models, *graphs, target)
        mutual = explanation["mutual_attention"].mean(axis=0)
        attention = (mutual.max(axis=1), mutual.max(axis=0))
        stem = _safe_name(pair.pair_id) + "-" + hashlib.sha256(pair.pair_id.encode()).hexdigest()[:12]
        highlights, counts = [set(), set()], []
        for side, (molecule, atom_attention) in enumerate(zip(molecules, attention)):
            ranked = _rank_side(molecule, graphs, side, atom_attention, explanation["logits"],
                                models, target, radius, rank_by).head(limit)
            counts.append(len(ranked))
            for rank, record in enumerate(ranked.to_dict("records"), 1):
                atoms = json.loads(record["parent_atom_indices"])
                record.update(pair_id=pair.pair_id, side="AB"[side], rank=rank,
                              parent_smiles=parent_smiles[side], rank_by=rank_by,
                              fragment_smiles=_fragment_smiles(molecule, atoms))
                highlights[side].update(atoms)
                records.append(record)
                sdf.append((extract_fragment_molecule(molecule, atoms, True), record))
        statuses.append((pair.pair_id, *counts, float(explanation["probabilities"].mean())))
        if save_full_attention:
            destination = output / "attention"
            destination.mkdir(exist_ok=True)
            np.savez_compressed(destination / f"{stem}.npz",
                                **{key: explanation[key] for key in
                                   ("attention_ab", "attention_ba", "mutual_attention")})
        if draw:
            destination = output / "figures"
            destination.mkdir(exist_ok=True)
            svg = Draw.MolsToGridImage(list(molecules), legends=["Ligand A", "Ligand B"],
                                       highlightAtomLists=[sorted(atoms) for atoms in highlights],
                                       useSVG=True)
            (destination / f"{stem}.svg").write_text(svg, encoding="utf-8")
    fragments = pd.DataFrame.from_records(records, columns=COLUMNS)
    write_table(fragments, output / "ranked_fragments.parquet")
    write_table(fragments, output / "ranked_fragments.tsv")
    write_table(pd.DataFrame(statuses, columns=["pair_id", "fragments_a", "fragments_b", "score"]),
                output / "explained_pairs.parquet")
    if not invalid.empty:
        write_table(invalid, output / "invalid_rows.tsv")
    _write_sdf(sdf, output / "ranked_fragments.sdf")
    write_json({"ranking": rank_by, "radius": radius, "limit_per_ligand": limit,
                "pairs": len(pairs), "fragments": len(fragments)}, output / "run_manifest.json")
    return fragments

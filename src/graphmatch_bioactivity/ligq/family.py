"""Build protein-disjoint training and validation sets from LigQ2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pandas as pd
from rdkit import rdBase

from ..data import balance_pairs, stable_seed
from ..io import input_record, write_json, write_table
from ..models import default_cache_home
from . import negatives, pairs, positives

BINDINGS = "results_databases/known_binding_data.parquet"
DOMAINS = "results_databases/protein_domains.parquet"
SEQUENCES = "sequences/target_sequences.fasta"


def source_file(relative, data_dir=None, *, repo_id=positives.DEFAULT_HF_REPO,
                revision="main", offline=False):
    source_key = hashlib.sha256(f"{repo_id}@{revision}".encode()).hexdigest()[:16]
    root = Path(data_dir or default_cache_home() / "ligq2" / source_key).expanduser()
    local = root / relative
    if local.is_file() and local.stat().st_size:
        return local
    if offline:
        raise FileNotFoundError(f"LigQ2 file missing in offline mode: {local}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install graphmatch-bioactivity[models] to download LigQ2") from exc
    return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=relative,
                                revision=revision, local_dir=root))


def list_families(data_dir=None, **source_options):
    source = source_file(BINDINGS, data_dir, **source_options)
    frame = pd.read_parquet(source, columns=["uniprot_id", "smiles", "binding_sites"])
    frame = frame.explode("binding_sites").dropna()
    frame["family"] = frame.binding_sites.map(positives.normalize_pfam_id)
    frame = frame.loc[frame.family.str.fullmatch(r"PF[0-9]{5}")]
    counts = frame.groupby(["family", "uniprot_id"]).smiles.nunique()
    totals = counts.groupby(level=0).agg(proteins_with_ligands="size", ligand_target_records="sum")
    totals["proteins_with_25_ligands"] = counts.ge(25).groupby(level=0).sum()
    totals["data_rich"] = totals.proteins_with_25_ligands.ge(10)
    return totals.reset_index().sort_values(["proteins_with_25_ligands", "family"],
                                            ascending=[False, True])


def _build_tables(family, files, seed, minimum_ligands, maximum_ligands, candidate_neighbors):
    print(f"[DATA] Selecting curated actives for {family}", flush=True)
    known = pd.read_parquet(files[BINDINGS])
    active, active_summary, positive_audit = positives.build_catalogue(
        known, pd.read_parquet(files[DOMAINS]), positives.parse_fasta(files[SEQUENCES]),
        family, min_ligands_per_protein=minimum_ligands)
    if active.empty:
        raise ValueError(f"{family} has no proteins with {minimum_ligands} diverse actives")
    features, _ = negatives.prepare_positive_features(active, radius=2, n_bits=1024)
    print(f"[DATA] Preparing the out-of-family control pool for {family}", flush=True)
    candidates, fingerprints, candidate_audit = negatives.build_candidate_pool(known, family)
    print(f"[DATA] Matching putative negatives for {family}", flush=True)
    controls, control_summary, negative_audit = negatives.select_diverse_negatives(
        features, candidates, fingerprints, candidate_neighbors=candidate_neighbors)
    if controls.empty:
        raise ValueError(f"No property-matched controls were found for {family}")
    active, controls = pairs._validate_catalogues(active, controls, family)
    cache = pairs.build_fingerprint_cache(
        pd.concat([active.canonical_smiles, controls.canonical_smiles]), 2, 1024)
    tables, audits = [], []
    for protein in active.uniprot_id.unique():
        pos, neg = pairs.select_matched_ligands(active, controls, protein, maximum_ligands)
        if len(pos) < minimum_ligands:
            continue
        table, audit = pairs.build_balanced_pairs(pos, neg, cache, "family_model", "family",
                                                  family, seed=seed)
        tables.append(table)
        audits.append(audit)
    if not tables:
        raise ValueError(f"No {family} proteins retain {minimum_ligands} matched ligands")
    audit = {"positives": positive_audit, "candidate_pool": candidate_audit,
             "negatives": negative_audit, "pair_construction": audits}
    return pd.concat(tables, ignore_index=True), active, controls, active_summary, control_summary, audit


def prepare_family_training(family, output, *, data_dir=None, seed=10,
                            minimum_ligands=25, maximum_ligands=100,
                            candidate_neighbors=4096, overwrite=False, **source_options):
    family = positives.normalize_pfam_id(family)
    if not re.fullmatch(r"PF[0-9]{5}", family):
        raise ValueError("Expected a Pfam accession such as PF00069")
    if not 2 <= minimum_ligands <= maximum_ligands or candidate_neighbors < 1:
        raise ValueError("Invalid ligand limits or candidate-neighbor count")
    output = Path(output)
    files = {name: source_file(name, data_dir, **source_options)
             for name in (BINDINGS, DOMAINS, SEQUENCES)}
    provenance = {"family": family, "seed": seed, "rdkit": rdBase.rdkitVersion,
                  "minimum_ligands": minimum_ligands, "maximum_ligands": maximum_ligands,
                  "candidate_neighbors": candidate_neighbors,
                  "source": {name: input_record(path) for name, path in files.items()},
                  "repository": source_options.get("repo_id", positives.DEFAULT_HF_REPO),
                  "revision": source_options.get("revision", "main")}
    manifest = output / "dataset_manifest.json"
    train_path, validation_path = (output / f"{split}_pairs.parquet"
                                   for split in ("train", "validation"))
    if manifest.is_file() and not overwrite:
        saved = json.loads(manifest.read_text())
        if saved.get("parameters") == provenance:
            paths = (train_path, validation_path)
            if all(path.is_file() and input_record(path)["sha256"] == saved["pairs_sha256"][path.name]
                   for path in paths):
                return tuple(pd.read_parquet(path) for path in paths)
        raise FileExistsError(f"Family dataset exists with different or incomplete inputs: {output}")

    all_pairs, active, controls, active_summary, control_summary, audit = _build_tables(
        family, files, seed, minimum_ligands, maximum_ligands, candidate_neighbors)
    val_proteins = pairs.select_validation_proteins(all_pairs, .10, 8,
                                                     stable_seed(seed, "validation"))
    val = all_pairs.loc[all_pairs.uniprot_id.isin(val_proteins)]
    reserved = set(active.loc[active.uniprot_id.isin(val_proteins), "canonical_smiles"])
    reserved.update(controls.loc[controls.uniprot_id.isin(val_proteins), "canonical_smiles"])
    train = all_pairs.loc[~all_pairs.uniprot_id.isin(val_proteins)]
    keep = ~train.canonical_smiles_1.isin(reserved) & ~train.canonical_smiles_2.isin(reserved)
    audit["train_pairs_removed_for_validation_overlap"] = int((~keep).sum())
    train = train.loc[keep]
    usable = train.loc[train.label.eq(1)].groupby("uniprot_id")[["canonical_smiles_1", "canonical_smiles_2"]].apply(
        lambda group: len(set(group.canonical_smiles_1) | set(group.canonical_smiles_2)),
    ) if not train.empty else pd.Series(dtype=int)
    train = train.loc[train.uniprot_id.isin(usable.index[usable.ge(minimum_ligands)])]
    frames = []
    for name, frame, cap in (("train", train, 200_000), ("validation", val, 50_000)):
        if frame.empty:
            raise ValueError(f"No {name} pairs remain after protein and ligand filtering")
        frame = frame.rename(columns={"uniprot_id": "protein_id"})
        frame = balance_pairs(frame, "protein-class-balanced", stable_seed(seed, name))
        frame = pairs.stratified_pair_sample(frame.rename(columns={"protein_id": "uniprot_id"}),
                                              cap, stable_seed(seed, name, "cap"))
        frame = balance_pairs(frame.rename(columns={"uniprot_id": "protein_id"}),
                              "protein-class-balanced", stable_seed(seed, name, "rebalance"))
        frames.append(frame)
    for path, frame in zip((train_path, validation_path), frames):
        write_table(frame, path)
    write_table(active_summary, output / "positive_catalogue_coverage.tsv")
    write_table(control_summary, output / "negative_matching_coverage.tsv")
    write_json({"parameters": provenance, "selection": audit, "validation_proteins": val_proteins,
                "splits": {"train": len(frames[0]), "validation": len(frames[1])},
                "pairs_sha256": {p.name: input_record(p)["sha256"] for p in (train_path, validation_path)}},
               manifest)
    return tuple(frames)

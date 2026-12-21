"""Package the completed 1:100 run as evaluation/v2 and a paper/v2 overlay.

Maintainer utility. Requires an intact v1 cache and local, already scored
folds. It never fits, resamples or uploads anything.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from artifacts import digest, table, write_json


def read(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def test_frame(folder, original):
    pairs = pd.read_parquet(folder / "pairs.parquet")
    molecules = pd.read_parquet(folder / "molecules.parquet")
    predictions = pd.read_parquet(folder / "predictions.parquet")
    compounds = pd.concat([pd.read_parquet(folder / f"{kind}_ligands.parquet",
                           columns=["canonical_smiles", "chem_comp_id"])
                           for kind in ("positive", "negative")], ignore_index=True)
    pd.testing.assert_series_equal(molecules.smiles, compounds.canonical_smiles, check_names=False)
    if not pairs.pair_id.is_unique or pairs.duplicated(["i", "j"]).any():
        raise ValueError(f"Duplicate pairs in {folder}")
    if not pairs.label.isin([0, 1]).all() or len(pairs) != 101 * pairs.label.sum():
        raise ValueError(f"Unexpected class ratio in {folder}")
    pd.testing.assert_frame_equal(pairs[["pair_id", "label"]], predictions[["pair_id", "label"]])
    if not pairs.tanimoto.lt(.40).all() or not molecules.smiles.is_unique:
        raise ValueError(f"Invalid similarity or duplicate ligand in {folder}")
    frame = pairs[["pair_id", "label", "tanimoto"]].copy()
    for key in ("fold_test_uniprot_id", "split", "uniprot_id", "pfam_id"):
        frame[key] = original[key].iat[0]
    for side, indices in enumerate((pairs.i, pairs.j), 1):
        if indices.min() < 0 or indices.max() >= len(molecules):
            raise ValueError("Invalid molecule index")
        frame[f"canonical_smiles_{side}"] = molecules.smiles.take(indices).array
        frame[f"molecule_{side}_id"] = molecules.molecule_id.take(indices).array
        frame[f"chem_comp_id_{side}"] = compounds.chem_comp_id.take(indices).array
        frame[f"role_{side}"] = np.where(molecules.active.to_numpy()[indices], "positive", "negative")
    frame = frame[original.columns]
    if not frame.role_1.eq("positive").all() or not frame.role_2.eq("positive").eq(frame.label).all():
        raise ValueError("Label disagrees with ligand roles")
    pd.testing.assert_frame_equal(frame.head(len(original)), original, check_dtype=False, check_exact=True)
    return frame, predictions


def export(cache, run, output):
    paper = cache / "paper/v1"
    manifest = json.loads((paper / "manifest.json").read_text())
    evaluation = json.loads((cache / "evaluation/v1/manifest.json").read_text())
    if len(evaluation["datasets"]) != 25 or manifest["version"] != "paper-v1":
        raise ValueError("Expected the complete v1 release")
    catalog = manifest["files"]
    for entry in catalog.values():
        entry["from_v1"] = True
    dest = output / "paper/v2"

    def register(name, stage, source):
        path = dest / name
        catalog[name] = dict(sha256=digest(path), bytes=path.stat().st_size, stage=stage, source=source)

    def save(name, data, stage="reference", source="1:100 benchmark"):
        table(dest / name, data)
        register(name, stage, source)

    evaluation.update(evaluation_bundle_version="2", repository_prefix="evaluation/v2",
                      description="Frozen LOPO test pairs. Balanced v1 tests and nested 1:100 tests.")
    evaluation["variants"]["imbalanced"]["negative_to_positive_ratio"] = 100
    for record in evaluation["datasets"]:
        pf, uid = record["family"], record["protein"]
        fold = f"{pf}/{uid}"
        print(fold, flush=True)
        for variant, metadata in record["files"].items():
            src = cache / metadata["path"]
            if digest(src) != metadata["sha256"]:
                raise ValueError(f"Invalid original test {src}")
            filename = "test_balanced.parquet" if variant == "balanced" else "test_imbalanced_1to100.parquet"
            path = output / "evaluation/v2" / fold / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            if variant == "balanced":
                copyfile(src, path)
            else:
                data, predictions = test_frame(run / "tests" / fold, pd.read_parquet(src))
                data.to_parquet(path, index=False, compression="zstd")
                n = int(data.label.sum())
                metadata.update(rows=len(data), positives=n, negatives=len(data) - n, prevalence=n/len(data))
                for model in ("historical_bsi", "graphmatch_residual_rank", "gnn_ma"):
                    if model == "gnn_ma" and uid == "P11511":
                        continue
                    scores = predictions[["pair_id", "label", model]].rename(columns={model: "score"})
                    if not scores.score.between(0, 1).all():
                        raise ValueError("Non-probability in score vector")
                    name = f"scores/{fold}/{model}/imbalanced.parquet"
                    (dest / name).parent.mkdir(parents=True, exist_ok=True)
                    scores.to_parquet(dest / name, index=False, compression="zstd")
                    register(name, "scores", f"1:100 frozen predictions for {fold}")
                del data, predictions
            metadata.update(path=path.relative_to(output).as_posix(), sha256=digest(path), bytes=path.stat().st_size)
    eval_manifest = output / "evaluation/v2/manifest.json"
    write_json(eval_manifest, evaluation)
    export_truncation(paper, run, dest, save, register)
    export_references(paper, run, save)
    export_cases(paper, run, dest, save, register)
    write_json(dest / "manifest.json", dict(schema=1, version="paper-v2",
               evaluation_manifest_sha256=digest(eval_manifest), files=dict(sorted(catalog.items()))))


def export_truncation(paper, run, dest, save, register):
    from methods.truncation import METHODS, metrics_for

    panel = pd.read_csv(paper / "panel/targets.csv")
    results = []
    for row in panel.itertuples(index=False):
        if row.uniprot == "P11511":
            continue
        fold = f"{row.familia}/{row.uniprot}"
        print("Truncation", fold, flush=True)
        name = f"truncation/{fold}/imbalanced.parquet"
        src = run / "truncation100" / fold / "imbalanced.parquet"
        frame = pd.read_parquet(src)
        scores = pd.read_parquet(dest / f"scores/{fold}/graphmatch_residual_rank/imbalanced.parquet")
        pd.testing.assert_frame_equal(
            frame[["pair_id", "label", "score_base"]],
            scores.rename(columns={"score": "score_base"}), check_dtype=False, check_exact=True)
        old = pd.read_parquet(paper / name).set_index("pair_id")
        pd.testing.assert_frame_equal(frame.set_index("pair_id").loc[old.index], old,
                                      check_dtype=False, check_exact=True)
        if not frame.filter(like="score_").apply(lambda s: s.between(0, 1).all()).all():
            raise ValueError(f"Invalid truncated scores in {fold}")
        threshold = json.loads((paper / f"checkpoints/{fold}/validation_threshold.json").read_text())
        metrics = metrics_for(frame, threshold["threshold_selected_on_ensemble_validation"], "imbalanced", 3)
        results.append(metrics.assign(family=row.familia))
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, dest / name)
        register(name, "truncation", f"Frozen 1:100 truncation and three controls per strategy for {fold}")

    if len(results) != 24:
        raise ValueError("Missing noncollapsed folds")
    fields = ["pr_auc", "roc_auc", "ef_2pct"]
    family = pd.concat(results).groupby(["family", "variant"])[fields].mean()
    means = family.groupby("variant").mean()
    summary = []
    for method in METHODS:
        record = dict(method=method, condition="imbalanced")
        for field in fields:
            record[field + "_base"] = means.loc["base", field]
            record[field + "_core"] = means.loc[method, field]
            record[field + "_random_mean"] = means.loc[[f"{method}_random_{i}" for i in range(3)], field].mean()
        summary.append(record)
    original = read(paper / "reference/truncation.tsv")
    balanced = original.loc[original.condition.eq("balanced"), list(summary[0])]
    save("reference/truncation.tsv", pd.concat([balanced, pd.DataFrame(summary)], ignore_index=True))


def export_references(paper, run, save):
    from methods.performance import paired_statistics

    rows = pd.concat([read(run / filename) for filename in ("per_target.tsv", "cyp19a1_separate.tsv")])
    lookup = rows.set_index(["pfam", "uniprot", "model"])
    if not lookup.index.is_unique or len(lookup) != 75:
        raise ValueError("Expected three local results per fold")
    targets = read(paper / "reference/targets.tsv")
    targets = targets[targets.model_name.isin(["historical_bsi", "graphmatch_residual_rank"])][
        ["familia", "uniprot", "model_name", "condition", "all_seeds_collapsed", "pr_auc", "ef_2pct"]].copy()
    targets["all_seeds_collapsed"] = targets.uniprot.eq("P11511") & targets.model_name.eq("graphmatch_residual_rank")
    comparison = read(paper / "reference/gnn_ma.tsv")
    for frame, keys, condition, columns in (
        (targets, ["familia", "uniprot", "model_name"], "condition", {"pr_auc": "ap", "ef_2pct": "ef2pct"}),
        (comparison, ["pfam", "uniprot", "model"], "test", {"ap": "ap", "ef2pct": "ef2pct", "n_pairs": "n_pairs"}),
    ):
        mask = frame[condition].eq("imbalanced")
        new = lookup.loc[pd.MultiIndex.from_frame(frame.loc[mask, keys])]
        for label, key in columns.items():
            frame.loc[mask, label] = new[key].to_numpy()
    order = pd.read_csv(paper / "panel/targets.csv").uniprot.tolist()
    targets = targets.sort_values("uniprot", key=lambda x: x.map(dict(zip(order, range(len(order))))), kind="stable")
    stats, _, _, _ = paired_statistics(targets)
    save("reference/targets.tsv", targets)
    save("reference/gnn_ma.tsv", comparison)
    save("reference/performance.tsv", stats)


def export_cases(paper, run, dest, save, register):
    directory = run / "rankings_casos/comparacion_bsi_gnn_ma"
    summary = read(directory / "rankings_1a100.tsv")
    if set(summary.case) != {"ESR1", "thrombin", "RORgamma"} or len(summary) != 3:
        raise ValueError("Incomplete case panel")
    for row in summary.to_dict("records"):
        name = row["case"]
        prefix = f"cases/{name}"
        filename = f"{prefix}/example.json"
        case = json.loads((paper / filename).read_text())
        # Retain only the numerical inputs used for the case-study replay.
        pair = {key: case["pair"][key] for key in (
            "family", "protein", "target", "query_id", "candidate_id", "pair_id", "label",
            "query_smiles", "candidate_smiles", "query_pdb", "candidate_pdb", "threshold")}
        selected = {key: case["selected"][key] for key in (
            "fragment_rank", "attention", "atoms", "delta_query", "delta_candidate",
            "delta_query_per_atom", "delta_candidate_per_atom")}
        case = {"pair": pair, "selected": selected}
        library = read(directory / f"{name}_candidates.tsv")
        if len(library) != row["n_candidates"] or not library.smiles.is_unique:
            raise ValueError(f"Invalid case library for {name}")
        if library.loc[library.illustrated_candidate, "smiles"].item() != pair["candidate_smiles"]:
            raise ValueError(f"Different partner for {name}")
        methods = ["graphmatch", "tanimoto", "chemberta", "bsi", "gnn_ma", "gnn_ma_reversed"]
        for method in methods:
            pair[method] = row[method]
        case["reference_ranking"] = dict(row, ranking_universe="fold_1to100_test_ligands_plus_partner")
        write_json(dest / filename, case)
        register(filename, "cases", "Frozen crystal pair with 1:100 reference ranking")
        save(f"{prefix}/reference_library_metrics.tsv",
             library[["smiles", "illustrated_candidate", "source", *methods]], "cases", "1:100 candidate scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(args.cache, args.run, args.output)

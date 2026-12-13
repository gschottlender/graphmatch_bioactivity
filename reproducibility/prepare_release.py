"""Maintainer-side export from the original experiment workspace.

The public runner consumes only the exported files. This script never trains,
selects new test pairs, or uploads artifacts.
"""
import argparse
import json
from pathlib import Path
from shutil import copy2

import pandas as pd

from artifacts import BASE_REVISION, digest, table, write_json


MODELS = ("historical_bsi", "graphmatch_residual_rank")
SCORES = {"balanced": "test_predictions.parquet", "imbalanced": "test_predictions_imbalanced.parquet"}
CASES = {
    "ESR1": "low_similarity/P03372_7NEL_7NFB",
    "thrombin": "additional_examples/P00734_1QHR_1GHV",
    "RORgamma": "additional_examples/P51449_5G44_5NTK",
}


def gnn_ma_inputs(expanded):
    gnn = expanded / "gnn_ma_full_panel"
    panel = pd.read_csv(gnn / "selected_targets.tsv", sep="\t")
    check = json.loads((gnn / "verification.json").read_text())
    expected = {(row.familia, row.uniprot, condition)
                for row in panel.itertuples(index=False) for condition in SCORES}
    verified = {(row["pfam"], row["uniprot"], row["test"]) for row in check["tests"]}
    if (not check["verified"] or len(panel) != 24 or len(expected) != 48
            or panel.uniprot.eq("P11511").any() or verified != expected):
        raise ValueError("The completed and verified 24-target GNN-MA results are required")
    yield gnn / "selected_targets.tsv", "panel/gnn_ma.tsv", "performance", None
    yield gnn / "comparison.tsv", "reference/gnn_ma.tsv", "reference", None
    yield gnn / "selection_protocol.json", "panel/gnn_ma_protocol.json", "performance", None
    for row in panel.itertuples(index=False):
        source = {"archive": expanded / "gnn_ma_supplement", "new_training": gnn}[row.gnn_ma_source]
        for condition in SCORES:
            yield (source / row.uniprot / f"predictions_{condition}.parquet",
                   f"scores/{row.familia}/{row.uniprot}/gnn_ma/{condition}.parquet",
                   "scores", ["pair_id", "label", "score"])


def export(workspace, destination):
    expanded = workspace / "evaluaciones_ampliadas_GNN" / "outputs"
    paper = workspace / "paper_graphmatch_bsi"
    structure = workspace / "evaluacion_estructural_ampliada_GNN"
    cases = workspace / "complete examples" / "double_crystal_pairs"
    panel = pd.read_csv(paper / "data/performance/target_panel.csv")
    catalog = {}

    def register(name, stage, source):
        path = destination / name
        catalog[name] = {"sha256": digest(path), "bytes": path.stat().st_size,
                         "stage": stage, "source": str(source.relative_to(workspace))}
        return path

    def copy(source, name, stage):
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or digest(path) != digest(source):
            copy2(source, path)
        register(name, stage, source)

    def select(source, name, stage, columns):
        table(destination / name, pd.read_parquet(source, columns=columns))
        register(name, stage, source)

    copy(paper / "data/performance/target_panel.csv", "panel/targets.csv", "panel")
    copy(paper / "manuscript_base/supplement.md", "panel/panel_source.md", "panel")
    copy(paper / "tables/shap_descriptor_group_composition.md", "shap/descriptor_groups.md", "shap")
    for source, name, stage, columns in gnn_ma_inputs(expanded):
        if columns is None:
            copy(source, name, stage)
        else:
            select(source, name, stage, columns)
    copy(paper / "data/performance/comparison_ensembles.tsv", "reference/targets.tsv", "reference")
    copy(paper / "tables/performance_statistics.tsv", "reference/performance.tsv", "reference")
    copy(paper / "data/attention_occlusion/global_summary.tsv", "reference/attention.tsv", "reference")
    copy(paper / "data/anchors/anchor_consensus_global_summary.tsv", "reference/anchors.tsv", "reference")
    copy(expanded / "occlusion_core_evaluation/macro_noncollapsed.tsv", "reference/truncation.tsv", "reference")
    for row in panel.itertuples(index=False):
        family, target = row.familia, row.uniprot
        fold = f"{family}/{target}"
        model_root = expanded / family / "models"
        for model in MODELS:
            run = model_root / "runs" / target / model / "seed_10"
            ens = model_root / "ensembles" / target / model
            copy(run / "checkpoint.pt", f"checkpoints/{fold}/{model}.pt", "checkpoints")
            for condition, filename in SCORES.items():
                select(ens / filename, f"scores/{fold}/{model}/{condition}.parquet", "scores",
                       ["pair_id", "label", "score"])
            if model == "graphmatch_residual_rank":
                copy(ens / "metrics.json", f"checkpoints/{fold}/validation_threshold.json", "checkpoints")
        if target == "P11511":
            continue
        null = (model_root / "interpretability" / MODELS[1] / target /
                "top_100_radius_2_fragments_3_cap_4/matched_occlusion/matched_null_controls.parquet")
        select(null, f"attention/controls/{fold}.parquet", "attention",
               ["pair_id", "fragment_rank", "control_index", "delta_both_logit_mean"])
        anchors = paper / "data/anchor_details" / fold / "anchor_pair_fragments.parquet"
        copy(anchors, f"anchors/{fold}/selected_partners.parquet", "anchors")
        for condition in SCORES:
            filename = f"predictions_{condition}.parquet"
            source = expanded / "occlusion_core_evaluation" / "full" / fold / filename
            columns = ["pair_id", "label", "score_base", "score_half", "score_fragments"]
            columns += [f"score_{method}_random_{i}" for method in ("half", "fragments") for i in range(3)]
            select(source, f"truncation/{fold}/{condition}.parquet", "truncation", columns)
    for name in ("relations.parquet", "protein_correlations.tsv"):
        copy(paper / "data/attention_occlusion" / name, f"attention/{name}", "attention")
    reference = structure / "outputs_contactos_v2"
    copy(reference / "panel.tsv", "contacts/panel.tsv", "contacts")
    for target in pd.read_csv(reference / "panel.tsv", sep="\t").itertuples(index=False):
        fold = f"{target.family}/{target.protein}"
        target_dir = f"contacts/inputs/{fold}"
        copy(reference / fold / "contact_records.json", f"{target_dir}/contact_records.json", "contacts")
        columns = ["anchor_id", "atoms_json", "atom_count", "boundary_bonds", "occlusion_rank",
                   "median_signed_delta_per_atom"]
        select(structure / "outputs_ranking_atencion_oclusion" / fold / "fragment_ranks.parquet",
               f"{target_dir}/joint.parquet", "contacts", [*columns, "attention_rank"])
        select(structure / "outputs_ranking_oclusion" / fold / "fragment_ranking.parquet",
               f"{target_dir}/occlusion.parquet", "contacts", columns)
    for ranking, folder in (("mean_rank", "medio"), ("attention", "atencion"), ("occlusion", "oclusion")):
        source = structure / f"outputs_cocientes_ranking_{folder}"
        copy(source / "counts_by_ligand.parquet", f"contacts/{ranking}/counts.parquet", "contacts")
        copy(source / "statistics.tsv", f"reference/contacts_{ranking}.tsv", "reference")
    for name, subdir in CASES.items():
        source = cases / subdir
        for filename in ("example.json", "verified_contacts.tsv", "reference_library_metrics.tsv"):
            if (source / filename).is_file():
                copy(source / filename, f"cases/{name}/{filename}", "cases")
    esr = json.loads((cases / CASES["ESR1"] / "example.json").read_text())["pair"]
    original_ranks = workspace / "ejemplos_recuperacion_local_GNN/rankings_all.tsv"
    ranks = pd.read_csv(original_ranks, sep="\t", float_precision="round_trip")
    ranks = ranks.loc[ranks.protein.eq(esr["protein"]) & ranks.query_id.eq(esr["query_id"])]
    if len(ranks) != esr["n_candidates"]:
        raise ValueError("Could not restore the ESR1 query library")
    table(destination / "cases/ESR1/reference_library_metrics.tsv", ranks)
    register("cases/ESR1/reference_library_metrics.tsv", "cases", original_ranks)
    write_json(destination / "manifest.json", {
        "schema": 1, "version": "paper-v1", "evaluation_revision": BASE_REVISION,
        "files": dict(sorted(catalog.items())),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.workspace.resolve(), args.output.resolve())

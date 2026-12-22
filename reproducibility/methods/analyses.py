"""Statistics and tabular outputs for the paper's interpretation experiments."""
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFMCS

from artifacts import table
from graphmatch_bioactivity.checkpoint import load_checkpoint, resolve_device
from graphmatch_bioactivity.interpretation import extract_fragment_molecule
from . import anchor_consensus, anchor_reports, contact_ratios, global_attention, truncation
from .attention_statistics import per_target
from .contact_statistics import holm
from .performance import CONDITIONS, GRAPH, METRICS, align_scores, frozen_frame


def attention(artifacts, output, figure_dir):
    relations = pd.read_parquet(artifacts.file("attention/relations.parquet"))
    panel = pd.read_csv(artifacts.file("panel/targets.csv"))
    order = {target: index for index, target in enumerate(panel.uniprot)}
    relations = relations.sort_values("uniprot", key=lambda targets: targets.map(order), kind="stable")
    keys = ["pair_id", "fragment_rank"]
    for (family, target), fragment_rows in relations.groupby(["familia", "uniprot"], sort=False):
        controls = pd.read_parquet(artifacts.file(f"attention/controls/{family}/{target}.parquet"))
        median = controls.groupby(keys).delta_both_logit_mean.median().reindex(
            pd.MultiIndex.from_frame(fragment_rows[keys]))
        trusted = fragment_rows.null_delta_median.notna()
        np.testing.assert_allclose(median.to_numpy()[trusted], fragment_rows.loc[trusted, "null_delta_median"],
                                   atol=1e-9, rtol=0)
        relations.loc[fragment_rows.index, "occlusion_excess_vs_matched"] = (
            fragment_rows.delta_both_logit_recomputed.to_numpy() - median.to_numpy())
    frame = per_target(relations)
    global_attention.build_global_attention_analysis(
        relations, frame, output, figure_dir=figure_dir,
    )
    path = output / "global_summary.tsv"
    summary = pd.read_csv(path, sep="\t")
    valid = summary.permutation_p_two_sided.notna()
    summary["p_holm"] = np.nan
    summary.loc[valid, "p_holm"] = holm(summary.loc[valid, "permutation_p_two_sided"])
    table(path, summary)
    return relations


def anchors(artifacts, output):
    manifest = artifacts.manifest()
    selected = sorted(name for name in manifest["files"] if name.startswith("anchors/"))
    relations = pd.read_parquet(artifacts.file("attention/relations.parquet"), columns=[
        "uniprot", "molecule_1_id", "molecule_2_id", "canonical_smiles_1", "canonical_smiles_2",
    ])
    results = []
    for name in selected:
        _, family, target, _ = name.split("/")
        pairs = pd.read_parquet(artifacts.file(name))
        chemistry = relations.loc[relations.uniprot.eq(target)]
        lookup = pd.concat([
            chemistry[[f"molecule_{side}_id", f"canonical_smiles_{side}"]].rename(
                columns={f"molecule_{side}_id": "id", f"canonical_smiles_{side}": "smiles"})
            for side in (1, 2)
        ]).drop_duplicates().set_index("id", verify_integrity=True).smiles
        pairs = pairs.assign(anchor_smiles=pairs.anchor_id.map(lookup), partner_smiles=pairs.partner_id.map(lookup))
        if pairs[["anchor_smiles", "partner_smiles"]].isna().any().any():
            raise ValueError(f"Missing molecular structures for selected {target} partners")
        summary, _, _, _, _ = anchor_consensus.summarize_joint_anchors(pairs)
        results.append(summary.assign(familia=family, uniprot=target))
    anchor_table = anchor_reports.prepare_anchor_report(pd.concat(results, ignore_index=True))
    proteins, families, global_summary = anchor_reports.summarize_anchor_report(anchor_table)
    for name, frame in (("with_fdr", anchor_table), ("by_target", proteins),
                        ("by_family", families), ("global", global_summary)):
        table(output / f"{name}.tsv", frame)
    return anchor_table, proteins


def truncated_scores(artifacts, output, args):
    panel = pd.read_csv(artifacts.file("panel/targets.csv"))
    matches = panel.loc[panel.uniprot.ne("P11511")]
    rows = []
    for family, target in matches[["familia", "uniprot"]].itertuples(index=False, name=None):
        threshold_path = artifacts.file(f"checkpoints/{family}/{target}/validation_threshold.json")
        threshold = json.loads(threshold_path.read_text())["threshold_selected_on_ensemble_validation"]
        expanded = None
        if args.source == "infer":
            checkpoint = artifacts.file(f"checkpoints/{family}/{target}/{GRAPH}.pt")
            device = resolve_device(args.device)
            scorer = truncation.FrozenScorer([load_checkpoint(checkpoint, device)], device, args.batch_size)
            test = frozen_frame(artifacts, family, target, "imbalanced")
            original = pd.read_parquet(artifacts.file(f"scores/{family}/{target}/{GRAPH}/imbalanced.parquet"))
            test["score"] = align_scores(test, original)
            test = test.set_index("pair_id").loc[original.pair_id].reset_index()
            chunks = []
            for start in range(0, len(test), 128):
                chunks.append(truncation.predict_chunk(test.iloc[start:start + 128], scorer, threshold, 3))
            expanded = pd.concat(chunks, ignore_index=True).set_index("pair_id")
            table(output / "inference" / family / f"{target}.parquet", expanded.reset_index())
        for condition in CONDITIONS:
            test = frozen_frame(artifacts, family, target, condition)
            frame = pd.read_parquet(artifacts.file(f"truncation/{family}/{target}/{condition}.parquet"))
            align_scores(test, frame.rename(columns={"score_base": "score"}))
            if expanded is not None:
                columns = [c for c in frame if c.startswith("score_")]
                rescored = expanded.loc[frame.pair_id, columns].reset_index(drop=True)
                inference = truncation.metrics_for(frame.assign(**rescored), threshold, condition, 3)
                table(output / "inference" / family / target / f"{condition}.tsv", inference)
            rows.append(truncation.metrics_for(frame, threshold, condition, 3).assign(family=family, protein=target))
    result = pd.concat(rows, ignore_index=True)
    table(output / "metrics_by_target.tsv", result)
    fields = [*METRICS, "roc_auc", "positives_top_2pct", "recovery_top_2pct", "tp", "fp", "decision_agreement"]
    families = result.groupby(["family", "condition", "variant"])[fields].mean().reset_index()
    table(output / "family_means.tsv", families)
    global_means = families.groupby(["condition", "variant"])[fields].mean().reset_index()
    table(output / "global_means.tsv", global_means)
    return global_means


def contacts(artifacts, output):
    for ranking in ("mean_rank", "attention", "occlusion"):
        counts = contact_ratios.reconstruct_counts(artifacts, ranking)
        frozen = pd.read_parquet(artifacts.file(f"contacts/{ranking}/counts.parquet"))
        keys = ["family", "protein", "anchor_id", "kind"]
        fields = ["positive", "negative", "matched_fragment_pairs", "scaffold_id"]
        pd.testing.assert_frame_equal(
            counts.set_index(keys).sort_index()[fields], frozen.set_index(keys).sort_index()[fields],
            check_exact=False, atol=1e-12, rtol=0,
        )
        table(output / ranking / "ligand_counts.parquet", counts)
        statistics = contact_ratios.summarize(counts)
        table(output / ranking / "statistics.tsv", statistics)
        wide = statistics.pivot(index=["family", "protein", "name", "n_ligands"],
                                columns="kind", values="hh_over_ll")
        table(output / ranking / "ratio_by_target.tsv", wide[list(contact_ratios.KINDS)].reset_index())


class FragmentAtomCompare(rdFMCS.MCSAtomCompare):
    """Match element and aromaticity regardless of formal charge."""

    def __call__(self, parameters, left, i, right, j):
        atom_a = left.GetAtomWithIdx(i)
        atom_b = right.GetAtomWithIdx(j)
        return (atom_a.GetAtomicNum() == atom_b.GetAtomicNum()
                and atom_a.GetIsAromatic() == atom_b.GetIsAromatic())


def fragment_mcs(pair, atom_indices):
    """Calculate the common substructure displayed for a selected fragment pair."""
    fragments = []
    for side in ("query", "candidate"):
        molecule = Chem.MolFromSmiles(pair[f"{side}_smiles"])
        if molecule is None:
            raise ValueError(f"Invalid {side} SMILES in the {pair['target']} case study")
        fragments.append(extract_fragment_molecule(molecule, atom_indices[side], add_attachment_dummies=False))

    parameters = rdFMCS.MCSParameters()
    parameters.AtomTyper = FragmentAtomCompare()
    parameters.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    parameters.Timeout = 10
    result = rdFMCS.FindMCS(fragments, parameters)
    if result.canceled:
        raise ValueError(f"Maximum common substructure search timed out for {pair['target']}")
    return {
        "mcs_atoms": result.numAtoms,
        "mcs_coverage_query": result.numAtoms / fragments[0].GetNumAtoms(),
        "mcs_coverage_candidate": result.numAtoms / fragments[1].GetNumAtoms(),
    }


CASE_TARGETS = {"ESR1": "ESR1", "thrombin": "Thrombin", "RORgamma": "RORγ"}
CASE_FIGURE_METHODS = ("tanimoto", "chemberta", "graphmatch")


def retrieval_ranks(values, score):
    """One-based best and worst ranks, and percentage through the last tie."""
    best = 1 + int((values > score).sum())
    worst = int((values >= score).sum())
    if best > worst:
        raise ValueError("The illustrated score must occur in the candidate library")
    return best, worst, 100.0 * worst / len(values)


def case_inputs(artifacts, name):
    case = json.loads(artifacts.file(f"cases/{name}/example.json").read_text())
    pair = case["pair"]
    scores = artifacts.file(f"scores/{pair['family']}/{pair['protein']}/{GRAPH}/imbalanced.parquet")
    return case, scores


def cases(artifacts, output):
    rows = []
    for name, target in CASE_TARGETS.items():
        case, score_path = case_inputs(artifacts, name)
        pair, fragment = case["pair"], case["selected"]
        archive = case["reference_ranking"]
        row = {"target": target, **{key: pair[key] for key in (
            "query_pdb", "candidate_pdb", "tanimoto", "chemberta", "graphmatch")}}
        row.update({key: fragment[key] for key in ("delta_query", "delta_candidate", "attention")})
        row.update(fragment_mcs(pair, fragment["atoms"]))
        row["n_candidates"] = archive["n_candidates"]
        library_name = f"cases/{name}/reference_library_metrics.tsv"
        library = pd.read_csv(artifacts.file(library_name), sep="\t", float_precision="round_trip")
        partner = library.loc[library.illustrated_candidate]
        if (len(partner) != 1 or partner.smiles.item() != pair["candidate_smiles"]
                or not library.smiles.is_unique or len(library) != row["n_candidates"]):
            raise ValueError(f"Invalid candidate library for {name}")
        for method in ("graphmatch", "tanimoto", "chemberta", "bsi", "gnn_ma", "gnn_ma_reversed"):
            values = library[method]
            score = partner[method].item()
            if not np.isfinite(values).all() or not np.isclose(score, archive[method], atol=1e-7, rtol=0):
                raise ValueError(f"Invalid {method} scores in {name}")
            row[method] = score
            best, worst, top_pct = retrieval_ranks(values, score)
            if method in CASE_FIGURE_METHODS:
                row[f"{method}_top_pct"] = top_pct
            for bound, rank in (("best", best), ("worst", worst)):
                key = f"{method}_rank_{bound}"
                if rank != archive[key]:
                    raise ValueError(f"Unexpected {key} in {name}")
                row[key] = int(rank)
        # The displayed score uses all negative pairs in the target's 1:100 test.
        # The retrieval ranks above use the query-specific candidate library.
        test = pd.read_parquet(score_path, columns=["label", "score"])
        negatives = test.loc[test.label.eq(0), "score"]
        if negatives.empty or not np.isfinite(negatives).all():
            raise ValueError(f"Invalid negative reference for {name}")
        row["graphmatch_pair_score"] = negatives.lt(np.float32(row["graphmatch"])).mean()
        row["rank_source"] = archive["ranking_universe"]
        contacts = pd.read_csv(artifacts.file(f"cases/{name}/verified_contacts.tsv"), sep="\t")
        keys = ["kind", "residue"]
        shared = contacts.groupby(keys).side.nunique().loc[lambda values: values == 2].reset_index()[keys]
        table(output / f"{name}_shared_contacts.tsv", contacts.merge(shared, on=keys))
        rows.append(row)
    metrics = pd.DataFrame(rows)
    table(output / "case_metrics.tsv", metrics)
    shown = ["target", "query_pdb", "candidate_pdb", "n_candidates", "graphmatch_pair_score",
             *(f"{m}_top_pct" for m in CASE_FIGURE_METHODS)]
    table(output / "case_top_percent.tsv", metrics[shown])

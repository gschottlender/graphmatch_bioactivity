"""Check regenerated tables against the archived experiment outputs."""
from pathlib import Path

import numpy as np
import pandas as pd

from artifacts import table


def compare(left, right, keys, fields, tolerance=1e-9):
    actual = left.set_index(keys, verify_integrity=True).sort_index()
    expected = right.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual[fields], expected[fields], rtol=0, atol=tolerance, equal_nan=True)


def verify(artifacts, output, stages):
    def observed(stage, name):
        return pd.read_csv(output / stage / f"{name}.tsv", sep="\t")

    def reference(name):
        return pd.read_csv(artifacts.file(f"reference/{name}.tsv"), sep="\t")

    reports = []
    if "panel" in stages:
        panel = observed("panel", "targets")
        if len(panel) != 25 or not panel.groupby("familia").size().eq(5).all():
            raise ValueError("Expected 25 targets in five equal-sized Pfam groups")
        reports.append("panel")
    if "performance" in stages:
        subset = reference("targets").query("model_name in ['graphmatch_residual_rank', 'historical_bsi']")
        compare(observed("performance", "by_target"), subset,
                ["familia", "uniprot", "condition", "model_name"], ["pr_auc", "ef_2pct"])
        compare(observed("performance", "gnn_ma_comparison"), reference("gnn_ma"),
                ["pfam", "uniprot", "model", "test"], ["n_pairs", "ap", "ef2pct"])
        compare(observed("performance", "performance_statistics"),
                reference("performance").query("model == 'graphmatch_residual_rank'"),
                ["scope", "condition", "metric"], ["estimate", "ci95_low", "ci95_high", "p_two_sided", "p_holm4"])
        reports.append("performance")
    if "attention" in stages:
        compare(observed("attention", "global_summary"), reference("attention"), ["analysis"],
                ["estimate", "ci95_low", "ci95_high", "permutation_p_two_sided"])
        per_target = pd.read_csv(artifacts.file("attention/protein_correlations.tsv"), sep="\t")
        compare(observed("attention", "protein_correlations"), per_target, ["familia", "uniprot"],
                ["spearman_rho", "ci95_low", "ci95_high", "n_fragment_relations", "n_molecular_pairs"])
        reports.append("attention")
    if "anchors" in stages:
        actual, expected = observed("anchors", "global"), reference("anchors")
        np.testing.assert_allclose(actual[expected.columns], expected, atol=1e-9, rtol=0)
        reports.append("anchors")
    if "truncation" in stages:
        data = observed("truncation", "global_means")
        original = reference("truncation")
        for row in original.itertuples(index=False):
            actual = data.loc[data.condition.eq(row.condition)].set_index("variant")
            controls = actual.loc[actual.index.str.startswith(f"{row.method}_random_")]
            for field in ("pr_auc", "roc_auc", "ef_2pct"):
                np.testing.assert_allclose(
                    [actual.loc["base", field], actual.loc[row.method, field], controls[field].mean()],
                    [getattr(row, f"{field}_{kind}") for kind in ("base", "core", "random_mean")],
                    atol=1e-9, rtol=0,
                )
        reports.append("truncation")
    if "contacts" in stages:
        for ranking in ("mean_rank", "attention", "occlusion"):
            data = pd.read_csv(output / "contacts" / ranking / "statistics.tsv", sep="\t")
            compare(data, reference(f"contacts_{ranking}"), ["family", "protein", "kind"],
                    ["n_ligands", "n_fragment_pairs", "mean_hh", "mean_ll", "hh_over_ll",
                     "ratio_ci95_low", "ratio_ci95_high", "p_scaffold", "p_holm"])
        reports.append("contacts")
    if "cases" in stages:
        cases = observed("cases", "case_metrics")
        np.testing.assert_array_equal(cases.n_candidates, [9795, 4243, 9798])
        for method, intervals in {
            "graphmatch": [(138, 138), (32, 35), (357, 357)],
            "tanimoto": [(2026, 2034), (3214, 3219), (6770, 6772)],
            "chemberta": [(7021, 7021), (4230, 4230), (9657, 9657)],
            "bsi": [(250, 250), (431, 431), (62, 62)],
            "gnn_ma": [(215, 215), (1, 1), (2225, 2225)],
            "gnn_ma_reversed": [(266, 266), (4086, 4086), (187, 187)],
        }.items():
            np.testing.assert_array_equal(cases[[f"{method}_rank_best", f"{method}_rank_worst"]], intervals)
        displayed = observed("cases", "case_top_percent")
        keys = ["target", "query_pdb", "candidate_pdb"]
        percentages = ["tanimoto_top_pct", "chemberta_top_pct", "graphmatch_top_pct"]
        compare(displayed, cases, keys, ["n_candidates", "graphmatch_pair_score", *percentages])
        np.testing.assert_allclose(
            cases.graphmatch_pair_score, [0.9927534364261169, 0.9998606271777004, 0.9593857388316152],
            rtol=0, atol=1e-12,
        )
        np.testing.assert_array_equal(
            cases[percentages].round(2),
            [[20.77, 71.68, 1.41], [75.87, 99.69, 0.82], [69.12, 98.56, 3.64]],
        )
        np.testing.assert_array_equal(cases.mcs_atoms, [6, 3, 3])
        np.testing.assert_allclose(
            cases[["mcs_coverage_query", "mcs_coverage_candidate"]],
            [[1.0, 1.0], [3 / 5, 3 / 6], [3 / 8, 3 / 6]],
            rtol=0, atol=1e-12,
        )
        reports.append("cases")
    if "shap" in stages:
        shares = observed("shap", "descriptor_heatmap_shap_shares")
        gaps = observed("shap", "descriptor_heatmap_estate_validation")
        auc = observed("shap", "auroc_by_family")
        if len(shares.family.unique()) != 5 or len(gaps) != 15 or len(auc) != 15:
            raise ValueError("Incomplete frozen-data descriptor results")
        if not shares.share_percent.between(0, 100).all() or not auc.auroc.between(0, 1).all():
            raise ValueError("Invalid SHAP percentages or AUROC values")
        reports_dir = Path(__file__).resolve().parent / "reference"
        benchmark_shares = pd.read_csv(reports_dir / "descriptor_heatmap_shap_shares.tsv", sep="\t")
        benchmark_shares = benchmark_shares.dropna(subset=["share_percent"])
        shown = shares.merge(benchmark_shares[["family", "group"]], on=["family", "group"])
        compare(shown, benchmark_shares, ["family", "group"], ["share_percent"], tolerance=.051)
        benchmark_gaps = pd.read_csv(reports_dir / "descriptor_heatmap_estate_validation.tsv", sep="\t")
        compare(gaps, benchmark_gaps, ["family", "representation"], ["median_gap_pp", "p_holm_reported"])
        benchmark_auc = pd.read_csv(reports_dir / "descriptor_auroc_by_family.tsv", sep="\t")
        compare(auc, benchmark_auc, ["family", "representation"], ["auroc"])
        reports.append("shap")
    table(output / "verification.tsv", pd.DataFrame({"stage": reports, "status": ["verified"] * len(reports)}))
    return reports

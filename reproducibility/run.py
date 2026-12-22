"""Download, regenerate and verify the GraphMatch-CA paper results."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd

from artifacts import Artifacts, PAPER_REVISION, SHAP_REVISION, table, write_json
from methods import analyses, performance, shap_analysis
from verify import verify

STAGES = ("panel", "performance", "attention", "anchors", "truncation", "shap", "contacts", "cases")


def figures(stage, artifacts, output, data):
    destination = output / "figures"
    supplement = destination / "supplement"
    supplement.mkdir(parents=True, exist_ok=True)
    if stage in {"performance", "attention", "anchors"}:
        panel = pd.read_csv(artifacts.file("panel/targets.csv"))
    if stage == "panel":
        from figures import plot_evaluation_panel, plot_model_architectures

        plot_evaluation_panel.main(artifacts.file("panel/panel_source.md"), supplement / "Table_S1.png")
        plot_model_architectures.draw(artifacts.file("cases/ESR1/example.json"), supplement)
    elif stage == "performance":
        from figures import plot_gnn_ma_comparison, plot_performance, plot_target_performance

        extra = destination / "additional" / stage
        extra.mkdir(parents=True, exist_ok=True)
        scores, stats, _, families, gnn_panel, comparison = data
        index = ["scope", "condition", "metric"]
        estimates = pd.concat([families, stats.assign(familia="GLOBAL")[families.columns]])
        plot_performance.draw_families(estimates.query("scope == '24_noncollapsed'"), destination, "Figure_1")
        plot_performance.draw_families(estimates.query("scope == '25_all'"), extra, "Figure_1_all_25")
        plot_performance.draw_global(stats.set_index(index), extra)
        plot_target_performance.main(panel, scores, supplement / "Table_S3.png")
        plot_gnn_ma_comparison.plot(gnn_panel, comparison, supplement / "Figure_S4")
    elif stage == "attention":
        from figures import plot_attention_occlusion_by_target, plot_attention_occlusion_example

        plot_attention_occlusion_by_target.draw(panel, output / stage, supplement / "Figure_S5")
        plot_attention_occlusion_example.main(destination, artifacts.file("attention/relations.parquet"))
    elif stage == "anchors":
        from figures import plot_anchor_supplement

        pairs = pd.read_parquet(artifacts.file("anchors/PF00069/P24941/selected_partners.parquet"))
        plot_anchor_supplement.main(data[0], pairs, panel, supplement, artifacts.file("attention/relations.parquet"))
    elif stage == "contacts":
        from figures import plot_structural_contact_ratios

        plot_structural_contact_ratios.draw(output / stage, destination)
    elif stage == "shap":
        from figures import plot_descriptor_heatmap, plot_shap_descriptor_groups

        shares, validation = data
        fig = plot_descriptor_heatmap.plot(shares, validation)
        for suffix in ("pdf", "svg", "png"):
            fig.savefig(destination / f"Figure_3.{suffix}", dpi=600)
        plot_shap_descriptor_groups.draw(artifacts.shap_file("descriptor_groups.md"), supplement / "Table_S7.png")


def run_stage(name, artifacts, output, args):
    print(f"[{name}] Starting", flush=True)
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    if name == "panel":
        frame = pd.read_csv(artifacts.file("panel/targets.csv"))
        table(directory / "targets.tsv", frame)
        return frame
    if name == "performance":
        return performance.run(artifacts, directory, args)
    if name == "attention":
        extra = None if args.no_figures else output / "figures" / "additional" / name
        return analyses.attention(artifacts, directory, extra)
    if name == "anchors":
        return analyses.anchors(artifacts, directory)
    if name == "truncation":
        return analyses.truncated_scores(artifacts, directory, args)
    if name == "shap":
        if args.shap_figure_from_report:
            source = Path(__file__).resolve().parent / "reference"
            paths = [source / f"descriptor_heatmap_{suffix}.tsv" for suffix in ("shap_shares", "estate_validation")]
            for path in paths:
                table(directory / path.name, pd.read_csv(path, sep="\t"))
            return tuple(pd.read_csv(path, sep="\t") for path in paths)
        return shap_analysis.run(args.shap_inputs or artifacts.shap_inputs(), directory)
    if name == "contacts":
        return analyses.contacts(artifacts, directory)
    return analyses.cases(artifacts, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "run", "verify"))
    parser.add_argument("stages", nargs="*", choices=None, metavar="STAGE")
    parser.add_argument("--model-home", type=Path)
    parser.add_argument("--revision", default=PAPER_REVISION)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("paper_results"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--source", choices=("scores", "infer"), default="scores",
                        help="Use archived scores or also replay checkpoint inference")
    parser.add_argument("--shap-inputs", type=Path)
    parser.add_argument("--shap-figure-from-report", action="store_true",
                        help="Render Figure 3 from the reported values, without reanalysing SHAP")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    stages = args.stages or list(STAGES)
    if set(stages).difference(STAGES):
        parser.error(f"Stage names: {', '.join(STAGES)}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    artifacts = Artifacts.open(args.model_home, args.revision, args.offline)
    paper_stages = set(stages) - {"shap"}
    manifest = artifacts.manifest() if paper_stages else None
    if args.action == "download":
        if "shap" in stages:
            artifacts.shap_inputs()
        inputs = paper_stages.copy()
        if "anchors" in inputs:
            inputs.add("attention")
        if "attention" in inputs:
            inputs.add("panel")
        if "panel" in paper_stages:
            inputs.add("cases")
        if inputs & {"performance", "truncation"}:
            inputs |= {"panel", "checkpoints", "scores"}
            panel = pd.read_csv(artifacts.file("panel/targets.csv"))
            for family, target in panel[["familia", "uniprot"]].itertuples(index=False, name=None):
                for condition in performance.CONDITIONS:
                    artifacts.evaluation(family, target, condition)
        if "cases" in paper_stages:
            for name in analyses.CASE_TARGETS:
                analyses.case_inputs(artifacts, name)
        inputs.add("reference")
        if manifest is not None:
            for name, entry in manifest["files"].items():
                if paper_stages == {"contacts"} and not name.startswith(("contacts/", "reference/contacts_")):
                    continue
                if entry["stage"] == "checkpoints" and Path(name).name in {"gnn_ma.pt", "gnn_ma_run.json"}:
                    continue
                if entry["stage"] in inputs:
                    artifacts.file(name)
        print(f"Paper inputs verified under {artifacts.home}")
        return 0
    output = args.output.resolve()
    if args.action == "verify":
        print("Verified: " + ", ".join(verify(artifacts, output, stages)))
        return 0
    status = {}
    for stage in stages:
        if stage in status:
            continue
        try:
            data = run_stage(stage, artifacts, output, args)
            if not args.no_figures and stage not in {"truncation", "cases"}:
                figures(stage, artifacts, output, data)
            mode = "rendered_from_report" if stage == "shap" and args.shap_figure_from_report else "complete"
            status[stage] = {"status": mode}
        except (OSError, ValueError, AssertionError, ImportError) as exc:
            print(f"[{stage}] {exc}", file=sys.stderr, flush=True)
            status[stage] = {"status": "failed", "error": str(exc)}
    write_json(output / "run.json", {
        "stages": status, "source": args.source, "device": args.device,
        "artifact_manifest_revision": args.revision if manifest else None,
        "evaluation_revision": args.revision if manifest else None,
        "shap_artifact_revision": (SHAP_REVISION if "shap" in stages
                                   and not (args.shap_inputs or args.shap_figure_from_report) else None),
        "parameters": {"bootstrap_seed": performance.SEED, "batch_size": args.batch_size,
                       "attention_seed": 10, "anchor_seed": 10},
        "versions": {p: importlib.metadata.version(p) for p in
                     ("numpy", "pandas", "pyarrow", "rdkit", "scipy", "scikit-learn", "torch", "torch-geometric")},
    })
    return int(any(item["status"] == "failed" for item in status.values()))


if __name__ == "__main__":
    raise SystemExit(main())

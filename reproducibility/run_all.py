"""Run the frozen paper analyses and write a complete log of the results."""
import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import subprocess
import sys
from time import monotonic

import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)
REQUIRED_OUTPUTS = (
    "figures/Figure_1.pdf",
    "figures/additional/performance/Figure_1_all_25.pdf",
    "figures/additional/performance/Performance_global_summary.pdf",
    "figures/additional/attention/forest_attention_occlusion.pdf",
    "figures/additional/attention/scatter_attention_occlusion_global.pdf",
    "figures/additional/attention/rank1_vs_lower_attention_fragments.pdf",
    "figures/Figure_2_attention_occlusion_example_DRD2.pdf",
    "figures/Figure_3.pdf",
    *(f"figures/{stem}.{ext}" for stem in ("Figure_4", "supplement/Figure_S8", "supplement/Figure_S9")
      for ext in ("pdf", "svg", "png")),
    "figures/supplement/Table_S1.png",
    "figures/supplement/Figure_S_model_architectures.pdf",
    "figures/supplement/Table_S3.png",
    "figures/supplement/Figure_S4.pdf",
    "figures/supplement/Figure_S5.pdf",
    "figures/supplement/Supplementary_figure_anchor_recurrence.pdf",
    "figures/supplement/Table_S7.png",
    "contacts/mean_rank/ratio_by_target.tsv",
    "contacts/attention/ratio_by_target.tsv",
    "contacts/occlusion/ratio_by_target.tsv",
    "cases/case_metrics.tsv",
    "run.json",
    "verification.tsv",
)


def cli(action, options):
    start = monotonic()
    LOG.info("Starting %s", action)
    command = [sys.executable, "-u", str(ROOT / "run.py"), action, *options]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            LOG.info("%s", line.rstrip())
        code = process.wait()
    if code:
        LOG.error("%s exited with status %d after %.1f s", action, code, monotonic() - start)
    else:
        LOG.info("Completed %s in %.1f s", action, monotonic() - start)
    return code


def summarize(output):
    def load(name):
        return pd.read_csv(output / name, sep="\t")

    def show(title, frame):
        LOG.info("%s\n%s", title, frame.to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    show("LOPO performance by target panel (equal weight per Pfam family)",
         load("performance/absolute.tsv"))
    show("Paired GraphMatch-CA minus BSI differences",
         load("performance/performance_statistics.tsv")[
             ["scope", "condition", "metric", "estimate", "ci95_low", "ci95_high", "p_holm4"]])
    comparison = load("performance/gnn_ma_comparison.tsv").query("test == 'imbalanced'")
    gnn_ma = comparison.groupby(["pfam", "model"])[["ap", "ef2pct"]].mean()
    show("GNN-MA comparison, 1:100 (equal weight per Pfam family)",
         gnn_ma.groupby("model").mean().reset_index())
    show("Attention, occlusion and top-ranked correspondence",
         load("attention/global_summary.tsv")[
             ["analysis", "estimate", "ci95_low", "ci95_high", "p_holm", "n_molecular_pairs"]])
    show("Anchor recurrence", load("anchors/global.tsv")[
        ["n_anchors", "median_pairwise_jaccard", "median_cross_scaffold_jaccard",
         "robust_consensus_fraction"]])
    show("Truncation, 1:100",
         load("truncation/global_means.tsv").query("condition == 'imbalanced'")[
             ["variant", "pr_auc", "roc_auc", "ef_2pct"]])
    show("Physicochemical classifier AUROC",
         load("shap/auroc_by_family.tsv").pivot(index="family", columns="representation",
                                               values="auroc").reset_index())
    show("EState-VSA minus general physicochemical SHAP attribution",
         load("shap/descriptor_heatmap_estate_validation.tsv")[
             ["family", "representation", "median_gap_pp", "p_holm_reported"]])
    for ranking in ("mean_rank", "attention", "occlusion"):
        show(f"Structural contacts, HRF/LRF ({ranking})",
             load(f"contacts/{ranking}/ratio_by_target.tsv"))
    show("Double-crystal case study ranks",
         load("cases/case_metrics.tsv")[["target", "n_candidates", "graphmatch_rank_best",
                                        "graphmatch_rank_worst", "tanimoto_rank_best",
                                        "tanimoto_rank_worst", "chemberta_rank_best",
                                        "chemberta_rank_worst", "bsi_rank_best", "gnn_ma_rank_best",
                                        "gnn_ma_reversed_rank_best"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Default: paper_results/<UTC timestamp>")
    parser.add_argument("--model-home", type=Path, help="Override the shared artifact cache")
    parser.add_argument("--offline", action="store_true", help="Use and check the local cache")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output or Path("paper_results") / timestamp).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "run.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w")])
    LOG.info("Paper reproduction output: %s", output)
    options = ["--output", str(output)]
    if args.model_home:
        options += ["--model-home", str(args.model_home.expanduser().resolve())]

    download_options = [*options, "--offline"] if args.offline else options
    stages = (("download", download_options), ("run", [*options, "--offline"]),
              ("verify", [*options, "--offline"]))
    for action, action_options in stages:
        code = cli(action, action_options)
        if code:
            return code
    missing = [name for name in REQUIRED_OUTPUTS if not (output / name).is_file()
               or not (output / name).stat().st_size]
    if missing:
        LOG.error("Missing or empty paper outputs: %s", ", ".join(missing))
        return 1
    summarize(output)
    LOG.info("All eight stages verified. Figures, tables and log are under %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

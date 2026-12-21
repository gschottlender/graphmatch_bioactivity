"""LOPO scores, paired effects and family-block uncertainty."""
import itertools

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import average_precision_score
import torch

from artifacts import table
from graphmatch_bioactivity.checkpoint import load_checkpoint, resolve_device
from graphmatch_bioactivity.inference import predict_pairs
from graphmatch_bioactivity.metrics import enrichment_factor
from .bsi import HistoricalBSI
from .contact_statistics import holm

GRAPH = "graphmatch_residual_rank"
BSI = "historical_bsi"
GNN = "gnn_ma"
SEED = 20261113
BOOTSTRAPS = 19_999
CONDITIONS = ("balanced", "imbalanced")
METRICS = ("ef_2pct", "pr_auc")


def align_scores(test, scores):
    if test.pair_id.duplicated().any() or scores.pair_id.duplicated().any():
        raise ValueError("Duplicate pair IDs in the evaluation data or predictions")
    checked = scores.set_index("pair_id").reindex(test.pair_id)
    if len(test) != len(scores) or not np.array_equal(checked.label, test.label):
        raise ValueError("Predictions and frozen tests have different IDs or labels")
    if not np.isfinite(checked.score).all():
        raise ValueError("Non-finite evaluation scores")
    return checked.score.to_numpy()


def metrics(labels, score):
    return {"pr_auc": average_precision_score(labels, score),
            "ef_2pct": enrichment_factor(labels, score, .02)}


def frozen_frame(artifacts, family, target, condition):
    pairs = pd.read_parquet(artifacts.evaluation(family, target, condition))
    if not pairs.uniprot_id.eq(target).all():
        raise ValueError(f"Test target mismatch for {family}/{target}")
    ratio = {"balanced": 1, "imbalanced": 100}[condition]
    if pairs.empty or not pairs.label.isin([0, 1]).all() or len(pairs) != (ratio + 1) * pairs.label.sum():
        raise ValueError(f"Expected 1:{ratio} pairs for {family}/{target}")
    return pairs


def infer_bsi(checkpoint, test, device, batch_size=2048):
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = HistoricalBSI().to(device).eval()
    model.load_state_dict(payload["state_dict"])
    cols = ["canonical_smiles_1", "canonical_smiles_2"]
    smiles = pd.unique(test[cols].to_numpy().ravel())
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    features = torch.from_numpy(np.stack([
        generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(value)) for value in smiles
    ])).to(device=device, dtype=torch.float32)
    indexes = {value: idx for idx, value in enumerate(smiles)}
    pairs = torch.tensor(np.column_stack([test[col].map(indexes) for col in cols]), device=device)
    with torch.inference_mode():
        return np.concatenate([model(features[rows[:, 0]] + features[rows[:, 1]]).sigmoid().cpu().numpy()
                               for rows in pairs.split(batch_size)])


def score_fold(artifacts, family, target, test, model, args):
    checkpoint = artifacts.file(f"checkpoints/{family}/{target}/{model}.pt")
    device = resolve_device(args.device)
    if model == BSI:
        return infer_bsi(checkpoint, test, device)
    loaded = load_checkpoint(checkpoint, device)
    scored, _, _ = predict_pairs(test, [loaded], device=device, batch_size=args.batch_size)
    return align_scores(test, scored)


def summary(scores):
    grouped = scores.groupby(["familia", "condition", "model_name"])[list(METRICS)].mean()
    return grouped.groupby(["condition", "model_name"]).mean().reset_index()


def paired_statistics(scores):
    idx = ["familia", "uniprot", "condition"]
    subset = scores.loc[scores.model_name.isin((GRAPH, BSI))]
    wide = subset.pivot(index=idx, columns="model_name", values=list(METRICS))
    wide = wide.reindex(pd.MultiIndex.from_frame(subset[idx].drop_duplicates()))
    if wide.isna().any().any():
        raise ValueError("Missing paired model metrics")
    contrasts, target_rows, family_rows, absolutes = [], [], [], []
    for scope in ("24_noncollapsed", "25_all"):
        omit = scope == "24_noncollapsed"
        selection = wide.loc[wide.index.get_level_values("uniprot") != "P11511"] if omit else wide
        absolute = summary(subset.loc[subset.uniprot.ne("P11511")] if omit else subset)
        absolutes.append(absolute.assign(scope=scope))
        for condition in CONDITIONS:
            selected = selection.xs(condition, level="condition")
            for metric in METRICS:
                delta = (selected[metric][GRAPH] - selected[metric][BSI]).rename("delta")
                target_rows.append(delta.reset_index().assign(scope=scope, condition=condition, metric=metric, model=GRAPH))
                groups = {name: series.to_numpy()
                          for name, series in delta.groupby(level="familia", sort=True)}
                means = np.array([group.mean() for group in groups.values()])
                effect = means.mean()
                # The original draw order interleaves sampled families and within-family draws.
                rng = np.random.default_rng(SEED)
                boot = [np.mean([rng.choice(groups[fam], len(groups[fam]), replace=True).mean()
                                 for fam in rng.choice(list(groups), len(groups), replace=True)])
                        for _ in range(BOOTSTRAPS)]
                lo, hi = np.quantile(boot, [.025, .975])
                null = np.abs(np.array(list(itertools.product([-1, 1], repeat=len(groups)))) @ means / len(groups))
                contrasts.append(dict(model=GRAPH, scope=scope, condition=condition, metric=metric,
                                      estimate=effect, ci95_low=lo, ci95_high=hi,
                                      p_two_sided=np.mean(null >= abs(effect) - 1e-12),
                                      families=len(groups), proteins=len(delta), assignments=len(null)))
                for fam, group in groups.items():
                    family_rng = np.random.default_rng(SEED)
                    interval = np.quantile(family_rng.choice(group, (BOOTSTRAPS, len(group))).mean(1), [.025, .975])
                    family_rows.append(dict(scope=scope, condition=condition, metric=metric, familia=fam,
                                            estimate=group.mean(), ci95_low=interval[0], ci95_high=interval[1],
                                            proteins=len(group)))
    stats = pd.DataFrame(contrasts)
    stats["p_holm4"] = stats.groupby("scope").p_two_sided.transform(holm)
    return stats, pd.concat(target_rows), pd.DataFrame(family_rows), pd.concat(absolutes)


def run(artifacts, output, args):
    panel = pd.read_csv(artifacts.file("panel/targets.csv"))
    gnn_panel = pd.read_csv(artifacts.file("panel/gnn_ma.tsv"), sep="\t")
    gnn_targets = set(gnn_panel.uniprot)
    rows, comparison, audit = [], [], []
    for row in panel.itertuples(index=False):
        family, target = row.familia, row.uniprot
        for condition in CONDITIONS:
            test = frozen_frame(artifacts, family, target, condition)
            for model in (BSI, GRAPH, GNN) if target in gnn_targets else (BSI, GRAPH):
                original = pd.read_parquet(artifacts.file(f"scores/{family}/{target}/{model}/{condition}.parquet"))
                reference = align_scores(test, original)
                if args.source == "infer" and model != GNN:
                    inferred = score_fold(artifacts, family, target, test, model, args)
                    tolerance = 5e-3 if model == BSI else 5e-4
                    np.testing.assert_allclose(inferred, reference, atol=tolerance, rtol=0)
                    audit.append(dict(familia=family, uniprot=target, condition=condition, model_name=model,
                                      max_score_error=np.abs(inferred-reference).max(),
                                      **metrics(test.label, inferred)))
                    table(output / "inference" / family / target / model / f"{condition}.parquet",
                          test[["pair_id", "label"]].assign(score=inferred))
                # Match the score-file order of the original primary benchmark, including ties.
                result = metrics(original.label, original.score)
                if model != GNN:
                    rows.append(dict(familia=family, uniprot=target, condition=condition, model_name=model,
                                     all_seeds_collapsed=(model == GRAPH and target == "P11511"), **result))
                if target in gnn_targets:
                    result = metrics(test.label, reference)
                    comparison.append(dict(pfam=family, uniprot=target, test=condition, model=model,
                                           n_pairs=len(test), ap=result["pr_auc"], ef2pct=result["ef_2pct"]))
    scores = pd.DataFrame(rows)
    table(output / "by_target.tsv", scores)
    stats, deltas, families, absolute = paired_statistics(scores)
    for name, frame in (("performance_statistics", stats), ("performance_deltas_all", deltas),
                        ("family_estimates", families), ("absolute", absolute),
                        ("gnn_ma_comparison", pd.DataFrame(comparison))):
        table(output / f"{name}.tsv", frame)
    if audit:
        table(output / "inference_audit.tsv", pd.DataFrame(audit))
    return scores, stats, deltas, families, gnn_panel, pd.DataFrame(comparison)

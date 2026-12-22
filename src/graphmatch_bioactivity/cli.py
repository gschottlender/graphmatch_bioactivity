"""Command-line interface for training, prediction, evaluation and explanation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import __version__
from .config import PRESETS, TrainingConfig
from .evaluation_data import (download_evaluation_sets,
                              list_evaluation_sets)
from .fragment_ranking import explain_ranked_neighborhoods
from .inference import predict_pairs
from .interpretation import explain_pairs
from .percentiles import make_reference, resolve_reference
from .io import file_sha256, input_record, normalize_pairs, read_table, write_json, write_table
from .ligq.family import list_families, prepare_family_training
from .smi import predict_smi, prepare_smi_training
from .metrics import choose_mcc_threshold, evaluate_frame, raw_score_frame
from .models import (DEFAULT_ARCHIVE, DEFAULT_REPO_ID, download_bundle,
                     install_bundle, list_models, load_model_reference)
from .training import train_model


def _add_model_reference(parser):
    parser.add_argument("--model", required=True,
                        help="Checkpoint/directory or installed model identifier")
    parser.add_argument("--model-home", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", default="auto")


def _training_arguments(train):
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--preset", choices=sorted(PRESETS), default="graphmatch-residual-rank")
    train.add_argument("--sampling", choices=("protein-class-balanced", "class-balanced", "as-provided"),
                       default="protein-class-balanced")
    train.add_argument("--seed", type=int, default=10)
    train.add_argument("--device", default="auto")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--patience", type=int, default=5)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--ranking-weight", type=float, default=.25)
    train.add_argument("--ranking-margin", type=float, default=.20)
    train.add_argument("--gce-q", type=float, default=.7)
    train.add_argument("--early-metric", default="macro_pr_auc")
    train.add_argument("--amp", action="store_true")
    train.add_argument("--overwrite", action="store_true")


def _prediction_arguments(predict):
    _add_model_reference(predict)
    predict.add_argument("--input", required=True, type=Path)
    predict.add_argument("--output", required=True, type=Path)
    predict.add_argument("--batch-size", type=int, default=128)
    predict.add_argument("--num-workers", type=int, default=0)
    predict.add_argument("--threshold", type=float, help="Decision threshold on the original 0–1 scale")
    predict.add_argument("--scoring", choices=["raw", "percentile"], default="raw",
                         help="Report raw scores (default) or the fraction of negative controls scoring lower (0–1)")
    predict.add_argument("--reference", type=Path, help="Override the default percentile reference (.npz)")
    predict.add_argument("--amp", action="store_true")
    predict.add_argument("--skip-invalid", action="store_true")


def _ligq_arguments(parser):
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--repo-id", default="gschottlender/LigQ_2")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--offline", action="store_true")


def build_parser():
    parser = argparse.ArgumentParser(prog="graphmatch-bioactivity")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Train GraphMatch from labeled pair tables")
    train.add_argument("--train", required=True, type=Path)
    train.add_argument("--validation", required=True, type=Path)
    train.add_argument("--test", type=Path)
    _training_arguments(train)
    train.add_argument("--allow-protein-overlap", action="store_true")
    train.add_argument("--allow-ligand-overlap", action="store_true")

    smi_train = commands.add_parser("train-smi", help="Train from active and control SMILES lists")
    _training_arguments(smi_train)
    smi_train.add_argument("--positives", required=True, type=Path)
    smi_train.add_argument("--negatives", required=True, type=Path)
    cutoff = smi_train.add_mutually_exclusive_group()
    cutoff.add_argument("--max-tanimoto", type=float, default=.40)
    cutoff.add_argument("--no-tanimoto-filter", action="store_true")

    family_train = commands.add_parser("train-family", help="Train on a LigQ2 Pfam family")
    _training_arguments(family_train)
    _ligq_arguments(family_train)
    family_train.add_argument("--family", required=True)
    family_train.add_argument("--candidate-neighbors", type=int, default=4096)
    family_train.add_argument("--prepare-only", action="store_true",
                              help="Build and audit pair tables without fitting a model")

    families = commands.add_parser("families", help="Explore LigQ2 family coverage")
    family_list = families.add_subparsers(dest="families_command", required=True).add_parser("list")
    _ligq_arguments(family_list)
    family_list.add_argument("--all", action="store_true", help="Include families below the coverage guideline")
    family_list.add_argument("--output", type=Path)

    reference = commands.add_parser("build-reference", help="Score a custom set of negative pairs once")
    _add_model_reference(reference)
    reference.add_argument("--input", required=True, type=Path)
    reference.add_argument("--output", required=True, type=Path)
    reference.add_argument("--batch-size", type=int, default=128)

    predict = commands.add_parser("predict", help="Score new molecular pairs")
    _prediction_arguments(predict)
    smi_predict = commands.add_parser("predict-smi", help="Score every unordered pair in a SMILES list")
    _prediction_arguments(smi_predict)
    smi_predict.add_argument("--max-tanimoto", type=float)

    evaluate = commands.add_parser("evaluate", help="Calculate metrics from stored predictions")
    evaluate.add_argument("--predictions", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--threshold", type=float)
    evaluate.add_argument("--validation-predictions", type=Path)

    explain = commands.add_parser("explain", help="Export attention and occlusion fragments")
    _add_model_reference(explain)
    explain.add_argument("--input", required=True, type=Path)
    explain.add_argument("--output", required=True, type=Path)
    explain.add_argument("--fragment-radius", type=int, choices=(0, 1, 2, 3), default=2)
    explain.add_argument("--top-fragments", type=int, default=3,
                         help="Candidates per stratum, per ligand for ranked neighborhoods, or per pair for top attention")
    explain.add_argument("--selection-mode", choices=("stratified", "top"),
                         default="stratified",
                         help="Sample high/low attention controls or retain legacy top-only selection")
    explain.add_argument("--attention-low-quantile", type=float, default=.25)
    explain.add_argument("--attention-high-quantile", type=float, default=.75)
    explain.add_argument("--occlusion-low-quantile", type=float, default=.25)
    explain.add_argument("--occlusion-high-quantile", type=float, default=.75)
    explain.add_argument("--rank-by", choices=("attention", "occlusion", "combined"),
                         help="Rank correspondences by attention or neighborhoods per ligand")
    explain.add_argument("--skip-invalid", action="store_true")
    explain.add_argument("--save-full-attention", action="store_true")
    explain.add_argument("--draw", action="store_true")

    models = commands.add_parser("models", help="Manage pretrained model bundles")
    model_commands = models.add_subparsers(dest="models_command", required=True)
    download = model_commands.add_parser("download")
    download.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    download.add_argument("--filename", default=DEFAULT_ARCHIVE)
    download.add_argument("--revision", default="main")
    download.add_argument("--destination", type=Path)
    install = model_commands.add_parser("install")
    install.add_argument("--archive", required=True, type=Path)
    install.add_argument("--destination", type=Path)
    install.add_argument("--sha256")
    listing = model_commands.add_parser("list")
    listing.add_argument("--model-home", type=Path)

    datasets = commands.add_parser("datasets", help="Manage frozen LOPO evaluation sets")
    dataset_commands = datasets.add_subparsers(dest="datasets_command", required=True)
    data_download = dataset_commands.add_parser("download")
    data_download.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    data_download.add_argument("--revision", default="main")
    data_download.add_argument("--destination", type=Path)
    data_download.add_argument("--family")
    data_download.add_argument("--protein")
    data_download.add_argument("--variant", choices=("balanced", "imbalanced", "both"),
                               default="both")
    data_download.add_argument("--all", action="store_true", dest="all_sets")
    data_listing = dataset_commands.add_parser("list")
    data_listing.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    data_listing.add_argument("--revision", default="main")
    data_listing.add_argument("--data-home", type=Path)
    data_listing.add_argument("--offline", action="store_true")
    return parser


def _model(args):
    return load_model_reference(args.model, args.model_home, device=args.device, offline=args.offline)


def _run(argv=None):
    args = build_parser().parse_args(argv)
    if args.command in {"train", "train-smi", "train-family"}:
        config = TrainingConfig(preset=args.preset, seed=args.seed, device=args.device,
            epochs=args.epochs, patience=args.patience, learning_rate=args.learning_rate,
            weight_decay=args.weight_decay, batch_size=args.batch_size,
            num_workers=args.num_workers, amp=args.amp, early_metric=args.early_metric,
            sampling=args.sampling, gce_q=args.gce_q, ranking_weight=args.ranking_weight,
            ranking_margin=args.ranking_margin)
        if args.command == "train-family":
            train, validation = prepare_family_training(
                args.family, args.output / "dataset", data_dir=args.data_dir, seed=args.seed,
                repo_id=args.repo_id, revision=args.revision, offline=args.offline,
                candidate_neighbors=args.candidate_neighbors, overwrite=args.overwrite)
            if args.prepare_only:
                print(f"[OK] training_pairs={len(train)} validation_pairs={len(validation)}")
                return 0
        elif args.command == "train-smi":
            if (args.output / "run_manifest.json").exists() and not args.overwrite:
                raise FileExistsError(f"Training run already exists at {args.output}; use --overwrite")
            cutoff = None if args.no_tanimoto_filter else args.max_tanimoto
            train, validation = prepare_smi_training(
                args.positives, args.negatives, args.output / "dataset",
                seed=args.seed, max_tanimoto=cutoff)
        else:
            train, validation = read_table(args.train), read_table(args.validation)
        test = getattr(args, "test", None)
        metrics = train_model(train, validation, args.output, test=read_table(test) if test else None,
            config=config, allow_protein_overlap=(args.command == "train-smi" or
                getattr(args, "allow_protein_overlap", False)),
            allow_ligand_overlap=getattr(args, "allow_ligand_overlap", False), overwrite=args.overwrite)
        print(f"[OK] checkpoint={args.output / 'checkpoint.pt'} best_epoch={metrics['best_epoch']}")
        return 0
    if args.command == "families":
        table = list_families(args.data_dir, repo_id=args.repo_id,
                              revision=args.revision, offline=args.offline)
        if not args.all:
            table = table.loc[table.data_rich]
        if args.output:
            write_table(table, args.output)
        print(table.to_string(index=False))
        return 0
    if args.command == "build-reference":
        frame = read_table(args.input)
        if "label" in frame:
            labels = pd.to_numeric(frame.pop("label"), errors="raise")
            if not labels.isin([0, 1]).all():
                raise ValueError("Reference labels must be 0 or 1")
            frame = frame.loc[labels.eq(0)]
        if frame.empty:
            raise ValueError("No negative reference pairs")
        loaded, _ = _model(args)
        controls, _, _ = predict_pairs(frame, loaded, device=args.device, batch_size=args.batch_size)
        reference = make_reference(controls.score, [m.checkpoint_sha256 for m in loaded],
                                   "custom", input_sha256=file_sha256(args.input))
        reference.save(args.output)
        print(f"[OK] reference={args.output} negatives={len(controls)}")
        return 0
    if args.command in {"predict", "predict-smi"}:
        if args.reference and args.scoring != "percentile":
            raise ValueError("--reference requires --scoring percentile")
        loaded, ensemble = _model(args)
        reference = None
        if args.scoring == "percentile":
            reference = resolve_reference(loaded, args.reference, identifier=args.model,
                                          model_home=args.model_home, offline=args.offline)
        options = dict(device=args.device, batch_size=args.batch_size,
                       num_workers=args.num_workers, amp=args.amp,
                       threshold=args.threshold, skip_invalid=args.skip_invalid,
                       scoring=args.scoring, reference=reference)
        if args.command == "predict-smi":
            count = predict_smi(args.input, args.output, loaded, max_tanimoto=args.max_tanimoto, **options)
            print(f"[OK] predictions={count}")
        else:
            predictions, invalid, threshold = predict_pairs(read_table(args.input), loaded, **options)
            write_table(predictions, args.output)
            if not invalid.empty:
                write_table(invalid, args.output.parent / "invalid_rows.tsv")
            print(f"[OK] predictions={len(predictions)} invalid={len(invalid)} threshold={threshold}")
        metadata = dict(ensemble or {"model": args.model, "checkpoints": [
            input_record(item.checkpoint_path) for item in loaded]})
        metadata["input"] = input_record(args.input)
        metadata["scoring"] = args.scoring
        if reference is not None:
            metadata["reference"] = reference.metadata
            metadata["score_scale"] = "fraction_of_negatives_below"
            metadata["threshold_scale"] = "raw"
            if args.reference:
                metadata["reference_file"] = input_record(args.reference)
        metadata["max_tanimoto"] = getattr(args, "max_tanimoto", None)
        write_json(metadata, args.output.with_name(args.output.name + ".run.json"))
        return 0
    if args.command == "evaluate":
        predictions = normalize_pairs(read_table(args.predictions), labeled=True)
        if "score" not in predictions:
            raise ValueError("Predictions table lacks score")
        if "reference_percentile" in predictions:
            print("[INFO] Evaluating raw_score on the original 0–1 scale")
        threshold = args.threshold
        if threshold is None and args.validation_predictions:
            validation = normalize_pairs(read_table(args.validation_predictions), labeled=True)
            threshold, _ = choose_mcc_threshold(validation.label, raw_score_frame(validation).score)
        if threshold is None and "decision_threshold" in predictions and predictions.decision_threshold.nunique() == 1:
            threshold = float(predictions.decision_threshold.iloc[0])
        if threshold is None:
            raise ValueError("Provide --threshold or --validation-predictions")
        metrics, proteins = evaluate_frame(predictions, threshold)
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(metrics, args.output / "metrics.json")
        write_table(proteins, args.output / "metrics_by_protein.tsv")
        print(f"[OK] PR-AUC={metrics['pr_auc']:.4f} EF2%={metrics['ef_2pct']:.4f}")
        return 0
    if args.command == "explain":
        loaded, ensemble = _model(args)
        frame = read_table(args.input)
        if args.rank_by in {"occlusion", "combined"}:
            explain_ranked_neighborhoods(frame, loaded, args.output, device=args.device,
                radius=args.fragment_radius, limit=args.top_fragments, rank_by=args.rank_by,
                skip_invalid=args.skip_invalid, save_full_attention=args.save_full_attention,
                draw=args.draw)
        else:
            explain_pairs(frame, loaded, args.output, device=args.device,
                radius=args.fragment_radius, top_fragments=args.top_fragments,
                skip_invalid=args.skip_invalid, save_full_attention=args.save_full_attention,
                draw=args.draw, selection_mode="top" if args.rank_by else args.selection_mode,
                attention_low_quantile=args.attention_low_quantile,
                attention_high_quantile=args.attention_high_quantile,
                occlusion_low_quantile=args.occlusion_low_quantile,
                occlusion_high_quantile=args.occlusion_high_quantile)
        if ensemble:
            write_json(ensemble, args.output / "ensemble.json")
        print(f"[OK] explanations={args.output}")
        return 0
    if args.command == "models":
        if args.models_command == "download":
            print(download_bundle(args.repo_id, args.filename, args.revision, args.destination))
            return 0
        if args.models_command == "install":
            print(install_bundle(args.archive, args.destination, args.sha256))
            return 0
        records = list_models(args.model_home)
        print(json.dumps(records, indent=2)); return 0
    if args.datasets_command == "download":
        manifest, installed = download_evaluation_sets(
            family=args.family, protein=args.protein, variant=args.variant,
            all_sets=args.all_sets, repo_id=args.repo_id, revision=args.revision,
            destination=args.destination)
        print(json.dumps({"manifest": str(manifest),
                          "installed": [str(path) for path in installed]}, indent=2))
        return 0
    records = list_evaluation_sets(
        args.data_home, repo_id=args.repo_id, revision=args.revision, offline=args.offline)
    print(json.dumps(records, indent=2)); return 0


def main(argv=None):
    try:
        return _run(argv)
    except (ValueError, OSError, RuntimeError) as exc:
        import sys

        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check GraphMatch imports, graph execution and optional pretrained scoring."""
import argparse
import importlib
from pathlib import Path
import platform
from tempfile import TemporaryDirectory


def check_graph(device):
    import torch
    from torch_geometric.data import Batch
    from graphmatch_bioactivity.checkpoint import build_model
    from graphmatch_bioactivity.chemistry import smiles_to_graph
    from graphmatch_bioactivity.config import ModelConfig

    model = build_model(ModelConfig()).to(device).eval()
    graphs = [Batch.from_data_list([smiles_to_graph(s)]).to(device) for s in ("CCO", "c1ccccc1")]
    with torch.inference_mode():
        score = model(*graphs)
    if score.numel() != 1 or not torch.isfinite(score).all():
        raise RuntimeError("Invalid GraphMatch forward pass")
    print(f"GraphMatch forward pass passed on {score.device}")


def check_pretrained(device):
    import pandas as pd
    from graphmatch_bioactivity.models import load_model_reference
    from graphmatch_bioactivity.smi import predict_smi

    identifier = "PF00069/ensemble/graphmatch-residual-rank"
    models, _ = load_model_reference(identifier, device=device)
    source = Path(__file__).resolve().parents[1] / "examples" / "compounds.smi"
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "scores.parquet"
        predict_smi(source, output, models, device=device)
        scores = pd.read_parquet(output)
        if len(scores) != 6 or not scores.pair_id.is_unique or not scores.score.between(0, 1).all():
            raise RuntimeError("Expected six distinct example pairs with scores in [0, 1]")
        print(f"{identifier}: {len(models)} models, {len(scores)} pairs scored on {device}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--require-cuda", dest="device", action="store_const", const="cuda")
    group.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args(argv)
    print(f"python={platform.python_version()}")
    modules = ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "rdkit", "torch", "torch_geometric"]
    if args.paper:
        modules.extend(["matplotlib", "PIL", "cairosvg", "huggingface_hub"])
    failed = False
    for name in modules:
        try:
            module = importlib.import_module(name)
            print(f"{name}={getattr(module, '__version__', 'available')}")
        except Exception as exc:
            failed = True
            print(f"{name}=ERROR:{type(exc).__name__}:{exc}")
    if failed:
        return 1
    import torch
    print(f"torch_cuda_build={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device={torch.cuda.get_device_name(0)}")
    elif args.device == "cuda":
        print("CUDA is unavailable. Check the NVIDIA driver and GPU visibility with nvidia-smi.")
        return 1
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    check_graph(device)
    if args.check_model:
        check_pretrained(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Report whether the minimal GraphMatch runtime is usable."""
from __future__ import annotations

import argparse
import importlib
import platform


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args(argv)
    print(f"python={platform.python_version()}")
    failed = False
    for name in ("numpy", "pandas", "pyarrow", "scipy", "sklearn", "rdkit", "torch", "torch_geometric"):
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
    return int(args.require_cuda and not torch.cuda.is_available())


if __name__ == "__main__":
    raise SystemExit(main())


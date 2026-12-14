#!/usr/bin/env bash
# Shared Linux installer for the CPU and CUDA entry points.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:?Specify cpu or cuda}
shift
case "$device" in
    cpu) build=cpu; name=graphmatch_bioactivity_cpu ;;
    cuda) build=cu124; name=graphmatch_bioactivity_gpu ;;
    *) echo "Expected cpu or cuda." >&2; exit 2 ;;
esac
paper=false
check_model=false
while (( $# )); do
    case "$1" in
        -n|--name)
            if (( $# < 2 )); then
                echo "Missing Conda environment name after $1." >&2
                exit 2
            fi
            name=$2
            shift ;;
        --paper) paper=true ;;
        --check-model) check_model=true ;;
        -h|--help)
            echo "Usage: bash install_$device.sh [--name NAME] [--paper] [--check-model]"
            echo "  --name, -n     Conda environment name (default: $name)."
            echo "  --paper        Include the paper reproduction dependencies."
            echo "  --check-model  Download or reuse the pretrained bundle and score example pairs."
            exit 0 ;;
        *) echo "Unknown option: $1. Run bash install_$device.sh --help." >&2; exit 2 ;;
    esac
    shift
done
if [[ ! "$name" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ || "$name" == base || "$name" == root ]]; then
    echo "Use a non-reserved Conda environment name, not a path or option." >&2
    exit 2
fi
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "These installers target Linux x86-64. See README.md for manual installation." >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
conda_exe=${CONDA_EXE:-conda}
if ! command -v "$conda_exe" >/dev/null; then
    echo "Conda is required. Install Miniconda or Miniforge and reopen your shell." >&2
    exit 1
fi
base=$("$conda_exe" info --base)
# Check all configured environment directories before allowing a noninteractive create.
prefix=$("$conda_exe" info --json | "$base/bin/python" -c '
import json, os, sys
for directory in json.load(sys.stdin)["envs_dirs"]:
    path = os.path.join(directory, sys.argv[1])
    if os.path.lexists(path):
        print(path)
        break
' "$name")
marker=".graphmatch-$build"
if [[ -z "$prefix" ]]; then
    "$conda_exe" create -y --name "$name" --no-default-packages --override-channels -c conda-forge python=3.11 pip
    prefix=$("$conda_exe" run -n "$name" printenv CONDA_PREFIX)
    touch "$prefix/$marker"
elif [[ ! -f "$prefix/$marker" || ! -d "$prefix/conda-meta" ]]; then
    echo "Environment '$name' already exists and was not created by this installer. Choose another name with --name." >&2
    exit 1
fi
python="$prefix/bin/python"
echo "Conda environment: $name ($prefix)"
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,11) else "Python 3.11 is required")'
"$python" -m pip install "torch==2.6.0+$build" --index-url "https://download.pytorch.org/whl/$build"
deps=(-e '.[models,viz]')
if $paper; then
    deps+=(-r reproducibility/requirements.txt)
fi
"$python" -m pip install "${deps[@]}"
"$python" -m pip check
"$prefix/bin/graphmatch-bioactivity" --help >/dev/null
checks=(--device "$device")
if $paper; then checks+=(--paper); fi
if $check_model; then checks+=(--check-model); fi
"$python" scripts/check_environment.py "${checks[@]}"
echo "GraphMatch is ready. Activate it in your shell with:"
echo "  conda activate $name"

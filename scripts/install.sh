#!/usr/bin/env bash
# Shared Linux installer for the CPU and CUDA entry points.
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:?Specify cpu or cuda}
shift
case "$device" in
    cpu) build=cpu ;;
    cuda) build=cu124 ;;
    *) echo "Expected cpu or cuda." >&2; exit 2 ;;
esac
paper=false
check_model=false
for arg in "$@"; do
    case "$arg" in
        --paper) paper=true ;;
        --check-model) check_model=true ;;
        -h|--help)
            echo "Usage: bash install_$device.sh [--paper] [--check-model]"
            echo "  --paper        Include the paper reproduction dependencies."
            echo "  --check-model  Download or reuse the pretrained bundle and score example pairs."
            echo "Set GRAPHMATCH_PYTHON to a Python 3.11 executable to select the interpreter."
            exit 0 ;;
        *) echo "Unknown option: $arg. Run bash install_$device.sh --help." >&2; exit 2 ;;
    esac
done
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "These installers target Linux x86-64. See README.md for manual installation." >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
prefix="$PWD/.venv/$device"
python="$prefix/bin/python"
marker="$prefix/.graphmatch-$build"
if [[ ! -f "$marker" ]]; then
    if [[ -e "$prefix" ]]; then
        echo "Refusing to overwrite $prefix. Move it aside before retrying." >&2
        exit 1
    fi
    interpreter=${GRAPHMATCH_PYTHON:-python3.11}
    conda_exe=${CONDA_EXE:-conda}
    if command -v "$interpreter" >/dev/null; then
        "$interpreter" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3,11) else "Python 3.11 is required")'
        "$interpreter" -m venv "$prefix"
    elif [[ -z ${GRAPHMATCH_PYTHON:-} ]] && command -v "$conda_exe" >/dev/null; then
        "$conda_exe" create -y --prefix "$prefix" --no-default-packages --override-channels -c conda-forge python=3.11 pip
    else
        echo "Install Python 3.11 with venv or Conda, or set GRAPHMATCH_PYTHON to a Python 3.11 executable." >&2
        exit 1
    fi
    touch "$marker"
fi
if [[ -d "$prefix/conda-meta" ]]; then
    printf -v activate 'conda activate %q' "$prefix"
else
    printf -v activate 'source %q' "$prefix/bin/activate"
fi
echo "Environment: $prefix"
"$python" -m pip install --upgrade pip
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
echo "  $activate"

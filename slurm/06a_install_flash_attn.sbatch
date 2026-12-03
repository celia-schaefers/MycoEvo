#!/bin/bash
#SBATCH --job-name=flash-attn-build
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/06a_install_flash_attn_%j.out
#SBATCH --error=logs/06a_install_flash_attn_%j.err
#
# Build flash-attn with CUDA support in the mycoevo-dl conda env.
# Needs a GPU node for CUDA compilation.
#
#   module load slurm/<gpu-cluster>     # needs GPU for CUDA compilation
#   sbatch slurm/06a_install_flash_attn.sbatch
#
# After this completes, the evo2 package should import correctly
# and 06b_finetune_evo2.sbatch can run.

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi')"
echo "=== python:  $(python --version)"
echo "=== torch:   $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')"
echo "=== started: $(date)"
echo

# Avoid cross-device link errors: pip cache and TMPDIR must be on same filesystem
export TMPDIR="/tmp/flash_attn_build_$$"
mkdir -p "$TMPDIR"

# flash-attn needs ninja for fast compilation
pip install ninja 2>&1 | tail -3
echo

# Install flash-attn — downloads a prebuilt wheel matching our torch+CUDA
echo "Building flash-attn (this takes a while if compiling from source)..."
MAX_JOBS=8 pip install flash-attn --no-build-isolation --no-cache-dir 2>&1 | tail -20

rm -rf "$TMPDIR"
echo

# Verify evo2 now imports
echo "Testing evo2 import..."
python -c "
import flash_attn
print(f'flash_attn version: {flash_attn.__version__}')

from evo2 import Evo2
print('evo2 import: OK')
print('Available models: evo2_7b_base, evo2_7b, evo2_1b_base')
" 2>&1

echo
echo "=== finished: $(date)"
echo
if python -c "from evo2 import Evo2" 2>/dev/null; then
    echo "SUCCESS: evo2 is ready. Submit slurm/06b_finetune_evo2.sbatch next."
else
    echo "FAILED: evo2 still cannot import. Check error log."
fi

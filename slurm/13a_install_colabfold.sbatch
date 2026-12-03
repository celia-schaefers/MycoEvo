#!/bin/bash
#SBATCH --job-name=mycoevo-install-cf
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/13a_install_colabfold_%j.out
#SBATCH --error=logs/13a_install_colabfold_%j.err
#
# Install ColabFold into the mycoevo-dl conda environment.
# Needs GPU node so JAX can detect CUDA and install correct wheel.
#
#   module load slurm/<gpu-cluster>     # needs GPU for JAX CUDA detection
#   cd <repo root>
#   sbatch slurm/13a_install_colabfold.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=== started: $(date)"
echo

# ColabFold depends on JAX with CUDA support
echo "Installing JAX with CUDA..."
pip install -U "jax[cuda12]" 2>&1 | tail -5
echo

echo "Installing ColabFold..."
pip install -U colabfold[alphafold] 2>&1 | tail -10
echo

# Download AlphaFold2 model weights (~3.5 GB, cached in ~/.cache)
echo "Downloading AlphaFold2 weights..."
python -c "
from colabfold.download import download_alphafold_params
download_alphafold_params('alphafold2_ptm', Path='.')
print('AF2 weights downloaded.')
" 2>&1 || echo "Weight download via API — will happen on first run"
echo

# Verify install
echo "Verifying installation..."
python -c "
import jax
print(f'JAX version: {jax.__version__}')
print(f'JAX devices: {jax.devices()}')
from colabfold.batch import run as cf_run
print('ColabFold import: OK')
" 2>&1

echo
echo "=== finished: $(date)"

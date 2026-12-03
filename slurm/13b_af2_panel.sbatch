#!/bin/bash
#SBATCH --job-name=mycoevo-af2
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/13b_af2_panel_%j.out
#SBATCH --error=logs/13b_af2_panel_%j.err
#
# AlphaFold2 structure prediction for the final synthesis panel via ColabFold.
# MSA is fetched once for WT and reused for all variants.
#
# Expects ~10-30 min per 797-aa variant on A40 (24 candidates ≈ 4-12h).
#
# Prerequisites:
#   - slurm/13a_install_colabfold.sbatch completed
#   - slurm/12_select_panel.sbatch completed (or provide --candidates)
#
#   module load slurm/<gpu-cluster>     # needs >=48 GB VRAM (e.g. gulf A40)
#   cd <repo root>
#   sbatch slurm/13b_af2_panel.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# ColabFold/JAX GPU memory preallocation
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=== started: $(date)"
echo

# Default to the diversity-selected panel; fall back to tier 2 candidates
CANDIDATES="results/select/panel/panel_aa.fasta"
if [ ! -f "$CANDIDATES" ]; then
    echo "Panel not found at $CANDIDATES"
    echo "Falling back to control arm AA sequences for validation"
    # Translate controls for a test run
    CANDIDATES="data/reference/controls/controls_aa.fasta"
fi

if [ ! -f "$CANDIDATES" ]; then
    echo "ERROR: no candidates found"
    exit 1
fi

WT_FASTA="data/reference/BPs_gp22.faa"
OUTDIR="results/score/af2_panel"

N=$(grep -c '^>' "$CANDIDATES")
echo "Candidates: $N from $CANDIDATES"
echo "WT: $WT_FASTA"
echo

python -I scripts/score/colabfold_score.py \
    --candidates "$CANDIDATES" \
    --wt-fasta "$WT_FASTA" \
    --outdir "$OUTDIR" \
    --model-type alphafold2_ptm \
    --num-recycles 3

echo
echo "=== finished: $(date)"

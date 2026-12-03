#!/bin/bash
#SBATCH --job-name=mycoevo-af2-test
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/13c_af2_controls_%j.out
#SBATCH --error=logs/13c_af2_controls_%j.err
#
# Baseline AF2 test: predict structures for a small control subset
# (WT + known mutants + 5 random) to validate the ColabFold pipeline
# and check whether pLDDT/pTM discriminates functional vs random.
#
# 12 sequences × ~10-30 min each = 2-6 hours.
#
#   module load slurm/<gpu-cluster>     # needs >=48 GB VRAM (e.g. gulf A40)
#   cd <repo root>
#   sbatch slurm/13c_af2_controls_test.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=== started: $(date)"
echo

CANDIDATES="data/reference/controls/controls_aa_subset.fasta"
WT_FASTA="data/reference/BPs_gp22.faa"
OUTDIR="results/score/af2_controls_test"

N=$(grep -c '^>' "$CANDIDATES")
echo "Test set: $N sequences"
echo

python -I scripts/score/colabfold_score.py \
    --candidates "$CANDIDATES" \
    --wt-fasta "$WT_FASTA" \
    --outdir "$OUTDIR" \
    --model-type alphafold2_ptm \
    --num-recycles 3

echo
echo "=== Results ==="
cat "$OUTDIR/af2_scores.tsv"
echo
echo "=== finished: $(date)"

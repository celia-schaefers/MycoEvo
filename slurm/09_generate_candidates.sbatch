#!/bin/bash
#SBATCH --job-name=mycoevo-generate
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/09_generate_%j.out
#SBATCH --error=logs/09_generate_%j.err
#
# Generate gp22 variant candidates using fine-tuned Evo 2 7B.
# Three mutation-rate regimes × 3 temperatures × 200 = 1800 candidates.
# Profile mode: ~2-6s per batch of 200. Total ~1-2 min of generation,
# but model loading takes ~10-15 min (loaded once, reused across batches).
#
#   module load slurm/<gpu-cluster>     # needs >=48 GB VRAM (e.g. gulf A40)
#   cd <repo root>
#   sbatch slurm/09_generate_candidates.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=== started: $(date)"
echo

# Use stage 2 adapter if available, fall back to stage 1
ADAPTER="results/finetune/evo2_stage2/final_adapter"
if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    ADAPTER="results/finetune/evo2_stage1/final_adapter"
    echo "Stage 2 adapter not found, using stage 1: $ADAPTER"
fi

if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    echo "ERROR: no adapter found"
    exit 1
fi

OUTDIR="results/generate/evo2"
mkdir -p "$OUTDIR"

# Single invocation: model loads once, sweeps all rate × temperature combos.
# 3 rates × 3 temps × 200 = 1800 candidates.
#   rate=0.01 → ~5 aa changes (near known functionals)
#   rate=0.03 → ~14 aa changes (moderate)
#   rate=0.05 → ~51 aa changes (exploratory)
python -I scripts/generate/generate_variants.py \
    --genome data/reference/BPs.fasta \
    --config config/project.yaml \
    --model evo2-7b-native \
    --adapter "$ADAPTER" \
    --n-candidates 200 \
    --mode profile \
    --temperature 0.8 1.0 1.2 \
    --mutation-rate 0.01 0.03 0.05 \
    --outdir "$OUTDIR" \
    --seed 42

N=$(grep -c '^>' "${OUTDIR}/all_candidates.fasta")
echo "Total merged candidates: $N"

echo
echo "=== finished: $(date)"

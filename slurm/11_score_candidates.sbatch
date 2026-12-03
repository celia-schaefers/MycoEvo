#!/bin/bash
#SBATCH --job-name=mycoevo-score-cands
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/11_score_candidates_%j.out
#SBATCH --error=logs/11_score_candidates_%j.err
#
# Score tier-2-passing candidates: log-likelihood with generic and fine-tuned
# Evo 2, then composite scoring ranked by delta LL.
# (Tier 4 structure dropped — AF2/ESMFold showed no discrimination for 797 aa gp22.)
#
#   module load slurm/<gpu-cluster>     # needs >=48 GB VRAM (e.g. gulf A40)
#   cd <repo root>
#   sbatch slurm/11_score_candidates.sbatch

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

CANDIDATES="results/filter/tier2_candidates/tier2_pass.fasta"
if [ ! -f "$CANDIDATES" ]; then
    echo "ERROR: tier 2 candidates not found at $CANDIDATES"
    echo "Run 10_filter_candidates.sbatch first."
    exit 1
fi

N_IN=$(grep -c '^>' "$CANDIDATES")
echo "Input candidates: $N_IN"
echo

# Use stage 2 adapter if available, fall back to stage 1
ADAPTER="results/finetune/evo2_stage2/final_adapter"
if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    ADAPTER="results/finetune/evo2_stage1/final_adapter"
    echo "Stage 2 adapter not found, using stage 1: $ADAPTER"
fi

# ── Tier 3: Log-likelihood scoring ──────────────────────────────────────
echo "################ tier 3a — log-likelihood (generic) ################"

LL_GEN_DIR="results/score/loglikelihood_candidates_generic"
mkdir -p "$LL_GEN_DIR"

python -I scripts/score/loglikelihood.py \
    --candidates "$CANDIDATES" \
    --model evo2-7b-native \
    --config config/project.yaml \
    --outdir "$LL_GEN_DIR" \
    --device cuda \
    --precision bf16
echo

echo "################ tier 3b — log-likelihood (fine-tuned) ################"

LL_FT_DIR="results/score/loglikelihood_candidates_finetuned"
mkdir -p "$LL_FT_DIR"

python -I scripts/score/loglikelihood.py \
    --candidates "$CANDIDATES" \
    --model evo2-7b-native \
    --adapter "$ADAPTER" \
    --config config/project.yaml \
    --outdir "$LL_FT_DIR" \
    --device cuda \
    --precision bf16
echo

# ── Composite scoring (delta LL as primary ranker) ─────────────────────
echo "################ composite scoring ################"

COMP_DIR="results/score/composite_candidates"
mkdir -p "$COMP_DIR"

python -I scripts/score/composite_score.py \
    --tier3 "$LL_FT_DIR/loglikelihood_scores.tsv" \
    --tier3-generic "$LL_GEN_DIR/loglikelihood_scores.tsv" \
    --config config/project.yaml \
    --outdir "$COMP_DIR"
echo

echo "=== finished: $(date)"
echo
echo "NEXT: sbatch slurm/12_select_panel.sbatch"

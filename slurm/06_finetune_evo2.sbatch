#!/bin/bash
#SBATCH --job-name=mycoevo-evo2
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/06_finetune_evo2_%j.out
#SBATCH --error=logs/06_finetune_evo2_%j.err
#
# Two-stage LoRA fine-tuning of Evo 2 (1B) on mycobacteriophage genomes.
#
# Target: gulf A40 nodes (48 GB VRAM, Ampere sm_86, bf16).
#
#   module load slurm/gulf
#   sbatch slurm/06_finetune_evo2.sbatch
#
# Evo 2 1B context = 8192 bp, so genomes are chunked into ~7k windows.
# Much faster per-step than HyenaDNA (8k vs 450k tokens) but more steps.
#
# Prerequisites:
#   - slurm/02_corpus_prep.sbatch completed (derep files exist)
#   - mycoevo-dl env built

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
echo "=== CUDA:    $(python -c 'import torch; print(torch.cuda.get_device_name(), torch.version.cuda)' 2>/dev/null || echo 'N/A')"
echo "=== started: $(date)"
echo

# ── Install evo2 if needed ───────────────────────────────────────────────
if ! python -c "import evo2" 2>/dev/null; then
    echo "Installing evo2 package..."
    pip install --no-build-isolation evo2 2>&1 | tail -5
    echo "evo2 installed."
    echo
fi

# Verify import
python -c "
import evo2
print(f'evo2 version: {getattr(evo2, \"__version__\", \"unknown\")}')
" || {
    echo "WARNING: evo2 package import failed."
    echo "Falling back to transformers trust_remote_code loading."
    echo "This should still work for fine-tuning."
}
echo

STAGE1_DIR="results/finetune/evo2_stage1"
STAGE2_DIR="results/finetune/evo2_stage2"

# ── Stage 1: Full mycobacteriophage corpus ────────────────────────────────
echo "################ STAGE 1 — full corpus ################"

if [ -f "${STAGE1_DIR}/final_adapter/adapter_config.json" ]; then
    echo "Stage 1 adapter already exists at ${STAGE1_DIR}/final_adapter"
    echo "Skipping stage 1. Delete the directory to re-run."
else
    python -I scripts/finetune/evo2_lora.py \
        --stage 1 \
        --derep-fasta data/interim/myco.derep.fasta \
        --derep-tsv data/interim/myco.derep.tsv \
        --output-dir "$STAGE1_DIR" \
        --epochs 3 \
        --batch-size 4 \
        --grad-accum 4 \
        --lr 2e-4 \
        --lora-rank 16 \
        --lora-alpha 32
fi
echo

# ── Stage 2: Cluster G narrowing ─────────────────────────────────────────
echo "################ STAGE 2 — cluster G ################"

if [ ! -f "${STAGE1_DIR}/final_adapter/adapter_config.json" ]; then
    echo "ERROR: stage 1 adapter not found — stage 1 may have failed"
    exit 1
fi

python -I scripts/finetune/evo2_lora.py \
    --stage 2 \
    --derep-fasta data/interim/clusterG.derep.fasta \
    --derep-tsv data/interim/clusterG.derep.tsv \
    --stage1-adapter "${STAGE1_DIR}/final_adapter" \
    --output-dir "$STAGE2_DIR" \
    --epochs 5 \
    --batch-size 4 \
    --grad-accum 2 \
    --lr 5e-5 \
    --lora-rank 16 \
    --lora-alpha 32
echo

echo "=== finished: $(date)"
echo
echo "NEXT STEPS:"
echo "  1. Check training_stats.json in both stage dirs for loss curves"
echo "  2. Re-score the control arm with the fine-tuned model:"
echo "     python -I scripts/score/loglikelihood.py \\"
echo "       --candidates data/reference/controls/controls.fasta \\"
echo "       --model evo2-1b --adapter ${STAGE2_DIR}/final_adapter"
echo "  3. Compare separation: generic Evo 2 vs fine-tuned vs HyenaDNA"

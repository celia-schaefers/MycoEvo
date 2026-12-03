#!/bin/bash
#SBATCH --job-name=mycoevo-evo2
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00
#SBATCH --output=logs/06b_finetune_evo2_%j.out
#SBATCH --error=logs/06b_finetune_evo2_%j.err
#
# Two-stage LoRA fine-tuning of Evo 2 7B base on mycobacteriophage genomes.
#
# Target: gulf A40 nodes (48 GB VRAM, Ampere sm_86, bf16).
# The 7B model runs in bf16 without FP8/Transformer Engine.
#
#   module load slurm/<gpu-cluster>     # needs >=48 GB VRAM (e.g. gulf A40)
#   sbatch slurm/06b_finetune_evo2.sbatch
#
# Evo 2 7B base context = 4096 bp (halved from 8192 to fit A40 VRAM).
# Uses evo2 package native loading (StripedHyena arch, not HF format).
#
# Prerequisites:
#   - slurm/06a_install_flash_attn.sbatch completed (flash-attn built)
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

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi')"
echo "=== CUDA:    $(python -c 'import torch; print(torch.cuda.get_device_name(), torch.version.cuda)' 2>/dev/null || echo 'N/A')"
echo "=== started: $(date)"
echo

# Verify evo2 imports before training
python -c "
from evo2 import Evo2
print('evo2 import: OK')
" || {
    echo "ERROR: evo2 cannot import. Run slurm/06a_install_flash_attn.sbatch first."
    exit 1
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
        --model-name evo2_7b_base \
        --derep-fasta data/interim/myco.derep.fasta \
        --derep-tsv data/interim/myco.derep.tsv \
        --output-dir "$STAGE1_DIR" \
        --epochs 3 \
        --batch-size 1 \
        --grad-accum 8 \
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
    --model-name evo2_7b_base \
    --derep-fasta data/interim/clusterG.derep.fasta \
    --derep-tsv data/interim/clusterG.derep.tsv \
    --stage1-adapter "${STAGE1_DIR}/final_adapter" \
    --output-dir "$STAGE2_DIR" \
    --epochs 5 \
    --batch-size 1 \
    --grad-accum 4 \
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
echo "       --model evo2-7b --adapter ${STAGE2_DIR}/final_adapter"
echo "  3. Compare separation: generic Evo 2 vs fine-tuned vs HyenaDNA"

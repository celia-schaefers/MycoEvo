#!/bin/bash
#SBATCH --job-name=score_gpu
#SBATCH --output=logs/score_gpu_%j.out
#SBATCH --error=logs/score_gpu_%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:nvidia_a30:1
#
# GPU scoring tiers (tier 3 log-likelihood + tier 4 structure).
#
# Cluster: astral (8× A30 24GB, sm_80, bf16)
#   Fallback: gust (identical hardware, also idle)
#   Last resort: gulf (2× A40 48GB/node, but deep queue)
#
# Submit from dev node:
#   module load slurm/astral
#   sbatch slurm/04_score_gpu.sbatch
#
# For gulf (different GRES string):
#   module load slurm/gulf
#   sbatch --gres=gpu:nvidia_a40:1 --time=00:30:00 slurm/04_score_gpu.sbatch
#   (NOTE: gulf DefaultTime is 30 min — always set --time explicitly!)
#
# For multiple GPUs on astral (8 available on as01):
#   sbatch --gres=gpu:nvidia_a30:4 slurm/04_score_gpu.sbatch

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"
mkdir -p logs

# ── conda ────────────────────────────────────────────────────────────────
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_ENVS_PATH="/sciclone/data10/caschaefers/conda_envs"
conda activate mycoevo-dl

# ── sanity check ─────────────────────────────────────────────────────────
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi -L 2>/dev/null || echo 'none visible')"
python -I -c "import torch; print(f'torch {torch.__version__}, CUDA {torch.version.cuda}, device {torch.cuda.get_device_name(0)}')" \
    || { echo "CUDA not available"; exit 1; }

# ── paths ────────────────────────────────────────────────────────────────
CONFIG="config/project.yaml"
CANDIDATES="results/filter/tier2_annotation/tier2_pass.fasta"
WT_PDB="data/interim/structures/wt_gp22.pdb"

# Fall back to tier-1 output if tier 2 hasn't run
if [ ! -f "$CANDIDATES" ]; then
    CANDIDATES="results/filter/tier1_sequence/tier1_pass.fasta"
fi

# ── tier 3: log-likelihood ──────────────────────────────────────────────
MODEL="${MODEL:-evo2-1b}"
PRECISION="${PRECISION:-bf16}"

echo "=== Tier 3: log-likelihood (${MODEL}, ${PRECISION}) ==="
python -I scripts/score/loglikelihood.py \
    --candidates "$CANDIDATES" \
    --model "$MODEL" \
    --config "$CONFIG" \
    --outdir results/score/loglikelihood \
    --device cuda \
    --precision "$PRECISION"

echo "Tier 3 complete."

# ── tier 4: structure prediction ─────────────────────────────────────────
echo "=== Tier 4: ESMFold + Foldseek ==="
python -I scripts/score/structure.py \
    --candidates "$CANDIDATES" \
    --wt-pdb "$WT_PDB" \
    --config "$CONFIG" \
    --outdir results/score/structure \
    --device cuda

echo "Tier 4 complete."
echo "GPU scoring done."

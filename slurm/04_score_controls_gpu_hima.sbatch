#!/bin/bash
#SBATCH --job-name=mycoevo-score-hima
#SBATCH --partition=hima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/04_score_controls_gpu_hima_%j.out
#SBATCH --error=logs/04_score_controls_gpu_hima_%j.err
#
# GPU scoring on bora/hima (P100 or V100, 16 GB).
# Fallback when astral A30s are busy.
#
# Key differences from the astral version:
#   - fp32 for HyenaDNA (P100/V100 lack bf16; fp16 overflows on 450k seqlen)
#   - fp16 for ESMFold (both P100 and V100 support fp16)
#   - 16 GB VRAM — tighter, but HyenaDNA-medium fits in fp32
#   - Longer wall time (4h) since fp32 is slower
#
#   module load slurm/<gpu-cluster>     # needs GPU with >=16 GB (e.g. bora/hima V100)
#   sbatch slurm/04_score_controls_gpu_hima.sbatch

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
echo "=== CUDA:    $(python -c 'import torch; print(torch.cuda.get_device_name(), torch.version.cuda)' 2>/dev/null || echo 'torch not available')"
echo "=== started: $(date)"
echo

CONTROLS_DIR="data/reference/controls"
CONTROLS_FASTA="${CONTROLS_DIR}/controls.fasta"

if [ ! -f "$CONTROLS_FASTA" ]; then
    echo "ERROR: controls not prepared — run slurm/03_score_controls.sbatch first"
    exit 1
fi

# ── Tier 3: Log-likelihood ────────────────────────────────────────────────
echo "################ tier 3 — log-likelihood ################"

MODEL="${SCORE_MODEL:-hyenadna}"
PRECISION="${SCORE_PRECISION:-fp32}"

python -I scripts/score/loglikelihood.py \
    --candidates "$CONTROLS_FASTA" \
    --model "$MODEL" \
    --config config/project.yaml \
    --outdir results/score/loglikelihood \
    --device cuda \
    --precision "$PRECISION"
echo

# ── Tier 4a: ESMFold structure prediction ─────────────────────────────────
echo "################ tier 4a — ESMFold ################"

STRUCT_DIR="results/score/structure"
mkdir -p "${STRUCT_DIR}/pdbs"

python -I scripts/score/structure.py \
    --candidates "$CONTROLS_FASTA" \
    --config config/project.yaml \
    --outdir "$STRUCT_DIR" \
    --device cuda
echo

# ── Tier 4b: Foldseek comparison ─────────────────────────────────────────
echo "################ tier 4b — Foldseek ################"

WT_PDB="${STRUCT_DIR}/pdbs/WT_gp22.pdb"
if [ -f "$WT_PDB" ]; then
    if command -v foldseek >/dev/null 2>&1; then
        python -I scripts/score/foldseek_score.py \
            --query-dir "${STRUCT_DIR}/pdbs" \
            --reference "$WT_PDB" \
            --output-dir results/score/foldseek \
            --threads "${SLURM_CPUS_PER_TASK:-4}"
    else
        echo "SKIP: foldseek not in PATH (it is in mycoevo-bio, not mycoevo-dl)"
        echo "  Run the Foldseek step separately under mycoevo-bio after this job."
    fi
else
    echo "SKIP: WT PDB not produced — ESMFold may have failed on WT_gp22"
fi
echo

# ── Composite re-run (all tiers now) ──────────────────────────────────────
echo "################ composite (all tiers) ################"

COMPOSITE_ARGS=(
    --controls "${CONTROLS_DIR}/controls.tsv"
    --tier1 results/filter/tier1_controls/tier1_summary.tsv
    --tier3 results/score/loglikelihood/loglikelihood_scores.tsv
    --tier4-plddt "${STRUCT_DIR}/structure_scores.tsv"
    --config config/project.yaml
    --outdir results/score/composite_controls
)

FS_TSV="results/score/foldseek/tier4_foldseek_results.parquet"
[ -f "$FS_TSV" ] && COMPOSITE_ARGS+=(--tier4-foldseek "$FS_TSV")

python -I scripts/score/composite_score.py "${COMPOSITE_ARGS[@]}"

echo
echo "=== finished: $(date)"
echo
echo "CHECK: results/score/composite_controls/composite_summary.json"
echo "  If 'separation' > 0, the pipeline can distinguish functional from random."

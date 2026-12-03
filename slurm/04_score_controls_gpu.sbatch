#!/bin/bash
#SBATCH --job-name=mycoevo-score-gpu
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/04_score_controls_gpu_%j.out
#SBATCH --error=logs/04_score_controls_gpu_%j.err
#
# GPU scoring tiers for the control arm.
#
# Submit to astral (A30 24 GB, sm_80, bf16) — no queue contention as of
# 2026-11-05. Gulf A40s work too but had 13 pending GPU jobs last check.
#
#   module load slurm/<gpu-cluster>     # any GPU cluster (e.g. astral A30)
#   sbatch slurm/04_score_controls_gpu.sbatch
#
# If your cluster requires a specific GPU type in --gres (e.g. gpu:a40:1),
# update the #SBATCH --gres line. Also check --time against your cluster's
# DefaultTime to avoid silent truncation.
#
# Runs:
#   Tier 3: log-likelihood under HyenaDNA (fits 24 GB easily, no model
#           download issues). Switch --model to evo2-1b once the Evo env
#           is tested.
#   Tier 4a: ESMFold structure prediction (fp16, chunk_size=64 fits 16 GB).
#   Tier 4b: Foldseek comparison to WT (CPU, fast).
#
# Prerequisites:
#   - slurm/03_score_controls.sbatch completed (controls.fasta exists)
#   - mycoevo-dl env built (sbatch slurm/00_build_envs.sbatch)
#
# After this completes, re-run 03_score_controls.sbatch (or just the
# composite step) to get the full combined table.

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
CONTROLS_AA="${CONTROLS_DIR}/controls_aa.fasta"

if [ ! -f "$CONTROLS_FASTA" ]; then
    echo "ERROR: controls not prepared — run slurm/03_score_controls.sbatch first"
    exit 1
fi

# ── Tier 3: Log-likelihood ────────────────────────────────────────────────
echo "################ tier 3 — log-likelihood ################"

# Start with HyenaDNA — lightweight, no download issues, validates the pipe.
# Once Evo 2 is tested, switch --model to evo2-1b and --precision to bf16.
MODEL="${SCORE_MODEL:-hyenadna}"
PRECISION="${SCORE_PRECISION:-bf16}"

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
    # Foldseek is CPU-only; it is in mycoevo-bio, but also works if
    # installed alongside. If not found, skip gracefully.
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

# composite_score.py only needs yaml + csv (stdlib-ish), so it works in
# either env. Parquet reading needs pandas, which mycoevo-dl has.
COMPOSITE_ARGS=(
    --controls "${CONTROLS_DIR}/controls.tsv"
    --tier1 results/filter/tier1_controls/tier1_summary.tsv
    --tier3 results/score/loglikelihood/loglikelihood_scores.tsv
    --tier4-plddt "${STRUCT_DIR}/structure_scores.tsv"
    --config config/project.yaml
    --outdir results/score/composite_controls
)

# Include Foldseek if it ran
FS_TSV="results/score/foldseek/tier4_foldseek_results.parquet"
[ -f "$FS_TSV" ] && COMPOSITE_ARGS+=(--tier4-foldseek "$FS_TSV")

python -I scripts/score/composite_score.py "${COMPOSITE_ARGS[@]}"

echo
echo "=== finished: $(date)"
echo
echo "CHECK: results/score/composite_controls/composite_summary.json"
echo "  If 'separation' > 0, the pipeline can distinguish functional from random."
echo "  If it overlaps, consider different model or tighter tier-1 filters."

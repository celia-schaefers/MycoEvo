#!/bin/bash
#SBATCH --job-name=mycoevo-score-ctrl
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/03_score_controls_%j.out
#SBATCH --error=logs/03_score_controls_%j.err
#
# Score the control arm: WT gp22, known mutants, and matched random controls
# through the full filter/scoring cascade.
#
# This is the CPU portion — tiers 1-2 and composite aggregation. It runs on
# bora (no GPU needed). The GPU tiers (3: log-likelihood, 4a: ESMFold) need a
# separate job on a GPU node — see slurm/04_score_controls_gpu.sbatch.
#
# Prerequisites:
#   - slurm/01_fetch_data.sbatch completed (BPs_gp22.fna exists)
#   - data/reference/known_mutants.yaml populated from your literature review
#     (the script runs with zero known mutants — it just makes random controls
#     at default edit distances — but the calibration is meaningless without
#     real functional/nonfunctional mutants to separate)
#
# Usage:
#   sbatch slurm/03_score_controls.sbatch

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-bio

echo "=== node:    $(hostname)"
echo "=== started: $(date)"
echo

# ── Step 1: Prepare controls ──────────────────────────────────────────────
echo "################ preparing control arm ################"

WT_FASTA="data/reference/BPs_gp22.fna"
if [ ! -f "$WT_FASTA" ]; then
    echo "ERROR: $WT_FASTA not found — run slurm/01_fetch_data.sbatch first"
    exit 1
fi

python -I scripts/score/prepare_controls.py \
    --wt "$WT_FASTA" \
    --mutants data/reference/known_mutants.yaml \
    --n-random 50 \
    --seed 42

CONTROLS_DIR="data/reference/controls"
echo

# ── Step 2: Tier 1 — sequence-level filters ───────────────────────────────
echo "################ tier 1 — sequence filters ################"

TIER1_DIR="results/filter/tier1_controls"
python -I scripts/filter/tier1_sequence.py \
    --candidates "${CONTROLS_DIR}/controls.fasta" \
    --config config/project.yaml \
    --outdir "$TIER1_DIR"
echo

# ── Step 2.5: Build tail spike reference DB if needed ─────────────────────
REF_DB="data/interim/tailspike_db/tailspike"
if [ ! -f "${REF_DB}.dbtype" ]; then
    echo "################ building tail spike ref DB ################"
    python -I scripts/score/build_tailspike_db.py \
        --wt-faa data/reference/BPs_gp22.faa
    echo
fi

# ── Step 3: Tier 2 — annotation ──────────────────────────────────────────
echo "################ tier 2 — annotation ################"

TIER2_DIR="results/filter/tier2_controls"
if [ -f "${REF_DB}.dbtype" ]; then
    python -I scripts/filter/tier2_annotation.py \
        --candidates "${TIER1_DIR}/tier1_pass.fasta" \
        --ref-db "$REF_DB" \
        --config config/project.yaml \
        --outdir "$TIER2_DIR" \
        --threads "${SLURM_CPUS_PER_TASK:-4}"
else
    echo "SKIP: tail spike reference DB build failed"
fi
echo

# ── Step 4: Composite (CPU tiers only) ────────────────────────────────────
# The composite scorer tolerates missing tier files — it just leaves those
# columns empty. Run it now for the tier-1 baseline, and again after the
# GPU job adds tier 3 + tier 4.
echo "################ composite (CPU tiers) ################"

COMPOSITE_ARGS=(
    --controls "${CONTROLS_DIR}/controls.tsv"
    --tier1 "${TIER1_DIR}/tier1_summary.tsv"
    --config config/project.yaml
    --outdir results/score/composite_controls
)

# Include tier 3/4 if previous GPU runs left results
T3="results/score/loglikelihood/loglikelihood_scores.tsv"
T4P="results/score/structure/structure_scores.tsv"
[ -f "$T3" ] && COMPOSITE_ARGS+=(--tier3 "$T3")
[ -f "$T4P" ] && COMPOSITE_ARGS+=(--tier4-plddt "$T4P")

python -I scripts/score/composite_score.py "${COMPOSITE_ARGS[@]}"

echo
echo "=== finished: $(date)"
echo
echo "NEXT STEPS:"
echo "  1. Submit the GPU scoring job:"
echo "     module load slurm/astral"
echo "     sbatch slurm/04_score_controls_gpu.sbatch"
echo "  2. After GPU job completes, re-run this script for the full composite"

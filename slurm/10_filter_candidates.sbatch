#!/bin/bash
#SBATCH --job-name=mycoevo-filter-cands
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/10_filter_candidates_%j.out
#SBATCH --error=logs/10_filter_candidates_%j.err
#
# Run tiers 1-2 filter cascade on generated candidates (CPU only).
#
#   module load slurm/bora    # or any CPU cluster
#   cd /sciclone/data10/caschaefers/supercomputing_final/MycoEvo
#   sbatch slurm/10_filter_candidates.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-bio

echo "=== node:    $(hostname)"
echo "=== started: $(date)"
echo

CANDIDATES="results/generate/evo2/all_candidates.fasta"
if [ ! -f "$CANDIDATES" ]; then
    echo "ERROR: candidates not found at $CANDIDATES"
    echo "Run 09_generate_candidates.sbatch first."
    exit 1
fi

N_IN=$(grep -c '^>' "$CANDIDATES")
echo "Input candidates: $N_IN"
echo

# ── Tier 1: Sequence filters ────────────────────────────────────────────
echo "################ tier 1 — sequence filters ################"

TIER1_DIR="results/filter/tier1_candidates"
mkdir -p "$TIER1_DIR"

python -I scripts/filter/tier1_sequence.py \
    --candidates "$CANDIDATES" \
    --config config/project.yaml \
    --outdir "$TIER1_DIR"

N_T1=$(grep -c '^>' "$TIER1_DIR/tier1_pass.fasta" 2>/dev/null || echo 0)
echo "Tier 1 pass: $N_T1 / $N_IN"
echo

if [ "$N_T1" -eq 0 ]; then
    echo "ERROR: no candidates passed tier 1"
    exit 1
fi

# ── Tier 2: Annotation filters ──────────────────────────────────────────
echo "################ tier 2 — annotation filters ################"

TIER2_DIR="results/filter/tier2_candidates"
mkdir -p "$TIER2_DIR"

REF_DB="data/interim/tailspike_db/tailspike"

python -I scripts/filter/tier2_annotation.py \
    --candidates "$TIER1_DIR/tier1_pass.fasta" \
    --ref-db "$REF_DB" \
    --config config/project.yaml \
    --outdir "$TIER2_DIR" \
    --threads "${SLURM_CPUS_PER_TASK:-8}"

N_T2=$(grep -c '^>' "$TIER2_DIR/tier2_pass.fasta" 2>/dev/null || echo 0)
echo "Tier 2 pass: $N_T2 / $N_T1"
echo

echo "=== Filter summary ==="
echo "  Input:    $N_IN"
echo "  Tier 1:   $N_T1"
echo "  Tier 2:   $N_T2"
echo
echo "=== finished: $(date)"

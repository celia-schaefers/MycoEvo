#!/bin/bash
#SBATCH --job-name=mycoevo-cascade
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/03_cascade_%A_%a.out
#SBATCH --error=logs/03_cascade_%A_%a.err
#
# Filter cascade tiers 1–2 as a SLURM array job.
#
# Each array task processes one shard of candidates.  Pre-split the input
# FASTA with seqkit before submitting:
#
#   # Split into shards of 500 (matches config/project.yaml compute.shard_size)
#   conda activate mycoevo-bio
#   mkdir -p data/interim/shards
#   seqkit split2 -s 500 -O data/interim/shards -f candidates.fasta
#   N=$(ls data/interim/shards/*.fasta | wc -l)
#   sbatch --array=1-${N} slurm/03_filter_cascade.sbatch
#
# The scaling study varies --cpus-per-task and the number of shards to show
# strong scaling on kuro.  Timing is recorded per-check in JSON files, so
# the analysis script can plot wall time vs. core count directly.
#
# To run on kuro (recommended for the scaling study):
#   #SBATCH --partition=<kuro partition from cluster probe>
#   #SBATCH --cpus-per-task=64
#   Submit from the kuro login node; /sciclone/data10 is shared.
#
# Prerequisite:
#   - Candidate FASTA shards exist in SHARD_DIR
#   - MMseqs2 reference DB built at REF_DB (for tier 2)
#   - mycoevo-bio env built (slurm/00_build_envs.sbatch)
#
# Usage:
#   sbatch --array=1-N slurm/03_filter_cascade.sbatch
#   sbatch --array=1-N slurm/03_filter_cascade.sbatch --export=SHARD_DIR=path,REF_DB=path

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"
mkdir -p logs

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-bio

# ---------------------------------------------------------------------------
# Paths — override with --export if needed
# ---------------------------------------------------------------------------
SHARD_DIR="${SHARD_DIR:-data/interim/shards}"
OUTPUT_DIR="${OUTPUT_DIR:-results/filter}"
REF_DB="${REF_DB:-data/reference/tailspike_db/tailspike_db}"
THREADS="${SLURM_CPUS_PER_TASK:-4}"

# Array task ID: SLURM_ARRAY_TASK_ID is 1-based
TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"

# Find the shard file for this task (sorted order → deterministic assignment)
mapfile -t SHARD_FILES < <(ls "${SHARD_DIR}"/*.fasta 2>/dev/null | sort)
N_SHARDS=${#SHARD_FILES[@]}

if [ "$N_SHARDS" -eq 0 ]; then
    echo "ERROR: no FASTA files in ${SHARD_DIR}" >&2
    exit 1
fi

# SLURM arrays are 1-based; array index 0-based
IDX=$((TASK_ID - 1))
if [ "$IDX" -ge "$N_SHARDS" ]; then
    echo "SKIP: task ${TASK_ID} exceeds shard count (${N_SHARDS})"
    exit 0
fi

SHARD="${SHARD_FILES[$IDX]}"
SHARD_LABEL="shard_$(printf '%04d' "$TASK_ID")"

echo "=== node:       $(hostname)"
echo "=== cluster:    $(scontrol show config 2>/dev/null | awk -F= '/ClusterName/{gsub(/ /,"",$2);print $2}')"
echo "=== cpus:       ${THREADS}"
echo "=== task:       ${TASK_ID} / ${N_SHARDS}"
echo "=== shard:      ${SHARD}"
echo "=== started:    $(date)"
echo

# ---------------------------------------------------------------------------
# Tier 1 — fast sequence + frame checks
# ---------------------------------------------------------------------------
echo "################ TIER 1 ################"
TIER1_START=$(date +%s%N)

python scripts/filter/tier1.py \
    --input "$SHARD" \
    --output-dir "${OUTPUT_DIR}" \
    --label "$SHARD_LABEL"

TIER1_END=$(date +%s%N)
TIER1_MS=$(( (TIER1_END - TIER1_START) / 1000000 ))
echo "tier 1 wall time: ${TIER1_MS} ms"
echo

# ---------------------------------------------------------------------------
# Tier 2 — annotation hits (MMseqs2)
# ---------------------------------------------------------------------------
TIER1_PASSING="${OUTPUT_DIR}/${SHARD_LABEL}_tier1_passing.fasta"
N_PASSING=$(grep -c '^>' "$TIER1_PASSING" 2>/dev/null || echo 0)

if [ "$N_PASSING" -eq 0 ]; then
    echo "no tier-1 passing candidates — skipping tier 2"
    echo "{\"input\": 0, \"pass_tier2\": 0}" > "${OUTPUT_DIR}/${SHARD_LABEL}_tier2_funnel.json"
else
    if [ ! -f "${REF_DB}.dbtype" ] && [ ! -f "${REF_DB}" ]; then
        echo "WARNING: MMseqs2 reference DB not found at ${REF_DB}"
        echo "  Tier 2 requires a tail-spike protein DB.  Build it first:"
        echo "    mmseqs createdb data/reference/tailspike_proteins.faa ${REF_DB}"
        echo "  Skipping tier 2 for now."
    else
        echo "################ TIER 2 ################"
        TIER2_START=$(date +%s%N)

        python scripts/filter/tier2.py \
            --input "$TIER1_PASSING" \
            --ref-db "$REF_DB" \
            --output-dir "${OUTPUT_DIR}" \
            --label "$SHARD_LABEL" \
            --threads "$THREADS"

        TIER2_END=$(date +%s%N)
        TIER2_MS=$(( (TIER2_END - TIER2_START) / 1000000 ))
        echo "tier 2 wall time: ${TIER2_MS} ms"
    fi
fi

echo
echo "=== outputs ==="
ls -la "${OUTPUT_DIR}/${SHARD_LABEL}"_* 2>/dev/null || true
echo
echo "=== finished: $(date)"

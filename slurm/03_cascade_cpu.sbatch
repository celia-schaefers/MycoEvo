#!/bin/bash
#SBATCH --job-name=cascade_cpu
#SBATCH --output=logs/cascade_cpu_%A_%a.out
#SBATCH --error=logs/cascade_cpu_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#
# CPU tiers of the filter cascade (tiers 1-2).
# Designed to run as a SLURM array over candidate shards for the APSC 424
# scaling study.
#
# Cluster: kuro (64 AMD EPYC 9334 cores/node, 384 GB RAM)
# Submit from dev node after: module load slurm/kuro
#
# Usage (single run, all candidates):
#   sbatch slurm/03_cascade_cpu.sbatch
#
# Usage (array over shards, for scaling study):
#   sbatch --array=0-19 slurm/03_cascade_cpu.sbatch
#
# For the scaling study, vary --cpus-per-task:
#   sbatch --cpus-per-task=1   slurm/03_cascade_cpu.sbatch
#   sbatch --cpus-per-task=8   slurm/03_cascade_cpu.sbatch
#   sbatch --cpus-per-task=64  slurm/03_cascade_cpu.sbatch

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"
mkdir -p logs

# ── conda ────────────────────────────────────────────────────────────────
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_ENVS_PATH="/sciclone/data10/caschaefers/conda_envs"
conda activate mycoevo-bio

# ── paths ────────────────────────────────────────────────────────────────
CONFIG="config/project.yaml"
CANDIDATES="data/interim/candidates.fasta"
REF_DB="data/interim/tailspike_db/tailspike"

# If running as an array, pick the shard for this task
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    SHARD_DIR="data/interim/shards"
    CANDIDATES="${SHARD_DIR}/shard_${SLURM_ARRAY_TASK_ID}.fasta"
    OUTDIR="results/filter/shard_${SLURM_ARRAY_TASK_ID}"
else
    OUTDIR="results/filter"
fi

mkdir -p "$OUTDIR"

# ── timing instrumentation (from the first run, not retrofitted) ─────────
TIMING_LOG="${OUTDIR}/timing.tsv"
echo -e "tier\tstart\tend\telapsed_s\tcpus\tnode" > "$TIMING_LOG"

log_timing() {
    local tier="$1" start="$2" end="$3"
    local elapsed=$(echo "$end - $start" | bc)
    echo -e "${tier}\t${start}\t${end}\t${elapsed}\t${SLURM_CPUS_PER_TASK}\t$(hostname)" >> "$TIMING_LOG"
}

# ── tier 1: sequence checks ─────────────────────────────────────────────
T1_START=$(date +%s.%N)
python -I scripts/filter/tier1_sequence.py \
    --candidates "$CANDIDATES" \
    --config "$CONFIG" \
    --outdir "${OUTDIR}/tier1_sequence"
T1_END=$(date +%s.%N)
log_timing "tier1" "$T1_START" "$T1_END"

echo "Tier 1 complete."

# ── tier 2: annotation ──────────────────────────────────────────────────
if [ -d "$REF_DB" ] || [ -f "${REF_DB}.dbtype" ]; then
    T2_START=$(date +%s.%N)
    python -I scripts/filter/tier2_annotation.py \
        --candidates "${OUTDIR}/tier1_sequence/tier1_pass.fasta" \
        --ref-db "$REF_DB" \
        --config "$CONFIG" \
        --outdir "${OUTDIR}/tier2_annotation" \
        --threads "${SLURM_CPUS_PER_TASK}"
    T2_END=$(date +%s.%N)
    log_timing "tier2" "$T2_START" "$T2_END"
    echo "Tier 2 complete."
else
    echo "Tier 2 skipped: ref DB not found at ${REF_DB}"
fi

echo "CPU cascade done. Timing in ${TIMING_LOG}"

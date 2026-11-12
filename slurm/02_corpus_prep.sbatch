#!/bin/bash
#SBATCH --job-name=mycoevo-derep
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/02_corpus_prep_%j.out
#SBATCH --error=logs/02_corpus_prep_%j.err
#
# Dereplicate the fetched genome sets by whole-genome ANI and report the
# effective corpus size.
#
# Runs on bora `batch` as written (20 cores). skani is CPU-parallel and this
# scales well, so once kuro access is confirmed, move it there:
#
#   #SBATCH --partition=<kuro partition from scripts/probe_cluster.sh>
#   #SBATCH --cpus-per-task=64
#
# and submit from the kuro login node. /sciclone/data10 is shared, so no data
# needs copying.
#
# Prerequisite: slurm/01_fetch_data.sbatch has completed.
#
# Usage, from the repo root:
#   sbatch slurm/02_corpus_prep.sbatch

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-bio

THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "=== node:    $(hostname)"
echo "=== cluster: $(scontrol show config 2>/dev/null | awk -F= '/ClusterName/{gsub(/ /,"",$2);print $2}')"
echo "=== threads: $THREADS"
echo "=== skani:   $(skani --version 2>&1 | head -1)"
echo "=== started: $(date)"
echo

for set_name in clusterG myco; do
    manifest="data/interim/${set_name}.manifest.tsv"
    if [ ! -f "$manifest" ]; then
        echo "### SKIP ${set_name} -- $manifest not found (run 01_fetch_data.sbatch)"
        continue
    fi

    echo "################ dereplicating ${set_name} ################"
    python scripts/corpus/dereplicate.py \
        --set-name "$set_name" \
        --threads "$THREADS" \
        --holdout BPs
    echo
done

echo "=== outputs ==="
ls -la data/interim/*.derep.tsv data/interim/*.derep.fasta 2>/dev/null || true
echo
echo "=== finished: $(date)"
echo
echo "NEXT: record the effective corpus size in PROJECT.md section 2, then"
echo "      build the cluster-wise train/val split -- dropping BPs's entire"
echo "      ANI component, not just BPs itself."

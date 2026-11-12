#!/bin/bash
#SBATCH --job-name=mycoevo-fetch
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/01_fetch_data_%j.out
#SBATCH --error=logs/01_fetch_data_%j.err
#
# Retrieve everything needed for the corpus and the reference.
#
#   1. phagesdb metadata for all sequenced phages  (~6,000 records)
#   2. BPs reference genome + NCBI annotation, gp22 extracted
#   3. Cluster G genome set        (BPs's cluster, ~100 genomes)
#   4. Full Mycobacterium genome set for domain adaptation
#
# Single core on purpose: this is a rate-limited, I/O-bound polite crawl of a
# small academic server, not a parallel workload. Compute nodes on bora have
# direct outbound internet (verified 2026-11-05 on bo44 -- HTTP 200 to both
# phagesdb.org and eutils.ncbi.nlm.nih.gov, no proxy required).
#
# Step 4 is the long one: ~6,000 records at a 0.34 s delay is ~35 min of
# delay alone. Set FETCH_FULL_CORPUS=0 to skip it on a first run.
#
# Usage, from the repo root:
#   sbatch slurm/01_fetch_data.sbatch
#   FETCH_FULL_CORPUS=0 sbatch --export=ALL slurm/01_fetch_data.sbatch

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"
mkdir -p logs

FETCH_FULL_CORPUS="${FETCH_FULL_CORPUS:-1}"

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-bio

echo "=== node:    $(hostname)"
echo "=== started: $(date)"
echo "=== python:  $(which python)"
echo

echo "################ 1/4  metadata + rosters ################"
python scripts/fetch/fetch_metadata.py --rosters G G1 G2 G3 G4 G5

echo
echo "################ 2/4  BPs reference + gp22 ################"
# NCBI asks automated clients to identify themselves; set NCBI_EMAIL in your
# shell and add --export=ALL to sbatch if you want to pass one.
python scripts/fetch/fetch_reference.py --phage BPs --accession NC_010762 --gene 22

echo
echo "################ 3/4  cluster G genomes ################"
python scripts/fetch/fetch_genomes.py --cluster G --set-name clusterG

if [ "$FETCH_FULL_CORPUS" = "1" ]; then
    echo
    echo "################ 4/4  full Mycobacterium corpus ################"
    python scripts/fetch/fetch_genomes.py --host-genus Mycobacterium --set-name myco
else
    echo
    echo "################ 4/4  SKIPPED (FETCH_FULL_CORPUS=0) ################"
fi

echo
echo "=== outputs ==="
ls -la data/reference/ 2>/dev/null || true
echo
ls -la data/interim/*.tsv data/interim/*.fasta 2>/dev/null || true
echo
echo "=== genomes downloaded: $(find data/raw/genomes -name '*.fasta' 2>/dev/null | wc -l)"
echo "=== finished: $(date)"
echo
echo "NEXT: paste the gp22 coordinates printed in step 2 into"
echo "      config/project.yaml, then dereplicate with MMseqs2."

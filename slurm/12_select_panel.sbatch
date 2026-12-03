#!/bin/bash
#SBATCH --job-name=mycoevo-select
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/12_select_panel_%j.out
#SBATCH --error=logs/12_select_panel_%j.err
#
# Diversity selection: pick the final 24-variant synthesis panel.
# Ranks by composite_delta (delta LL), then greedy MaxMin for diversity.
#
#   module load slurm/bora    # or any CPU cluster
#   cd /sciclone/data10/caschaefers/supercomputing_final/MycoEvo
#   sbatch slurm/12_select_panel.sbatch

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

CANDIDATES="results/filter/tier2_candidates/tier2_pass.fasta"
SCORES="results/score/composite_candidates/composite_scores.tsv"
PANEL_DIR="results/select/panel"

if [ ! -f "$CANDIDATES" ]; then
    echo "ERROR: candidates not found at $CANDIDATES"
    exit 1
fi

if [ ! -f "$SCORES" ]; then
    echo "ERROR: composite scores not found at $SCORES"
    echo "Run 11_score_candidates.sbatch first."
    exit 1
fi

mkdir -p "$PANEL_DIR"

python -I scripts/select/diversity_select.py \
    --candidates "$CANDIDATES" \
    --scores "$SCORES" \
    --score-col composite_delta \
    --wt-fasta data/reference/BPs_gp22.fna \
    --wt-name BPs_gp22 \
    --config config/project.yaml \
    --outdir "$PANEL_DIR" \
    --panel-size 24 \
    --stratify 10 30
echo

echo "=== Panel selected ==="
echo "  Output: $PANEL_DIR/"
ls -la "$PANEL_DIR/"
echo
echo "=== finished: $(date)"

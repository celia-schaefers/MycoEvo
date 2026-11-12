#!/bin/bash
#SBATCH --job-name=mycoevo-structure
#SBATCH --partition=hima
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --nodelist=hi07
#SBATCH --time=08:00:00
#SBATCH --output=logs/04_structure_%j.out
#SBATCH --error=logs/04_structure_%j.err
#
# Tier 4: ESMFold structure prediction + Foldseek comparison.
#
# Runs ESMFold on tier-2-passing protein sequences (GPU), then Foldseek
# structural comparison against WT gp22 (CPU).  Written for bora/hima/hi07
# (V100 16 GB, fp16) — the cheapest GPU node available and sufficient for
# a ~500 aa tail spike with chunk_size=64.
#
# To run on gulf (A40 48 GB) instead, change:
#   #SBATCH --partition=<gulf partition from cluster probe>
#   #SBATCH --gres=gpu:a40:1
#   Remove --nodelist=hi07
#   The precision can stay fp16 or switch to bf16.
#
# Prerequisite:
#   - Tier 2 has run: tier2_passing.faa exists
#   - WT gp22 reference PDB exists (either ESMFold-predicted or fetched)
#   - mycoevo-dl env built (for ESMFold)
#   - mycoevo-bio env built (for Foldseek)
#
# Usage:
#   sbatch slurm/04_score_structure.sbatch
#   sbatch slurm/04_score_structure.sbatch --export=INPUT_FAA=path,WT_PDB=path

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"
mkdir -p logs

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
INPUT_FAA="${INPUT_FAA:-results/filter/tier2_passing.faa}"
WT_PDB="${WT_PDB:-data/reference/BPs_gp22_esmfold.pdb}"
OUTPUT_DIR="${OUTPUT_DIR:-results/score}"
THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "=== node:       $(hostname)"
echo "=== cluster:    $(scontrol show config 2>/dev/null | awk -F= '/ClusterName/{gsub(/ /,"",$2);print $2}')"
echo "=== cpus:       ${THREADS}"
echo "=== gpu:        $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=== started:    $(date)"
echo

# ---------------------------------------------------------------------------
# Step 1: ESMFold (needs mycoevo-dl env + GPU)
# ---------------------------------------------------------------------------
echo "################ ESMFold ################"

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"

if [ ! -f "$INPUT_FAA" ]; then
    echo "ERROR: input not found: ${INPUT_FAA}"
    echo "  Run the filter cascade (slurm/03_filter_cascade.sbatch) first."
    exit 1
fi

N_SEQ=$(grep -c '^>' "$INPUT_FAA" 2>/dev/null || echo 0)
echo "input: ${N_SEQ} protein sequences"

conda activate mycoevo-dl

python scripts/score/esmfold_score.py \
    --input "$INPUT_FAA" \
    --output-dir "$OUTPUT_DIR" \
    --precision fp16 \
    --chunk-size 64

# ---------------------------------------------------------------------------
# Step 2: Foldseek (CPU-only, needs mycoevo-bio env)
# ---------------------------------------------------------------------------
echo
echo "################ Foldseek ################"

STRUCTURE_DIR="${OUTPUT_DIR}/structures"
N_PDB=$(ls "${STRUCTURE_DIR}"/*.pdb 2>/dev/null | wc -l)
echo "predicted structures: ${N_PDB}"

if [ "$N_PDB" -eq 0 ]; then
    echo "no PDB files produced — skipping Foldseek"
else
    if [ ! -f "$WT_PDB" ]; then
        echo "WARNING: WT reference PDB not found at ${WT_PDB}"
        echo "  To create it, run ESMFold on the WT gp22 protein first:"
        echo "    python scripts/score/esmfold_score.py --input data/reference/BPs_gp22.faa"
        echo "  Then copy the output PDB to ${WT_PDB}"
        echo "  Skipping Foldseek for now."
    else
        conda deactivate
        conda activate mycoevo-bio

        python scripts/score/foldseek_score.py \
            --query-dir "$STRUCTURE_DIR" \
            --reference "$WT_PDB" \
            --output-dir "$OUTPUT_DIR" \
            --threads "$THREADS"
    fi
fi

echo
echo "=== outputs ==="
ls -la "${OUTPUT_DIR}"/tier4_* "${OUTPUT_DIR}"/foldseek_* 2>/dev/null || true
ls "${STRUCTURE_DIR}"/*.pdb 2>/dev/null | wc -l | xargs -I{} echo "PDB files: {}"
echo
echo "=== finished: $(date)"

#!/bin/bash
#SBATCH --job-name=mycoevo-rescore
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/07_rescore_finetuned_%j.out
#SBATCH --error=logs/07_rescore_finetuned_%j.err
#
# Re-score control arm with fine-tuned HyenaDNA (stage 2 adapter).
# Compares generic vs fine-tuned log-likelihood separation.
#
#   module load slurm/<gpu-cluster>     # any GPU cluster (e.g. astral A30)
#   sbatch slurm/07_rescore_finetuned.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=== started: $(date)"
echo

CONTROLS="data/reference/controls/controls.fasta"
ADAPTER="results/finetune/hyenadna_stage2/final_adapter"

if [ ! -d "$ADAPTER" ]; then
    echo "ERROR: adapter not found at $ADAPTER"
    echo "  Run slurm/05_finetune_hyenadna.sbatch first."
    exit 1
fi

# ── Score with fine-tuned HyenaDNA ──────────────────────────────────────
echo "################ fine-tuned HyenaDNA (stage 2 adapter) ################"

OUTDIR="results/score/loglikelihood_finetuned"
mkdir -p "$OUTDIR"

python -I scripts/score/loglikelihood.py \
    --candidates "$CONTROLS" \
    --model hyenadna \
    --adapter "$ADAPTER" \
    --config config/project.yaml \
    --outdir "$OUTDIR" \
    --device cuda \
    --precision bf16
echo

# ── Compare generic vs fine-tuned ───────────────────────────────────────
echo "################ comparison ################"

python -I -c "
import csv, json, statistics

def load_scores(path):
    with open(path) as f:
        reader = csv.DictReader(f, delimiter='\t')
        return {r['name']: float(r['mean_loglik']) for r in reader}

generic = load_scores('results/score/loglikelihood/loglikelihood_scores.tsv')
finetuned = load_scores('$OUTDIR/loglikelihood_scores.tsv')

controls_tsv = 'data/reference/controls/controls.tsv'
groups = {}
with open(controls_tsv) as f:
    reader = csv.DictReader(f, delimiter='\t')
    for r in reader:
        groups[r['name']] = r['class']

print(f'  {\"Model\":<25s} {\"Functional mean\":>15s} {\"Random mean\":>12s} {\"Range\":>10s} {\"Separation\":>12s}')
print(f'  {\"-\"*25} {\"-\"*15} {\"-\"*12} {\"-\"*10} {\"-\"*12}')

for label, scores in [('Generic HyenaDNA', generic), ('Fine-tuned HyenaDNA', finetuned)]:
    func = [s for n, s in scores.items() if groups.get(n) in ('known_mutant', 'conservative_control', 'synonymous_control')]
    rand = [s for n, s in scores.items() if groups.get(n) == 'random_control']
    all_vals = list(scores.values())
    rng = max(all_vals) - min(all_vals)
    sep = min(func) - max(rand)
    print(f'  {label:<25s} {statistics.mean(func):>15.6f} {statistics.mean(rand):>12.6f} {rng:>10.6f} {sep:>12.6f}')

print()
print('Separation > 0 means functional sequences all score higher than random.')
"

echo
echo "=== finished: $(date)"

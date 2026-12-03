#!/bin/bash
# Lightweight job monitor — runs via cron on the login node.
# Checks SLURM queue and training progress, appends to a status log.
# Safe for login node: only reads files and runs squeue.

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
LOGFILE="${PROJECT}/logs/monitor.log"

# Try loading slurm module (cron doesn't inherit shell profile)
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
for mod_init in /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do
    [ -f "$mod_init" ] && source "$mod_init" 2>/dev/null
done
module load slurm/gulf 2>/dev/null

{
    echo "========================================"
    echo "Monitor check: $(date)"
    echo "========================================"

    # Active jobs
    echo
    echo "--- SLURM queue ---"
    squeue -u "$USER" --format="%.10i %.12j %.2t %.10M %.6D %R" 2>/dev/null || echo "(squeue unavailable)"

    # Evo 2 fine-tuning (job 93496)
    echo
    echo "--- Evo 2 fine-tuning (stage 1) ---"
    TRAIN_LOG=$(ls -t "$PROJECT"/logs/06b_finetune_evo2_*.out 2>/dev/null | head -1)
    if [ -n "$TRAIN_LOG" ]; then
        LAST_STEP=$(grep "step " "$TRAIN_LOG" 2>/dev/null | tail -1)
        LAST_EPOCH=$(grep "^Epoch " "$TRAIN_LOG" 2>/dev/null | tail -1)
        SAVED=$(grep "Saved best" "$TRAIN_LOG" 2>/dev/null | tail -1)
        FINISHED=$(grep "STAGE.*COMPLETE\|finished:" "$TRAIN_LOG" 2>/dev/null | tail -1)
        echo "  Log: $TRAIN_LOG"
        [ -n "$LAST_STEP" ] && echo "  Last step: $LAST_STEP"
        [ -n "$LAST_EPOCH" ] && echo "  Last epoch: $LAST_EPOCH"
        [ -n "$SAVED" ] && echo "  $SAVED"
        [ -n "$FINISHED" ] && echo "  $FINISHED"
    else
        echo "  (no training log found)"
    fi

    # Re-scoring (job 93854)
    echo
    echo "--- Evo 2 re-scoring ---"
    RESCORE_LOG=$(ls -t "$PROJECT"/logs/08_rescore_evo2_*.out 2>/dev/null | head -1)
    if [ -n "$RESCORE_LOG" ]; then
        echo "  Log: $RESCORE_LOG"
        SCORED=$(grep "^Scored\|scored\|Separation\|comparison" "$RESCORE_LOG" 2>/dev/null | tail -5)
        FINISHED=$(grep "finished:" "$RESCORE_LOG" 2>/dev/null | tail -1)
        if [ -n "$SCORED" ]; then
            echo "$SCORED" | sed 's/^/  /'
        fi
        [ -n "$FINISHED" ] && echo "  $FINISHED"
        # Print the comparison table if it exists
        if grep -q "Fine-tuned Evo 2" "$RESCORE_LOG" 2>/dev/null; then
            echo "  --- Comparison table ---"
            grep -A20 "^  Model\|^  ---\|Generic\|Fine-tuned" "$RESCORE_LOG" 2>/dev/null | sed 's/^/  /'
        fi
    else
        echo "  (no re-scoring log found)"
    fi

    # Adapter status
    echo
    echo "--- Adapters ---"
    for d in "$PROJECT"/results/finetune/evo2_stage1/final_adapter \
             "$PROJECT"/results/finetune/evo2_stage1_epoch2 \
             "$PROJECT"/results/finetune/evo2_stage2/final_adapter; do
        if [ -f "$d/adapter_config.json" ]; then
            SIZE=$(du -sh "$d" 2>/dev/null | cut -f1)
            MOD=$(stat -c %y "$d/adapter_model.safetensors" 2>/dev/null | cut -d. -f1)
            echo "  OK  $d ($SIZE, $MOD)"
        else
            echo "  --  $d (not yet)"
        fi
    done

    echo
} >> "$LOGFILE" 2>&1

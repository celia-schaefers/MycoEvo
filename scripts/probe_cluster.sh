#!/bin/bash
# Record each SciClone cluster's Slurm layout so job scripts can target it.
#
# Every cluster runs its own Slurm controller and keeps slurm.conf in
# /usr/local, which is not shared between clusters. The dev node solves this:
# it carries a `slurm/<cluster>` module per cluster, so loading one points the
# Slurm client at that controller. From dev this script walks every cluster in
# one pass; from a cluster login node it records just that cluster.
#
#   bash scripts/probe_cluster.sh              # all clusters (on dev)
#   bash scripts/probe_cluster.sh gulf kuro    # only these
#
# Output: data/interim/cluster_probe/<cluster>.txt on the shared filesystem.
#
# Read-only, single-core, a couple of seconds per cluster -- fine on dev or a
# login node per AGENTS.md. It submits nothing; GPU driver details need a real
# job (see the gpuprobe jobs recorded alongside as <cluster>_gpu.txt).
#
# The exact GRES string matters: `--gres=gpu:nvidia_a40:1` and `--gres=gpu:1`
# are both accepted on gulf, but a wrong device name means a job that queues
# forever instead of failing.

set -uo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
OUT_DIR="${PROJECT_ROOT}/data/interim/cluster_probe"
mkdir -p "$OUT_DIR"

# Non-interactive shells do not get the module function by default.
if ! command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh 2>/dev/null || true
fi

# Which clusters can we reach? On dev there is a slurm/<cluster> module per
# cluster; elsewhere we can only see the local one.
discover_clusters() {
    local found
    found="$(module avail 2>&1 | tr ' ' '\n' | sed -n 's|^slurm/\(.*\)$|\1|p' | sort -u)"
    if [ -n "$found" ]; then
        echo "$found"
    else
        scontrol show config 2>/dev/null | awk -F= '/ClusterName/{gsub(/ /,"",$2); print $2}'
    fi
}

probe_one() {
    local cluster="$1"
    local out="${OUT_DIR}/${cluster}.txt"

    {
        echo "cluster:  $cluster"
        echo "probed:   $(date -Is)   from $(hostname -f)"
        echo "slurm:    $(sinfo --version 2>/dev/null)"
        echo

        echo "### partitions (name / nodes / timelimit / cpus / mem_MB / gres)"
        # A trailing * marks the cluster's default partition.
        sinfo -a -h -o "%18P %5D %14l %5c %9m %G" | sort -u
        echo

        echo "### partition limits (default walltime matters -- it is often short)"
        scontrol show partition 2>/dev/null \
            | grep -E "PartitionName|MaxTime=|DefaultTime=|TRES=" \
            | sed 's/^ */   /'
        echo

        echo "### gres by node"
        sinfo -a -h -o "%n|%G" | grep -v '|(null)' | sort -u || echo "   (no GRES on any node)"
        echo

        echo "### node specs per partition"
        for p in $(sinfo -a -h -o "%P" | tr -d '*' | sort -u); do
            echo "-- partition $p"
            sinfo -p "$p" -h -o "   nodes=%5D cpus=%4c mem=%9m time=%14l state=%6t gres=%G" | sort -u
        done
        echo

        echo "### current load and queue depth"
        echo "   running: $(squeue -h -t RUNNING 2>/dev/null | wc -l)   pending: $(squeue -h -t PENDING 2>/dev/null | wc -l)"
        echo "   pending jobs requesting a GPU: $(squeue -h -t PENDING -o '%b' 2>/dev/null | grep -ci gpu)"
        echo "   idle nodes: $(sinfo -a -h -t idle -o '%D' 2>/dev/null | paste -sd+ | bc 2>/dev/null || echo '?')"
        echo

        echo "### a GPU node in full (first found)"
        local gpu_node
        gpu_node="$(sinfo -a -h -o "%n|%G" | grep -v '|(null)' | head -1 | cut -d'|' -f1)"
        if [ -n "$gpu_node" ]; then
            scontrol show node "$gpu_node" \
                | grep -iE "NodeName|CPUTot|RealMemory|Gres=|AvailableFeatures|Partitions|State=" \
                | sed 's/^ */   /'
        else
            echo "   (no GPU nodes)"
        fi
        echo

        echo "### account / QOS"
        sacctmgr -n -p show assoc user="$USER" format=Cluster,Account,Partition,QOS,GrpTRES,MaxWall 2>/dev/null \
            | sed 's/^/   /' || echo "   (sacctmgr unavailable)"
    } > "$out" 2>&1

    # One-line summary per cluster for the terminal.
    local gpus
    gpus="$(sinfo -a -h -o "%G" 2>/dev/null | grep -v '(null)' | sort -u | paste -sd, )"
    printf "  %-8s nodes=%-5s pending=%-4s gpu=%s\n" \
        "$cluster" \
        "$(sinfo -a -h -o '%D' 2>/dev/null | paste -sd+ | bc 2>/dev/null)" \
        "$(squeue -h -t PENDING 2>/dev/null | wc -l)" \
        "${gpus:-none}"
}

if [ "$#" -gt 0 ]; then
    CLUSTERS="$*"
else
    CLUSTERS="$(discover_clusters)"
fi

echo "probing: $(echo "$CLUSTERS" | tr '\n' ' ')"
echo
for cluster in $CLUSTERS; do
    # Each cluster in a subshell so its module load cannot leak into the next.
    (
        module load "slurm/${cluster}" 2>/dev/null
        if ! command -v sinfo >/dev/null 2>&1; then
            echo "  ${cluster}: no Slurm client (module slurm/${cluster} unavailable)"
            exit 0
        fi
        probe_one "$cluster"
    )
done
echo
echo "wrote ${OUT_DIR}/<cluster>.txt"

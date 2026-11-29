#!/usr/bin/env bash
set -u

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" || exit 1
PYTHON="${PYTHON:-python3}"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"

# Algorithm 1 variants, run in parallel (one process each; they write to separate algo_1_* folders).
# Override with e.g. ALGOS="hybrid binary_search" bash run_algorithm_1.sh
ALGOS="${ALGOS:-greedy optimal hybrid binary_search}"

run_one() {
    local algo=$1
    local script="algorithm_1_${algo}.py"
    local log="$LOG_DIR/algorithm_1_${algo}_$STAMP.log"
    if [ ! -f "$script" ]; then
        echo "==> $script not found" >&2
        return 1
    fi
    echo "==> $script started (log: $log)"
    local start=$SECONDS
    # Full output goes to the log; the job's stdout gets the same lines tagged with the algorithm.
    "$PYTHON" -u "$script" 2>&1 | tee "$log" | sed -u "s/^/[$algo] /"
    local status=${PIPESTATUS[0]}
    if [ "$status" -eq 0 ]; then
        echo "==> $script finished in $((SECONDS - start))s"
    else
        echo "==> $script FAILED after $((SECONDS - start))s, see $log" >&2
    fi
    return "$status"
}

total_start=$SECONDS
pids=()
names=()
for algo in $ALGOS; do
    run_one "$algo" &
    pids+=($!)
    names+=("$algo")
done

status=0
failed=()
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { failed+=("${names[$i]}"); status=1; }
done

echo "==> all Algorithm 1 variants done in $((SECONDS - total_start))s"
if [ "$status" -ne 0 ]; then
    echo "==> failed: ${failed[*]}" >&2
fi
exit "$status"

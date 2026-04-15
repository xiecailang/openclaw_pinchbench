#!/bin/bash
# Run PinchBench (24 tasks) then SWE-bench (20 tasks) sequentially
# Usage: ./run_all_benchmarks.sh [--timeout-multiplier N]

set -e

export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://hf-mirror.com

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TIMEOUT_MULT="${TIMEOUT_MULT:-3.0}"
PINCHBENCH_EXIT=0
SWEBENCH_EXIT=0

echo "============================================"
echo " PinchBench + SWE-bench Sequential Run"
echo "============================================"
echo "Date: $(date -Iseconds)"
echo "Model: gpt-oss-120b"
echo "PinchBench tasks: 24"
echo "SWE-bench tasks: 20"
echo "Timeout multiplier: $TIMEOUT_MULT"
echo "============================================"
echo

# ═══════════════════════════════════════════════
# Phase 1: PinchBench
# ═══════════════════════════════════════════════
echo "============================================"
echo " Phase 1/2: PinchBench (24 tasks)"
echo " Started: $(date -Iseconds)"
echo "============================================"

PINCHBENCH_START=$(date +%s)

source /home/nvidia/my_project/venv/bin/activate

cd "$SCRIPT_DIR/skill"
python3 scripts/benchmark.py \
    --model "gpt-oss-120b" \
    --base-url "http://127.0.0.1:18789/v1" \
    --api-key "${OPENCLAW_API_KEY:-}" \
    --suite "all" \
    --output-dir "$SCRIPT_DIR/results" \
    --timeout-multiplier $TIMEOUT_MULT \
    --no-upload \
    --no-fail-fast \
    --verbose \
    2>&1 | tee "$SCRIPT_DIR/results/pinchbench_$(date +%Y%m%d_%H%M%S).log" || PINCHBENCH_EXIT=$?

PINCHBENCH_END=$(date +%s)
PINCHBENCH_DURATION=$((PINCHBENCH_END - PINCHBENCH_START))

echo
echo "============================================"
echo " PinchBench completed in ${PINCHBENCH_DURATION}s (exit: $PINCHBENCH_EXIT)"
echo " Finished: $(date -Iseconds)"
echo "============================================"
echo

# ═══════════════════════════════════════════════
# Phase 2: SWE-bench
# ═══════════════════════════════════════════════
echo "============================================"
echo " Phase 2/2: SWE-bench Pro (20 tasks)"
echo " Started: $(date -Iseconds)"
echo "============================================"

SWEBENCH_START=$(date +%s)

cd "$SCRIPT_DIR"

OUTPUT_DIR="$SCRIPT_DIR/swebench_results"
mkdir -p "$OUTPUT_DIR"

CONFIG="$SCRIPT_DIR/swebench_config.yaml"

# Load task list (Python only)
TASK_LIST_FILE="$OUTPUT_DIR/task_list.json"
python3 << 'PYEOF' > "$TASK_LIST_FILE"
import json, os
from datasets import load_dataset

ds = load_dataset("ScaleAI/SWE-bench_Pro", split="test", token=True)
python_tasks = [t for t in ds if t.get("repo_language") == "python"]
with open(os.environ.get("TASK_LIST_FILE", "/dev/stdout"), "w") as f:
    for i, t in enumerate(python_tasks):
        json.dump({
            "index": i,
            "instance_id": t["instance_id"],
            "repo": t["repo"],
            "problem_statement": t["problem_statement"],
            "base_commit": t["base_commit"],
            "dockerhub_tag": t.get("dockerhub_tag", ""),
            "before_repo_set_cmd": t.get("before_repo_set_cmd", ""),
            "patch": t.get("patch", ""),
        }, f)
        f.write("\n")
PYEOF

TOTAL_TASKS=$(wc -l < "$TASK_LIST_FILE")
echo "Loaded $TOTAL_TASKS Python tasks, running first 20"

TASK_NUM=0
RUN_COUNT=0
while IFS= read -r line; do
    if [ $TASK_NUM -ge 20 ]; then
        break
    fi

    INSTANCE_ID=$(echo "$line" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['instance_id'])")
    REPO=$(echo "$line" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['repo'])")

    echo ""
    echo "----------------------------------------"
    echo "SWE-bench Task $((TASK_NUM + 1))/20: $INSTANCE_ID"
    echo "Repo: $REPO"
    echo "Started: $(date -Iseconds)"
    echo "----------------------------------------"

    TASK_OUTPUT="$OUTPUT_DIR/${INSTANCE_ID}.json"
    if [ -f "$TASK_OUTPUT" ]; then
        echo "Already completed, skipping"
        TASK_NUM=$((TASK_NUM + 1))
        continue
    fi

    mini-extra swebench-single \
        --subset "ScaleAI/SWE-bench_Pro" \
        --instance "$TASK_NUM" \
        --model "openai/gpt-oss-120b" \
        --config "$CONFIG" \
        --yolo \
        --cost-limit 0 \
        --output "$TASK_OUTPUT" \
        2>&1 | tee "$OUTPUT_DIR/${INSTANCE_ID}.log" || true

    RUN_COUNT=$((RUN_COUNT + 1))
    echo "Completed: $INSTANCE_ID ($(date -Iseconds))"

    TASK_NUM=$((TASK_NUM + 1))
done < "$TASK_LIST_FILE"

SWEBENCH_END=$(date +%s)
SWEBENCH_DURATION=$((SWEBENCH_END - SWEBENCH_START))

echo
echo "============================================"
echo " SWE-bench completed in ${SWEBENCH_DURATION}s"
echo " Tasks run: $RUN_COUNT"
echo " Finished: $(date -Iseconds)"
echo "============================================"
echo

# ═══════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════
TOTAL_DURATION=$((PINCHBENCH_DURATION + SWEBENCH_DURATION))

echo "============================================"
echo " All Benchmarks Complete"
echo "============================================"
echo "PinchBench: ${PINCHBENCH_DURATION}s (exit: $PINCHBENCH_EXIT)"
echo "SWE-bench:  ${SWEBENCH_DURATION}s ($RUN_COUNT tasks)"
echo "Total:      ${TOTAL_DURATION}s"
echo "Finished:   $(date -Iseconds)"
echo "============================================"

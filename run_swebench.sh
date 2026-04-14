#!/bin/bash
# Run SWE-bench Pro tasks with gpt-oss-120b via mini-swe-agent
# Usage: ./run_swebench.sh [--num N] [--start N] [--output-dir DIR]

set -e

export HF_ENDPOINT=https://hf-mirror.com
export PATH="$HOME/.local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

NUM_TASKS=20
START_INDEX=0
OUTPUT_DIR="$SCRIPT_DIR/swebench_results"

while [[ $# -gt 0 ]]; do
    case $1 in
        --num) NUM_TASKS="$2"; shift 2 ;;
        --start) START_INDEX="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

CONFIG="$SCRIPT_DIR/swebench_config.yaml"

echo "========================================"
echo "SWE-bench Pro + gpt-oss-120b"
echo "========================================"
echo "Tasks: $START_INDEX to $((START_INDEX + NUM_TASKS - 1))"
echo "Config: $CONFIG"
echo "Output: $OUTPUT_DIR"
echo "========================================"

# Load task list (Python only)
python3 << 'PYEOF' > "$OUTPUT_DIR/task_list.json"
import json, os
from datasets import load_dataset

ds = load_dataset("ScaleAI/SWE-bench_Pro", split="test", token=True)
python_tasks = [t for t in ds if t.get("repo_language") == "python"]
# Export as JSONL with needed fields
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

TASK_LIST_FILE="$OUTPUT_DIR/task_list.json"

echo "Loaded $(wc -l < "$TASK_LIST_FILE") Python tasks"

# Run each task
TASK_NUM=0
while IFS= read -r line; do
    if [ $TASK_NUM -lt $START_INDEX ]; then
        TASK_NUM=$((TASK_NUM + 1))
        continue
    fi
    if [ $TASK_NUM -ge $((START_INDEX + NUM_TASKS)) ]; then
        break
    fi

    INSTANCE_ID=$(echo "$line" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['instance_id'])")
    REPO=$(echo "$line" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['repo'])")

    echo ""
    echo "========================================"
    echo "Task $((TASK_NUM + 1)): $INSTANCE_ID"
    echo "Repo: $REPO"
    echo "Started: $(date -Iseconds)"
    echo "========================================"

    # Create per-task output
    TASK_OUTPUT="$OUTPUT_DIR/${INSTANCE_ID}.json"
    if [ -f "$TASK_OUTPUT" ]; then
        echo "Already completed, skipping"
        TASK_NUM=$((TASK_NUM + 1))
        continue
    fi

    # Run mini-swe-agent swebench-single
    # We need to pass the task index (0-based within Python subset)
    mini-extra swebench-single \
        --subset "ScaleAI/SWE-bench_Pro" \
        --instance "$TASK_NUM" \
        --model "openai/gpt-oss-120b" \
        --config "$CONFIG" \
        --yolo \
        --cost-limit 0 \
        --output "$TASK_OUTPUT" \
        2>&1 | tee "$OUTPUT_DIR/${INSTANCE_ID}.log" || true

    echo "Completed: $INSTANCE_ID ($(date -Iseconds))"

    TASK_NUM=$((TASK_NUM + 1))
done < "$TASK_LIST_FILE"

echo ""
echo "========================================"
echo "All tasks completed"
echo "========================================"

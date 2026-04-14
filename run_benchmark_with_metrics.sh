#!/bin/bash
# PinchBench with vLLM Metrics Collection
# Usage: ./run_benchmark_with_metrics.sh [--suite SUITE] [--timeout-multiplier N]
#
# Orchestrates:
# 1. Start vLLM metrics collector in background
# 2. Run PinchBench benchmark
# 3. Stop metrics collector
# 4. Save run metadata

set -e

# Ensure uv is on PATH
export PATH="$HOME/.local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Default values
SUITE="${SUITE:-all}"
TIMEOUT_MULT="${TIMEOUT_MULT:-3.0}"
RUN_ID="run_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="$SCRIPT_DIR/results"
VLLM_METRICS_URL="http://localhost:8000/metrics"
METRICS_INTERVAL=1.0

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --suite)
            SUITE="$2"
            shift 2
            ;;
        --timeout-multiplier)
            TIMEOUT_MULT="$2"
            shift 2
            ;;
        --run-id)
            RUN_ID="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Ensure output directory exists
mkdir -p "$OUTPUT_DIR"

# Model configuration for local vLLM
# PinchBench connects to OpenClaw gateway, which proxies to vLLM
MODEL_ID="gpt-oss-120b"
OPENCLAW_BASE_URL="http://127.0.0.1:18789/v1"
OPENCLAW_API_KEY="${OPENCLAW_API_KEY:-}"
VLLM_BASE_URL="http://127.0.0.1:8000/v1"
VLLM_API_KEY="empty"
PROXY_PORT=8001

echo "========================================"
echo "PinchBench + vLLM Metrics Collection"
echo "========================================"
echo "Run ID: $RUN_ID"
echo "Model: $MODEL_ID"
echo "OpenClaw Gateway: $OPENCLAW_BASE_URL"
echo "vLLM Direct: $VLLM_BASE_URL"
echo "Usage Proxy: http://127.0.0.1:$PROXY_PORT -> $VLLM_BASE_URL"
echo "Suite: $SUITE"
echo "Timeout Multiplier: $TIMEOUT_MULT"
echo "Output: $OUTPUT_DIR"
echo "========================================"
echo

# Record start time
START_EPOCH=$(date +%s.%N)
START_ISO=$(date -Iseconds)

echo "[$(date -Iseconds)] Starting usage proxy (captures per-request token data)..."
node "$SCRIPT_DIR/usage_proxy.js" \
    --port $PROXY_PORT \
    --target 8000 \
    --output "$OUTPUT_DIR/${RUN_ID}_usage.jsonl" \
    > "$OUTPUT_DIR/${RUN_ID}_usage_proxy.log" 2>&1 &
PROXY_PID=$!
echo "[$(date -Iseconds)] Usage proxy started (PID: $PROXY_PID)"

echo "[$(date -Iseconds)] Reconfiguring OpenClaw to use usage proxy..."

# Point OpenClaw's model config to the usage proxy instead of direct vLLM
OPENCLAW_CONFIG="$HOME/.openclaw/openclaw.json"
OPENCLAW_AGENT_CONFIG="$HOME/.openclaw/agents/bench-gpt-oss-120b/agent/models.json"

# Backup configs
cp "$OPENCLAW_CONFIG" "$OPENCLAW_CONFIG.pre_benchmark"
if [ -f "$OPENCLAW_AGENT_CONFIG" ]; then
    cp "$OPENCLAW_AGENT_CONFIG" "$OPENCLAW_AGENT_CONFIG.pre_benchmark"
fi

# Preserve exec-approvals.json backup (so we can restore exec approval config)
EXEC_APPROVALS="$HOME/.openclaw/exec-approvals.json"
cp "$EXEC_APPROVALS" "$EXEC_APPROVALS.pre_benchmark" 2>/dev/null || true

# Switch to proxy
sed -i "s|http://127.0.0.1:8000/v1|http://127.0.0.1:${PROXY_PORT}/v1|g" "$OPENCLAW_CONFIG"
if [ -f "$OPENCLAW_AGENT_CONFIG" ]; then
    sed -i "s|http://127.0.0.1:8000/v1|http://127.0.0.1:${PROXY_PORT}/v1|g" "$OPENCLAW_AGENT_CONFIG"
fi

# Restart OpenClaw gateway to pick up new config
echo "[$(date -Iseconds)] Restarting OpenClaw gateway..."
# Kill openclaw processes without matching ourselves
ps aux | grep '[o]penclaw' | awk '{print $2}' | xargs kill -9 2>/dev/null || true
sleep 3
nohup openclaw gateway > "$OUTPUT_DIR/${RUN_ID}_openclaw.log" 2>&1 &
OPENCLAW_PID=$!
sleep 5

echo "[$(date -Iseconds)] Starting vLLM metrics collector..."

# Start metrics collector in background (collects from vLLM directly)
METRICS_LOG="$OUTPUT_DIR/${RUN_ID}_metrics_collector.log"
python3 "$SCRIPT_DIR/collect_vllm_metrics.py" \
    --output-dir "$OUTPUT_DIR" \
    --run-id "$RUN_ID" \
    --endpoint "$VLLM_METRICS_URL" \
    --interval $METRICS_INTERVAL \
    > "$METRICS_LOG" 2>&1 &

METRICS_PID=$!
echo "[$(date -Iseconds)] Metrics collector started (PID: $METRICS_PID)"
echo "  Log: $METRICS_LOG"

# Wait a moment for collector to initialize
sleep 2

# Check if collector is running
if ! kill -0 $METRICS_PID 2>/dev/null; then
    echo "ERROR: Metrics collector failed to start!"
    cat "$METRICS_LOG"
    exit 1
fi

echo
echo "[$(date -Iseconds)] Starting PinchBench..."

# Run PinchBench (connects to OpenClaw gateway)
cd "$SCRIPT_DIR/skill"
PINCHBENCH_EXIT_CODE=0
source /home/nvidia/my_project/venv/bin/activate
python3 scripts/benchmark.py \
    --model "$MODEL_ID" \
    --base-url "$OPENCLAW_BASE_URL" \
    --api-key "$OPENCLAW_API_KEY" \
    --suite "$SUITE" \
    --output-dir "$OUTPUT_DIR" \
    --timeout-multiplier $TIMEOUT_MULT \
    --no-upload \
    --verbose \
    2>&1 | tee "$OUTPUT_DIR/${RUN_ID}_pinchbench.log" || PINCHBENCH_EXIT_CODE=$?

# Record end time
END_EPOCH=$(date +%s.%N)
END_ISO=$(date -Iseconds)

echo
echo "[$(date -Iseconds)] PinchBench completed (exit code: $PINCHBENCH_EXIT_CODE)"

# Stop metrics collector
echo "[$(date -Iseconds)] Stopping metrics collector..."
kill -TERM $METRICS_PID 2>/dev/null || true
wait $METRICS_PID 2>/dev/null || true

# Stop usage proxy
echo "[$(date -Iseconds)] Stopping usage proxy..."
kill -TERM $PROXY_PID 2>/dev/null || true
wait $PROXY_PID 2>/dev/null || true

# Restore OpenClaw configs
echo "[$(date -Iseconds)] Restoring OpenClaw configs..."
cp "$OPENCLAW_CONFIG.pre_benchmark" "$OPENCLAW_CONFIG"
if [ -f "$OPENCLAW_AGENT_CONFIG.pre_benchmark" ]; then
    cp "$OPENCLAW_AGENT_CONFIG.pre_benchmark" "$OPENCLAW_AGENT_CONFIG"
fi

# Restore exec-approvals.json from backup
if [ -f "$EXEC_APPROVALS.pre_benchmark" ]; then
    cp "$EXEC_APPROVALS.pre_benchmark" "$EXEC_APPROVALS"
    echo "[$(date -Iseconds)] Restored exec-approvals config"
fi

rm -f "$OPENCLAW_CONFIG.pre_benchmark" "$OPENCLAW_AGENT_CONFIG.pre_benchmark" "$EXEC_APPROVALS.pre_benchmark"

# Restart OpenClaw with original config
echo "[$(date -Iseconds)] Restarting OpenClaw gateway with original config..."
ps aux | grep '[o]penclaw' | awk '{print $2}' | xargs kill -9 2>/dev/null || true
sleep 3
nohup openclaw gateway > /dev/null 2>&1 &

# Calculate duration
DURATION=$(echo "$END_EPOCH - $START_EPOCH" | bc)

echo
echo "========================================"
echo "Collection Complete"
echo "========================================"
echo "Duration: ${DURATION}s"
echo "Results directory: $OUTPUT_DIR"
echo
echo "Output files:"
ls -lh "$OUTPUT_DIR/${RUN_ID}"* 2>/dev/null || echo "  (no files found)"

# Save run metadata
METADATA_FILE="$OUTPUT_DIR/${RUN_ID}_metadata.json"
cat > "$METADATA_FILE" <<EOF
{
  "run_id": "$RUN_ID",
  "model": "$MODEL_ID",
  "base_url": "$OPENCLAW_BASE_URL",
  "suite": "$SUITE",
  "timeout_multiplier": $TIMEOUT_MULT,
  "start_time": "$START_ISO",
  "end_time": "$END_ISO",
  "duration_seconds": $DURATION,
  "pinchbench_exit_code": $PINCHBENCH_EXIT_CODE,
  "output_dir": "$OUTPUT_DIR",
  "files": {
    "metrics_jsonl": "$OUTPUT_DIR/${RUN_ID}_vllm_metrics.jsonl",
    "metrics_summary": "$OUTPUT_DIR/${RUN_ID}_metrics_summary.json",
    "usage_jsonl": "$OUTPUT_DIR/${RUN_ID}_usage.jsonl",
    "pinchbench_log": "$OUTPUT_DIR/${RUN_ID}_pinchbench.log",
    "metrics_collector_log": "$METRICS_LOG"
  }
}
EOF

echo
echo "Metadata saved to: $METADATA_FILE"

exit $PINCHBENCH_EXIT_CODE
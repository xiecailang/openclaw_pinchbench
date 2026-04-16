#!/bin/bash
# Start vLLM gpt-oss-120b server
# Usage: ./start_vllm.sh

set -e

CONTAINER_NAME="vllm-gpt-oss-120b"
IMAGE="nvcr.io/nvidia/vllm:26.03-py3"
MODEL_PATH="/home/nvidia/my_project/gpt-oss-120b/openai-mirror/gpt-oss-120b"
HOST_PORT=8000
TIKTOKEN_DIR="/home/nvidia/my_project/tiktoken_encodings"

# Check if container already exists
if sudo docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "Container ${CONTAINER_NAME} exists. Starting..."
    sudo docker start "$CONTAINER_NAME"
else
    echo "Creating new container ${CONTAINER_NAME}..."
    sudo docker run -d \
        --name "$CONTAINER_NAME" \
        --gpus all \
        --network bridge \
        -p ${HOST_PORT}:8000 \
        -v ${MODEL_PATH}:${MODEL_PATH} \
        -v ${TIKTOKEN_DIR}:/workspace/tiktoken_encodings \
        "$IMAGE" \
        vllm serve "$MODEL_PATH" \
            --port 8000 \
            --trust-remote-code \
            --enable-prefix-caching \
            --enable-prompt-tokens-details
fi

# Wait for server to be ready
echo "Waiting for vLLM server to be ready..."
for i in $(seq 1 600); do
    if curl -sf http://127.0.0.1:${HOST_PORT}/v1/models > /dev/null 2>&1; then
        echo "vLLM server is ready on port ${HOST_PORT}"
        echo "Model endpoint: http://127.0.0.1:${HOST_PORT}/v1"
        exit 0
    fi
    if [ $((i % 30)) -eq 0 ]; then
        echo "  Still waiting... ($((i * 2))s elapsed)"
    fi
    sleep 2
done

echo "ERROR: vLLM server did not become ready within 20 minutes"
echo "Check logs with: sudo docker logs ${CONTAINER_NAME}"
exit 1

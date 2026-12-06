#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the absolute path of the pinned FP8 snapshot}"
[[ "$MODEL_DIR" = /* && -r "$MODEL_DIR/config.json" && -r "$MODEL_DIR/model.safetensors.index.json" ]] || { echo 'Incomplete or invalid model path' >&2; exit 1; }
exec docker run --rm --pull=never --restart=no --name qwen4-spark \
  --gpus device=0 --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=2048 --shm-size=2g \
  --cgroup-parent=qwen4native.slice --memory=82000000000 --memory-swap=82000000000 \
  -p 127.0.0.1:8000:8000 --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  --entrypoint vllm vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 serve \
  /model \
  --served-model-name \
  Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size \
  1 \
  --max-model-len \
  524288 \
  --max-num-seqs \
  2 \
  --max-num-batched-tokens \
  2048 \
  --kv-cache-memory-bytes \
  8000000000 \
  --enforce-eager \
  --disable-flashinfer-autotune \
  --kv-cache-dtype \
  fp8 \
  --attention-config.indexer_kv_dtype \
  fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser \
  qwen4 \
  --reasoning-parser \
  qwen4 \
  --load-format \
  safetensors \
  --safetensors-load-strategy \
  lazy \
  --engram-config \
  '{"disk_offload":true}' \
  --speculative-config \
  '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'

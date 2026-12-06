# Serving Qwen4-35B-A3B with vLLM on NVIDIA DGX Spark

A single-GB10 setup for **[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)**. The `-FP8` suffix is intentional: this is the tested checkpoint and API ID, not a recipe for the unsuffixed weights. The model stays on local NVMe; Docker runs the pinned ARM64 vLLM engine and systemd owns its lifecycle.

## Quickstart: already installed

Do not start a second engine or reinstall the unit. On the Spark, check `systemctl status qwen4-vllm.service`. From a client, set `BASE` to the actual bound address; the fresh-install example below binds **only loopback**. Run the following in Bash:

```bash
BASE=${BASE:-http://127.0.0.1:8000}
ready=false
for ((i=0; i<120; i++)); do
  if curl -fsS --max-time 2 "$BASE/health" >/dev/null 2>&1; then ready=true; break; fi
  sleep 5
done
if "$ready"; then
  curl -fsS --max-time 10 "$BASE/v1/models" && printf '\n'
  curl -fsS --max-time 90 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen/Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Reply only with SPARK-OK"}],"reasoning_effort":"none","max_tokens":32}'
else
  printf 'Readiness deadline reached; inspect the unit before restarting.\n' >&2
  false
fi
```

### Startup delay: when is vLLM ready?

Two measured service starts reached HTTP readiness after **83 seconds each**. Neither was a cleared-cache test. After a separate host reboot the first LAN connection was refused, then `/health` returned 200 and a real completion succeeded without a manual start or automatic restart. That request took **3.14 seconds after readiness**. The cold boot-to-ready interval was not established. An active unit alone does not mean the model can serve requests.

If the first connection is refused, check the bind address, wait and probe again. If the deadline expires or restarts increase, inspect `systemctl show qwen4-vllm.service -p ActiveState -p Result -p NRestarts` and `journalctl -b -u qwen4-vllm.service -o short-monotonic`. Look for the *first* failure: port or GPU already occupied, unreadable/incomplete snapshot, unsupported kernel, or cgroup limit failure. Do not mask failures by increasing timeouts or removing memory limits. To measure a cold boot, record boot-relative unit start, first HTTP 200 and first successful completion on the same boot, without manually starting the unit.

## Fresh install on a dedicated Spark

These are sanitized examples, **not an upgrade procedure for an existing deployment**. The included launcher preserves the recorded engine arguments; it is not the installed wrapper with its site-specific pre-load checks. Have Docker with NVIDIA GPU support, cgroup v2 with the systemd driver, local NVMe space for the complete snapshot and image, and no competing GPU workload. Confirm `nvidia-smi`, `docker info --format '{{.CgroupDriver}} {{.CgroupVersion}}'` (expected `systemd 2`), and that port 8000 and the unit/container names are unused. Do not overwrite an existing unit. Tested post-reboot driver: `580.196.07`.

1. Reuse an existing verified snapshot, or stage it using the Hugging Face CLI. Keep its original safetensors files on local NVMe: the lazy loader needs stable file-backed mappings for Engram disk mode. The launch permits model-supplied code; review and trust the pinned revision before running.

```bash
MODEL_DIR=/srv/models/Qwen4-35B-A3B-FP8/7e689cc8aa1658cac9c3186dacd502852f312385
# Fresh installation only; the staging account must have write access here.
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 7e689cc8aa1658cac9c3186dacd502852f312385 --local-dir "$MODEL_DIR"
docker pull --platform linux/arm64 vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
```

2. From this repository on the new host, set `MODEL_DIR` to the absolute snapshot directory. Install the examples and start the service. Enable at boot only after inference works.

```bash
: "${MODEL_DIR:?Set the absolute snapshot path first}"
sudo install -D -m 0755 run.sh /usr/local/libexec/qwen4-spark/run.sh
sudo install -m 0644 qwen4native.slice qwen4-vllm.service /etc/systemd/system/
printf 'MODEL_DIR="%s"\n' "$MODEL_DIR" | sudo tee /etc/qwen4-spark.conf >/dev/null
sudo systemctl daemon-reload
sudo systemctl start qwen4-vllm.service
# Run the quickstart probe above before enabling autostart.
```

After a successful completion: `sudo systemctl enable qwen4-vllm.service`. Use SSH forwarding or an authenticated access layer for remote clients; do not expose the unauthenticated API publicly.

## Why these settings?

| Setting | Tested value and reason |
|---|---|
| Weight and auxiliary-table loading | FP8 safetensors, lazy mapping, Engram disk offload; do not substitute GGUF or an eager byte-copy loader. |
| KV cache and indexer | Both FP8; fixed KV reservation of 8,000,000,000 bytes. Other Blackwell kernel recipes need not support GB10. |
| Context and batching | 524,288 total tokens; 2 scheduled sequences; 2,048 tokens per batch. Two scheduled requests do not imply two full windows fit. |
| Speculation | One MTP draft token, with shared index; acceptance demonstrates use, not a guaranteed speedup. |
| Memory | Service-only slice: 36 GB reclaim threshold, 82 GB hard cgroup limit, zero swap. GB10 uses unified memory: cgroup counters alone do not bound all GPU allocations. Do not add host and GPU measurements together. |

## Measured capacity and limitations

On the recorded service restart: native tool call and result, image recognition, streaming with one and two clients, and **5/5 retrieval checks at 520,125 actual input tokens** passed with 4,096 tokens reserved for output. Runtime estimated 1.23 full windows; two simultaneous full windows were not validated. The lowest sampled host MemAvailable was 71,243,857,920 bytes; peak sampled GPU allocation was 48,663 MiB. These are observations of that run, not sizing guarantees. No general tokens/second or cold-boot latency claim is made.

## Stop or roll back

For this fresh-install example, `sudo systemctl disable --now qwen4-vllm.service` stops serving and disables boot startup; it does not delete the checkpoint or image. Before replacing an existing deployment, preserve its own launcher, unit, slice, configuration, image digest and snapshot. To revert, stop the new engine, restore the previous files and enabled state, reload systemd, then verify the prior model with a real completion. Do not run both engines concurrently. A restore of these public example files was not rehearsed on the reference host.

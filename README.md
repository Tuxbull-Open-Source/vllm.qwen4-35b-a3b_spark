# Serve Qwen4-35B-A3B with vLLM on NVIDIA DGX Spark

Run [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on a single DGX Spark and send it a chat request at `http://127.0.0.1:8000`. This recipe uses the **FP8 checkpoint**, an ARM64 Docker image, and a systemd service. You choose where to store the weights. The service does not download them at startup.

## 1. Check the Spark

Run these commands on the Spark. You need Docker with NVIDIA GPU support, a driver compatible with the pinned image, and cgroup v2 with the systemd driver. Use a local NVMe filesystem with space for the entire snapshot, and check that Docker's data filesystem has room for the image.

```bash
nvidia-smi
docker info --format '{{.CgroupDriver}} {{.CgroupVersion}}'  # expected: systemd 2
ss -ltn 'sport = :8000'                                    # no listener expected
```

**If Ollama is installed**, it can stay installed. Run `ollama ps` to see whether it has a model loaded. Ollama and vLLM use the same physical memory on a Spark even when they listen on different ports. If you need that memory for vLLM, let active requests finish, then use `ollama stop MODEL` with the exact model name from `ollama ps`. There is no need to uninstall Ollama or disable its service. Check other GPU workloads for the same reason.

## 2. Prepare the checkpoint and engine

Run the following in Bash. If you already have this exact revision as a **self-contained directory** of weights and configuration, set `MODEL_DIR` to its absolute path and skip `hf download`. A Hugging Face cache snapshot containing symlinks to an external `blobs/` directory is not self-contained: those links will not resolve inside a container that mounts only the snapshot.

```bash
git clone https://github.com/Tuxbull-Open-Source/vllm.qwen4-35b-a3b_spark.git
cd vllm.qwen4-35b-a3b_spark
REV=7e689cc8aa1658cac9c3186dacd502852f312385
MODEL_DIR="$HOME/models/Qwen4-35B-A3B-FP8/$REV"  # choose a local NVMe path
hf download Qwen/Qwen4-35B-A3B-FP8 --revision "$REV" --local-dir "$MODEL_DIR"
```

Download the engine separately, even if the weights are already present. Check GPU access inside the image before installing the service:

```bash
IMAGE=vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67
docker pull --platform linux/arm64 "$IMAGE"
docker run --rm --gpus device=0 --entrypoint nvidia-smi "$IMAGE" -L
```

The launcher mounts the weights read-only and enables `--trust-remote-code`. Review the pinned model revision before running it; a read-only mount prevents modification of the weights, not execution of model code.

## 3. Install and start the service

From the cloned repository, in the same shell, install the supplied launcher and units. These commands are for a **new installation**. If `qwen4-vllm.service`, `qwen4native.slice`, `/etc/qwen4-spark.conf`, or the container name `qwen4-spark` already belongs to another deployment, do not overwrite it.

```bash
: "${MODEL_DIR:?Set the absolute path to the FP8 checkpoint}"
sudo install -D -m 0755 run.sh /usr/local/libexec/qwen4-spark/run.sh
sudo install -m 0644 qwen4native.slice qwen4-vllm.service /etc/systemd/system/
printf 'MODEL_DIR="%s"\n' "$MODEL_DIR" | sudo tee /etc/qwen4-spark.conf >/dev/null
sudo systemctl daemon-reload
sudo systemctl start qwen4-vllm.service
```

## Startup delay: when is vLLM ready?

`systemctl start` can return while vLLM is still loading weights and initializing its inference engine. A refused connection during that interval does not by itself mean the service failed. Startup time depends on storage, filesystem cache and competing workloads. Follow initialization with `journalctl -fu qwen4-vllm.service`, or use this bounded readiness check on the Spark:

```bash
curl --fail --silent --show-error --retry 60 --retry-connrefused \
  --retry-delay 5 --retry-max-time 300 --max-time 5 http://127.0.0.1:8000/health
```

After `/health` succeeds, check that `/v1/models` lists `Qwen/Qwen4-35B-A3B-FP8`, then send a chat request. A successful response contains the generated reply under `choices[0].message.content`.

```bash
curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models
curl -fsS --max-time 90 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"Say hello in one sentence."}],"reasoning_effort":"none","max_tokens":32}'
```

If you want the service to start at boot, run `sudo systemctl enable qwen4-vllm.service` after the chat request succeeds. The API binds only to loopback. For access from another machine, use an SSH tunnel or an authenticated proxy rather than publishing an unauthenticated port.

## If startup fails

| Symptom | What to check |
|---|---|
| Health check times out | Run `systemctl show qwen4-vllm.service -p ActiveState -p Result -p NRestarts` and `journalctl -b -u qwen4-vllm.service`. If the restart count rises, find the first engine or Docker error rather than repeatedly restarting. |
| Port already allocated | Use `ss -ltnp 'sport = :8000'` to identify the listener. Resolve the conflict before starting a second server. |
| Model file not found | Verify `MODEL_DIR` in `/etc/qwen4-spark.conf`, the revision, and that every safetensors shard is readable through the read-only mount. |
| GPU unavailable or out of memory | Repeat the container GPU check above. Check for resident models or concurrent GPU jobs before changing memory limits. |

## Configuration and shutdown

[`run.sh`](run.sh) sets a **524,288-token context ceiling**, two scheduler sequences, an 8 GB FP8 KV cache, FP8 indexer cache, disk-backed Engram tables and one MTP draft token. These are configuration values, not throughput or capacity guarantees. Two scheduler slots do not guarantee that two full-length requests fit at once.

[`qwen4native.slice`](qwen4native.slice) sets a 36 GB memory-pressure threshold, an 82 GB hard cgroup limit and no swap for the worker. DGX Spark uses unified memory; those limits do not reserve GPU capacity for other applications.

To stop serving, run `sudo systemctl stop qwen4-vllm.service`. To also turn off boot startup, use `sudo systemctl disable --now qwen4-vllm.service`. Neither command removes the checkpoint or image.

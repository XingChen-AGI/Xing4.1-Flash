# Xing4.1-Flash SGLang Deployment Guide

English | [简体中文](Xing4.1-Flash_SGLang部署文档.md)

> Note: SGLang support for Xing4.1-Flash is still in PR stage ([sgl-project/sglang#63234](https://github.com/sgl-project/sglang/pull/63234)) and has not been merged into upstream `main` yet, so the code must be installed from the PR branch source. Once the PR is merged, upstream `main` can be used directly.

---

## 1. Image Selection and Environment Preparation

Use the **official SGLang image** (for example `lmsysorg/sglang:latest`, or an official/custom image matching the branch you check out). The image already includes CUDA, PyTorch, FlashInfer, sgl-kernel, and other runtime dependencies.

> The official image may not include `git`. If `git clone` is unavailable inside the container, clone the repository on the **host** first and mount it into the container.

### 1.1 Prepare the PR branch source on the host

```bash
# Run on the host
git clone https://github.com/sgl-project/sglang.git
cd sglang

# Before the PR is merged, fetch the PR branch directly
git fetch origin pull/63234/head:feat/xing4.1-flash
git checkout feat/xing4.1-flash

# Verify that the adaptation code exists
grep -n "Xing4_1Flash" python/sglang/srt/hf_transformers/config.py \
  python/sglang/srt/hf_transformers/common.py
cd ..
```

If the container already has `git` and can access GitHub, the commands above can also be run inside the container.

### 1.2 Start the container with source and model mounts

```bash
docker run -it --gpus all --ipc=host --shm-size=16g \
  -v $(pwd)/sglang:/workspace/sglang \
  -v /path/to/models:/models \
  --entrypoint /bin/bash \
  lmsysorg/sglang:latest
```

Notes:

- `--gpus all`: use all GPUs (for single-node 8-GPU deployments);
- `--ipc=host` and `--shm-size`: recommended for multi-GPU / multi-process serving;
- Mounts the SGLang source to `/workspace/sglang` inside the container;
- Mounts the model directory to `/models` inside the container (`MODEL_PATH` below uses the container path).

### 1.3 Install from source inside the container (editable)

```bash
cd /workspace/sglang

export SGLANG_RUST_BUILD_MODE=auto

# The official image already provides runtime dependencies.
# Use --no-deps to avoid replacing PyTorch / FlashInfer / sgl-kernel in the image.
# Add --no-build-isolation if build isolation requires network access.
python3 -m pip install -e "python" --no-deps --no-build-isolation
```

Verify where SGLang is loaded from:

```bash
python3 -c "import sglang; print(sglang.__file__, sglang.__version__)"
```

Make sure `sglang.__file__` points to `/workspace/sglang/python/...` (the mounted source), not the original site-packages installation inside the image.

> For a reusable image, create a Dockerfile based on the official image: `COPY sglang /workspace/sglang`, then run the same `pip install -e "python" --no-deps --no-build-isolation`. This avoids installing again at runtime and does not require `git` inside the image.

---

## 2. Start the Service

### 2.1 Complete command

Run inside the container (or save as a startup script):

```bash
export MODEL_PATH=/models/xing4.1-flash
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_RUST_BUILD_MODE=auto

# Example multi-GPU NCCL settings; adjust to the actual network interface on your machine.
# If NVLink fabric errors occur, disable CUMEM/NVLS.
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export NCCL_CUMEM_ENABLE=0
export NCCL_NVLS_ENABLE=0

sglang serve --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name xing4_1_flash \
  --tp-size 8 \
  --dtype bfloat16 \
  --context-length 262144 \
  --mem-fraction-static 0.85 \
  --max-running-requests 32 \
  --reasoning-parser xing4_0 \
  --tool-call-parser xing4_0 \
  --enable-metrics
```

### 2.2 Parameter descriptions

| Parameter | Description |
|---|---|
| `--model-path` | Path to the Xing4.1-Flash checkpoint (container path) |
| `--served-model-name xing4_1_flash` | Public model name; the `model` field in requests must match it |
| `--tp-size 8` | Tensor parallelism across 8 GPUs on a single node; recommended for 285B-class weights |
| `--dtype bfloat16` | Compute/weight precision |
| `--context-length 262144` | Context length; adjust according to GPU memory and workload |
| `--mem-fraction-static 0.85` | Static GPU memory fraction; lower it if OOM occurs |
| `--max-running-requests 32` | Maximum concurrent requests; tune for memory and load |
| `--reasoning-parser xing4_0` | Xing4-family reasoning parser (stable name) |
| `--tool-call-parser xing4_0` | Xing4-family tool-call parser (stable name) |
| `--trust-remote-code` | Allow loading tokenizer/chat template files from the checkpoint |
| `--enable-metrics` | Enable Prometheus metrics (optional) |

> Important: In the SGLang source PR, the parser name is `xing4_0`; **do not use `xing4_1_flash`**. Explicit parser flags also bypass automatic parser detection.

### 2.3 Thinking and Tool Calling

- The checkpoint's `chat_template.jinja` enables thinking by default;
- Disable thinking per request with:

```json
"chat_template_kwargs": {"enable_thinking": false}
```

- Change the server-side default with:

```bash
--default-chat-template-kwargs '{"enable_thinking": false}'
```

- Override the checkpoint chat template with:

```bash
--chat-template /path/to/chat_template.jinja
```

- Tool calls are parsed by `--tool-call-parser xing4_0`, supporting JSON, name+JSON, and tag formats inside `<tool_call>...</tool_call>`.

---

## 3. Verify the Service

### 3.1 List models

```bash
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

### 3.2 Chat request (thinking disabled)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "xing4_1_flash",
    "messages": [{"role": "user", "content": "Introduce yourself in one sentence."}],
    "max_tokens": 128,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | python3 -m json.tool
```

### 3.3 Chat request (thinking enabled)

Remove `chat_template_kwargs`; reasoning content and final content should be correctly separated by the `xing4_0` reasoning parser.

### 3.4 Check startup logs

Confirm that:

- The model architecture is recognized successfully, without errors such as `Xing4_1FlashForCausalLM` being unsupported;
- The server is listening on `0.0.0.0:8000`;
- If logs still show `Xing4_1FlashForCausalLM` as the architecture, the loaded code is not the PR branch source; check `sglang.__file__` and branch contents.

---

## 4. Troubleshooting

| Symptom | Possible Cause | Resolution |
|---|---|---|
| `Model architecture Xing4_1FlashForCausalLM is not supported` | The environment is not using the PR branch code | Verify the branch includes PR #63234 and that editable install targets the serving environment; check `sglang.__file__` |
| Config loading failure or attempts to load missing `configuration_xing4_1_flash.py` | Adaptation code not active or mixed environments | Ensure `sglang` comes from the mounted source and reinstall in editable mode |
| Auto parser detection fails or parser is `None` | No explicit parser flags and template auto-detection unavailable | Add `--reasoning-parser xing4_0 --tool-call-parser xing4_0` explicitly |
| `git: command not found` in container | Official image does not include git | Clone on host and mount with `-v`, or COPY source into a custom image |
| NCCL/CUDA NVLink fabric or unhandled cuda error | Abnormal NVLink fabric driver state | Set `NCCL_CUMEM_ENABLE=0` and `NCCL_NVLS_ENABLE=0` |
| Out-of-memory (OOM) | Context/concurrency/memory fraction too high | Lower `--context-length`, `--mem-fraction-static`, `--max-running-requests`; ensure TP=8 |
| Missing Python dependencies | Base image environment incomplete | Use the full official SGLang image or preinstall dependencies per `python/pyproject.toml` |
| `pip install -e "python"` build failure | Missing build tools or no network in image | Use `--no-deps --no-build-isolation`; build an image from `docker/Dockerfile` if needed |

---

## 5. References

- SGLang repository: `https://github.com/sgl-project/sglang`
- Adaptation PR: `https://github.com/sgl-project/sglang/pull/63234`

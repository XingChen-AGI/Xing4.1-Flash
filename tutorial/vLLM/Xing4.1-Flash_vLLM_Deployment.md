# Xing4.1-Flash vLLM Deployment Guide

English | [简体中文](Xing4.1-Flash_vLLM部署文档.md)

> Deployment method: vLLM main repository + `vllm-xing4-plugin` plugin, without modifying vLLM source code.

---

## 1. Image Selection and Notes

Use the **official vLLM image** (for example `vllm/vllm-openai:latest`, or an official image matching the vLLM main/nightly version supported by the plugin). The plugin contains no custom CUDA kernels and only needs to be installed into the same Python environment as vLLM.

> **Important: The official vLLM image does not include `git` by default.**
> Do not run `git clone` inside the container. Fetch the plugin source on the **host** first, then pass it into the container via a bind mount or build a custom image.

---

## 2. Get the Plugin Source (on the Host)

```bash
# Run on the host. The official vLLM image has no git, so clone outside the container.
git clone -b feat/xing4.1-flash https://github.com/XingChen-AGI/xing4-vllm-plugin.git xing4-vllm-plugin
```

If you already have the plugin repository, make sure the `feat/xing4.1-flash` branch is checked out and up to date.

---

## 3. Start the Container and Install the Plugin

### 3.1 Option 1: Mount the plugin directory and install inside the container (recommended)

```bash
docker run -it --gpus all --ipc=host --shm-size=16g \
  -v $(pwd)/xing4-vllm-plugin:/workspace/xing4-vllm-plugin \
  -v /path/to/models:/models \
  -p 8000:8000 \
  --entrypoint /bin/bash \
  vllm/vllm-openai:latest
```

Inside the container:

```bash
# Remove the legacy package if it was installed previously, avoiding stale entry points
python3 -m pip uninstall -y vllm-xing4_0-plugin

# Install the plugin into the same Python environment as vLLM
python3 -m pip install -e /workspace/xing4-vllm-plugin --no-deps

# Verify that the entry points are visible
python3 -c "from importlib.metadata import entry_points; \
print([(e.name, e.value) for e in entry_points(group='vllm.general_plugins')])"
```

The output should include:

```text
('xing4_0', 'vllm_xing4_plugin.xing4_0:register')
('xing4_1_preview', 'vllm_xing4_plugin.xing4_1.preview:register')
('xing4_1_flash', 'vllm_xing4_plugin.xing4_1.flash:register')
```

`--no-deps` prevents replacing the vLLM installation and dependencies already present in the image. If the legacy package is not uninstalled, stale entry points may cause module loading errors.

### 3.2 Option 2: Build a custom image containing the plugin (recommended for production reuse)

Create a Dockerfile on the host (no `git` required inside the image):

```dockerfile
FROM vllm/vllm-openai:latest
COPY xing4-vllm-plugin /opt/xing4-vllm-plugin
RUN python3 -m pip install --no-deps /opt/xing4-vllm-plugin
```

Build and run:

```bash
docker build -t vllm-xing4-flash:latest .
docker run -d --gpus all --ipc=host --shm-size=16g \
  -v /path/to/models:/models \
  -p 8000:8000 \
  vllm-xing4-flash:latest \
  vllm serve /models/xing4.1-flash \
    --served-model-name xing4_1_flash \
    --tensor-parallel-size 8 \
    --max-num-seqs 32 \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.85 \
    --dtype bfloat16 \
    --trust-remote-code \
    --tokenizer-mode hf \
    --enable-auto-tool-choice \
    --reasoning-parser xing4_0 \
    --tool-call-parser xing4_0 \
    --host 0.0.0.0 \
    --port 8000
```

> Note: The default entrypoint of `vllm/vllm-openai` is `vllm serve`. When overriding the command, pass the full `vllm serve ...` command. Choose an image tag compatible with the plugin version.

---

## 4. Start the Service

Run inside the container/environment where the plugin is installed:

```bash
export MODEL_PATH=/models/xing4.1-flash

# Example multi-GPU NCCL settings; adjust to the actual network interface on your machine.
# If NVLink fabric errors occur, disable CUMEM/NVLS.
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export NCCL_CUMEM_ENABLE=0
export NCCL_NVLS_ENABLE=0

export VLLM_LOGGING_LEVEL=INFO
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

vllm serve "${MODEL_PATH}" \
  --served-model-name xing4_1_flash \
  --tensor-parallel-size 8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16 \
  --trust-remote-code \
  --tokenizer-mode hf \
  --enable-auto-tool-choice \
  --reasoning-parser xing4_0 \
  --tool-call-parser xing4_0 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --host 0.0.0.0 \
  --port 8000
```

### 4.1 Parameter descriptions

| Parameter | Description |
|---|---|
| `--served-model-name xing4_1_flash` | Public model name; the `model` field in requests must match it |
| `--tensor-parallel-size 8` | Tensor parallelism across 8 GPUs on a single node; recommended for 285B-class weights |
| `--max-num-seqs 32` | Maximum concurrent sequences; tune for memory and load |
| `--max-model-len 262144` | Context length; adjust according to GPU memory and workload |
| `--gpu-memory-utilization 0.85` | GPU memory utilization; lower it if OOM occurs |
| `--dtype bfloat16` | Compute/weight precision |
| `--trust-remote-code` | Allow loading tokenizer/chat template files from the checkpoint |
| `--tokenizer-mode hf` | Use the tokenizer and chat template shipped with the checkpoint |
| `--enable-auto-tool-choice` | Enable automatic tool calling |
| `--reasoning-parser xing4_0` | Xing4-family reasoning parser (stable name) |
| `--tool-call-parser xing4_0` | Xing4-family tool-call parser (stable name) |
| `--default-chat-template-kwargs '{"enable_thinking": true}'` | Enable thinking by default (the Xing4.1 template already defaults to enabled; keeping it is compatible) |

Additional notes:

- `xing4_0` is the stable family parser name and works for all Xing4 versions; `xing4_1_flash` is also registered as a version alias, so `--reasoning-parser xing4_1_flash --tool-call-parser xing4_1_flash` also works;
- The plugin enables thinking by default for `xing4_0` / `xing4_1_flash`; `--default-chat-template-kwargs` may be omitted;
- If `VLLM_PLUGINS` allowlist is set, include `xing4_1_flash` (entry-point name);
- On some nightly images, if automatic NUMA binding triggers an assertion failure, add `--no-numa-bind`.

### 4.2 Check startup logs

Look for plugin registration logs such as:

```text
vllm-xing4-plugin[xing4_0]: ...
vllm-xing4-plugin[xing4_1_flash]: registered support for model_type xing4_1_flash ...
```

There should be no errors such as `Invalid model type xing4_1_flash`, `auto_map` loading failure, or missing `configuration_xing4_1_flash.py`.

---

## 5. Verify the Service

### 5.1 List models

```bash
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

### 5.2 Chat request (thinking disabled)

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

### 5.3 Chat request (thinking enabled)

Remove `chat_template_kwargs`; reasoning content and final content should be correctly separated by the `xing4_0` reasoning parser.

### 5.4 Tool calling verification

Pass `tools` definitions in the request and verify that `tool_calls` are parsed correctly; JSON, name+JSON, and tag formats inside `<tool_call>...</tool_call>` are supported.

---

## 6. Troubleshooting

| Symptom | Possible Cause | Resolution |
|---|---|---|
| `git: command not found` in container | Official vLLM image has no git | Clone the plugin on the host and mount it with `-v`, or build a custom image as in section 3.2 |
| `Invalid model type xing4_1_flash` or attempts to load missing `configuration_xing4_1_flash.py` | Plugin not installed in the current environment or entry points not visible | Run `python3 -m pip install -e /workspace/xing4-vllm-plugin --no-deps` inside the container and check the entry-point list |
| Plugin loading error about missing legacy module | Stale metadata from `vllm-xing4_0-plugin` | Run `python3 -m pip uninstall -y vllm-xing4_0-plugin` and reinstall the plugin |
| No plugin registration logs; model fails as unknown architecture | `VLLM_PLUGINS` allowlist does not include the plugin | Add `xing4_1_flash` to `VLLM_PLUGINS` or unset the variable |
| `--reasoning-parser` / `--tool-call-parser` reports unsupported | Plugin not loaded or typo | Use `xing4_0` or `xing4_1_flash` and confirm entry points are loaded |
| NCCL/CUDA NVLink fabric or unhandled cuda error | Abnormal NVLink fabric driver state | Set `NCCL_CUMEM_ENABLE=0` and `NCCL_NVLS_ENABLE=0` |
| Out-of-memory (OOM) | Context/concurrency/memory utilization too high | Lower `--max-model-len`, `--gpu-memory-utilization`, `--max-num-seqs`; ensure TP=8 |
| NUMA wrapper assertion failure at startup | Nightly automatic NUMA binding race | Add `--no-numa-bind` |
| Long-context request exceeds default limit | vLLM default length limit | Set `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and adjust `--max-model-len` |

---

## 7. References

- vLLM repository: `https://github.com/vllm-project/vllm`
- Plugin repository: `https://github.com/XingChen-AGI/xing4-vllm-plugin`
- Plugin branch: `feat/xing4.1-flash`

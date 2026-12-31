# Xing4.1-Flash SGLang 部署文档

[English](Xing4.1-Flash_SGLang_Deployment.md) | 简体中文

> 说明：SGLang 对 Xing4.1-Flash 的适配目前还在 PR 阶段（[sgl-project/sglang#63234](https://github.com/sgl-project/sglang/pull/63234)），尚未合入上游 `main`，因此需要基于 PR 分支源码安装。PR 合并后可直接使用上游 `main`。

---

## 1. 镜像选择与环境准备

推荐使用 **SGLang 官方镜像**（如 `lmsysorg/sglang:latest`，或与所检出分支匹配的官方/自建镜像），镜像中已包含 CUDA、PyTorch、FlashInfer、sgl-kernel 等运行依赖。

> 官方镜像不一定包含 `git`。如果容器内无法执行 `git clone`，请先在**宿主机**克隆代码，再通过挂载目录传入容器。

### 1.1 在宿主机准备适配分支源码

```bash
# 在宿主机执行
git clone https://github.com/sgl-project/sglang.git
cd sglang

# PR 未合并前，直接拉取 PR 分支
git fetch origin pull/63234/head:feat/xing4.1-flash
git checkout feat/xing4.1-flash

# 确认适配代码存在
grep -n "Xing4_1Flash" python/sglang/srt/hf_transformers/config.py \
  python/sglang/srt/hf_transformers/common.py
cd ..
```

如果容器内已经有 `git` 且能访问 GitHub，也可以直接在容器内执行以上命令。

### 1.2 启动容器并挂载源码和模型

```bash
docker run -it --gpus all --ipc=host --shm-size=16g \
  -v $(pwd)/sglang:/workspace/sglang \
  -v /path/to/models:/models \
  --entrypoint /bin/bash \
  lmsysorg/sglang:latest
```

参数说明：

- `--gpus all`：使用全部 GPU（单机 8 卡场景）；
- `--ipc=host`、`--shm-size`：多卡/多进程运行建议开启；
- 将宿主机上的 SGLang 源码挂载到容器内 `/workspace/sglang`；
- 将模型权重目录挂载到容器内 `/models`（后续 `MODEL_PATH` 使用容器内路径）。

### 1.3 在容器内安装源码（editable）

```bash
cd /workspace/sglang

export SGLANG_RUST_BUILD_MODE=auto

# 官方镜像已带运行依赖，使用 --no-deps 避免替换镜像内的 PyTorch/FlashInfer 等
# 如构建隔离导致联网失败，可加 --no-build-isolation
python3 -m pip install -e "python" --no-deps --no-build-isolation
```

验证安装来源：

```bash
python3 -c "import sglang; print(sglang.__file__, sglang.__version__)"
```

确认 `sglang.__file__` 指向 `/workspace/sglang/python/...`（即挂载的源码目录），而不是镜像中原有的 site-packages 安装。

> 如果需要制作可复用的镜像，可基于官方镜像写一个 Dockerfile：`COPY sglang /workspace/sglang`，然后执行上述 `pip install -e "python" --no-deps --no-build-isolation`，这样后续运行容器不需要再安装，也不需要容器内存在 `git`。

---

## 2. 启动服务

### 2.1 完整启动命令

在容器内执行（或保存为启动脚本）：

```bash
export MODEL_PATH=/models/xing4.1-flash
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_RUST_BUILD_MODE=auto

# 以下为多卡 NCCL 环境示例，请按机器实际网卡调整
# 如遇到 NVLink fabric 相关报错，可关闭 CUMEM/NVLS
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

### 2.2 参数说明

| 参数 | 说明 |
|---|---|
| `--model-path` | Xing4.1-Flash 权重目录（容器内路径） |
| `--served-model-name xing4_1_flash` | 对外模型名，可自定义；请求中的 `model` 字段需与之匹配 |
| `--tp-size 8` | 单机 8 卡张量并行；285B 级别权重建议 TP=8 |
| `--dtype bfloat16` | 计算/权重精度 |
| `--context-length 262144` | 上下文长度，可按显存与业务调整 |
| `--mem-fraction-static 0.85` | 静态显存占用比例，OOM 时适当调低 |
| `--max-running-requests 32` | 最大并发请求数，按显存与负载调整 |
| `--reasoning-parser xing4_0` | Xing4 系列 reasoning parser（稳定名称） |
| `--tool-call-parser xing4_0` | Xing4 系列 tool-call parser（稳定名称） |
| `--trust-remote-code` | 允许加载权重目录中的 tokenizer/chat template 等文件 |
| `--enable-metrics` | 开启 Prometheus 指标（可选） |

> 注意：SGLang 源码 PR 中的 parser 名称是 `xing4_0`，**不要写成 `xing4_1_flash`**。显式指定 parser 后，服务不会依赖自动 parser 识别逻辑。

### 2.3 thinking 与工具调用

- Xing4.1-Flash 权重自带的 `chat_template.jinja` 默认开启 thinking；
- 请求中关闭 thinking：

```json
"chat_template_kwargs": {"enable_thinking": false}
```

- 如需修改服务端默认值，可追加：

```bash
--default-chat-template-kwargs '{"enable_thinking": false}'
```

- 如需覆盖权重自带模板，可追加：

```bash
--chat-template /path/to/chat_template.jinja
```

- 工具调用由 `--tool-call-parser xing4_0` 解析，支持 `<tool_call>...</tool_call>` 内的 JSON、name+JSON 和 tag 格式。

---

## 3. 验证服务

### 3.1 模型列表

```bash
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

### 3.2 对话请求（关闭 thinking）

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "xing4_1_flash",
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
    "max_tokens": 128,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | python3 -m json.tool
```

### 3.3 对话请求（开启 thinking）

去掉 `chat_template_kwargs` 即可，响应中的推理内容与最终回答应能被 `xing4_0` reasoning parser 正确分离。

### 3.4 启动日志检查

启动日志中应确认：

- 模型架构识别成功，没有 `Xing4_1FlashForCausalLM` 不支持之类的报错；
- 服务成功监听 `0.0.0.0:8000`；
- 若日志中出现架构仍为 `Xing4_1FlashForCausalLM` 的提示，说明加载的不是适配分支源码，请检查 `sglang.__file__` 和分支内容。

---

## 4. 常见问题排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 报错 `Model architecture Xing4_1FlashForCausalLM is not supported` | 环境加载的不是适配分支代码 | 确认源码分支包含 PR #63234，且 `pip install -e "python"` 安装到启动服务所用环境；检查 `sglang.__file__` |
| 启动时报配置加载失败，或尝试加载不存在的 `configuration_xing4_1_flash.py` | 适配代码未生效或环境混用 | 确认容器内 `sglang` 来自挂载源码目录，重新执行 editable 安装 |
| 自动 parser 识别失败或 parser 为 `None` | 未显式指定 parser，且模板自动识别不可用 | 显式添加 `--reasoning-parser xing4_0 --tool-call-parser xing4_0` |
| 容器内 `git: command not found` | 官方镜像未安装 git | 在宿主机 clone 后通过 `-v` 挂载进容器，或在宿主机构建镜像时 COPY 源码 |
| NCCL/CUDA 报 NVLink fabric 或 unhandled cuda error | NVLink fabric 驱动状态异常 | 设置 `NCCL_CUMEM_ENABLE=0`、`NCCL_NVLS_ENABLE=0` |
| 显存不足 OOM | 上下文/并发/显存比例过高 | 降低 `--context-length`、`--mem-fraction-static`、`--max-running-requests`，确认 TP=8 |
| 缺少 Python 依赖 | 基础镜像环境不完整 | 使用完整 SGLang 官方镜像，或按仓库 `python/pyproject.toml` 预装依赖 |
| `pip install -e "python"` 构建失败 | 镜像缺少编译工具或无法联网 | 使用 `--no-deps --no-build-isolation`；必要时基于仓库 `docker/Dockerfile` 构建镜像 |

---

## 5. 相关链接

- SGLang 仓库：`https://github.com/sgl-project/sglang`
- 适配 PR：`https://github.com/sgl-project/sglang/pull/63234`

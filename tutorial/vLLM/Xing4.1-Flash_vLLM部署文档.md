# Xing4.1-Flash vLLM 部署文档

[English](Xing4.1-Flash_vLLM_Deployment.md) | 简体中文

> 部署方式：vLLM 主仓 + `vllm-xing4-plugin` 插件，无需修改 vLLM 源码。

---

## 1. 镜像选择与注意事项

推荐使用 **vLLM 官方镜像**（如 `vllm/vllm-openai:latest`，或与插件适配的 vLLM main/nightly 对应的官方镜像）。插件不包含自定义 CUDA kernel，安装到 vLLM 所在的同一个 Python 环境中即可。

> **重要：vLLM 官方镜像默认不包含 `git`。**
> 不要在容器内执行 `git clone`；请先在**宿主机**获取插件代码，再通过挂载目录或构建镜像的方式传入容器。

---

## 2. 获取插件代码（在宿主机执行）

```bash
# 在宿主机执行，官方 vLLM 镜像内没有 git，因此不要进容器再 clone
git clone -b feat/xing4.1-flash https://github.com/XingChen-AGI/xing4-vllm-plugin.git xing4-vllm-plugin
```

如果已有插件仓库，确认所在分支为 `feat/xing4.1-flash` 并更新到最新提交。

---

## 3. 启动容器并安装插件

### 3.1 方式一：挂载插件目录，在容器内安装（推荐）

```bash
docker run -it --gpus all --ipc=host --shm-size=16g \
  -v $(pwd)/xing4-vllm-plugin:/workspace/xing4-vllm-plugin \
  -v /path/to/models:/models \
  -p 8000:8000 \
  --entrypoint /bin/bash \
  vllm/vllm-openai:latest
```

进入容器后执行：

```bash
# 如果之前安装过旧包，先卸载，避免旧 entry point 残留
python3 -m pip uninstall -y vllm-xing4_0-plugin

# 安装插件到 vLLM 所在的同一 Python 环境
python3 -m pip install -e /workspace/xing4-vllm-plugin --no-deps

# 确认 entry point 可见
python3 -c "from importlib.metadata import entry_points; \
print([(e.name, e.value) for e in entry_points(group='vllm.general_plugins')])"
```

预期输出包含：

```text
('xing4_0', 'vllm_xing4_plugin.xing4_0:register')
('xing4_1_preview', 'vllm_xing4_plugin.xing4_1.preview:register')
('xing4_1_flash', 'vllm_xing4_plugin.xing4_1.flash:register')
```

`--no-deps` 用于避免替换镜像内已经安装好的 vLLM 及其依赖。若旧包未卸载，可能出现旧 entry point 指向已不存在模块的加载错误。

### 3.2 方式二：构建包含插件的自定义镜像（适合生产复用）

在宿主机准备一个 Dockerfile（无需在镜像内安装 git）：

```dockerfile
FROM vllm/vllm-openai:latest
COPY xing4-vllm-plugin /opt/xing4-vllm-plugin
RUN python3 -m pip install --no-deps /opt/xing4-vllm-plugin
```

构建并运行：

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

> 说明：`vllm/vllm-openai` 镜像的默认入口是 `vllm serve`，覆盖命令时需写完整 `vllm serve ...`；具体镜像 tag 请选择与插件适配版本一致的官方镜像。

---

## 4. 启动服务

在已安装插件的容器/环境中执行：

```bash
export MODEL_PATH=/models/xing4.1-flash

# 多卡 NCCL 环境示例，请按机器实际网卡调整
# 如遇到 NVLink fabric 相关报错，可关闭 CUMEM/NVLS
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

### 4.1 参数说明

| 参数 | 说明 |
|---|---|
| `--served-model-name xing4_1_flash` | 对外模型名，可自定义；请求中的 `model` 字段需与之匹配 |
| `--tensor-parallel-size 8` | 单机 8 卡张量并行；285B 级别权重建议 TP=8 |
| `--max-num-seqs 32` | 最大并发序列数，按显存与负载调整 |
| `--max-model-len 262144` | 上下文长度，可按显存与业务调整 |
| `--gpu-memory-utilization 0.85` | 显存使用比例，OOM 时适当调低 |
| `--dtype bfloat16` | 计算/权重精度 |
| `--trust-remote-code` | 允许加载权重目录中的 tokenizer/chat template 等文件 |
| `--tokenizer-mode hf` | 使用权重目录自带的 tokenizer 与 chat template |
| `--enable-auto-tool-choice` | 开启自动工具调用 |
| `--reasoning-parser xing4_0` | Xing4 系列 reasoning parser（稳定名称） |
| `--tool-call-parser xing4_0` | Xing4 系列 tool-call parser（稳定名称） |
| `--default-chat-template-kwargs '{"enable_thinking": true}'` | 默认开启 thinking（Xing4.1 模板默认即开启，保留兼容） |

补充说明：

- `xing4_0` 是稳定系列 parser 名称，适用于所有 Xing4 版本；`xing4_1_flash` 作为版本别名也已注册，写 `--reasoning-parser xing4_1_flash --tool-call-parser xing4_1_flash` 同样可用；
- 插件会为 `xing4_0` / `xing4_1_flash` 默认开启 thinking，如不想在启动参数中重复指定，可以去掉 `--default-chat-template-kwargs`；
- 如果设置了 `VLLM_PLUGINS` 白名单，需要包含 `xing4_1_flash`（entry point 名称）；
- 某些 nightly 镜像若出现自动 NUMA 绑定断言失败，可加 `--no-numa-bind`。

### 4.2 启动日志检查

日志中应出现插件注册信息，例如：

```text
vllm-xing4-plugin[xing4_0]: ...
vllm-xing4-plugin[xing4_1_flash]: registered support for model_type xing4_1_flash ...
```

并且不应出现 `Invalid model type xing4_1_flash`、`auto_map` 加载失败或缺少 `configuration_xing4_1_flash.py` 等报错。

---

## 5. 验证服务

### 5.1 模型列表

```bash
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

### 5.2 对话请求（关闭 thinking）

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

### 5.3 对话请求（开启 thinking）

去掉 `chat_template_kwargs` 即可，响应中的推理内容与最终回答应能被 `xing4_0` reasoning parser 正确分离。

### 5.4 工具调用验证

在请求中传入 `tools` 定义，确认响应中的 `tool_calls` 被正确解析；支持 `<tool_call>...</tool_call>` 内的 JSON、name+JSON 和 tag 三种格式。

---

## 6. 常见问题排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 容器内 `git: command not found` | vLLM 官方镜像默认没有 git | 在宿主机 clone 插件后通过 `-v` 挂载进容器，或按 3.2 构建自定义镜像 |
| `Invalid model type xing4_1_flash` 或尝试加载不存在的 `configuration_xing4_1_flash.py` | 插件未安装到当前环境，或 entry point 未生效 | 在容器内执行 `python3 -m pip install -e /workspace/xing4-vllm-plugin --no-deps`，并检查 entry point 列表 |
| 插件加载时报旧模块不存在 | 旧包 `vllm-xing4_0-plugin` 元数据残留 | `python3 -m pip uninstall -y vllm-xing4_0-plugin` 后重新安装插件 |
| 日志中没有插件注册信息，模型按未知架构失败 | `VLLM_PLUGINS` 白名单未包含插件 | 在 `VLLM_PLUGINS` 中加入 `xing4_1_flash`，或取消该环境变量 |
| `--reasoning-parser` / `--tool-call-parser` 提示不支持 | 插件未加载或拼写错误 | 使用 `xing4_0` 或 `xing4_1_flash`，并确认 entry point 已加载 |
| NCCL/CUDA 报 NVLink fabric 或 unhandled cuda error | NVLink fabric 驱动状态异常 | 设置 `NCCL_CUMEM_ENABLE=0`、`NCCL_NVLS_ENABLE=0` |
| 显存不足 OOM | 上下文/并发/显存比例过高 | 降低 `--max-model-len`、`--gpu-memory-utilization`、`--max-num-seqs`，确认 TP=8 |
| 启动时报 NUMA wrapper 断言失败 | nightly 自动 NUMA 绑定竞态 | 添加 `--no-numa-bind` |
| 长上下文超过默认限制报错 | vLLM 默认长度限制 | 设置 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 并按需调整 `--max-model-len` |

---

## 7. 相关链接

- vLLM 仓库：`https://github.com/vllm-project/vllm`
- 插件仓库：`https://github.com/XingChen-AGI/xing4-vllm-plugin`
- 插件分支：`feat/xing4.1-flash`

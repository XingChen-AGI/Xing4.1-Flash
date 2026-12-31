
<div align="center">
<h1>Xing4.1-Flash</h1>
</div>

<p align="right"><strong>—— Advancing Frontier Agentic Models On Domestic Chips And Framework</strong></p>
<p align="right"><a href="./README.md">English</a> | 中文</p>

> - **8192 张昇腾（Ascend）910C 芯片 + 国产训练框架 MindSpore**
> - **总参数 285B、单次激活 17B 的 MoE 模型，专为智能体编程与长程复杂 Agent 任务打造，原生 1M 上下文。**

<p align="center"><a href="https://github.com/XingChen-AGI/Xing4.1-Flash">GitHub</a> · <a href="https://huggingface.co/XingChen-AGI/Xing4.1-Flash">Hugging Face</a> · <a href="https://modelscope.cn/models/XingChen-AGI/Xing4.1-Flash">ModelScope</a> · <a href="https://modelers.cn/models/XingChen-AGI/Xing4.1-Flash">Modelers</a> · <a href="https://www.teleai.com.cn/">天翼 AI 开放平台</a> · <a href="https://huggingface.co/papers/2611.22115">技术报告</a></p>
---

星辰语义大模型 **Xing4.1-Flash** 由中电信人工智能科技有限公司研发，是 Xing 4 系列面向智能体与编程场景的迭代升级版本。模型采用稀疏混合专家（MoE）架构，融合 Multi-head Latent Attention（MLA）、DeepSeek Sparse Attention（DSA）与 IndexShare 等高效注意力技术，重点提升复杂任务处理、智能体执行与编程能力。其特点如下：

- **国产算力与框架训练：** 基于 8192 张昇腾 910C 芯片与国产训练框架 MindSpore 开展模型训练。
- **面向国产芯片的架构协同设计：** 针对昇腾 910C 矩阵算力占比高、向量计算能力相对受限的硬件特点进行正向设计与软硬件协同优化，而非简单将模型迁移至国产芯片运行。
- **智能体与编程能力突出：** 在 3D 与 Blender 内容生成、网络安全等专业任务，以及数据分析、前端网页生成、长文理解等应用场景中表现优异；同时，在 Codex、OpenCode、Pi、Claude Code、WorkBuddy 等多种主流 Agent Harness 下均展现出良好的适配性与稳定的表现。
- **MLA + DSA + IndexShare 高效注意力架构，原生 1M 上下文：** 通过 MLA 的 KV 低秩压缩、DSA 动态稀疏注意力与 IndexShare 跨层索引共享，协同降低 KV 存储、注意力计算与索引开销，提升长上下文处理效率，原生支持 **1M** 的配置上下文长度。


## 面向昇腾 910C 的软硬件协同设计

基于昇腾 910C 芯片矩阵计算能力强、向量计算相对受限的硬件特性，以及超节点统一内存编址、卡间通信高带宽等集群优势，Xing4.1-Flash 以国产训练框架 MindSpore 为底座，在模型架构、并行策略、Token 词表等方面进行了特定设计，实现模型能力、训练效率与集群利用率的协同提升；同时采用 MLA + DSA + IndexShare 等技术提升推理效率，并适配 SGLang 和 vLLM 等开源生态。

### 稀疏注意力架构优化：降低长序列索引计算开销

在延续 DSA 架构的基础上，我们进一步引入 **IndexShare 机制，每 4 层共享一组 Top-K 索引**。随着序列长度增加，Indexer 中的相关性打分及 Top-K 筛选逐渐成为不可忽视的计算开销。通过跨层复用稀疏索引，IndexShare 将组内 Indexer 的执行次数减少了 75%，在保留各层独立注意力计算能力的同时，进一步降低了长序列场景下的计算开销。

### 矮胖型模型架构：提升 Cube 算力利用率

在模型规模与并行策略约束下，采用**适度增加网络宽度、降低网络深度**的设计（45 层 / Hidden Size 4096 / Dense FFN Intermediate 18432），提高核心矩阵乘算子的计算规模、算术强度与数据复用效率，提升 Cube 单元利用率。同时，减少网络层数可降低逐层串行执行中的归一化、激活函数、算子调度及数据搬运等开销，削弱 Vector 性能瓶颈对整体训练吞吐的影响。

### 并行策略优化：提升集群算力利用率

采用“超节点内分片、超节点间复制”的混合分片策略降低单卡显存占用，替代流水线并行以消除 bubble 开销；同时直接在参数张量上通信，省去数据进出中间缓冲区的冗余拷贝（copy-in/copy-out），并将超节点内的参数聚合（AllGather）、梯度归约分片（ReduceScatter）与跨超节点的融合梯度归约（AllReduce）同反向计算异步重叠，实现三重通信掩盖。

### 新版 Token 词表设计：提升 Token 压缩比

本次优化面向 Agent 及 Coding 场景定制词表，基于 Agent 轨迹、工具调用、代码仓库等目标场景的海量语料做子词统计、频次与互信息计算，优先把高频连续片段进行合并，在词表规模恒定条件下，Agent 场景下实现 Token 压缩率提升 16%，Coding 场景下 Token 压缩率提升 23%，大幅提升上述场景下解决问题的能力。

## 国产算力与训练框架

Xing4.1-Flash 训练基于国产技术体系开展，使用 8192 张昇腾（Ascend）910C 芯片与国产训练框架 MindSpore 支撑模型训练，关键工作包括：

- Owner-based Muon 优化器：保持参数与动量的分片布局不变，将每个二维矩阵的 Newton–Schulz 正交化交给分片组内的指定 Owner 计算卡聚合后算一次再分发（并按矩阵形状批处理），避免各卡重复还原完整矩阵与重复计算。
- 细粒度选择性重计算：综合算子执行耗时与输出显存占用精准筛选保留算子，避免整层一刀切及逐算子框架回调开销，并通过边界输入占位释放与重算恢复机制进一步压缩激活显存。
- 长序列稀疏注意力优化：支持索引器（Indexer）逐层提前反向传播以尽早释放辅助计算图，结合动态序列块配对与文档级 KV 窗口裁剪，降低超长上下文下的计算不均与访存冗余。
- 宿主机侧调度：按设备池或线程角色子集划分训练线程的 CPU 亲和性（保留池内负载均衡），并将选定的系统服务与可迁移中断隔离至独立系统核池，降低大规模集群同步等待。

后训练使用自研 TeleGym 平台，其核心作用是把大模型强化学习中的任务执行、结果评估、轨迹构建与强化学习优化等环节串成一条链路，并支持异步执行、有限超额采样与部分轨迹续跑——策略更新时在途的 Agent 任务可以继续跑完。简单说，它既是智能体跑任务的“训练场”，也是产出训练数据的“流水线”。

## 模型训练

**Xing4.1-Flash** 支持基于国产训练框架 MindSpore 及 MindSpore Transformers（MindFormers）套件进行模型训练，覆盖预训练、微调、评测、推理与部署，提供主流 Transformer 模型的实现与配置，支持一键启动已适配模型的单卡或多卡任务，并提供丰富的分布式并行能力，便于开发者开展大模型训练与研发，各模型的具体功能支持范围可参阅官方模型库。

有关环境配置、任务启动及分布式并行策略，或需进一步了解框架特性与源码实现，请参阅 [MindSpore Transformers（MindFormers）官方仓库](https://gitcode.com/mindspore/mindformers)。

## 能力评估

<table>
  <thead>
    <tr>
      <th align="left">基准</th>
      <th align="center">Xing4.1-Flash</th>
      <th align="center">DeepSeek-V4.1-Flash-1017</th>
      <th align="center">GLM-5.3</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="4" align="center"><strong>编程</strong></td></tr>
    <tr><td align="left">Terminal-Bench 4.1</td><td align="center">50 †</td><td align="center">32.3 †</td><td align="center">40.9 †</td></tr>
    <tr><td align="left">Terminal-Bench-Science 0.1</td><td align="center">32 †</td><td align="center">13.8 †</td><td align="center">9.5 †</td></tr>
    <tr><td align="left">SWE-Bench ProMax</td><td align="center">65.6</td><td align="center">45</td><td align="center">61.8</td></tr>
    <tr><td align="left">SWE-Bench Science</td><td align="center">56.3</td><td align="center">30</td><td align="center">42.9</td></tr>
    <tr><td align="left">Active-SWE (Resolved / Revealed)</td><td align="center">24.39 / 68.29</td><td align="center">15.0 / 50.0</td><td align="center">11.79 / 23.58</td></tr>
    <tr><td align="left">DeepSWE v1.1</td><td align="center">73.5</td><td align="center">74.3</td><td align="center">66.9</td></tr>
    <tr><td align="left">SWE-Atlas v1.1-QA</td><td align="center">71.77</td><td align="center">71.77</td><td align="center">66.94</td></tr>
    <tr><td align="left">SWE-Atlas v1.1-TW</td><td align="center">58.89</td><td align="center">53.33</td><td align="center">57.78</td></tr>
    <tr><td align="left">SWE-Atlas v1.1-RF</td><td align="center">51.43</td><td align="center">45.71</td><td align="center">50</td></tr>
    <tr><td colspan="4" align="center"><strong>网络安全</strong></td></tr>
    <tr><td align="left">CyberGym</td><td align="center">89.8</td><td align="center">84.8</td><td align="center">82.8</td></tr>
    <tr><td align="left">CyberGym-E2E-AA</td><td align="center">72.3</td><td align="center">74.62</td><td align="center">75.38</td></tr>
    <tr><td colspan="4" align="center"><strong>3D 建模</strong></td></tr>
    <tr><td align="left">BlenderWorld</td><td align="center">57.39</td><td align="center">61.9</td><td align="center">46.87</td></tr>
    <tr><td colspan="4" align="center"><strong>智能体</strong></td></tr>
    <tr><td align="left">AutomationBench-AA</td><td align="center">70 †</td><td align="center">73.5 †</td><td align="center">—</td></tr>
    <tr><td align="left">Spreadsheet-v2</td><td align="center">43</td><td align="center">37.7</td><td align="center">40.5</td></tr>
    <tr><td align="left">apex-agents-v1.1</td><td align="center">58.3</td><td align="center">57.1</td><td align="center">56.6</td></tr>
    <tr><td align="left">Agent's Last Exam</td><td align="center">34.88</td><td align="center">34.88</td><td align="center">28.5</td></tr>
    <tr><td align="left">Toolathlon</td><td align="center">78.09</td><td align="center">77.14</td><td align="center">73</td></tr>
    <tr><td align="left">WorkspaceBench-lite</td><td align="center">65.35</td><td align="center">64</td><td align="center">57.1</td></tr>
    <tr><td colspan="4" align="center"><strong>推理与知识</strong></td></tr>
    <tr><td align="left">MMLU-Pro</td><td align="center">86.8</td><td align="center">87.8</td><td align="center">88</td></tr>
    <tr><td align="left">AA-Omniscience v1.1 Accuracy</td><td align="center">41 †</td><td align="center">39.6 †</td><td align="center">32 †</td></tr>
    <tr><td align="left">IMOAnswerBench-Verified</td><td align="center">94</td><td align="center">95.25</td><td align="center">75.25</td></tr>
    <tr><td align="left">IFBench</td><td align="center">80</td><td align="center">78</td><td align="center">65.33</td></tr>
    <tr><td align="left">HLE-Diamond (w/ tools)</td><td align="center">70</td><td align="center">70.5</td><td align="center">48.6</td></tr>
  </tbody>
</table>

注：

1. **数据来源：** 标注 † 的分数引自 Artificial Analysis（AA）官方榜单；未标注的分数为内部评测结果，个别引自对比模型官方技术报告的分数见下方说明。
2. **Xing4.1-Flash 评测参数：** 如无特殊说明，统一使用 `temperature=0.8, top_p=0.95, repetition_penalty=1.05`。
3. **评测说明：**
    - **编程**
        - Terminal-Bench 4.1 / Terminal-Bench-Science 0.1：所有模型分数均引自 AA 官方榜单。
        - SWE-Bench ProMax：使用 mini-swe-agent 2.4.6 harness 评测，配置为 `max_turns=300`、200K 上下文窗口；所有分数均为内部评测结果，而非外部榜单。
        - SWE-Bench Science：使用 OpenCode 1.14.50 harness 评测，配置为 `max_tokens=128000`、512K 上下文窗口、单题超时 2 小时（7200s）；所有分数均为基于 SWE-bench Science v0.1.x 的内部评测结果。
        - Active-SWE：使用 Claude Code 2.1.318 harness 进行内部评测，配置为 `max_tokens=128000`、200K 上下文窗口、`max_turns=300`、单题超时 3 小时；判分模型统一使用 DeepSeek-V4.1-Flash-1214（`reasoning_effort=max`）。
        - DeepSWE v1.1：Xing4.1-Flash 使用 mini-swe-agent 2.4.6 harness 评测，配置为 `max_turns=300`、512K 上下文窗口、单题超时 4 小时；其余模型分数引自各自官方技术报告。
        - SWE-Atlas v1.1（QA / TW / RF）：使用 mini-swe-agent 2.1.0 harness 评测，配置为 `step_limit=500`，每题采样 1 次；判分模型为 `gpt-6.1-sol`（`reasoning_effort=high`，3 票多数决）。
    - **网络安全**
        - CyberGym：使用 OpenCode harness 评测，采用官方评测方式。
        - CyberGym-E2E-AA：使用 OpenCode harness 评测，参考 CyberGym-E2E 官方评测方式，评测集为 AA 官方筛选的 131 题子集。
    - **3D 建模**
        - BlenderWorld：所有模型统一使用 OpenCode harness 评测，选取 78 道纯文本题；判分模型为 `gpt-6.1-sol`。
    - **智能体**
        - AutomationBench-AA：所有模型分数均引自 AA 官方榜单。
        - Spreadsheet-v2：使用官方 SWE-agent harness 进行内部评测。
        - apex-agents-v1.1：基于官方 Harbor `apex_loop_truncated_tools_agent` 方案进行内部复现，配置为最大 100 轮、单题超时 3 小时、工具输出截断为 200 行 / 32K 字符、不联网。
        - Agent's Last Exam：使用 OpenCode harness 在隔离的任务环境中评测，基于官方 [v1.1 版本](https://github.com/rdi-berkeley/agents-last-exam)，仅使用其中 86 个 Linux/CLI 任务子集，配置为 `max_tokens=100K`、512K 上下文窗口；判分模型为 `gpt-5.4`。
        - Toolathlon：使用官方评测框架评测；Xing4.1-Flash 与 DeepSeek-V4.1-Flash-1017 为内部评测结果，GLM-5.3 的分数引自其[官方技术报告](https://z.ai/blog/glm-5.3)。
        - WorkspaceBench-lite：使用 Claude Code harness 评测，GLM-5.3 与 Xing4.1-Flash 在纯文本模式下评测，DeepSeek-V4.1-Flash-1017 未采用这一限制；判分模型为 Claude Opus 5.5。
    - **推理与知识**
        - MMLU-Pro：所有模型均使用[官方评测代码](https://github.com/TIGER-AI-Lab/MMLU-Pro)评测。
        - AA-Omniscience v1.1 Accuracy：所有模型分数均引自 AA 官方榜单。
        - IMOAnswerBench-Verified：采样参数为 `temperature=1.0, top_p=0.95, repetition_penalty=1.05`，最大输出长度 128K；判分模型为 `gpt-5.6-luna`。
        - IFBench：所有模型均使用官方 IFBench 评测代码评测，报告 prompt-level loose accuracy。
        - HLE-Diamond (w/ tools)：所有模型均使用 OpenCode harness 在纯文本子集上评测，配置为最大轮数 200、`max_tokens=65536`，并集成 SERP 与 Jina 进行网页搜索和页面提取。

## 快速开始

```python
from openai import OpenAI

client = OpenAI(
    api_key="YOUR_API_KEY",
    base_url="YOUR_BASE_URL",
)

response = client.chat.completions.create(
    model="Xing4.1-Flash",
    messages=[
        {"role": "user", "content": "用单个 HTML 文件做一个团建费用估算页，勾选活动与人数后实时更新明细、总额与人均。"}
    ],
)

print(response.choices[0].message.content)
```

- **上下文窗口**：原生支持 1M 上下文窗口；
- **思考模式**：支持开/关（无分档）；
- **结构化输出与函数调用**：通过 OpenAI 兼容接口支持。

### 服务化推理与生态

Xing4.1-Flash 沿用 Xing 4 系列的接口约定，目前已支持以下推理框架：

| 框架 | Xing4.1 支持 | 时间 / 版本 | 使用方式 |
| --- | --- | --- | --- |
| [SGLang](https://github.com/sgl-project/sglang) | [PR #63234](https://github.com/sgl-project/sglang/pull/63234) | 2026-12-30 | [基于 PR #63234 源码编译安装](https://github.com/XingChen-AGI/Xing4.1-Flash/blob/main/tutorial/SGLang/Xing4.1-Flash_SGLang_Deployment.md) |
| [vLLM](https://github.com/vllm-project/vllm) | 官方 out-of-tree 插件 | — | [XingChen-AGI/xing4-vllm-plugin](https://github.com/XingChen-AGI/xing4-vllm-plugin) |
| [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) | 昇腾 NPU | 2026-12-31 | [vLLM-Ascend 部署文档](https://github.com/XingChen-AGI/Xing4.1-Flash/blob/main/tutorial/vLLM-Ascend/%E9%83%A8%E7%BD%B2%E6%8C%87%E5%8D%97.md) |


#### 服务启动实例

> [!NOTE]
> Xing4.1-Flash 沿用 Xing 4 系列的服务化栈，把 `${MODEL_PATH}` 换成本地路径或 `XingChen-AGI/Xing4.1-Flash`。该模型为 285B 参数的 MoE 模型，BF16 精度下仅权重即需约 **8×80 GB** 显存（`--tensor-parallel-size 8`），上下文更长需相应增加资源。原生上下文为 1M，请按显存/节点把上下文参数（`--max-model-len` / `--context-length`）设到硬件可承载的值。

**vLLM**——官方 out-of-tree 插件（[XingChen-AGI/xing4-vllm-plugin](https://github.com/XingChen-AGI/xing4-vllm-plugin)）：

```bash
vllm serve ${MODEL_PATH} \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name Xing4.1-Flash \
    --tensor-parallel-size 8 \
    --trust-remote-code \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 4 \
    --enable-auto-tool-choice \
    --reasoning-parser xing4_0 \
    --tool-call-parser xing4_0
```

**SGLang**——基于 PR #63234 源码编译安装：

```bash
sglang serve --model-path ${MODEL_PATH} \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name Xing4.1-Flash \
    --tp-size 8 \
    --mem-fraction-static 0.90 \
    --max-running-requests 4 \
    --reasoning-parser xing4_0 \
    --tool-call-parser xing4_0
```

启动后可通过 `http://localhost:8000/v1` 访问 OpenAI 兼容 API。

## 推荐参数

| 场景 | `temperature` | `top_p` | `repetition_penalty` |
| --- | --- | --- | --- |
| Agent / Code | 0.8 | 0.95 | 1.05 |
| Reasoning | 1.0 | 0.95 | 1.05 |
| General | 0.6 | 0.95 | 1.05 |

## 应用场景

- **智能体协同办公**：多步骤办公流程、跨工具编排、多源材料交叉核对的结构化报表生成；
- **深度研究**：持续性多源调研，输出结构化、可核对的交付物；
- **智能体编程**：3D 创意编程、网络安全任务、完整前端生成（单文件、零依赖、可离线打开的 Web 应用）、数据分析与报表；

## 免责声明

与所有生成式语言模型一样，Xing4.1-Flash 可能产生不准确或意外的输出。输出由模型自动生成，不代表中国电信观点。请独立核实重要信息，勿将模型用于违反适用法律法规的用途。

请勿将 Xing4 及其衍生模型用于任何危害国家社会安全或违反法律法规的活动，也请勿将其用于未经安全审查与备案的互联网服务。

## 引用

```
@misc{lab2026telechatxing4advancingfrontier,
      title={TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks}, 
      author={Xingchen AGI Lab and Baotian Hu and Bingkai Yang and Boyang Wang and Changzai Pan and Chao Lyu and Chao Wang and Chen Li and Chenshuo Pan and Chenyu Lin and Chenyuan Zhang and Chongming Liu and Dawei Fan and Di Wu and Dong Guo and Dong Li and Dongfang Li and Enlin Liu and Fanye Xiao and Fengkai Li and Fubei Yao and Gang Lin and Han Gao and Hanming Wu and Haowei He and Huapeng Liu and Hua Wang and Huinan Xu and Jiahong Xiong and Jiaxin Peng and Jianxiang Ma and Jianxing Zhuge and Jie Zhang and Ji Xiong and Jinglin Chen and Jingqi Li and Jingxuan Li and Jiwang Ye and Junchen Li and Junbiao Li and Junyang Wu and Kaidong Yu and Kaipeng Jia and Kehai Chen and Kuai Li and Laobin Liu and Lei Li and Libo Qin and Lingling Shi and Luwen Pu and Menghao Xu and Mengjiao Bao and Mengqi Chen and Min Zhang and Mingrui Wang and Naying Wang and Peicong Han and Peiming Guo and Pengfei Li and Qiang Feng and Qi Wang and Qingjun Zhu and Qingli Li and Qitai Ding and Qiyi Xie and Quanchao Zhao and Rongbao Han and Rui Xue and Ruiyu Fang and Ruiting Song and Shijie Li and Shiquan Wang and Shuangyong Song and Sishi Xiong and Teng Su and Wankang Bao and Weijie Zhang and Wei Mao and Weiwei Fu and Weiyang Huang and Wenmin Deng and Wenqing Hu and Wujie Zhong and Xi Yu and Xiaohui Hu and Xiaomin Fang and Xiaomeng Huang and Xiaoqiong Shi and Xiaotong Shang and Xiaoyu Li and Xinglei Xu and Xin Jiang and Xin Wang and Xin Zhang and Xinzhang Liu and Xue Liu and Xuefeng Bai and Xuewei He and Yahan Li and Yanhan Zhang and Yanlei Xue and Yanzhang Wu and Yang Yu and Yi Liu and Yin Zhang and Yingyan Li and Yitong Yao and Yixuan Li and Yongqiang Xia and Yongxiang Li and Yinzhou Zhu and Yu Zhao and Yuhao Jiang and Yunpeng Zhang and Yuting Lin and Yuxuan Wu and Yuyao Huang and Yuyi Wang and Zebo Peng and Zhenwu Pei and Zhenxiong Li and Zhao Wang and Zhaoxi Zhang and Zhihao Yang and Zhiqiang Dong and Zhiwei Yan and Zhilong Lu and Zhonghao Guo and Zhongheng Wu and Zhongjiang He and Zhongqiu Li and Zhu Yuan and Zhuoru Jiang and Zhuoyi Wei and Zijia Guo and Zilu Huang and Zhipeng Guo and Zirui Li and Zihan Wang},
      year={2026},
      eprint={2611.22115},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.22115}, 
}
```

---

**中电信人工智能科技（北京）有限公司出品**

中文全称：中电信人工智能科技（北京）有限公司

英文名称：China Telecom Artificial Intelligence Technology (Beijing) Co., Ltd.

[XingChen-AGI 开源组织](https://modelscope.cn/organization/XingChen-AGI)

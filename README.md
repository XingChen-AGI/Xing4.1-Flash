
<div align="center">
<h1>Xing4.1-Flash</h1>
</div>

<p align="right"><strong>—— Advancing Frontier Agentic Models On Domestic Chips And Framework</strong></p>
<p align="right">English | <a href="./README_ZH.md">中文</a></p>

> - **8,192 Ascend 910C chips + MindSpore training framework**
> - **285B total parameters / 17B activated parameters per token, built for agentic coding and long-horizon complex agent tasks, with native 1M context.**

<p align="center"><a href="https://github.com/XingChen-AGI/Xing4.1-Flash">GitHub</a> · <a href="https://huggingface.co/XingChen-AGI/Xing4.1-Flash">Hugging Face</a> · <a href="https://modelscope.cn/models/XingChen-AGI/Xing4.1-Flash">ModelScope</a> · <a href="https://modelers.cn/models/XingChen-AGI/Xing4.1-Flash">Modelers</a> · <a href="https://www.teleai.com.cn/">TeleAI Open Platform</a> · <a href="https://huggingface.co/papers/2611.22115">Technical Report</a></p>
---

**Xing4.1-Flash** is developed by China Telecom Artificial Intelligence Technology Co., Ltd. It is an upgraded iteration of the Xing 4 series for agentic and coding scenarios. The model adopts a Sparse Mixture-of-Experts (MoE) architecture and combines Multi-head Latent Attention (MLA), DeepSeek Sparse Attention (DSA), and IndexShare and other efficient attention techniques, with a focus on complex task handling, agentic execution, and coding capabilities. Key features:

- **Domestic compute and framework training:** Trained on 8,192 Ascend 910C chips with the domestic training framework MindSpore.
- **Architecture co-design for domestic chips:** The model is designed from the ground up and co-optimized in hardware and software for the characteristics of Ascend 910C, which has strong matrix compute and relatively constrained vector compute, rather than simply porting the model to domestic chips.
- **Strong agentic and coding capabilities:** Demonstrates strong performance on specialized tasks such as 3D and Blender content generation and cybersecurity, as well as on application scenarios including data analysis, frontend web generation, and long-document comprehension. It also shows good compatibility and stable performance across mainstream agent harnesses such as Codex, OpenCode, Pi, Claude Code, and WorkBuddy.
- **MLA + DSA + IndexShare efficient attention architecture with native 1M context:** MLA's low-rank KV compression, DSA's dynamic sparse attention, and IndexShare's cross-layer index sharing work together to reduce KV storage, attention computation, and indexing overhead and improve long-context efficiency, natively supporting a **1M** configured context length.

## Hardware-Software Co-design for Ascend 910C

**Based on the hardware characteristics of Ascend 910C — strong matrix compute and relatively constrained vector compute — together with cluster advantages such as unified memory addressing and high inter-card communication bandwidth in the super-pod, Xing4.1-Flash uses the domestic training framework MindSpore as its foundation. Targeted designs have been applied across model architecture, parallelism strategy, token vocabulary, and other aspects to jointly improve model capability, training efficiency, and cluster utilization. The model also adopts MLA + DSA + IndexShare techniques to improve inference efficiency and is compatible with open-source ecosystems such as SGLang and vLLM.**

### Sparse Attention Architecture Optimization: Reducing Long-Sequence Indexing Overhead

Building on the DSA architecture, we further introduce the **IndexShare mechanism, where every 4 layers share one set of Top-K indices**. As sequence length grows, relevance scoring and Top-K selection in the Indexer become non-negligible computational overhead. By reusing sparse indices across layers, IndexShare reduces the number of Indexer executions within a group by 75%, further lowering computation overhead in long-sequence scenarios while preserving independent attention computation in each layer.

### Wide-and-Shallow Architecture: Improving Cube Utilization

Under the constraints of model scale and parallelism strategy, we adopt a design that **moderately increases network width while reducing depth** (45 layers / Hidden Size 4096 / Dense FFN Intermediate 18432). This increases the computation scale, arithmetic intensity, and data reuse efficiency of core matrix multiplication operators, thereby improving Cube unit utilization. At the same time, reducing the number of layers lowers per-layer sequential overheads such as normalization, activation functions, operator scheduling, and data movement, mitigating the impact of Vector performance bottlenecks on overall training throughput.

### Parallelism Strategy Optimization: Improving Cluster Utilization

We adopt a hybrid sharding strategy — "shard within super-pods, replicate across super-pods" — to reduce per-device memory footprint, replacing pipeline parallelism to eliminate bubble overhead. Communication is performed directly on parameter tensors, avoiding redundant copy-in/copy-out through intermediate buffers. Intra-super-pod AllGather for parameters, ReduceScatter for gradients, and inter-super-pod fused gradient AllReduce are overlapped asynchronously with backward computation, achieving three-fold communication overlap.

### Optimized Token Vocabulary: Improving Token Compression Ratio

The vocabulary was customized for agent and coding scenarios. Subword statistics, frequency counts, and mutual information were computed over large-scale corpora from target domains such as agent trajectories, tool calls, and code repositories, and high-frequency contiguous spans were preferentially merged. With the vocabulary size held constant, the vocabulary improves the token compression ratio by 16% in agent scenarios and 23% in coding scenarios, substantially boosting problem-solving capability in these domains.

## Compute and Training Framework

Xing4.1-Flash training is carried out on a domestic technology stack, using 8,192 Ascend 910C chips and the domestic training framework MindSpore to support model training. Key contributions include:

- Owner-based Muon optimizer: Keeps parameter and momentum sharding layout unchanged. The Newton–Schulz orthogonalization of each 2D matrix is aggregated and computed once by a designated Owner device within the sharding group and then redistributed (batched by matrix shape), avoiding redundant full-matrix reconstruction and duplicate computation across devices.
- Fine-grained selective recomputation: Operators are precisely selected for retention based on execution time and output memory footprint, avoiding coarse whole-layer recomputation and per-operator framework callback overhead. Boundary input placeholder release and recomputation recovery mechanisms further compress activation memory.
- Long-sequence sparse attention optimization: Supports layer-wise early backward propagation of Indexers to release auxiliary computation graphs as soon as possible, combined with dynamic sequence block pairing and document-level KV window pruning, reducing computation imbalance and memory access redundancy under ultra-long contexts.
- Host-side scheduling: Training threads are assigned CPU affinity by device pool or thread role subset (while preserving intra-pool load balancing), and selected system services and migratable interrupts are isolated to a dedicated system core pool, reducing large-scale cluster synchronization stalls.

Post-training uses the in-house TeleGym platform, whose core role is to link the stages of large-model reinforcement learning — task execution, result evaluation, trajectory construction, and reinforcement learning optimization — into a single pipeline. It supports asynchronous execution, bounded oversampling, and partial rollout: agent tasks in flight can continue to completion while the policy is updated. In short, it is both a "training ground" where agents run tasks and a "production line" that produces training data.

## Model Training

**Xing4.1-Flash** supports model training via the domestic training framework MindSpore and the MindSpore Transformers (MindFormers) toolkit, covering pre-training, fine-tuning, evaluation, inference, and deployment. It provides implementations and configurations for mainstream Transformer models, supports one-click launch of single-device or multi-device tasks for adapted models, and offers rich distributed parallelism capabilities for large-model training and development. For the specific feature support scope of each model, please refer to the official model library.

For environment setup, task launching, and distributed parallelism strategies, or to learn more about framework features and source code, please refer to the [MindSpore Transformers (MindFormers) official repository](https://gitcode.com/mindspore/mindformers).

## Evaluation Results

<table>
  <thead>
    <tr>
      <th align="left">Benchmark</th>
      <th align="center">Xing4.1-Flash</th>
      <th align="center">DeepSeek-V4.1-Flash-1017</th>
      <th align="center">GLM-5.3</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="4" align="center"><strong>Coding</strong></td></tr>
    <tr><td align="left">Terminal-Bench 4.1</td><td align="center">50 †</td><td align="center">32.3 †</td><td align="center">40.9 †</td></tr>
    <tr><td align="left">Terminal-Bench-Science 0.1</td><td align="center">32 †</td><td align="center">13.8 †</td><td align="center">9.5 †</td></tr>
    <tr><td align="left">SWE-Bench ProMax</td><td align="center">65.6</td><td align="center">45</td><td align="center">61.8</td></tr>
    <tr><td align="left">SWE-Bench Science</td><td align="center">56.3</td><td align="center">30</td><td align="center">42.9</td></tr>
    <tr><td align="left">Active-SWE (Resolved / Revealed)</td><td align="center">24.39 / 68.29</td><td align="center">15.0 / 50.0</td><td align="center">11.79 / 23.58</td></tr>
    <tr><td align="left">DeepSWE v1.1</td><td align="center">73.5</td><td align="center">74.3</td><td align="center">66.9</td></tr>
    <tr><td align="left">SWE-Atlas v1.1-QA</td><td align="center">71.77</td><td align="center">71.77</td><td align="center">66.94</td></tr>
    <tr><td align="left">SWE-Atlas v1.1-TW</td><td align="center">58.89</td><td align="center">53.33</td><td align="center">57.78</td></tr>
    <tr><td align="left">SWE-Atlas v1.1-RF</td><td align="center">51.43</td><td align="center">45.71</td><td align="center">50</td></tr>
    <tr><td colspan="4" align="center"><strong>Cybersecurity</strong></td></tr>
    <tr><td align="left">CyberGym</td><td align="center">89.8</td><td align="center">84.8</td><td align="center">82.8</td></tr>
    <tr><td align="left">CyberGym-E2E-AA</td><td align="center">72.3</td><td align="center">74.62</td><td align="center">75.38</td></tr>
    <tr><td colspan="4" align="center"><strong>3D Modeling</strong></td></tr>
    <tr><td align="left">BlenderWorld</td><td align="center">57.39</td><td align="center">61.9</td><td align="center">46.87</td></tr>
    <tr><td colspan="4" align="center"><strong>Agent</strong></td></tr>
    <tr><td align="left">AutomationBench-AA</td><td align="center">70 †</td><td align="center">73.5 †</td><td align="center">—</td></tr>
    <tr><td align="left">Spreadsheet-v2</td><td align="center">43</td><td align="center">37.7</td><td align="center">40.5</td></tr>
    <tr><td align="left">apex-agents-v1.1</td><td align="center">58.3</td><td align="center">57.1</td><td align="center">56.6</td></tr>
    <tr><td align="left">Agent's Last Exam</td><td align="center">34.88</td><td align="center">34.88</td><td align="center">28.5</td></tr>
    <tr><td align="left">Toolathlon</td><td align="center">78.09</td><td align="center">77.14</td><td align="center">73</td></tr>
    <tr><td align="left">WorkspaceBench-lite</td><td align="center">65.35</td><td align="center">64</td><td align="center">57.1</td></tr>
    <tr><td colspan="4" align="center"><strong>Reasoning &amp; Knowledge</strong></td></tr>
    <tr><td align="left">MMLU-Pro</td><td align="center">86.8</td><td align="center">87.8</td><td align="center">88</td></tr>
    <tr><td align="left">AA-Omniscience v1.1 Accuracy</td><td align="center">41 †</td><td align="center">39.6 †</td><td align="center">32 †</td></tr>
    <tr><td align="left">IMOAnswerBench-Verified</td><td align="center">94</td><td align="center">95.25</td><td align="center">75.25</td></tr>
    <tr><td align="left">IFBench</td><td align="center">80</td><td align="center">78</td><td align="center">65.33</td></tr>
    <tr><td align="left">HLE-Diamond (w/ tools)</td><td align="center">70</td><td align="center">70.5</td><td align="center">48.6</td></tr>
  </tbody>
</table>

Notes:

1. **Data sources:** Scores marked with † are from the official Artificial Analysis (AA) leaderboard; unmarked scores are internal evaluation results. Scores from comparison models' official technical reports are noted in the evaluation notes below.
2. **Xing4.1-Flash evaluation parameters:** Unless otherwise specified, `temperature=0.8, top_p=0.95, repetition_penalty=1.05` is used.
3. **Evaluation notes:**
    - **Coding**
        - Terminal-Bench 4.1 / Terminal-Bench-Science 0.1: all model scores are from the official AA leaderboard.
        - SWE-Bench ProMax: evaluated with the mini-swe-agent 2.4.6 harness, configured with `max_turns=300` and a 200K context window; all scores are internal evaluation results rather than from an external leaderboard.
        - SWE-Bench Science: evaluated with the OpenCode 1.14.50 harness, configured with `max_tokens=128000`, a 512K context window, and a 2-hour (7200s) per-task timeout; all scores are internal evaluation results based on SWE-bench Science v0.1.x.
        - Active-SWE: internal evaluation with the Claude Code 2.1.318 harness, configured with `max_tokens=128000`, a 200K context window, `max_turns=300`, and a 3-hour per-task timeout; the judge model is DeepSeek-V4.1-Flash-1214 (`reasoning_effort=max`) for all models.
        - DeepSWE v1.1: Xing4.1-Flash is evaluated with the mini-swe-agent 2.4.6 harness, configured with `max_turns=300`, a 512K context window, and a 4-hour per-task timeout; scores for the other models are from their official technical reports.
        - SWE-Atlas v1.1 (QA / TW / RF): evaluated with the mini-swe-agent 2.1.0 harness, configured with `step_limit=500`, with 1 sample per task; the judge model is `gpt-6.1-sol` (`reasoning_effort=high`, 3-vote majority).
    - **Cybersecurity**
        - CyberGym: evaluated with the OpenCode harness following the official evaluation method.
        - CyberGym-E2E-AA: evaluated with the OpenCode harness following the official CyberGym-E2E evaluation method, on a 131-task subset selected by AA.
    - **3D Modeling**
        - BlenderWorld: all models are evaluated with the OpenCode harness on 78 text-only tasks; the judge model is `gpt-6.1-sol`.
    - **Agent**
        - AutomationBench-AA: all model scores are from the official AA leaderboard.
        - Spreadsheet-v2: internal evaluation with the official SWE-agent harness.
        - apex-agents-v1.1: internally reproduced based on the official Harbor `apex_loop_truncated_tools_agent` setup, configured with a maximum of 100 turns, a 3-hour per-task timeout, tool output truncated to 200 lines / 32K characters, and no internet access.
        - Agent's Last Exam: evaluated with the OpenCode harness in isolated task environments, based on the official [v1.1 release](https://github.com/rdi-berkeley/agents-last-exam), using only the 86 Linux/CLI task subset, configured with `max_tokens=100K` and a 512K context window; the judge model is `gpt-5.4`.
        - Toolathlon: evaluated with the official evaluation framework; Xing4.1-Flash and DeepSeek-V4.1-Flash-1017 are internal evaluation results, and GLM-5.3's score is from its [official technical report](https://z.ai/blog/glm-5.3).
        - WorkspaceBench-lite: evaluated with the Claude Code harness; GLM-5.3 and Xing4.1-Flash are evaluated in text-only mode, while DeepSeek-V4.1-Flash-1017 is not subject to this restriction; the judge model is Claude Opus 5.5.
    - **Reasoning & Knowledge**
        - MMLU-Pro: all models are evaluated with the [official evaluation code](https://github.com/TIGER-AI-Lab/MMLU-Pro).
        - AA-Omniscience v1.1 Accuracy: all model scores are from the official AA leaderboard.
        - IMOAnswerBench-Verified: sampling parameters are `temperature=1.0, top_p=0.95, repetition_penalty=1.05`, with a maximum output length of 128K; the judge model is `gpt-5.6-luna`.
        - IFBench: all models are evaluated with the official IFBench evaluation code; prompt-level loose accuracy is reported.
        - HLE-Diamond (w/ tools): all models are evaluated with the OpenCode harness on a text-only subset, configured with a maximum of 200 turns and `max_tokens=65536`, with SERP and Jina integrated for web search and page extraction.

## Quick Start

```python
from openai import OpenAI

client = OpenAI(
    api_key="YOUR_API_KEY",
    base_url="YOUR_BASE_URL",
)

response = client.chat.completions.create(
    model="Xing4.1-Flash",
    messages=[
        {"role": "user", "content": "Build a single-file HTML page for estimating team-building costs: users check activities and enter headcount, and the page updates the breakdown, total, and per-person cost in real time."}
    ],
)

print(response.choices[0].message.content)
```

- **Context window:** Supports a native 1M-token context window;
- **Thinking mode:** Supports on/off (no tiered levels);
- **Structured output and function calling:** Supported via the OpenAI-compatible API.

### Serving and Ecosystem

Xing4.1-Flash follows the interface conventions of the Xing 4 series and currently supports the following inference frameworks:

| Framework | Xing4.1 Support | Date / Version | Usage |
| --- | --- | --- | --- |
| [SGLang](https://github.com/sgl-project/sglang) | [PR #63234](https://github.com/sgl-project/sglang/pull/63234) | 2026-12-30 | [Build from source based on PR #63234](https://github.com/XingChen-AGI/Xing4.1-Flash/blob/main/tutorial/SGLang/Xing4.1-Flash_SGLang_Deployment.md) |
| [vLLM](https://github.com/vllm-project/vllm) | Official out-of-tree plugin | -  | [XingChen-AGI/xing4-vllm-plugin](https://github.com/XingChen-AGI/xing4-vllm-plugin) |
| [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) | Ascend NPU | 2026-12-31 | [vLLM-Ascend deployment guide](https://github.com/XingChen-AGI/Xing4.1-Flash/blob/main/tutorial/vLLM-Ascend/%E9%83%A8%E7%BD%B2%E6%8C%87%E5%8D%97.md) |

#### Serving Examples

> [!NOTE]
> Xing4.1-Flash reuses the Xing 4 series serving stack — replace `${MODEL_PATH}` with a local path or `XingChen-AGI/Xing4.1-Flash`. The model is a 285B-parameter MoE model; in BF16, weights alone require approximately **8×80 GB** of memory (`--tensor-parallel-size 8`), and longer contexts require proportionally more resources. The native context length is 1M; set the context parameters (`--max-model-len` / `--context-length`) to a value the hardware can accommodate.

**vLLM** — official out-of-tree plugin ([XingChen-AGI/xing4-vllm-plugin](https://github.com/XingChen-AGI/xing4-vllm-plugin)):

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

**SGLang** — build from source based on PR #63234:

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

After startup, the OpenAI-compatible API is available at `http://localhost:8000/v1`.

## Recommended Parameters

| Scenario | `temperature` | `top_p` | `repetition_penalty` |
| --- | --- | --- | --- |
| Agent / Code | 0.8 | 0.95 | 1.05 |
| Reasoning | 1.0 | 0.95 | 1.05 |
| General | 0.6 | 0.95 | 1.05 |

## Use Cases

- **Agentic collaborative office work**: Multi-step office workflows, cross-tool orchestration, and structured report generation with multi-source material cross-verification;
- **Deep research**: Sustained multi-source investigation, producing structured and verifiable deliverables;
- **Agentic coding**: 3D creative coding, cybersecurity tasks, complete frontend generation (single-file, zero-dependency, offline-ready web apps), data analysis and reporting;

## Disclaimer

Like all generative language models, Xing4.1-Flash may produce inaccurate or unexpected outputs. Outputs are generated automatically by the model and do not represent the views of China Telecom. Please independently verify important information and do not use the model for purposes that violate applicable laws and regulations.

Do not use Xing4 or its derivative models for any activity that endangers national security or public safety or violates laws and regulations, nor for internet services that have not undergone the required safety review and filing.

## Citation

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

**Developed by China Telecom Artificial Intelligence Technology (Beijing) Co., Ltd.**

Chinese name: 中电信人工智能科技（北京）有限公司

English name: China Telecom Artificial Intelligence Technology (Beijing) Co., Ltd.

[XingChen-AGI Open Source Organization](https://modelscope.cn/organization/XingChen-AGI)

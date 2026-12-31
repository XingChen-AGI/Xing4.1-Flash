#!/bin/bash

# 替换为本机通信 IP，与启动命令中的 --dp-address 保持一致。
local_ip="192.0.2.11"
# 替换为绑定上述 IP 的实际网卡名。
nic_name="eth0"
# 替换为容器内包含 config.json 和 chat_template.jinja 的权重目录。
weights="/yourpath/models/xing4.1-flash"

current_dir=$(cd -- "$(dirname -- "$0")" && pwd)
log_file="${current_dir}/${local_ip}_$(date +%Y%m%d_%H%M).log"
echo "master_ip is ${5}" >> $log_file 2>&1
echo "nic_name is ${nic_name}" >> $log_file 2>&1
echo "local_ip is ${local_ip}" >> $log_file 2>&1

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=600
export HCCL_CONNECT_TIMEOUT=600

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=2048
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export VLLM_USE_V1=1

#export USE_MULTI_BLOCK_POOL=1
export ASCEND_RT_VISIBLE_DEVICES=$1
export ASCEND_BUFFER_POOL=0:0
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:/usr/local/lib:$LD_LIBRARY_PATH
#export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD

export CPU_AFFINITY_CONF=1
export ASCEND_AGGREGATE_ENABLE=1
export ASCEND_TRANSPORT_PRINT=1
export ACL_OP_INIT_MODE=1
#export VLLM_ASCEND_ENABLE_FUSED_MC2=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_LOGGING_LEVEL=INFO
export PYTHONHASHSEED=0
#export VLLM_PREFIX_CACHE_RETENTION_INTERVAL=0

#export VLLM_ASCEND_ENABLE_MLAPO=1
#export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_USE_FASTOKENS=1

export VLLM_USE_V2_MODEL_RUNNER=1

unset LOCAL_RANK RANK WORLD_SIZE MASTER_ADDR MASTER_PORT DIST_INIT_METHOD 2>/dev/null || true

nohup vllm serve "$weights" \
 --host 0.0.0.0 \
 --port $2 \
 --data-parallel-size $3 \
 --data-parallel-rank $4 \
 --data-parallel-address $5 \
 --data-parallel-rpc-port $6 \
 --tensor-parallel-size $7 \
 --enable-expert-parallel \
 --seed 1024 \
 --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
 --served-model-name xing4.1-flash \
 --max-model-len 32768 \
 --max-num-batched-tokens 512 \
 --max-num-seqs 64 \
 --trust-remote-code \
 --gpu-memory-utilization 0.95 \
 --async-scheduling \
 --cp-kv-cache-interleave-size 128 \
 --attention_config.indexer_kv_dtype int8 \
 --kv-cache-dtype int8 \
 --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64]}' \
 --additional-config '{"tokenizer_cache_gb": 1, "scheduler_config": {"recompute_scheduler_enable": true}, "finegrained_tp_config": {"lmhead_tensor_parallel_size": 2, "embedding_tensor_parallel_size": 2}, "enable_cpu_binding": true, "enable_flashcomm1": true, "enable_mlapo":true, "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}, "multistream_overlap_shared_expert": true, "enable_shared_expert_dp": true, "weight_nz_mode":2}' \
 --profiler-config '{"profiler": "torch", "torch_profiler_dir": "./vllm_profile", "torch_profiler_with_stack": false}' \
 --uvicorn-log-level "error" \
 --chat-template "${weights}/chat_template.jinja" \
 --tokenizer-mode hf \
 --enable-prompt-tokens-details \
 --kv-transfer-config \
  "{\"kv_connector\": \"MooncakeConnectorV1\",
    \"kv_role\": \"kv_consumer\",
    \"kv_port\": \"30300\",
	\"kv_connector_extra_config\": {
    \"prefill\": {
    \"dp_size\": 2,
    \"tp_size\": 1
   },
    \"decode\": {
    \"dp_size\": $3,
    \"tp_size\": $7
   }
  }
}" \
 >> $log_file 2>&1 &

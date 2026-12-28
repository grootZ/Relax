#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 VL SFT on 2 x 8 H20-141G with Muon, one MTP layer and DeepEP.
# The reference environment uses DeepEP and emerging-optimizers 0.3.0 on every worker.
# MODEL_DIR, DATA_PATH (JSONL) and SAVE_DIR must be visible to both nodes.
# SAVE_DIR holds native checkpoints. Reuse it to resume the same training run.
set -euo pipefail
export WORKDIR="${WORKDIR:-/root/qwen38}"
export MODEL_DIR=${MODEL_DIR:-/data1/zhujinlei/Qwen4-35B-A3B}
export DATA_PATH=${DATA_PATH:-/data1/zhujinlei/opensearch_vl/32k/train.jsonl}
export RELAX_PROPAGATE_ENV_VARS="CUDA_VISIBLE_DEVICES,XPU_VISIBLE_DEVICES,RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"
export XMLIR_USE_HYDRA_LINEAR=${XMLIR_USE_HYDRA_LINEAR:-1}
export XMLIR_ENABLE_FAST_FC=${XMLIR_ENABLE_FAST_FC:-1}
export XMLIR_MATMUL_FAST_MODE=${XMLIR_MATMUL_FAST_MODE:-1}
export XMLIR_MEMCPY_RETRY_SYNC=${XMLIR_MEMCPY_RETRY_SYNC:-false}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-eth0}
export BKCL_RDMA_NICS=${BKCL_RDMA_NICS:-bond0,bond1,bond2,bond3,bond4,bond5,bond6,bond7}
unset http_proxy && unset https_proxy
JOB_HTTP_PROXY="${JOB_HTTP_PROXY:-http://agent.baidu.com:8891}"
JOB_NO_PROXY="${JOB_NO_PROXY:-localhost,127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16}"

now=$(date "+%Y%m%d-%H%M%S")
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"


ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${MODEL_DIR:?Set MODEL_DIR to the Qwen4-35B-A3B HF checkpoint}"
DATA_PATH=${DATA_PATH:-${DATA_DIR:?Set DATA_PATH or DATA_DIR}/train.jsonl}
# : "${SAVE_DIR:?Set SAVE_DIR to the native checkpoint directory}"
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "$ROOT/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi
source "$ROOT/scripts/models/qwen4-35B-A3B.sh"

# Ray actors on every node need the same training and network settings.
train_env=$(python3 - <<'PYENV'
import json
import os

env = {
    "MCORE_QSA_SPARSE_BACKEND": "flex",
    "RELAX_QWEN38_QSA_FUSED_ATTENTION": "xfa",
    # "RELAX_QWEN38_QSA_FUSED_SELECTOR": "1",
    "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
    "RELAX_QWEN38_QSA_SPARSE_BLOCKMASK": "1",
    "RELAX_QWEN38_QSA_LOCAL_QUERY": "1",
    "RELAX_QWEN38_QSA_ROUTED_QKV": "1",
    "RELAX_QWEN38_QSA_RECOMPUTE_REPLAY": "1",
    "RELAX_QWEN38_QSA_CPU_LAYOUT": "0",
    "RELAX_QWEN38_QSA_COMMUNITY_BACKEND": "",
    "QWEN38_PLE_CPU_OFFLOAD": "1",
    "RELAX_QWEN38_PLE_STREAMED": "0",
    "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
    "RELAX_SKIP_NONFINITE_GRAD": "0",
    "NVTE_FLASH_ATTN_V2": "1",
    "NVTE_FLASH_ATTN_V3": "0",
    "NVTE_FLASH_ATTN_V4": "0",
    "NCCL_NVLS_ENABLE": "0",
    "NCCL_P2P_DISABLE": "0",
    "NCCL_NET_PLUGIN": "",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    # "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,garbage_collection_threshold:0.8",
    "TOKENIZERS_PARALLELISM": "false",

    "CUDA_DEVICE_MAX_CONNECTIONS": "8",
    "MCORE_FLEX_EP_ASYNC_FINISH": "0",
    "MCORE_FLEX_EP_ALLOCATE_ON_COMM_STREAM": "0",
    "MCORE_MUON_BATCHED_NS": "1",
}
for name in (
    "NCCL_IB_DISABLE",
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
):
    if name in os.environ:
        env[name] = os.environ[name]
print(json.dumps(env))
PYENV
)

seq_length=${SEQ_LENGTH:-8192}
train_args=(
    # Model and Ray resources.
    "${MODEL_ARGS[@]}"
    --moe-aux-loss-coeff 0
    --hf-checkpoint "$MODEL_DIR"
    --ref-load "$MODEL_DIR"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    --resource '{"sft":[1,0],"actor":[1,16]}'
    --actor-num-nodes 2
    --actor-num-gpus-per-node 8

    # SFT data and batching.
    --loss-type sft
    --prompt-data "$DATA_PATH"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 16384
    --sft-invalid-multimodal-strategy error
    --sft-oversize-strategy skip
    # --num-epoch 1
    --global-batch-size "${GLOBAL_BATCH_SIZE:-1024}"
    --micro-batch-size 1
    --seq-length "$seq_length"
    --rollout-max-context-len "$seq_length"
    --max-tokens-per-gpu "$seq_length"
    --use-dynamic-batch-size
    --calculate-per-token-loss
    --data-pad-size-multiplier 128
    --sft-prefetch-num-workers 16
    --sft-max-in-flight-steps 2
    --num-data-storage-units 2

    # Trainable parameters and MTP.
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list '(^|\.)per_layer_embedding\.|self_attention\.indexer\.'
    --enable-mtp-training
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1
    --mtp-detach-paths none

    # Parallelism and expert dispatch.
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-grouped-gemm

    # Precision and activation memory.
    --colocate
    --no-offload-train
    --no-rope-fusion
    --attention-backend flash
    --attention-softmax-in-fp32
    --bf16
    --attention-dropout 0
    --hidden-dropout 0
    --accumulate-allreduce-grads-in-fp32
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --sft-chunked-logits
    --sft-logits-chunk-size 1024

    # Optimizer and schedule.
    --optimizer muon
    --use-distributed-optimizer
    --no-store-param-remainders
    --no-use-precision-aware-optimizer
    --lr 2e-5
    --lr-decay-style cosine
    --min-lr 2e-6
    --lr-warmup-fraction 0.05
    --lr-warmup-init 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --seed 1234
    --rollout-seed 1234
    --num-rollout "${NUM_ROLLOUT:-200}"

    # Checkpointing and actor environment.
    # --load "$SAVE_DIR"
    # --save "$SAVE_DIR"
    # --save-interval 20
    # --max-actor-ckpt-to-keep 3
    # --ckpt-format torch_dist
    --use-health-check
    --train-env-vars "$train_env"
)

if [[ -n "${WANDB_API_KEY:-}" && "${WANDB_MODE:-}" != disabled ]]; then
    train_args+=(
        --tb-experiment-name qwen4-35B-A3B-8l-vl-sft
        --use-wandb
        --wandb-team "${WANDB_TEAM:-kscott18-hillsborough-community-college}"
        --wandb-project qwen4-35B-A3B-vl-sft
        --wandb-group "qwen4-35B-A3B-8l-vl-sft-8xklx-${now}"
        --wandb-key "${WANDB_API_KEY}"
        --disable-wandb-random-suffix
        --no-use-metrics-service
    )
fi

if [[ -n "${PROFILE_STEP:-}" ]]; then
    train_args+=(
        --use-pytorch-profiler
        --profile-ranks 0 1 2 3 4 5 6 7
        --profile-step-start "${PROFILE_STEP}"
        --profile-step-end "${PROFILE_STEP}"
        # --profile-with-stack
    )
fi

################################  launch  #####################################
EXTRA_ENV_VARS_JSON="
    \"MASTER_ADDR\": \"${MASTER_ADDR}\",
    \"XPU_CUPTI_ENABLE_DEVICE\": \"0\",
    \"XPU_ENABLE_PROFILER_TRACING\": \"1\",
    \"XPU_CUPTI_ENABLE_KERNEL_FILTER\": \"0\",
    \"XMLIR_ENABLE_FALLBACK_TO_CPU_BOOL\": \"${XMLIR_ENABLE_FALLBACK_TO_CPU_BOOL:-false}\",
    \"XDNN_USE_FAST_GELU\": \"1\",
    \"XMLIR_ENABLE_MEMCPY_SPLIT\": \"1\",
    \"http_proxy\": \"${JOB_HTTP_PROXY}\",
    \"https_proxy\": \"${JOB_HTTP_PROXY}\",
    \"no_proxy\": \"${JOB_NO_PROXY}\",
    \"DISABLE_CAST_CACHE\": \"0\",
    \"RELAX_XPU_WEIGHTED_SWIGLU\": \"${RELAX_XPU_WEIGHTED_SWIGLU:-1}\",
    \"RELAX_XPU_HEAD_CACHE\": \"${RELAX_XPU_HEAD_CACHE:-1}\",
    \"RELAX_FAST_LINEAR_GEMM\": \"1\",
    \"RELAX_PROPAGATE_ENV_VARS\": \"${RELAX_PROPAGATE_ENV_VARS}\""

source "${SCRIPT_DIR}/../../entrypoint/runtime-env-klx.sh"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    --submission-id "${SUBMISSION_ID:-qwen4-h20-sft-$(date +%Y%m%d-%H%M%S)}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -m relax.entrypoints.train "${train_args[@]}" "$@" 2>&1 | tee logs/sft-$(date +%Y%m%d-%H%M%S).log

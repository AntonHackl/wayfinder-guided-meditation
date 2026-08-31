#!/usr/bin/env bash
set -euo pipefail

readonly REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly HF_CACHE_ROOT="${WAYFINDER_HF_CACHE_DIR:-$REPOSITORY_ROOT/.cache/huggingface}"
readonly TENSOR_PARALLEL_SIZE="${WAYFINDER_TENSOR_PARALLEL_SIZE:-2}"
if [[ "${CONDA_DEFAULT_ENV:-}" != "wayfinder-mvp" ]]; then
  echo "Activate the project environment first: conda activate wayfinder-mvp" >&2
  exit 2
fi

export HF_HOME="$HF_CACHE_ROOT"
export HF_HUB_CACHE="$HF_CACHE_ROOT/hub"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE_ROOT/hub"
export TRANSFORMERS_CACHE="$HF_CACHE_ROOT/transformers"
# On the tested gx26 dual-A40 host, NCCL peer-to-peer initialization can
# deadlock before vLLM loads any weights. Shared-memory transport remains
# available; it is slower but sufficient for this single-user CLI MVP.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
# FlashInfer's optional top-k/top-p sampler tries to JIT-compile kernels with
# mismatched CUDA 13 component versions on this cluster. vLLM's native sampler
# is fully sufficient for the one-request MVP and avoids nvcc entirely.
export VLLM_USE_FLASHINFER_SAMPLER=0

mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE"

exec vllm serve Qwen/Qwen3-32B \
  --revision 1aecd22f7ae87d957e541aaf933345c33d8a3a26 \
  --dtype bfloat16 --max-model-len 8192 \
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
  --disable-custom-all-reduce \
  --gpu-memory-utilization 0.92 --max-num-seqs 1 "$@"

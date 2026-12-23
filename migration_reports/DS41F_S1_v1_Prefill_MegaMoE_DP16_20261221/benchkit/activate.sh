# Source inside a fresh shell in the node36 2406 MACA 3.11 image.
export PATH=/opt/conda/bin:/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/opt/maca/tools/cu-bridge/lib:/opt/maca/mxshmem/lib:/opt/maca/mxgdrcopy/lib:/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export MACA_PATH=/opt/maca MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export CUDA_PATH=/opt/maca/tools/cu-bridge PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SGLANG_LOAD_MODEL_WORKERS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export FLASHMLA_DIAGNOSTICS=0 DS41_PREFILL_AUDIT=0
export SGLANG_PLUGINS=
unset PYTHONPATH SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD
unset SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT SGLANG_DSV41_ENGRAM_BROKER_SOCKET
unset S1_STAGE_TRACE MC_FORCE_TCP
unset DS41_CP8_SKIP_MIDDLE DS41_CP8_WARM_FRAGMENTS DS41_CP8_KEEP_PACKED_SHORT
unset DS41_CP8_IDLE_JOIN_MS
unset DS41_CP8_BURST_GAP_MS DS41_CP8_LOCAL_REPLAY DS41_DSPARK_MTP_SHARDS
unset DS41_FAST_INPUT_IDS DS41_BLOCKING_COPY_DONE DS41_C600U_DECODE_MLA
unset FLASHMLA_DIAG_EP AB_D_OBSERVE AB_ATTENTION_COMPARE
unset SGLANG_DSV41_ENGRAM_NUMA_NODES
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF SGLANG_KV_CACHE_NON_EXPANDABLE
export LD_LIBRARY_PATH=$(grep -z '^LD_LIBRARY_PATH=' /proc/1/environ | cut -z -d= -f2- | tr -d '\000'):/opt/maca/tools/cu-bridge/lib
unset DS41_P_WARMUP DS41_CP8_BURST_JOIN_MS
export ENABLE_HICACHE=0 PD_HOST=127.0.0.1
export MODEL_PATH=/data/data_shared/DeepSeek-V4.1-Flash-1017

#pragma once
#include <humming/utils/base.cuh>

// The SDK direct-copy primitive zeroes inactive lanes in our probes. Only use
// it for an unconditional call made by a complete physical wave. Predicated
// interfaces below deliberately retain ordinary loads and exact store semantics.
template<typename T> CUDA_INLINE void humming_maca_direct_copy(const T* src, T* dst) {
  if (__activemask() == ~0ULL) {
    if constexpr (sizeof(T) == 4) {
      __builtin_mxc_ldg_b32_bsm(dst, const_cast<T*>(src), 0, -1, true, true, false, true);
      return;
    } else if constexpr (sizeof(T) == 8) {
      __builtin_mxc_ldg_b64_bsm(dst, const_cast<T*>(src), 0, -1, true, true, false, true);
      return;
    } else if constexpr (sizeof(T) == 16) {
      __builtin_mxc_ldg_b128_bsm(dst, const_cast<T*>(src), 0, -1, true, true, false, true);
      return;
    }
  }
  *dst = *src;
}

template<bool Async, typename T, uint32_t Cache=0>
CUDA_INLINE void legacy_load(const T* src, T* dst) {
  if constexpr (Async) humming_maca_direct_copy(src, dst);
  else *dst = *src;
}
template<bool Async, typename T, uint32_t Cache=0>
CUDA_INLINE void legacy_load_pred(const T* src, T* dst, bool pred) {
  if (pred) *dst = *src;
}
template<bool Async, typename T, uint32_t Cache=0>
CUDA_INLINE void legacy_load_zfill(const T* src, T* dst, bool valid) {
  *dst = valid ? *src : T{};
}
template<bool Async, typename T, uint32_t Cache=0>
CUDA_INLINE void legacy_load_zfill_pred(const T* src, T* dst, bool valid, bool pred) {
  if (pred) *dst = valid ? *src : T{};
}

// MACA counts issued operations rather than CUDA commit groups. There is no
// separate commit instruction here. Every wait drains ALL operations, which is
// stronger than wait_group<N>. Initial enablement is limited to two stages.
CUDA_INLINE void cp_async_commit_group() {}
template<uint32_t N> CUDA_INLINE void cp_async_wait_group() {
  __builtin_mxc_arrive(64);
}
__device__ void cp_async_commit_mbarrier(uint64_t*)
  __attribute__((error("Direct-copy experiment does not support mbarrier")));

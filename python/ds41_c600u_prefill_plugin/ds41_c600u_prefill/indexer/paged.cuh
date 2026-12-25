/**
 * \file paged.cuh
 * \brief TopK kernel for DeepSeek v4.
 * Adapted from
 * 1:
 *   https://github.com/vllm-project/vllm/blob/a8c6ee9b787d273916206a29b77feebadb80c368/csrc/persistent_topk.cuh
 * 2:
 *   https://github.com/flashinfer-ai/flashinfer/blob/c2b4db2b1a84448d802f0e6ac445243312bd6a4c/include/flashinfer/topk.cuh
 * DarkSharpness never took a detailed look at these 2 implementation, but his claude code did.
 * So we add credit to the reference implementations.
 */
// The first JIT input is the native deepseek_v4/topk_v2.cuh. Reuse its
// host validation, planner, page transform and radix primitives unchanged.
// These specializations only exist in the plugin's private mode-1 module.
#if SGL_TOPK_MODE != 1 || defined(SGL_TOPK_SCORE_BF16)
#error C600U paged TopK requires mode 1 with FP32 scores
#endif

namespace sglang::device::topk {
inline namespace SGL_TOPK_MODE_NAMESPACE {

struct C600UFoldedStreaming : TopKStreaming {
  SGL_DEVICE static void forward(TopKProblem problem, Smem* smem) {
    const auto tx = threadIdx.x;

    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    __syncthreads();
    PDLWaitPrimary<false>();

    // In the optional single-block MACA path, accumulate one likely hot
    // bin per lane. This leaves every histogram count exactly unchanged.
    const auto common_bin = extract_coarse_bin<kHistBits>(problem.in[problem.seq_len >> 2]);
    uint32_t common_count = 0;
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t) {
      const auto bin = extract_coarse_bin<kHistBits>(val);
      if (bin == common_bin) ++common_count;
      else atomicAdd(&smem->histogram[bin], 1);
    });
    if (common_count) atomicAdd(&smem->histogram[common_bin], common_count);
    const auto num_padding = problem.input_start;
    if (tx == 0 && num_padding != 0) {
      atomicSub(&smem->histogram[extract_coarse_bin<kHistBits>(padding_value())], num_padding);
      atomicAdd(&smem->histogram[0], num_padding);
    }
    __syncthreads();

    // Phase 2: Find the threshold bin
    find_threshold(problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
      const auto [v_lo, v_hi] = coarse_bin_bounds<kHistBits>(threshold_bin);
      smem->v_hi = v_hi;
      smem->v_lo = v_lo;
      if constexpr (kExact) smem->thr_count = smem->histogram[threshold_bin];
    });

    // Phase 3: collect by the bin's two fp32 edges (coarse_bin_bounds), which avoids
    // recomputing the fp16 bin of every score.
    const auto v_hi = smem->v_hi;
    const auto v_lo = smem->v_lo;
    const auto topk = problem.topk;
    const bool zero_bin = kExact && zero_bin_shortcut(v_lo);
    if constexpr (kExact) {
      if (!zero_bin && smem->thr_count > kMaxNumTie) [[unlikely]] {
        // The threshold bin overflows the staging buffer (known from the histogram):
        // the collect pass builds refine_ties' first histogram instead of staging.
        return collect_overflow(problem, smem, v_lo, v_hi);
      }
    }
    if (zero_bin) {
      if (tx == 0) smem->tie_nonzero = 0;
      __syncthreads();
    }
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
      if (val >= v_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]] {
          problem.emit(pos, idx);
        }
      } else if (val >= v_lo) {
        const auto pos = atomicAdd(&smem->count_eq, 1);
        if (zero_bin && __float_as_uint(val) != 0u) atomicOr(&smem->tie_nonzero, 1u);
        if (pos < kMaxNumTie) [[likely]] {
          smem->tie_values[pos] = {val, idx};
        }
      }
    });

    // Phase 4: handle ties. The output layout follows the collect counts, not the
    // histogram's, so it stays consistent with the fp32 classification above.
    __syncthreads();
    if constexpr (kExact) {
      if (smem->count_eq > kMaxNumTie && (!zero_bin || smem->tie_nonzero != 0)) [[unlikely]] {
        // See the register path.
        refine_ties(problem, smem, v_lo, v_hi, smem->count_eq);
      }
    }
    handle_staged_ties(problem, smem);
  }
};

}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang::device::topk

namespace sglang {
inline namespace SGL_TOPK_MODE_NAMESPACE {

// Probe a common score, then prove the result over every valid position.
// For a true cutoff, any distinct ties fill the last slots in mode 1.
// If more than k positions exceed the probe, select over that smaller set
// with the existing exact radix primitive. Overflow falls back to full TopK.
struct RepeatedCutoff : Streaming {
  template <uint32_t K>
  SGL_DEVICE static bool candidate(const TopKProblem& problem, float& pivot) {
    if (problem.topk != K || problem.input_start != 0) return false;
    // A short run of distinct scores can cover one or two probes. Use a
    // majority only to propose a cutoff. Every valid position is checked.
    const auto q = problem.seq_len >> 2;
    const float a = problem.in[q], b = problem.in[2 * q], c = problem.in[3 * q];
    const float d = problem.in[q / 2], e = problem.in[3 * q + q / 2];
    if (a == b || a == c || b == c) {
      pivot = (a == b || a == c) ? a : b;
      if ((a == b && b == c) || d == pivot || e == pivot) return true;
    }
    pivot = d;
    return d == e && (a == d || b == d || c == d);
  }

  template <uint32_t K>
  static __device__ __noinline__ bool select(const TopKProblem problem, Smem* s, float pivot) {
    static_assert(K == 512 || K == 2048);
    const auto tx = threadIdx.x;
    if (tx == 0) {
      s->count_gt = 0;
      s->count_eq = 0;
    }
    __syncthreads();
    uint32_t first = UINT_MAX, last = UINT_MAX;
    uint32_t n = 0;
    uint32_t ids[4] = {};
    bool invalid = false;
    for_each_input(problem.in, problem.seq_len, [&](float value, uint32_t index) {
      invalid |= value != value;
      if (value == pivot) {
        if constexpr (K == 2048) {
          if (first == UINT_MAX) first = index;
        }
        last = index;
      }
      if (value > pivot) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (n == i) ids[i] = index;
        }
        ++n;
      }
    });
    // One reservation per lane. If the row fits the existing tie buffer
    // but a lane overflowed its local array, only that lane rescans its
    // vector strip. Every reserved slot then has exactly one writer.
    const uint32_t base = n == 0 && !invalid ? 0 : atomicAdd(&s->count_gt, invalid ? kMaxNumTie + 1 : n);
    const bool pair = K == 2048 && first != last;
    const uint32_t eq = last == UINT_MAX ? 0 : atomicAdd(&s->count_eq, pair ? 2u : 1u);
    __syncthreads();
    const uint32_t gt = s->count_gt;
    const bool hit = gt <= kMaxNumTie && gt + s->count_eq >= K;
    // A miss aliases the histogram in the original routine.
    if (!hit) {
      __syncthreads();
      if constexpr (K == 512) {
        impl::C600UFoldedStreaming::forward(problem, s);
        return true;
      }
      return false;
    }
    if (n <= 4) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i < n) s->tie_values[base + i].idx = ids[i];
      }
    } else {
      auto pos = base;
      for_each_input(problem.in, problem.seq_len, [&](float value, uint32_t index) {
        if (value > pivot) s->tie_values[pos++].idx = index;
      });
    }
    __syncthreads();
    if (gt <= K) {
      for (uint32_t i = tx; i < gt; i += kBlockSize) problem.emit(i, s->tie_values[i].idx);
      if (last != UINT_MAX && gt + eq < K) problem.emit(gt + eq, last);
      if (pair && gt + eq + 1 < K) problem.emit(gt + eq + 1, first);
    } else {
      if constexpr (K < kMaxNumTie) {
        for (uint32_t i = tx; i < gt; i += kBlockSize) {
          s->tie_values[i].value = problem.in[s->tie_values[i].idx];
        }
        __syncthreads();
        if (gt <= kBlockSize) {
          radix_tie_select<1>(s->tie_values, problem, 0, gt, K, &s->tie_handle);
        } else {
          radix_tie_select<2>(s->tie_values, problem, 0, gt, K, &s->tie_handle);
        }
      }
    }
    __syncthreads();
    return true;
  }
};

// Only the non-cluster, non-PDL launches can take these fast paths. Keep
// the register path for shorter rows and the original reduction on a miss.
template <TopKMode Mode, int Level>
SGL_DEVICE void c600u_select(TopKPagedParams params) {
  device::enable_smem_spilling();
  __shared__ impl::MaxSmem<Register2::Smem, Register4::Smem, Streaming::Smem> smem;
  __shared__ int32_t staged[kMaxTopK];
  const auto bx = blockIdx.x;
  auto problem = params.problem(bx);
  if (problem.seq_len <= problem.topk) {
    return trivial_transform<false, Mode>(problem, params.get_transform<Mode>(bx));
  }
  auto* scratch = reinterpret_cast<Streaming::Smem*>(&smem);
  float pivot;
  if constexpr (Mode == TopKMode::INDICES) {
    if (problem.seq_len > kReg2MaxSeqLen && RepeatedCutoff::candidate<2048>(problem, pivot) &&
        RepeatedCutoff::select<2048>(problem, scratch, pivot)) return;
  } else {
    static_assert(Mode == TopKMode::PAGE_TABLE && Level == 2);
    problem.out = staged;
  }
  if constexpr (Level == 1) {
    __builtin_assume(problem.seq_len <= kReg4MaxSeqLen);
    Register4::forward<false>(problem, &smem);
  } else if (problem.seq_len <= kReg4MaxSeqLen) {
    Register4::forward<false>(problem, &smem);
  } else if constexpr (Mode == TopKMode::PAGE_TABLE) {
    if (RepeatedCutoff::candidate<512>(problem, pivot)) {
      RepeatedCutoff::select<512>(problem, scratch, pivot);
    } else {
      Streaming::forward<false>(problem, &smem);
    }
  } else {
    Streaming::forward<false>(problem, &smem);
  }
  device::PDLTriggerSecondary<false>();
  if constexpr (Mode == TopKMode::PAGE_TABLE) {
    __syncthreads();
    paged_transform<Mode>(problem, params.get_output_ptr(bx), params.get_transform<Mode>(bx));
  }
}

template <>
TOPK_KERNEL void topk_main_kernel<false, 1, TopKMode::INDICES>(const __grid_constant__ TopKPagedParams params) {
  c600u_select<TopKMode::INDICES, 1>(params);
}

template <>
TOPK_KERNEL void topk_main_kernel<false, 2, TopKMode::INDICES>(const __grid_constant__ TopKPagedParams params) {
  c600u_select<TopKMode::INDICES, 2>(params);
}

template <>
TOPK_KERNEL void topk_main_kernel<false, 2, TopKMode::PAGE_TABLE>(const __grid_constant__ TopKPagedParams params) {
  c600u_select<TopKMode::PAGE_TABLE, 2>(params);
}

}  // namespace SGL_TOPK_MODE_NAMESPACE
}  // namespace sglang

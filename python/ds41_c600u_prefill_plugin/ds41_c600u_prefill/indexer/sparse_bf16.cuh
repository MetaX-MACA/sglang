/* 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved. */
/**
 * \brief DeepSeek-V4.1's bf16 top-k kernel for short rows (<= 16384 scores)
 * Adapted from https://github.com/deepseek-ai/DeepSelect
 * Plain SIMT (no tensor cores or clusters), tuned for 16384-wide rows with k = 512.
 */
#pragma once

// Included after deepseek_v4/topk_bf16_small.cuh in the plugin JIT module.
// Keep S1's layout, full two-byte selection and page translation.
namespace sglang {

template <>
__global__ __launch_bounds__(TopKBF16Config::kBlockSize, TopKBF16Config::kOccupancy)  //
    void topk_bf16_small_kernel<false>(const __grid_constant__ TopKBF16Params params) {
  using namespace device;
  using C = TopKBF16Config;
  using vec_t = C::vec_t;
  __shared__ C::Smem smem;

  const auto bx = blockIdx.x;
  const auto tx = threadIdx.x;
  const auto lane_id = warp::get_lane_id();
  const auto warp_id = tx / kWarpThreads;
  const auto topk = params.topk;
  // a selected index i maps through this row's table to slot
  // table[i >> page_bits] << page_bits | (i & mask); -1 past what the row has
  const auto* __restrict__ table = params.page_table + bx * params.page_table_stride;
  auto* __restrict__ out = params.page_indices + bx * params.page_indices_stride;
  const auto page_bits = params.page_bits;
  const auto page_mask = (1u << page_bits) - 1;
  const auto transform = [&](uint32_t idx) -> int32_t {
    return (table[idx >> page_bits] << page_bits) | static_cast<int32_t>(idx & page_mask);
  };

  {
    using zero_vec_t = AlignedVector<uint32_t, 4>;
    static_assert(sizeof(smem.histogram) % sizeof(zero_vec_t) == 0);
    constexpr uint32_t kZeroVecs = sizeof(smem.histogram) / sizeof(zero_vec_t);
    zero_vec_t zeros;
    zeros.fill(0);
#pragma unroll
    for (uint32_t idx = tx; idx < kZeroVecs; idx += C::kBlockSize) {
      zeros.store(smem.histogram, idx);
    }
    if (tx == 0) smem.count_gt_eq = 0;
  }

  // NOTE: we prefetch metadata like seq_len
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto* __restrict__ scores_row = params.scores + bx * params.score_stride;
  if (seq_len <= topk) {  // every element is selected, -1 past the row
    PDLWaitPrimary<false>();
    for (uint32_t t = tx; t < topk; t += C::kBlockSize) {
      out[t] = t < seq_len ? transform(t) : -1;
    }
    return PDLTriggerSecondary<false>();
  }
  PDLWaitPrimary<false>();

  // Contiguous slices of whole vectors, balanced so short rows still spread over the block.
  // Only the last vector of a row can be partial; it is padded with NaNs (see kPadElem).
  const uint32_t num_vecs = div_ceil(seq_len, C::kVecSize);
  const uint32_t num_full = seq_len / C::kVecSize;
  const uint32_t vecs_per_thread = num_vecs / C::kBlockSize;
  const uint32_t vecs_rem = num_vecs % C::kBlockSize;
  const uint32_t vec_start = tx * vecs_per_thread + min(tx, vecs_rem);
  const uint32_t num_my = vecs_per_thread + (tx < vecs_rem ? 1 : 0);
  vec_t vecs[C::kMaxVecs];
#pragma unroll
  for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
    if (i >= num_my) break;
    const auto v = vec_start + i;
    if (v < num_full) {
      vecs[i].load(scores_row, v);
    } else {
      const auto* ptr = reinterpret_cast<const uint16_t*>(scores_row) + v * C::kVecSize;
      const auto n = seq_len - v * C::kVecSize;  // in [1, kVecSize)
#pragma unroll
      for (uint32_t j = 0; j < C::kVecSize / 2; ++j) {
        vecs[i][j].x = bitcast<bf16_t>(2 * j + 0 < n ? ptr[2 * j + 0] : static_cast<uint16_t>(C::kPadElem));
        vecs[i][j].y = bitcast<bf16_t>(2 * j + 1 < n ? ptr[2 * j + 1] : static_cast<uint16_t>(C::kPadElem));
      }
    }
  }

  __syncthreads();

  // Pass 1: histogram of the raw high byte (sign + 7 exponent bits)
  const auto hist_msb = smem.histogram[0];
  // Fold each thread's most accessible bin in registers before atomics.
  // This is a counter optimization only. All scores retain both bytes.
  const uint32_t sample = num_my ? bitcast<uint32_t>(vecs[0][0]) : 0u;
  const uint32_t common_hi = (sample >> 8) & 255u;
  uint32_t hi_count = 0;
#pragma unroll
  for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
    if (i >= num_my) break;
#pragma unroll
    for (uint32_t j = 0; j < C::kVecSize / 2; ++j) {
      const auto raw = bitcast<uint32_t>(vecs[i][j]);
      /// NOTE: spelled as byte extraction so the address is one PRMT + one LEA per element
      const auto b0 = __byte_perm(raw, 0, 0x4441);
      const auto b1 = __byte_perm(raw, 0, 0x4443);
      if (b0 == common_hi) ++hi_count;
      else atomicAdd(hist_msb + b0 + (b0 >> 7) * C::kNegShift, 1);
      if (b1 == common_hi) ++hi_count;
      else atomicAdd(hist_msb + b1 + (b1 >> 7) * C::kNegShift, 1);
    }
  }
  if (hi_count) atomicAdd(hist_msb + common_hi + (common_hi >> 7) * C::kNegShift, hi_count);
  __syncthreads();

  const auto pivot_of = [&](const uint32_t* hist, uint32_t k, bool msb_mode, bool neg) -> TopKBF16Pivot {
    if (warp_id == 0) topk_bf16_find_pivot_warp(hist, k, msb_mode, neg, lane_id, smem);
    __syncthreads();
    return {smem.pivot_bin, smem.pivot_remain};
  };
  const auto msb = pivot_of(hist_msb, topk, true, false);
  const bool negative = msb.bin < 0x80;
  const auto pivot_hi = negative ? 0xFF - msb.bin : msb.bin - 0x80;  // raw high byte

  // Only matching high bytes can reach the low-byte pivot.
  const auto hist_lsb = smem.histogram[1];
  const uint32_t common_lo = sample & 255u;
  uint32_t lo_count = 0;
#pragma unroll
  for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
    if (i >= num_my) break;
#pragma unroll
    for (uint32_t j = 0; j < C::kVecSize / 2; ++j) {
      const auto raw = bitcast<uint32_t>(vecs[i][j]);
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const auto bits = raw >> (b * 16);
        if (((bits >> 8) & 255u) != pivot_hi) continue;
        const uint32_t lo = bits & 255u;
        if (lo == common_lo) ++lo_count;
        else atomicAdd(hist_lsb + lo, 1);
      }
    }
  }
  if (lo_count) atomicAdd(hist_lsb + common_lo, lo_count);
  __syncthreads();

  const auto lsb = pivot_of(hist_lsb, msb.remain, false, negative);
  const uint32_t pivot_lo = negative ? 0xFF - lsb.bin : lsb.bin;
  const uint32_t pivot_bits = pivot_hi << 8 | pivot_lo;
  const auto pivot_x2 = bitcast<bf16x2_t>(pivot_bits << 16 | pivot_bits);

  // Census: one bit per element of the slice, in element order (vector i fills byte i)
  uint32_t gt_mask = 0;
  uint32_t eq_mask = 0;
#pragma unroll
  for (uint32_t i = 0; i < C::kMaxVecs; ++i) {
    if (i >= num_my) break;
    uint32_t gt[4], eq[4];
#pragma unroll
    for (uint32_t j = 0; j < C::kVecSize / 2; ++j) {
      gt[j] = __hgt2_mask(vecs[i][j], pivot_x2);
      eq[j] = __heq2_mask(vecs[i][j], pivot_x2);
    }
    // drop the new byte into slot i, keeping the other three
    constexpr uint32_t kInsert[4] = {0x3214, 0x3240, 0x3410, 0x4210};
    gt_mask = __byte_perm(gt_mask, topk_bf16_pack_hits(gt), kInsert[i]);
    eq_mask = __byte_perm(eq_mask, topk_bf16_pack_hits(eq), kInsert[i]);
  }
  const uint32_t cnt_gt = __popc(gt_mask);
  const uint32_t cnt_eq = __popc(eq_mask);

  // Block-wide exclusive prefix of (gt, eq), packed: one warp scan plus one shared atomic per
  // warp. Warps land in arrival order, which is fine since the output is unordered.
  const uint32_t local = cnt_gt << 16 | cnt_eq;
  const uint32_t warp_inc = warp::inclusive_sum(local, lane_id);
  uint32_t warp_base = 0;
  if (lane_id == kWarpThreads - 1) warp_base = atomicAdd(&smem.count_gt_eq, warp_inc);
  warp_base = __shfl_sync(warp::kFullMask, warp_base, kWarpThreads - 1);
  const uint32_t before = warp_base + warp_inc - local;

  // Everything above the pivot is taken, plus `remain` of the elements equal to it.
  uint32_t eq_total = lsb.remain;
  if (pivot_bits == C::kNegZeroBits) {
    /// NOTE: the census compares as floats, so a -0 pivot also sees +0 as equal while the
    /// histogram ranked +0 above it. Both are worth the same, so let the equal quota absorb
    /// them: the quota then has to come from the census total (one extra barrier, rare).
    __syncthreads();
    eq_total = topk - (smem.count_gt_eq >> 16);
  }
  const uint32_t gt_before = before >> 16;
  const uint32_t eq_before = before & 0xFFFF;
  const uint32_t eq_start = min(eq_before, eq_total);
  const uint32_t eq_quota = min(eq_before + cnt_eq, eq_total) - eq_start;
  // keep only `eq_quota` of the equal bits (which ones does not matter)
  if (eq_quota == 0) {
    eq_mask = 0;
  } else {
#pragma unroll 1
    for (uint32_t n = cnt_eq; n > eq_quota; --n) {
      eq_mask &= eq_mask - 1;
    }
  }

  uint32_t hits = gt_mask | eq_mask;
  auto* dst = smem.stage + gt_before + eq_start;
  const uint32_t elem_base = vec_start * C::kVecSize;
  while (hits != 0) {
    const auto e = __ffs(hits) - 1;
    hits &= hits - 1;
    *dst++ = elem_base + e;
  }

  PDLTriggerSecondary<false>();
  __syncthreads();

  // Slots past the census total were never staged (only NaN scores cause that: counted by the
  // histogram, never selected); write -1 there.
  const uint32_t totals = smem.count_gt_eq;
  const uint32_t num_staged = (totals >> 16) + min(totals & 0xFFFFu, eq_total);
  // TODO(perf): unroll once k regularly exceeds 512.
  for (uint32_t t = tx; t < topk; t += C::kBlockSize) {
    out[t] = t < num_staged ? transform(smem.stage[t]) : -1;
  }
}

}  // namespace sglang

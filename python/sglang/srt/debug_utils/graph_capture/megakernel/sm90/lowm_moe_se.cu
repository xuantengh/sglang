// The MoE block at a few rows with its shared expert folded in as one more
// expert per token, and the block's output written whole: out =
// bf16(sigmoid(x . gate) * shared + bf16(routed sum)), which is what the shared
// expert's GEMMs, SiLU-and-mul and _fused_gate_sigmoid_mul_add_kernel compute
// after the routed experts. The shared expert has the routed experts' TP8
// shapes (gate_up [256, 4096], down [4096, 128]).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

namespace {

constexpr int kHidden = 4096;
constexpr int kInter = 128;
constexpr int kBlock = 128;
constexpr float kFp8Max = 448.0f;
// Each lane of gemm1 owns 16 K-elements of a 512-wide stripe; 8 stripes cover
// the hidden size.
constexpr int kStripes = kHidden / 512;
constexpr int kGemm1Warps = 8;
constexpr int kGemm1Threads = 32 * kGemm1Warps;
constexpr int kGemm2RowsPerCta = 32;
constexpr int kGemm2Threads = 8 * kGemm2RowsPerCta;
constexpr int kMaxTopk = 16;
static_assert(kGemm1Threads * 16 == kHidden,
              "gemm1 quantizes one activation row, 16 values a thread");
static_assert(kMaxTopk * 8 <= kGemm2Threads,
              "gemm2 quantizes every expert row of a token at once");

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ----- 1D TMA (cp.async.bulk) into shared memory, completed on an mbarrier
// ----- Weight streaming goes through the bulk-copy engine: a handful of CTAs
// then keeps HBM busy, which per-thread 16-byte loads do not at this grid size.
__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)),
               "r"(count)
               : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   smem_u32(bar)),
               "r"(bytes)
               : "memory");
}

// `bytes` a multiple of 16, both addresses 16-byte aligned.
__device__ __forceinline__ void bulk_load(void *dst, const void *src,
                                          uint32_t bytes, uint64_t *bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
               "bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile("{\n"
               ".reg .pred done;\n"
               "WAIT_%=:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
               "@!done bra.uni WAIT_%=;\n"
               "}\n" ::"r"(smem_u32(bar)),
               "r"(phase)
               : "memory");
}

__device__ __forceinline__ float group8_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  return v;
}

__device__ __forceinline__ float group8_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

// Reads data a programmatic primary wrote: through L2, and never on the
// read-only path a __restrict__ const pointer allows, which the compiler may
// hoist above griddepcontrol.wait.
__device__ __forceinline__ void load_bf16x16_cg(const __nv_bfloat16 *src,
                                                float (&out)[16]) {
  const uint4 *p = reinterpret_cast<const uint4 *>(src);
  uint4 halves[2] = {__ldcg(p), __ldcg(p + 1)};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat162 *v =
        reinterpret_cast<const __nv_bfloat162 *>(&halves[h]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(v[i]);
      out[8 * h + 2 * i] = f.x;
      out[8 * h + 2 * i + 1] = f.y;
    }
  }
}

__device__ __forceinline__ void load_bf16x16(const __nv_bfloat16 *src,
                                             float (&out)[16]) {
  const uint4 *p = reinterpret_cast<const uint4 *>(src);
  uint4 halves[2] = {p[0], p[1]};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat162 *v =
        reinterpret_cast<const __nv_bfloat162 *>(&halves[h]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(v[i]);
      out[8 * h + 2 * i] = f.x;
      out[8 * h + 2 * i + 1] = f.y;
    }
  }
}

// Quantizes 16 values of a 128-group spread over 8 consecutive lanes in place
// (E4M3 values as floats) with the group-quant kernel's arithmetic; returns the
// group's dequant scale.
__device__ __forceinline__ float quantize_group(float (&v)[16]) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(group8_max(amax), 1e-10f);
  const float quant = kFp8Max / amax;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    v[i] = float(__nv_fp8_e4m3(fminf(v[i] * quant, kFp8Max)));
  return amax * (1.f / kFp8Max);
}

__device__ __forceinline__ void store16(float *dst, const float (&v)[16]) {
  float4 *p = reinterpret_cast<float4 *>(dst);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    p[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

__device__ __forceinline__ float dot_fp8x16(const uint4 &w, const float *x) {
  const __nv_fp8x2_storage_t *p =
      reinterpret_cast<const __nv_fp8x2_storage_t *>(&w);
  const float4 *xv = reinterpret_cast<const float4 *>(x);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 a = xv[i];
    const float2 lo = __half22float2(
        __half2(__nv_cvt_fp8x2_to_halfraw2(p[2 * i], __NV_E4M3)));
    const float2 hi = __half22float2(
        __half2(__nv_cvt_fp8x2_to_halfraw2(p[2 * i + 1], __NV_E4M3)));
    acc = fmaf(lo.x, a.x, acc);
    acc = fmaf(lo.y, a.y, acc);
    acc = fmaf(hi.x, a.z, acc);
    acc = fmaf(hi.y, a.w, acc);
  }
  return acc;
}

struct SharedExpert {
  const uint8_t *w13;        // [2 * kInter, kHidden] E4M3
  const float *s13;          // [2, kHidden / kBlock]
  const uint8_t *w2;         // [kHidden, kInter] E4M3
  const float *s2;           // [kHidden / kBlock, 1]
  const __nv_bfloat16 *gate; // [kHidden], the shared expert gate's weight
};

// grid (kInter / kGemm1Warps, tokens * (topk + 1)), block kGemm1Threads; pair
// tokens * topk + t is token t's shared expert. The CTA's 8 gate rows and 8 up
// rows are two contiguous 32 KB blocks, each one bulk copy.
constexpr int kGemm1TileBytes = kGemm1Warps * kHidden;
constexpr size_t kGemm1Smem = 2 * kGemm1TileBytes + kHidden * sizeof(float);

__global__ void __launch_bounds__(kGemm1Threads)
    lowm_moe_se_gemm1(const __nv_bfloat16 *__restrict__ x,
                      const int32_t *__restrict__ topk_ids,
                      const uint8_t *__restrict__ w13,
                      const float *__restrict__ s13, const SharedExpert shared,
                      __nv_bfloat16 *__restrict__ act, int tokens, int topk) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t *w_tile = smem; // gate rows, then up rows
  float *x_q = reinterpret_cast<float *>(smem + 2 * kGemm1TileBytes);
  __shared__ float x_scale[kHidden / kBlock];
  __shared__ float w_scale[2][kHidden / kBlock];
  __shared__ uint64_t bar;

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int channel0 = blockIdx.x * kGemm1Warps;
  const int pair = blockIdx.y;
  const bool is_shared = pair >= tokens * topk;
  const int token = is_shared ? pair - tokens * topk : pair / topk;
  const int64_t expert = is_shared ? 0 : topk_ids[pair];
  const uint8_t *gate_rows = (is_shared ? shared.w13 : w13) +
                             (expert * 2 * kInter + channel0) * kHidden;
  const float *scales = is_shared ? shared.s13 : s13;

  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    mbar_expect_tx(&bar, 2 * kGemm1TileBytes);
    bulk_load(w_tile, gate_rows, kGemm1TileBytes, &bar);
    bulk_load(w_tile + kGemm1TileBytes, gate_rows + int64_t(kInter) * kHidden,
              kGemm1TileBytes, &bar);
  }
  pdl_launch_dependents();

  if (threadIdx.x < 2 * (kHidden / kBlock)) {
    w_scale[threadIdx.x / (kHidden / kBlock)]
           [threadIdx.x % (kHidden / kBlock)] =
               scales[expert * 2 * (kHidden / kBlock) + threadIdx.x];
  }
  {
    float v[16];
    load_bf16x16(x + int64_t(token) * kHidden + threadIdx.x * 16, v);
    const float scale = quantize_group(v);
    store16(x_q + threadIdx.x * 16, v);
    if ((threadIdx.x & 7) == 0)
      x_scale[threadIdx.x / 8] = scale;
  }
  __syncthreads();
  mbar_wait(&bar, 0);

  const uint8_t *gate_row = w_tile + warp * kHidden;
  const uint8_t *up_row = gate_row + kGemm1TileBytes;
  float acc_g = 0.f, acc_u = 0.f;
#pragma unroll
  for (int s = 0; s < kStripes; ++s) {
    const int offset = s * 512 + lane * 16;
    const int block = offset / kBlock;
    const float *xv = x_q + offset;
    const uint4 wg = *reinterpret_cast<const uint4 *>(gate_row + offset);
    const uint4 wu = *reinterpret_cast<const uint4 *>(up_row + offset);
    acc_g = fmaf(dot_fp8x16(wg, xv), x_scale[block] * w_scale[0][block], acc_g);
    acc_u = fmaf(dot_fp8x16(wu, xv), x_scale[block] * w_scale[1][block], acc_u);
  }
  acc_g = warp_sum(acc_g);
  acc_u = warp_sum(acc_u);

  if (lane == 0) {
    // GEMM1 is stored in BF16 and SiLU-and-mul reads it back, on both the
    // Triton and the shared expert path.
    const float g = __bfloat162float(__float2bfloat16(acc_g));
    const float u = __bfloat162float(__float2bfloat16(acc_u));
    act[int64_t(pair) * kInter + channel0 + warp] =
        __float2bfloat16(g / (1.f + __expf(-g)) * u);
  }
}

// grid (kHidden / kGemm2RowsPerCta, tokens), block kGemm2Threads: four rows a
// warp, eight lanes a row. Each expert's 32 rows are one contiguous 4 KB tile,
// bulk-copied before the wait on GEMM1.
constexpr int kGemm2TileBytes = kGemm2RowsPerCta * kInter;
constexpr size_t kGemm2Smem = (kMaxTopk + 1) * kGemm2TileBytes;

__global__ void __launch_bounds__(kGemm2Threads)
    lowm_moe_se_gemm2(const __nv_bfloat16 *__restrict__ x,
                      const __nv_bfloat16 *act,
                      const int32_t *__restrict__ topk_ids,
                      const float *__restrict__ topk_weights,
                      const uint8_t *__restrict__ w2,
                      const float *__restrict__ s2, const SharedExpert shared,
                      __nv_bfloat16 *__restrict__ out, int tokens, int topk) {
  // Tiles and rows 0..topk-1: the routed experts; tile and row kMaxTopk: the
  // shared expert.
  extern __shared__ __align__(128) uint8_t w_tiles[];
  __shared__ __align__(16) float a_q[kMaxTopk + 1][kInter];
  __shared__ float a_scale[kMaxTopk + 1];
  __shared__ float gate_partial[kGemm2Threads / 32];
  __shared__ uint64_t bar;

  const int part = threadIdx.x & 7;
  const int tile = blockIdx.x;
  const int row = tile * kGemm2RowsPerCta + (threadIdx.x >> 3);
  const int token = blockIdx.y;

  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    mbar_expect_tx(&bar, (topk + 1) * kGemm2TileBytes);
    for (int k = 0; k < topk; ++k) {
      const int64_t expert = topk_ids[token * topk + k];
      bulk_load(w_tiles + k * kGemm2TileBytes,
                w2 + (expert * kHidden + tile * kGemm2RowsPerCta) * kInter,
                kGemm2TileBytes, &bar);
    }
    bulk_load(w_tiles + kMaxTopk * kGemm2TileBytes,
              shared.w2 + int64_t(tile) * kGemm2RowsPerCta * kInter,
              kGemm2TileBytes, &bar);
  }

  // The block scales and routed weights do not depend on GEMM1 either.
  float w_scale[kMaxTopk + 1], route[kMaxTopk];
#pragma unroll
  for (int k = 0; k < kMaxTopk; ++k) {
    if (k < topk) {
      const int64_t expert = topk_ids[token * topk + k];
      w_scale[k] = __ldg(s2 + expert * (kHidden / kBlock) + row / kBlock);
      route[k] = __ldg(topk_weights + token * topk + k);
    }
  }
  w_scale[kMaxTopk] = __ldg(shared.s2 + row / kBlock);

  // The gate logit x . gate over the token's hidden row, in FP32; the MoE input
  // is ready before GEMM1 ran.
  {
    float xv[16], gv[16];
    load_bf16x16(x + int64_t(token) * kHidden + threadIdx.x * 16, xv);
    load_bf16x16(shared.gate + threadIdx.x * 16, gv);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      dot = fmaf(xv[i], gv[i], dot);
    dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0)
      gate_partial[threadIdx.x >> 5] = dot;
  }

  pdl_wait();
  {
    // Every thread quantizes so the shuffles see full warps; threads past the
    // rows repeat the last.
    const int slot = min(int(threadIdx.x / 8), topk);
    const int64_t pair =
        slot < topk ? token * topk + slot : int64_t(tokens) * topk + token;
    float v[16];
    load_bf16x16_cg(act + pair * kInter + part * 16, v);
    const float scale = quantize_group(v);
    if (threadIdx.x < (topk + 1) * 8) {
      const int dst = slot < topk ? slot : kMaxTopk;
      store16(&a_q[dst][part * 16], v);
      if (part == 0)
        a_scale[dst] = scale;
    }
  }
  __syncthreads();
  mbar_wait(&bar, 0);

  float routed = 0.f;
#pragma unroll
  for (int k = 0; k < kMaxTopk; ++k) {
    if (k < topk) {
      const uint4 w = *reinterpret_cast<const uint4 *>(
          w_tiles + k * kGemm2TileBytes + threadIdx.x * 16);
      const float value = group8_sum(dot_fp8x16(w, a_q[k] + part * 16)) *
                          (a_scale[k] * w_scale[k]);
      // The fused GEMM2 applies the routed weight before its BF16 store; the
      // sum reduces those in FP32.
      routed += __bfloat162float(__float2bfloat16(value * route[k]));
    }
  }
  const uint4 ws = *reinterpret_cast<const uint4 *>(
      w_tiles + kMaxTopk * kGemm2TileBytes + threadIdx.x * 16);
  const float shared_out = __bfloat162float(
      __float2bfloat16(group8_sum(dot_fp8x16(ws, a_q[kMaxTopk] + part * 16)) *
                       a_scale[kMaxTopk] * w_scale[kMaxTopk]));
  float logit = 0.f;
#pragma unroll
  for (int i = 0; i < kGemm2Threads / 32; ++i)
    logit += gate_partial[i];
  const float gate = 1.f / (1.f + __expf(-logit));
  if (part == 0) {
    const float routed_bf16 = __bfloat162float(__float2bfloat16(routed));
    out[int64_t(token) * kHidden + row] =
        __float2bfloat16(gate * shared_out + routed_bf16);
  }
}

__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// x_q holds E4M3 values, exact in FP16; widened before the same FMAs, in the
// same order, as dot_fp8x16 (no register array: indexing one through a pointer
// puts it in local memory).
__device__ __forceinline__ float dot_fp8x16_h(const uint4 &w, const __half *x) {
  const __nv_fp8x2_storage_t *p =
      reinterpret_cast<const __nv_fp8x2_storage_t *>(&w);
  const uint4 xa = *reinterpret_cast<const uint4 *>(x);
  const uint4 xb = *reinterpret_cast<const uint4 *>(x + 8);
  const __half2 *h0 = reinterpret_cast<const __half2 *>(&xa);
  const __half2 *h1 = reinterpret_cast<const __half2 *>(&xb);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 a = __half22float2(i < 2 ? h0[2 * i] : h1[2 * i - 4]);
    const float2 b = __half22float2(i < 2 ? h0[2 * i + 1] : h1[2 * i - 3]);
    const float2 lo = __half22float2(
        __half2(__nv_cvt_fp8x2_to_halfraw2(p[2 * i], __NV_E4M3)));
    const float2 hi = __half22float2(
        __half2(__nv_cvt_fp8x2_to_halfraw2(p[2 * i + 1], __NV_E4M3)));
    acc = fmaf(lo.x, a.x, acc);
    acc = fmaf(lo.y, a.y, acc);
    acc = fmaf(hi.x, b.x, acc);
    acc = fmaf(hi.y, b.y, acc);
  }
  return acc;
}

// ----- One launch: a CTA cluster per (token, expert) pair ------------------
// The plugin's mkm layout on SM90: a pair's C CTAs split GEMM1's 128 channels
// and GEMM2's 4096 rows; the activation crosses the cluster through DSMEM, so
// GEMM2's weights stream right behind GEMM1's through one TMA pipeline with no
// grid-wide wait. Each pair writes its BF16-rounded rows to `partial`; per
// (token, rank) the last pair to finish sums them in expert order. Same
// arithmetic as lowm_moe_se_gemm1 / _gemm2.
constexpr int kClusterStageBytes = 32 * 1024;
constexpr int kClusterChannels =
    4; // GEMM1 channels a stage: 4 gate + 4 up rows
constexpr int kClusterRows = kClusterStageBytes / kInter; // GEMM2 rows a stage
constexpr int kClusterMaxRanks = 16;
template <int kClusterStages>
constexpr size_t kClusterSmem =
    size_t(kClusterStages) * kClusterStageBytes + kHidden * sizeof(__half);

// Hop: the block's output goes straight into every rank's FlashInfer one-shot
// Lamport buffer (trtllm_allreduce_fusion.cuh, 8 ranks, BF16) in place of
// `out`; lowm_hop.cu then finishes the all-reduce. Null workspace: no hop.
struct Hop {
  void **workspace = nullptr;
  int rank = 0;
};
constexpr int kHopRanks = 8;

template <int kClusterStages>
__global__ void __launch_bounds__(kGemm1Threads)
    lowm_moe_se_cluster(const __nv_bfloat16 *__restrict__ x,
                        const int32_t *topk_ids, const float *topk_weights,
                        const uint8_t *__restrict__ w13,
                        const float *__restrict__ s13,
                        const uint8_t *__restrict__ w2,
                        const float *__restrict__ s2, const SharedExpert shared,
                        float *partial, int *counters,
                        __nv_bfloat16 *__restrict__ out, int tokens, int topk,
                        unsigned long long *stamps, const Hop hop) {
  namespace cg = cooperative_groups;
  // Optional [gridDim.x, 8] %globaltimer stamps of the phases.
  auto stamp = [&](int at) {
    if (stamps != nullptr && threadIdx.x == 0) {
      unsigned long long now;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      stamps[blockIdx.x * 8 + at] = now;
    }
  };
  stamp(0);
  cg::cluster_group cluster = cg::this_cluster();
  extern __shared__ __align__(128) uint8_t smem[];
  __half *x_q =
      reinterpret_cast<__half *>(smem + kClusterStages * kClusterStageBytes);
  __shared__ float x_scale[kHidden / kBlock];
  __shared__ float act_local[kInter];
  __shared__ __align__(16) float a_q[kInter];
  __shared__ float a_scale;
  __shared__ float row_dot[2][kClusterChannels];
  // GEMM1's gate and up block scales, then GEMM2's, for this pair.
  __shared__ float w_scale[3 * (kHidden / kBlock)];
  __shared__ float gate_partial[kGemm1Threads / 32];
  __shared__ int is_last;
  __shared__ uint64_t full[kClusterStages];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ranks = cluster.num_blocks();
  const int rank = cluster.block_rank();
  const int pair = blockIdx.x / ranks;
  const bool is_shared = pair >= tokens * topk;
  const int token = is_shared ? pair - tokens * topk : pair / topk;
  const int channels = kInter / ranks, rows = kHidden / ranks;
  const int units1 = channels / kClusterChannels,
            units = units1 + rows / kClusterRows;
  // Set once the routing is known; the shared expert's right away.
  int64_t expert = 0;
  const uint8_t *gate_up = nullptr, *down = nullptr;
  auto locate = [&]() {
    gate_up = (is_shared ? shared.w13 : w13) +
              (expert * 2 * kInter + rank * channels) * kHidden;
    down = (is_shared ? shared.w2 : w2 + expert * kHidden * kInter) +
           int64_t(rank) * rows * kInter;
  };

  auto issue = [&](int unit) {
    const int stage = unit % kClusterStages;
    uint8_t *dst = smem + stage * kClusterStageBytes;
    mbar_expect_tx(&full[stage], kClusterStageBytes);
    if (unit < units1) {
      const uint8_t *rows4 =
          gate_up + int64_t(unit) * kClusterChannels * kHidden;
      bulk_load(dst, rows4, kClusterStageBytes / 2, &full[stage]);
      bulk_load(dst + kClusterStageBytes / 2, rows4 + int64_t(kInter) * kHidden,
                kClusterStageBytes / 2, &full[stage]);
    } else {
      bulk_load(dst, down + int64_t(unit - units1) * kClusterStageBytes,
                kClusterStageBytes, &full[stage]);
    }
  };

  if (is_shared)
    locate();
  if (threadIdx.x == 0) {
    for (int s = 0; s < kClusterStages; ++s)
      mbar_init(&full[s], 1);
    if (is_shared)
      for (int unit = 0; unit < min(units, kClusterStages); ++unit)
        issue(unit);
  }
  float route = 1.f;
  {
    float v[16], gv[16];
    load_bf16x16(x + int64_t(token) * kHidden + threadIdx.x * 16, v);
    // The shared expert gate's logit, used only if this CTA ends up summing.
    load_bf16x16(shared.gate + threadIdx.x * 16, gv);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      dot = fmaf(v[i], gv[i], dot);
    dot = warp_sum(dot);
    if (lane == 0)
      gate_partial[warp] = dot;
    const float scale = quantize_group(v);
    __half2 *dst = reinterpret_cast<__half2 *>(x_q + threadIdx.x * 16);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dst[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    if ((threadIdx.x & 7) == 0)
      x_scale[threadIdx.x / 8] = scale;
  }

  // The routing is the PDL primary's output: read it through L2 after the wait.
  pdl_wait();
  if (!is_shared) {
    expert = __ldcg(topk_ids + pair);
    route = __ldcg(topk_weights + pair);
    locate();
    if (threadIdx.x == 0)
      for (int unit = 0; unit < min(units, kClusterStages); ++unit)
        issue(unit);
  }
  if (threadIdx.x < 3 * (kHidden / kBlock)) {
    const int i = threadIdx.x;
    w_scale[i] =
        i < 2 * (kHidden / kBlock)
            ? __ldg((is_shared ? shared.s13 : s13) +
                    expert * 2 * (kHidden / kBlock) + i)
            : __ldg((is_shared ? shared.s2 : s2 + expert * (kHidden / kBlock)) +
                    i - 2 * (kHidden / kBlock));
  }
  __syncthreads();
  stamp(1);
  for (int unit = 0; unit < units; ++unit) {
    const int stage = unit % kClusterStages;
    const uint8_t *tile = smem + stage * kClusterStageBytes;
    mbar_wait(&full[stage], (unit / kClusterStages) & 1);
    if (unit == 0)
      stamp(2);

    if (unit < units1) {
      // Warps 0-3: the stage's gate rows; warps 4-7: its up rows.
      const int half = warp / kClusterChannels, c = warp % kClusterChannels;
      const uint8_t *row = tile + half * (kClusterStageBytes / 2) + c * kHidden;
      float acc = 0.f;
#pragma unroll
      for (int s = 0; s < kStripes; ++s) {
        const int offset = s * 512 + lane * 16;
        const int block = offset / kBlock;
        const uint4 w = *reinterpret_cast<const uint4 *>(row + offset);
        acc = fmaf(dot_fp8x16_h(w, x_q + offset),
                   x_scale[block] * w_scale[half * (kHidden / kBlock) + block],
                   acc);
      }
      acc = warp_sum(acc);
      if (lane == 0)
        row_dot[half][c] = acc;
      __syncthreads();
      if (threadIdx.x < kClusterChannels) {
        const float g =
            __bfloat162float(__float2bfloat16(row_dot[0][threadIdx.x]));
        const float u =
            __bfloat162float(__float2bfloat16(row_dot[1][threadIdx.x]));
        act_local[rank * channels + unit * kClusterChannels + threadIdx.x] =
            __bfloat162float(__float2bfloat16(g / (1.f + __expf(-g)) * u));
      }
    } else {
      if (unit == units1) {
        // The pair's whole activation row, from every rank's slice.
        stamp(3);
        cluster.sync();
        if (threadIdx.x < kInter)
          a_q[threadIdx.x] = *cluster.map_shared_rank(&act_local[threadIdx.x],
                                                      threadIdx.x / channels);
        __syncthreads();
        if (warp == 0) {
          const int part = lane & 7;
          float v[16];
#pragma unroll
          for (int i = 0; i < 16; ++i)
            v[i] = a_q[part * 16 + i];
          __syncwarp();
          const float scale = quantize_group(v);
          if (lane < 8) {
            store16(a_q + part * 16, v);
            if (lane == 0)
              a_scale = scale;
          }
        }
        // No rank leaves while a peer may still read its slice.
        cluster.sync();
        stamp(4);
      }
      const int part = threadIdx.x & 7;
      const int base = rank * rows + (unit - units1) * kClusterRows;
      float *dst = partial + int64_t(pair) * kHidden;
#pragma unroll 1
      for (int pass = 0; pass < kClusterRows / kGemm2RowsPerCta; ++pass) {
        const int local = pass * kGemm2RowsPerCta + (threadIdx.x >> 3);
        const int row = base + local;
        const uint4 w =
            *reinterpret_cast<const uint4 *>(tile + local * kInter + part * 16);
        const float dot = group8_sum(dot_fp8x16(w, a_q + part * 16));
        const float down_scale = w_scale[2 * (kHidden / kBlock) + row / kBlock];
        const float value =
            is_shared
                ? __bfloat162float(__float2bfloat16(dot * a_scale * down_scale))
                : __bfloat162float(
                      __float2bfloat16(dot * (a_scale * down_scale) * route));
        if (part == 0)
          dst[row] = value;
      }
    }

    __syncthreads();
    if (threadIdx.x == 0 && unit + kClusterStages < units) {
      fence_proxy_async();
      issue(unit + kClusterStages);
    }
  }

  stamp(5);
  // The last of a token's topk + 1 pairs at this rank sums its rows.
  if (threadIdx.x == 0) {
    __threadfence();
    int *counter = counters + token * kClusterMaxRanks + rank;
    is_last = atomicAdd(counter, 1) == topk;
    if (is_last) {
      *counter = 0;
      __threadfence();
    }
  }
  __syncthreads();
  stamp(6);
  if (!is_last)
    return;

  float logit = 0.f;
#pragma unroll
  for (int i = 0; i < kGemm1Threads / 32; ++i)
    logit += gate_partial[i];
  const float gate = 1.f / (1.f + __expf(-logit));
  for (int row = rank * rows + threadIdx.x; row < (rank + 1) * rows;
       row += blockDim.x) {
    float values[kMaxTopk];
#pragma unroll
    for (int k = 0; k < kMaxTopk; ++k)
      if (k < topk)
        values[k] = __ldcg(partial + int64_t(token * topk + k) * kHidden + row);
    float routed = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxTopk; ++k)
      if (k < topk)
        routed += values[k];
    const float shared_out =
        __ldcg(partial + int64_t(tokens * topk + token) * kHidden + row);
    const float routed_bf16 = __bfloat162float(__float2bfloat16(routed));
    const __nv_bfloat16 value =
        __float2bfloat16(gate * shared_out + routed_bf16);
    if (hop.workspace == nullptr) {
      out[int64_t(token) * kHidden + row] = value;
      continue;
    }
    // Lamport payload: -0 is the not-yet-written mark, so it travels as +0.
    __nv_bfloat16_raw raw = value;
    if (raw.x == 0x8000)
      raw.x = 0;
    const int *control =
        reinterpret_cast<const int *>(hop.workspace[3 * kHopRanks]);
    const int64_t offset = int64_t(control[2] % 3) * control[3];
    const int64_t element =
        int64_t(hop.rank) * tokens * kHidden + int64_t(token) * kHidden + row;
#pragma unroll
    for (int r = 0; r < kHopRanks; ++r)
      reinterpret_cast<__nv_bfloat16_raw *>(
          reinterpret_cast<uint8_t *>(hop.workspace[2 * kHopRanks + r]) +
          offset)[element] = raw;
  }
  __syncthreads();
  stamp(7);
}

} // namespace

// Two launches (GEMM1, then GEMM2 as its PDL dependent): the reference the
// cluster kernel is checked against bit for bit.
torch::Tensor lowm_moe_se_two_launch(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor w13, torch::Tensor s13, torch::Tensor w2, torch::Tensor s2,
    torch::Tensor shared_w13, torch::Tensor shared_s13, torch::Tensor shared_w2,
    torch::Tensor shared_s2, torch::Tensor gate) {
  const int tokens = x.size(0), topk = topk_ids.size(1);
  TORCH_CHECK(x.size(1) == kHidden && x.scalar_type() == at::kBFloat16 &&
              x.is_contiguous());
  TORCH_CHECK(topk <= kMaxTopk && topk_ids.scalar_type() == at::kInt &&
              topk_ids.is_contiguous());
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat &&
              topk_weights.is_contiguous());
  TORCH_CHECK(w13.size(1) == 2 * kInter && w13.size(2) == kHidden &&
              w2.size(1) == kHidden && w2.size(2) == kInter);
  TORCH_CHECK(s13.size(1) == 2 && s13.size(2) == kHidden / kBlock &&
              s2.size(1) == kHidden / kBlock);
  TORCH_CHECK(shared_w13.size(0) == 2 * kInter &&
              shared_w13.size(1) == kHidden && shared_w13.is_contiguous());
  TORCH_CHECK(shared_w2.size(0) == kHidden && shared_w2.size(1) == kInter &&
              shared_w2.is_contiguous());
  TORCH_CHECK(shared_s13.numel() == 2 * (kHidden / kBlock) &&
              shared_s13.scalar_type() == at::kFloat);
  TORCH_CHECK(shared_s2.numel() == kHidden / kBlock &&
              shared_s2.scalar_type() == at::kFloat);
  TORCH_CHECK(gate.numel() == kHidden && gate.scalar_type() == at::kBFloat16 &&
              gate.is_contiguous());

  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto act = torch::empty({tokens * (topk + 1), kInter}, x.options());
  auto out = torch::empty({tokens, kHidden}, x.options());
  SharedExpert shared{reinterpret_cast<const uint8_t *>(shared_w13.data_ptr()),
                      shared_s13.data_ptr<float>(),
                      reinterpret_cast<const uint8_t *>(shared_w2.data_ptr()),
                      shared_s2.data_ptr<float>(),
                      reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr())};
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      lowm_moe_se_gemm1, cudaFuncAttributeMaxDynamicSharedMemorySize,
      int(kGemm1Smem)));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      lowm_moe_se_gemm2, cudaFuncAttributeMaxDynamicSharedMemorySize,
      int(kGemm2Smem)));
  lowm_moe_se_gemm1<<<dim3(kInter / kGemm1Warps, tokens * (topk + 1)),
                      kGemm1Threads, kGemm1Smem, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<const uint8_t *>(w13.data_ptr()), s13.data_ptr<float>(),
      shared, reinterpret_cast<__nv_bfloat16 *>(act.data_ptr()), tokens, topk);

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kHidden / kGemm2RowsPerCta, tokens);
  config.blockDim = dim3(kGemm2Threads);
  config.dynamicSmemBytes = kGemm2Smem;
  config.stream = stream;
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &config, lowm_moe_se_gemm2,
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(act.data_ptr()),
      topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
      reinterpret_cast<const uint8_t *>(w2.data_ptr()), s2.data_ptr<float>(),
      shared, reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), tokens, topk));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

template <int kStages>
void launch_cluster(const torch::Tensor &x, const int32_t *topk_ids,
                    const float *topk_weights, int topk,
                    const torch::Tensor &w13, const torch::Tensor &s13,
                    const torch::Tensor &w2, const torch::Tensor &s2,
                    const SharedExpert &shared, torch::Tensor &partial,
                    torch::Tensor &counters, torch::Tensor &out, int ranks,
                    unsigned long long *stamps, const Hop &hop) {
  const int tokens = x.size(0);
  const int pairs = tokens * (topk + 1);
  auto stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      lowm_moe_se_cluster<kStages>, cudaFuncAttributeMaxDynamicSharedMemorySize,
      int(kClusterSmem<kStages>)));
  C10_CUDA_CHECK(
      cudaFuncSetAttribute(lowm_moe_se_cluster<kStages>,
                           cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(pairs * ranks);
  config.blockDim = dim3(kGemm1Threads);
  config.dynamicSmemBytes = kClusterSmem<kStages>;
  config.stream = stream;
  cudaLaunchAttribute attributes[2];
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim.x = ranks;
  attributes[0].val.clusterDim.y = 1;
  attributes[0].val.clusterDim.z = 1;
  // The router's kernel is the primary; shared-expert loads and the input
  // quantization start before it ends.
  attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attributes;
  config.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &config, lowm_moe_se_cluster<kStages>,
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()), topk_ids,
      topk_weights, reinterpret_cast<const uint8_t *>(w13.data_ptr()),
      s13.data_ptr<float>(), reinterpret_cast<const uint8_t *>(w2.data_ptr()),
      s2.data_ptr<float>(), shared, partial.data_ptr<float>(),
      counters.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), tokens, topk, stamps,
      hop));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor lowm_moe_se_cluster_launch(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor w13, torch::Tensor s13, torch::Tensor w2, torch::Tensor s2,
    torch::Tensor shared_w13, torch::Tensor shared_s13, torch::Tensor shared_w2,
    torch::Tensor shared_s2, torch::Tensor gate, torch::Tensor counters,
    int64_t ranks_override, c10::optional<torch::Tensor> stamps, int64_t stages,
    c10::optional<torch::Tensor> hop_workspace, int64_t hop_rank) {
  const int tokens = x.size(0), topk = topk_ids.size(1);
  TORCH_CHECK(x.size(1) == kHidden && x.scalar_type() == at::kBFloat16 &&
              x.is_contiguous());
  TORCH_CHECK(topk <= kMaxTopk && topk_ids.scalar_type() == at::kInt &&
              topk_ids.is_contiguous());
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat &&
              topk_weights.is_contiguous());
  TORCH_CHECK(w13.size(1) == 2 * kInter && w13.size(2) == kHidden &&
              w2.size(1) == kHidden && w2.size(2) == kInter &&
              w2.is_contiguous());
  TORCH_CHECK(shared_w13.is_contiguous() && shared_w2.is_contiguous() &&
              gate.is_contiguous());
  TORCH_CHECK(counters.scalar_type() == at::kInt &&
              counters.numel() >= tokens * kClusterMaxRanks);

  const at::cuda::CUDAGuard guard(x.device());
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int pairs = tokens * (topk + 1);
  // Two stages keep three CTAs on an SM; the most ranks those slots hold,
  // at most 8 past one token: 16 / 8 / 8 / 4 ranks at 1 / 2 / 4 / 8 tokens
  // measured fastest (logs/tmp/diag_lowm_cluster_sweep.py).
  const int max_ranks = pairs < 16 ? kClusterMaxRanks : 8;
  int ranks = 1;
  while (ranks < max_ranks && pairs * ranks * 2 <= 3 * sms)
    ranks *= 2;
  if (ranks_override > 0) {
    TORCH_CHECK(ranks_override <= kClusterMaxRanks &&
                (ranks_override & (ranks_override - 1)) == 0);
    ranks = int(ranks_override);
  }
  auto out = torch::empty({tokens, kHidden}, x.options());
  auto partial = torch::empty({pairs, kHidden}, x.options().dtype(at::kFloat));
  SharedExpert shared{reinterpret_cast<const uint8_t *>(shared_w13.data_ptr()),
                      shared_s13.data_ptr<float>(),
                      reinterpret_cast<const uint8_t *>(shared_w2.data_ptr()),
                      shared_s2.data_ptr<float>(),
                      reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr())};

  unsigned long long *stamp_ptr =
      stamps.has_value()
          ? reinterpret_cast<unsigned long long *>(stamps->data_ptr())
          : nullptr;
  const int32_t *ids = topk_ids.data_ptr<int32_t>();
  const float *weights = topk_weights.data_ptr<float>();
  TORCH_CHECK(stages == 2 || stages == 3);
  Hop hop;
  if (hop_workspace.has_value()) {
    hop.workspace = reinterpret_cast<void **>(hop_workspace->data_ptr());
    hop.rank = int(hop_rank);
  }
  if (stages == 2)
    launch_cluster<2>(x, ids, weights, topk, w13, s13, w2, s2, shared, partial,
                      counters, out, ranks, stamp_ptr, hop);
  else
    launch_cluster<3>(x, ids, weights, topk, w13, s13, w2, s2, shared, partial,
                      counters, out, ranks, stamp_ptr, hop);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lowm_moe_se_cluster", &lowm_moe_se_cluster_launch, py::arg("x"),
        py::arg("topk_ids"), py::arg("topk_weights"), py::arg("w13"),
        py::arg("s13"), py::arg("w2"), py::arg("s2"), py::arg("shared_w13"),
        py::arg("shared_s13"), py::arg("shared_w2"), py::arg("shared_s2"),
        py::arg("gate"), py::arg("counters"), py::arg("ranks") = 0,
        py::arg("stamps") = py::none(), py::arg("stages") = 2,
        py::arg("hop_workspace") = py::none(), py::arg("hop_rank") = 0);
  m.def("lowm_moe_se_two_launch", &lowm_moe_se_two_launch, py::arg("x"),
        py::arg("topk_ids"), py::arg("topk_weights"), py::arg("w13"),
        py::arg("s13"), py::arg("w2"), py::arg("s2"), py::arg("shared_w13"),
        py::arg("shared_s13"), py::arg("shared_w2"), py::arg("shared_s2"),
        py::arg("gate"));
}

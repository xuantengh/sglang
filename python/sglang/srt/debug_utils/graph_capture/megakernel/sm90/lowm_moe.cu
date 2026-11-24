// Low-row routed experts of a block-FP8 (W8A8, 128x128 weight blocks, 1x128
// activation groups) MoE on SM90, for decode steps of a few tokens under TP
// MoE, where every rank holds an I_LOCAL = 128 slice of each expert. Two
// launches replace align + quantize + GEMM1 + SiLU-and-mul + quantize + GEMM2 +
// sum-reduce:
//   gemm1: one warp per (token, expert, intermediate channel); the CTA
//   quantizes the token's activation once
//          into shared memory with the group-quant kernel's arithmetic, and
//          writes silu(gate) * up rounded as the Triton path rounds it.
//   gemm2: one 8-lane group per (token, output row); the CTA quantizes the
//   token's expert rows into shared
//          memory and sums the routed-weighted, BF16-rounded expert outputs in
//          FP32, as the fused GEMM and moe_sum_reduce do.
// Every thread issues its weight loads first; gemm2 is a programmatic dependent
// of gemm1, so its weight loads run under gemm1's tail and only its activation
// reads wait for gemm1.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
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

// grid (kInter / kGemm1Warps, tokens * topk), block kGemm1Threads.
__global__ void __launch_bounds__(kGemm1Threads)
    lowm_moe_gemm1(const __nv_bfloat16 *__restrict__ x,
                   const int32_t *__restrict__ topk_ids,
                   const uint8_t *__restrict__ w13,
                   const float *__restrict__ s13,
                   __nv_bfloat16 *__restrict__ act, int topk) {
  __shared__ __align__(16) float x_q[kHidden];
  __shared__ float x_scale[kHidden / kBlock];
  __shared__ float w_scale[2][kHidden / kBlock];

  const int lane = threadIdx.x & 31;
  const int channel = blockIdx.x * kGemm1Warps + (threadIdx.x >> 5);
  const int pair = blockIdx.y;
  const int token = pair / topk;
  const int64_t expert = topk_ids[pair];

  const uint8_t *gate_row = w13 + (expert * 2 * kInter + channel) * kHidden;
  const uint8_t *up_row = gate_row + int64_t(kInter) * kHidden;
  uint4 wg[kStripes], wu[kStripes];
#pragma unroll
  for (int s = 0; s < kStripes; ++s) {
    wg[s] =
        __ldg(reinterpret_cast<const uint4 *>(gate_row + s * 512 + lane * 16));
    wu[s] =
        __ldg(reinterpret_cast<const uint4 *>(up_row + s * 512 + lane * 16));
  }
  pdl_launch_dependents();

  // s13: [E, 2 * kInter / kBlock, kHidden / kBlock]; gate rows are block row 0,
  // up rows block row 1.
  if (threadIdx.x < 2 * (kHidden / kBlock)) {
    w_scale[threadIdx.x / (kHidden / kBlock)]
           [threadIdx.x % (kHidden / kBlock)] =
               s13[expert * 2 * (kHidden / kBlock) + threadIdx.x];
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

  float acc_g = 0.f, acc_u = 0.f;
#pragma unroll
  for (int s = 0; s < kStripes; ++s) {
    const int offset = s * 512 + lane * 16;
    const int block = offset / kBlock;
    const float *xv = x_q + offset;
    acc_g =
        fmaf(dot_fp8x16(wg[s], xv), x_scale[block] * w_scale[0][block], acc_g);
    acc_u =
        fmaf(dot_fp8x16(wu[s], xv), x_scale[block] * w_scale[1][block], acc_u);
  }
  acc_g = warp_sum(acc_g);
  acc_u = warp_sum(acc_u);

  if (lane == 0) {
    // The Triton path stores GEMM1 in BF16 and SiLU-and-mul reads it back.
    const float g = __bfloat162float(__float2bfloat16(acc_g));
    const float u = __bfloat162float(__float2bfloat16(acc_u));
    act[int64_t(pair) * kInter + channel] =
        __float2bfloat16(g / (1.f + __expf(-g)) * u);
  }
}

// grid (kHidden / kGemm2RowsPerCta, tokens), block kGemm2Threads: four rows a
// warp, eight lanes a row.
__global__ void __launch_bounds__(kGemm2Threads)
    lowm_moe_gemm2(const __nv_bfloat16 *act,
                   const int32_t *__restrict__ topk_ids,
                   const float *__restrict__ topk_weights,
                   const uint8_t *__restrict__ w2, const float *__restrict__ s2,
                   __nv_bfloat16 *__restrict__ out, int topk) {
  __shared__ __align__(16) float a_q[kMaxTopk][kInter];
  __shared__ float a_scale[kMaxTopk];

  const int part = threadIdx.x & 7;
  const int row = blockIdx.x * kGemm2RowsPerCta + (threadIdx.x >> 3);
  const int token = blockIdx.y;

  uint4 w[kMaxTopk];
#pragma unroll
  for (int k = 0; k < kMaxTopk; ++k) {
    if (k < topk) {
      const int64_t expert = topk_ids[token * topk + k];
      w[k] = __ldg(reinterpret_cast<const uint4 *>(
          w2 + (expert * kHidden + row) * kInter + part * 16));
    }
  }

  pdl_wait();
  {
    // Every thread quantizes so the shuffles see full warps; threads past the
    // token's rows repeat the last.
    const int k = min(int(threadIdx.x / 8), topk - 1);
    float v[16];
    load_bf16x16_cg(act + int64_t(token * topk + k) * kInter + part * 16, v);
    const float scale = quantize_group(v);
    if (threadIdx.x < topk * 8) {
      store16(&a_q[k][part * 16], v);
      if (part == 0)
        a_scale[k] = scale;
    }
  }
  __syncthreads();

  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < kMaxTopk; ++k) {
    if (k < topk) {
      const int64_t expert = topk_ids[token * topk + k];
      // s2: [E, kHidden / kBlock, kInter / kBlock] with kInter == kBlock.
      const float scale =
          a_scale[k] * s2[expert * (kHidden / kBlock) + row / kBlock];
      const float value =
          group8_sum(dot_fp8x16(w[k], &a_q[k][part * 16])) * scale;
      // The fused GEMM2 applies the routed weight before its BF16 store; the
      // sum reduces those in FP32.
      sum += __bfloat162float(
          __float2bfloat16(value * topk_weights[token * topk + k]));
    }
  }
  if (part == 0)
    out[int64_t(token) * kHidden + row] = __float2bfloat16(sum);
}

void check_inputs(const torch::Tensor &x, const torch::Tensor &topk_ids,
                  const torch::Tensor &topk_weights, const torch::Tensor &w13,
                  const torch::Tensor &s13, const torch::Tensor &w2,
                  const torch::Tensor &s2) {
  TORCH_CHECK(x.size(1) == kHidden && x.scalar_type() == at::kBFloat16 &&
              x.is_contiguous());
  TORCH_CHECK(topk_ids.size(1) <= kMaxTopk &&
              topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous());
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat &&
              topk_weights.is_contiguous());
  TORCH_CHECK(w13.size(1) == 2 * kInter && w13.size(2) == kHidden &&
              w13.element_size() == 1);
  TORCH_CHECK(w2.size(1) == kHidden && w2.size(2) == kInter &&
              w2.element_size() == 1);
  TORCH_CHECK(s13.size(1) == 2 && s13.size(2) == kHidden / kBlock &&
              s13.scalar_type() == at::kFloat);
  TORCH_CHECK(s2.size(1) == kHidden / kBlock && s2.size(2) == 1 &&
              s2.scalar_type() == at::kFloat);
}

// ----- One persistent launch: both GEMMs through a per-pair mailbox -----
// One CTA per SM. Each CTA prefetches the GEMM2 weights of its first output
// tiles into shared memory with cp.async, then runs GEMM1 warp units (pair,
// channel, K half) and posts each unit's partial sums to a pair counter, then
// runs its GEMM2 tiles once their pairs' counters are full. The last CTA to
// finish zeroes the counters for the next launch, so a CUDA graph needs no
// memset node.

constexpr int kFusedThreads = 256;
constexpr int kFusedWarps = kFusedThreads / 32;
constexpr int kTiles = kHidden / kGemm2RowsPerCta;
// GEMM1 warp units per pair: kInter channels, two K halves each.
constexpr int kUnitsPerPair = 2 * kInter;
constexpr int kHalfStripes = kStripes / 2;
constexpr int kTileBytes = kGemm2RowsPerCta * kInter;
constexpr int kMaxTokens = 8;
constexpr int kMaxPairs = kMaxTokens * kMaxTopk;
constexpr int kPrefetchTiles = 2;

__device__ __forceinline__ int load_acquire(const int *p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void add_release(int *p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v)
               : "memory");
}

__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem)
               : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;" ::: "memory");
}

__device__ __forceinline__ float dot_fp8x16_half(const uint4 &w,
                                                 const __half *x) {
  const __nv_fp8x2_storage_t *p =
      reinterpret_cast<const __nv_fp8x2_storage_t *>(&w);
  const uint4 *xv = reinterpret_cast<const uint4 *>(x);
  const uint4 xa = xv[0], xb = xv[1];
  const __half2 *h[2] = {reinterpret_cast<const __half2 *>(&xa),
                         reinterpret_cast<const __half2 *>(&xb)};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 wf =
        __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p[i], __NV_E4M3)));
    const float2 xf = __half22float2(h[i / 4][i % 4]);
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
  }
  return acc;
}

struct FusedParams {
  const __nv_bfloat16 *x;
  const int32_t *topk_ids;
  const float *topk_weights;
  const uint8_t *w13;
  const float *s13;
  const uint8_t *w2;
  const float *s2;
  __nv_bfloat16 *out;
  float *partial; // [2 (K half), kMaxPairs, 2 * kInter] FP32, gate then up
  int *counters;  // [kMaxPairs + 1]; the last entry counts finished CTAs
  int tokens;
  int topk;
};

__global__ void __launch_bounds__(kFusedThreads, 1)
    lowm_moe_fused(const FusedParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tokens = p.tokens, topk = p.topk, pairs = tokens * topk;
  // Layout: GEMM2 weight tiles, quantized activations (E4M3 values as half),
  // their scales, GEMM2 inputs.
  uint8_t *w2_tiles = smem;
  __half *x_q = reinterpret_cast<__half *>(
      w2_tiles + kPrefetchTiles * kMaxTopk * kTileBytes);
  float *x_scale = reinterpret_cast<float *>(x_q + tokens * kHidden);
  float *a_q = x_scale + tokens * (kHidden / kBlock);
  float *a_scale = a_q + kMaxTopk * kInter;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int ctas = gridDim.x;
  const int tile_units = tokens * kTiles;

  // GEMM2 weights of the first output tiles: a tile is 32 consecutive rows of
  // each expert, 4 KB contiguous.
  for (int slot = 0; slot < kPrefetchTiles; ++slot) {
    const int unit = blockIdx.x + slot * ctas;
    if (unit >= tile_units)
      break;
    const int token = unit / kTiles, tile = unit % kTiles;
    for (int k = 0; k < topk; ++k) {
      const int64_t expert = p.topk_ids[token * topk + k];
      const uint8_t *src =
          p.w2 + (expert * kHidden + tile * kGemm2RowsPerCta) * kInter;
      cp_async16(w2_tiles + (slot * kMaxTopk + k) * kTileBytes +
                     threadIdx.x * 16,
                 src + threadIdx.x * 16);
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");

  for (int token = 0; token < tokens; ++token) {
    float v[16];
    load_bf16x16(p.x + int64_t(token) * kHidden + threadIdx.x * 16, v);
    const float scale = quantize_group(v);
    __half *dst = x_q + token * kHidden + threadIdx.x * 16;
#pragma unroll
    for (int i = 0; i < 16; i += 2)
      *reinterpret_cast<__half2 *>(dst + i) = __floats2half2_rn(v[i], v[i + 1]);
    if ((threadIdx.x & 7) == 0)
      x_scale[token * (kHidden / kBlock) + threadIdx.x / 8] = scale;
  }
  __syncthreads();

  // GEMM1: warp unit u = (pair, channel, K half), half fastest so a pair's two
  // halves sit on adjacent warps. The next unit's weights are in flight while
  // this unit computes.
  const int units = pairs * kUnitsPerPair;
  const int stride = ctas * kFusedWarps;
  auto load_unit = [&](int unit, uint4(&wg)[kHalfStripes],
                       uint4(&wu)[kHalfStripes]) {
    const int pair = unit / kUnitsPerPair, channel = (unit % kUnitsPerPair) / 2,
              half = unit & 1;
    const int64_t expert = p.topk_ids[pair];
    const uint8_t *gate_row = p.w13 +
                              (expert * 2 * kInter + channel) * kHidden +
                              half * (kHidden / 2);
    const uint8_t *up_row = gate_row + int64_t(kInter) * kHidden;
#pragma unroll
    for (int s = 0; s < kHalfStripes; ++s) {
      wg[s] = __ldg(
          reinterpret_cast<const uint4 *>(gate_row + s * 512 + lane * 16));
      wu[s] =
          __ldg(reinterpret_cast<const uint4 *>(up_row + s * 512 + lane * 16));
    }
  };
  uint4 wg[kHalfStripes], wu[kHalfStripes], ng[kHalfStripes], nu[kHalfStripes];
  int unit = blockIdx.x * kFusedWarps + warp;
  if (unit < units)
    load_unit(unit, wg, wu);
  for (; unit < units; unit += stride) {
    if (unit + stride < units)
      load_unit(unit + stride, ng, nu);
    const int pair = unit / kUnitsPerPair, channel = (unit % kUnitsPerPair) / 2,
              half = unit & 1;
    const int token = pair / topk;
    const int64_t expert = p.topk_ids[pair];
    const float *gate_scale = p.s13 + expert * 2 * (kHidden / kBlock);
    float acc_g = 0.f, acc_u = 0.f;
#pragma unroll
    for (int s = 0; s < kHalfStripes; ++s) {
      const int offset = half * (kHidden / 2) + s * 512 + lane * 16;
      const int block = offset / kBlock;
      const float sx = x_scale[token * (kHidden / kBlock) + block];
      const __half *xv = x_q + token * kHidden + offset;
      acc_g = fmaf(dot_fp8x16_half(wg[s], xv), sx * __ldg(gate_scale + block),
                   acc_g);
      acc_u = fmaf(dot_fp8x16_half(wu[s], xv),
                   sx * __ldg(gate_scale + kHidden / kBlock + block), acc_u);
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
      float *dst = p.partial + (int64_t(half) * kMaxPairs + pair) * 2 * kInter;
      dst[channel] = acc_g;
      dst[kInter + channel] = acc_u;
      add_release(p.counters + pair, 1);
    }
#pragma unroll
    for (int s = 0; s < kHalfStripes; ++s) {
      wg[s] = ng[s];
      wu[s] = nu[s];
    }
  }

  // GEMM2 tiles: unit = (token, 32-row tile).
  for (int unit = blockIdx.x, slot = 0; unit < tile_units;
       unit += ctas, ++slot) {
    const int token = unit / kTiles, tile = unit % kTiles;
    if (threadIdx.x < topk) {
      const int *counter = p.counters + token * topk + threadIdx.x;
      // Back off so the polls do not crowd the producers' counter updates in
      // L2.
      while (load_acquire(counter) < kUnitsPerPair)
        __nanosleep(200);
    }
    __syncthreads();

    {
      // Every thread runs the quantization so the shuffles see full warps;
      // threads past the rows repeat the last.
      const int k = min(int(threadIdx.x / 8), topk - 1), part = threadIdx.x & 7;
      const int pair = token * topk + k;
      const float *lo = p.partial + int64_t(pair) * 2 * kInter;
      const float *hi = p.partial + (int64_t(kMaxPairs) + pair) * 2 * kInter;
      float v[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int c = part * 16 + i;
        // The Triton path stores GEMM1 in BF16 and SiLU-and-mul reads it back.
        const float g =
            __bfloat162float(__float2bfloat16(__ldcg(lo + c) + __ldcg(hi + c)));
        const float u = __bfloat162float(__float2bfloat16(
            __ldcg(lo + kInter + c) + __ldcg(hi + kInter + c)));
        v[i] = __bfloat162float(__float2bfloat16(g / (1.f + __expf(-g)) * u));
      }
      const float scale = quantize_group(v);
      if (threadIdx.x < topk * 8) {
        store16(a_q + k * kInter + part * 16, v);
        if (part == 0)
          a_scale[k] = scale;
      }
    }
    if (slot < kPrefetchTiles)
      cp_async_wait_all();
    __syncthreads();

    const int part = threadIdx.x & 7;
    const int row = tile * kGemm2RowsPerCta + (threadIdx.x >> 3);
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) {
      const int64_t expert = p.topk_ids[token * topk + k];
      uint4 w;
      if (slot < kPrefetchTiles) {
        w = *reinterpret_cast<const uint4 *>(
            w2_tiles + (slot * kMaxTopk + k) * kTileBytes + threadIdx.x * 16);
      } else {
        w = __ldg(reinterpret_cast<const uint4 *>(
            p.w2 + (expert * kHidden + row) * kInter + part * 16));
      }
      const float scale =
          a_scale[k] * __ldg(p.s2 + expert * (kHidden / kBlock) + row / kBlock);
      const float value =
          group8_sum(dot_fp8x16(w, a_q + k * kInter + part * 16)) * scale;
      // The fused GEMM2 applies the routed weight before its BF16 store; the
      // sum reduces those in FP32.
      sum += __bfloat162float(
          __float2bfloat16(value * p.topk_weights[token * topk + k]));
    }
    if (part == 0)
      p.out[int64_t(token) * kHidden + row] = __float2bfloat16(sum);
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(p.counters + kMaxPairs, 1) == ctas - 1) {
      for (int i = 0; i <= kMaxPairs; ++i)
        p.counters[i] = 0;
      __threadfence();
    }
  }
}

// ----- Low-row block-FP8 linear: out[M, N] = x[M, K] @ W[N, K]^T -----
// The plugin's lowm projections on SM90 warps: the CTA quantizes the token rows
// into shared memory with the group-quant kernel's arithmetic, and every lane
// streams eight 16-byte weight chunks once for all tokens. A warp covers 4096 /
// K weight rows; lanes of one row reduce by shuffles.

constexpr int kLinearMaxTokens = 8;

// A programmatic dependent of the kernel that writes x: the weights and their
// scales load before griddepcontrol.wait, so they stream under the producer's
// tail (the plugin's lowm order).
template <int K>
__global__ void __launch_bounds__(256)
    lowm_linear_kernel(const __nv_bfloat16 *x, const uint8_t *__restrict__ w,
                       const float *__restrict__ w_scale,
                       __nv_bfloat16 *__restrict__ out, int tokens, int n) {
  constexpr int kChunks = K / 16; // 16-byte chunks a weight row
  constexpr int kRowsPerWarp = 256 / kChunks;
  constexpr int kLanesPerRow = kChunks < 32 ? kChunks : 32;
  extern __shared__ __align__(16) uint8_t smem[];
  __half *x_q = reinterpret_cast<__half *>(smem);
  float *x_scale = reinterpret_cast<float *>(x_q + tokens * K);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row0 = (blockIdx.x * 8 + warp) * kRowsPerWarp;

  uint4 wv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int f = i * 32 + lane;
    wv[i] = __ldg(reinterpret_cast<const uint4 *>(
        w + int64_t(row0 + f / kChunks) * K + (f % kChunks) * 16));
  }
  float sw[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int f = i * 32 + lane;
    sw[i] = __ldg(w_scale + ((row0 + f / kChunks) / kBlock) * (K / kBlock) +
                  (f % kChunks) / 8);
  }
  pdl_launch_dependents();

  pdl_wait();
  for (int token = 0; token < tokens; ++token) {
    // Every thread quantizes so the shuffles see full warps; threads past the
    // row repeat chunks and do not store.
    const int chunk = threadIdx.x % kChunks;
    float v[16];
    load_bf16x16_cg(x + int64_t(token) * K + chunk * 16, v);
    const float scale = quantize_group(v);
    if (threadIdx.x < kChunks) {
      __half *dst = x_q + token * K + chunk * 16;
#pragma unroll
      for (int i = 0; i < 16; i += 2)
        *reinterpret_cast<__half2 *>(dst + i) =
            __floats2half2_rn(v[i], v[i + 1]);
      if ((chunk & 7) == 0)
        x_scale[token * (K / kBlock) + chunk / 8] = scale;
    }
  }
  __syncthreads();

  float acc[kLinearMaxTokens][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int f = i * 32 + lane;
    const int chunk = f % kChunks;
#pragma unroll
    for (int token = 0; token < kLinearMaxTokens; ++token) {
      acc[token][i] = 0.f;
      if (token < tokens) {
        acc[token][i] = dot_fp8x16_half(wv[i], x_q + token * K + chunk * 16) *
                        (sw[i] * x_scale[token * (K / kBlock) + chunk / 8]);
      }
    }
  }

#pragma unroll
  for (int token = 0; token < kLinearMaxTokens; ++token) {
    if (token >= tokens)
      break;
    if constexpr (kChunks >= 32) {
      // Stripe i of the warp lies in row (32 * i) / kChunks.
      constexpr int kStripesPerRow = kChunks / 32;
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        float sum = 0.f;
#pragma unroll
        for (int i = r * kStripesPerRow; i < (r + 1) * kStripesPerRow; ++i)
          sum += acc[token][i];
        sum = warp_sum(sum);
        if (lane == 0)
          out[int64_t(token) * n + row0 + r] = __float2bfloat16(sum);
      }
    } else {
      // Stripe i holds rows (32 * i + lane) / kChunks: lanes of one row are
      // kLanesPerRow consecutive lanes.
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float sum = acc[token][i];
#pragma unroll
        for (int offset = kLanesPerRow / 2; offset > 0; offset >>= 1) {
          sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane % kLanesPerRow == 0) {
          out[int64_t(token) * n + row0 + (i * 32 + lane) / kChunks] =
              __float2bfloat16(sum);
        }
      }
    }
  }
}

size_t fused_smem_bytes(int tokens) {
  return size_t(kPrefetchTiles) * kMaxTopk * kTileBytes +
         size_t(tokens) * kHidden * sizeof(__half) +
         size_t(tokens) * (kHidden / kBlock) * sizeof(float) +
         kMaxTopk * kInter * sizeof(float) + kMaxTopk * sizeof(float);
}

} // namespace

torch::Tensor lowm_moe_fused_launch(torch::Tensor x, torch::Tensor topk_ids,
                                    torch::Tensor topk_weights,
                                    torch::Tensor w13, torch::Tensor s13,
                                    torch::Tensor w2, torch::Tensor s2,
                                    torch::Tensor workspace) {
  check_inputs(x, topk_ids, topk_weights, w13, s13, w2, s2);
  const int tokens = x.size(0);
  TORCH_CHECK(tokens <= kMaxTokens, "lowm_moe_fused covers at most ",
              kMaxTokens, " tokens");
  TORCH_CHECK(workspace.numel() * 4 >=
              int64_t(2 * kMaxPairs * 2 * kInter + kMaxPairs + 1) * 4);

  const at::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({tokens, kHidden}, x.options());
  FusedParams params;
  params.x = reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr());
  params.topk_ids = topk_ids.data_ptr<int32_t>();
  params.topk_weights = topk_weights.data_ptr<float>();
  params.w13 = reinterpret_cast<const uint8_t *>(w13.data_ptr());
  params.s13 = s13.data_ptr<float>();
  params.w2 = reinterpret_cast<const uint8_t *>(w2.data_ptr());
  params.s2 = s2.data_ptr<float>();
  params.out = reinterpret_cast<__nv_bfloat16 *>(out.data_ptr());
  params.partial = reinterpret_cast<float *>(workspace.data_ptr());
  params.counters =
      reinterpret_cast<int *>(params.partial + 2 * kMaxPairs * 2 * kInter);
  params.tokens = tokens;
  params.topk = topk_ids.size(1);

  const size_t smem = fused_smem_bytes(tokens);
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      lowm_moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
  const int ctas = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  lowm_moe_fused<<<ctas, kFusedThreads, smem,
                   at::cuda::getCurrentCUDAStream()>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

template <int K>
void launch_lowm_linear(const torch::Tensor &x, const torch::Tensor &w,
                        const torch::Tensor &s, torch::Tensor &out) {
  const int tokens = x.size(0), n = w.size(0);
  constexpr int kRowsPerCta = 8 * (256 / (K / 16));
  TORCH_CHECK(n % kRowsPerCta == 0, "N = ", n, " is not a multiple of ",
              kRowsPerCta);
  const size_t smem = size_t(tokens) * K * sizeof(__half) +
                      size_t(tokens) * (K / kBlock) * sizeof(float);
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      lowm_linear_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize,
      int(smem)));
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(n / kRowsPerCta);
  config.blockDim = dim3(256);
  config.dynamicSmemBytes = smem;
  config.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &config, lowm_linear_kernel<K>,
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      reinterpret_cast<const uint8_t *>(w.data_ptr()), s.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), tokens, n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor lowm_linear(torch::Tensor x, torch::Tensor w, torch::Tensor s) {
  const int k = x.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
              x.size(0) <= kLinearMaxTokens);
  TORCH_CHECK(w.element_size() == 1 && w.is_contiguous() && w.size(1) == k);
  TORCH_CHECK(s.scalar_type() == at::kFloat && s.is_contiguous());
  TORCH_CHECK(s.size(0) == (w.size(0) + kBlock - 1) / kBlock &&
              s.size(1) == k / kBlock);
  const at::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({x.size(0), w.size(0)}, x.options());
  switch (k) {
  case 4096:
    launch_lowm_linear<4096>(x, w, s, out);
    break;
  case 2048:
    launch_lowm_linear<2048>(x, w, s, out);
    break;
  case 1024:
    launch_lowm_linear<1024>(x, w, s, out);
    break;
  case 512:
    launch_lowm_linear<512>(x, w, s, out);
    break;
  case 128:
    launch_lowm_linear<128>(x, w, s, out);
    break;
  default:
    TORCH_CHECK(false, "lowm_linear has no K = ", k);
  }
  return out;
}

std::vector<torch::Tensor> lowm_moe_debug(torch::Tensor x,
                                          torch::Tensor topk_ids,
                                          torch::Tensor topk_weights,
                                          torch::Tensor w13, torch::Tensor s13,
                                          torch::Tensor w2, torch::Tensor s2) {
  check_inputs(x, topk_ids, topk_weights, w13, s13, w2, s2);
  const int tokens = x.size(0);
  const int topk = topk_ids.size(1);

  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto act = torch::empty({tokens * topk, kInter}, x.options());
  auto out = torch::empty({tokens, kHidden}, x.options());
  lowm_moe_gemm1<<<dim3(kInter / kGemm1Warps, tokens * topk), kGemm1Threads, 0,
                   stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<const uint8_t *>(w13.data_ptr()), s13.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16 *>(act.data_ptr()), topk);

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kHidden / kGemm2RowsPerCta, tokens);
  config.blockDim = dim3(kGemm2Threads);
  config.stream = stream;
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &config, lowm_moe_gemm2,
      reinterpret_cast<const __nv_bfloat16 *>(act.data_ptr()),
      topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
      reinterpret_cast<const uint8_t *>(w2.data_ptr()), s2.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), topk));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {act, out};
}

torch::Tensor lowm_moe(torch::Tensor x, torch::Tensor topk_ids,
                       torch::Tensor topk_weights, torch::Tensor w13,
                       torch::Tensor s13, torch::Tensor w2, torch::Tensor s2) {
  return lowm_moe_debug(x, topk_ids, topk_weights, w13, s13, w2, s2)[1];
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lowm_moe", &lowm_moe);
  m.def("lowm_moe_debug", &lowm_moe_debug);
  m.def("lowm_moe_fused", &lowm_moe_fused_launch);
  m.def("lowm_linear", &lowm_linear);
}

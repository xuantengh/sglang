// lowm_moe.cu's two launches with the MoE block's shared expert folded in as
// one more expert per token, and the block's output written whole: out =
// bf16(sigmoid(x . gate) * shared + bf16(routed sum)), which is what the shared
// expert's GEMMs, SiLU-and-mul and _fused_gate_sigmoid_mul_add_kernel compute
// after the routed experts. The shared expert has the routed experts' TP8
// shapes (gate_up [256, 4096], down [4096, 128]).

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

// ----- One token, one persistent launch: the MoE block as a megakernel -----
// One CTA per SM. At entry each CTA bulk-copies every weight it will touch: up
// to two GEMM1 units (a pair's 8 gate rows and 8 up rows, 64 KB) and its GEMM2
// tile (the 32 rows of each expert and the shared expert, 4 KB each), so all of
// the block's weights stream at once. GEMM1 units post to a per-pair counter; a
// GEMM2 tile waits on its pairs' counters. The last CTA to finish zeroes the
// counters for the next launch.
constexpr int kUnitsPerPair1 = kInter / kGemm1Warps; // GEMM1 units of one pair
constexpr int kSlots1 = 2;
constexpr int kTiles2 = kHidden / kGemm2RowsPerCta;
constexpr size_t kPersistentSmem = kSlots1 * 2 * kGemm1TileBytes +
                                   (kMaxTopk + 1) * kGemm2TileBytes +
                                   kHidden * sizeof(float);
constexpr int kCounterWords =
    32; // counters[0..topk], then the finished-CTA count at the end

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

__global__ void __launch_bounds__(kGemm1Threads, 1) lowm_moe_se_persistent(
    const __nv_bfloat16 *__restrict__ x, const int32_t *__restrict__ topk_ids,
    const float *__restrict__ topk_weights, const uint8_t *__restrict__ w13,
    const float *__restrict__ s13, const uint8_t *__restrict__ w2,
    const float *__restrict__ s2, const SharedExpert shared,
    __nv_bfloat16
        *act, // [topk + 1, kInter], written and read inside this launch
    int *counters, __nv_bfloat16 *__restrict__ out, int topk,
    unsigned long long
        *stamps) { // optional [gridDim.x, 8] %globaltimer stamps of the phases
  extern __shared__ __align__(128) uint8_t smem[];
  auto stamp = [&](int at) {
    if (stamps != nullptr && threadIdx.x == 0) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      stamps[blockIdx.x * 8 + at] = t;
    }
  };
  stamp(0);
  uint8_t *g1_tiles = smem; // slot s: gate rows, then up rows
  uint8_t *g2_tiles = g1_tiles + kSlots1 * 2 * kGemm1TileBytes;
  float *x_q =
      reinterpret_cast<float *>(g2_tiles + (kMaxTopk + 1) * kGemm2TileBytes);
  __shared__ float x_scale[kHidden / kBlock];
  __shared__ float g1_scale[kSlots1][2][kHidden / kBlock];
  __shared__ __align__(16) float a_q[kMaxTopk + 1][kInter];
  __shared__ float a_scale[kMaxTopk + 1];
  __shared__ float gate_partial[kGemm1Threads / 32];
  __shared__ uint64_t bars[kSlots1 + 1];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5,
            part = threadIdx.x & 7;
  const int pairs = topk + 1;
  const int units1 = pairs * kUnitsPerPair1;
  const int tile = blockIdx.x; // the GEMM2 tile, when < kTiles2

  auto unit_expert = [&](int unit) -> int64_t {
    return unit / kUnitsPerPair1 < topk ? topk_ids[unit / kUnitsPerPair1] : 0;
  };
  auto unit_rows = [&](int unit) -> const uint8_t * {
    const int pair = unit / kUnitsPerPair1,
              channel0 = (unit % kUnitsPerPair1) * kGemm1Warps;
    const uint8_t *base = pair < topk ? w13 : shared.w13;
    return base + (unit_expert(unit) * 2 * kInter + channel0) * kHidden;
  };

  if (threadIdx.x == 0) {
    for (int slot = 0; slot < kSlots1; ++slot) {
      const int unit = blockIdx.x + slot * gridDim.x;
      mbar_init(&bars[slot], 1);
      if (unit < units1) {
        const uint8_t *rows = unit_rows(unit);
        mbar_expect_tx(&bars[slot], 2 * kGemm1TileBytes);
        bulk_load(g1_tiles + slot * 2 * kGemm1TileBytes, rows, kGemm1TileBytes,
                  &bars[slot]);
        bulk_load(g1_tiles + slot * 2 * kGemm1TileBytes + kGemm1TileBytes,
                  rows + int64_t(kInter) * kHidden, kGemm1TileBytes,
                  &bars[slot]);
      }
    }
    mbar_init(&bars[kSlots1], 1);
    if (tile < kTiles2) {
      mbar_expect_tx(&bars[kSlots1], pairs * kGemm2TileBytes);
      for (int k = 0; k < topk; ++k) {
        bulk_load(
            g2_tiles + k * kGemm2TileBytes,
            w2 + (int64_t(topk_ids[k]) * kHidden + tile * kGemm2RowsPerCta) *
                     kInter,
            kGemm2TileBytes, &bars[kSlots1]);
      }
      bulk_load(g2_tiles + kMaxTopk * kGemm2TileBytes,
                shared.w2 + int64_t(tile) * kGemm2RowsPerCta * kInter,
                kGemm2TileBytes, &bars[kSlots1]);
    }
  }

  // Scales of the GEMM1 units, and the token's activation quantized once.
  if (threadIdx.x < kSlots1 * 2 * (kHidden / kBlock)) {
    const int slot = threadIdx.x / (2 * (kHidden / kBlock)),
              i = threadIdx.x % (2 * (kHidden / kBlock));
    const int unit = blockIdx.x + slot * gridDim.x;
    if (unit < units1) {
      const float *scales = unit / kUnitsPerPair1 < topk ? s13 : shared.s13;
      g1_scale[slot][i / (kHidden / kBlock)][i % (kHidden / kBlock)] =
          scales[unit_expert(unit) * 2 * (kHidden / kBlock) + i];
    }
  }
  float gate_dot;
  {
    float v[16], gv[16];
    load_bf16x16(x + threadIdx.x * 16, v);
    load_bf16x16(shared.gate + threadIdx.x * 16, gv);
    gate_dot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      gate_dot = fmaf(v[i], gv[i], gate_dot);
    const float scale = quantize_group(v);
    store16(x_q + threadIdx.x * 16, v);
    if ((threadIdx.x & 7) == 0)
      x_scale[threadIdx.x / 8] = scale;
  }
  gate_dot = warp_sum(gate_dot);
  if (lane == 0)
    gate_partial[warp] = gate_dot;
  __syncthreads();

  // GEMM1: one channel a warp; each finished unit adds its 8 channels to the
  // pair's counter.
  for (int slot = 0; slot < kSlots1; ++slot) {
    const int unit = blockIdx.x + slot * gridDim.x;
    if (unit >= units1)
      break;
    mbar_wait(&bars[slot], 0);
    stamp(1 + slot);
    const uint8_t *gate_row =
        g1_tiles + slot * 2 * kGemm1TileBytes + warp * kHidden;
    const uint8_t *up_row = gate_row + kGemm1TileBytes;
    float acc_g = 0.f, acc_u = 0.f;
#pragma unroll
    for (int s = 0; s < kStripes; ++s) {
      const int offset = s * 512 + lane * 16;
      const int block = offset / kBlock;
      const float *xv = x_q + offset;
      acc_g = fmaf(
          dot_fp8x16(*reinterpret_cast<const uint4 *>(gate_row + offset), xv),
          x_scale[block] * g1_scale[slot][0][block], acc_g);
      acc_u = fmaf(
          dot_fp8x16(*reinterpret_cast<const uint4 *>(up_row + offset), xv),
          x_scale[block] * g1_scale[slot][1][block], acc_u);
    }
    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    const int pair = unit / kUnitsPerPair1,
              channel = (unit % kUnitsPerPair1) * kGemm1Warps + warp;
    if (lane == 0) {
      // GEMM1 is stored in BF16 and SiLU-and-mul reads it back, on both the
      // Triton and the shared expert path.
      const float g = __bfloat162float(__float2bfloat16(acc_g));
      const float u = __bfloat162float(__float2bfloat16(acc_u));
      act[pair * kInter + channel] =
          __float2bfloat16(g / (1.f + __expf(-g)) * u);
      add_release(counters + pair, 1);
    }
  }

  stamp(3);
  if (tile < kTiles2) {
    const int row = tile * kGemm2RowsPerCta + (threadIdx.x >> 3);
    float w_scale[kMaxTopk + 1], route[kMaxTopk];
#pragma unroll
    for (int k = 0; k < kMaxTopk; ++k) {
      if (k < topk) {
        w_scale[k] = __ldg(s2 + int64_t(topk_ids[k]) * (kHidden / kBlock) +
                           row / kBlock);
        route[k] = __ldg(topk_weights + k);
      }
    }
    w_scale[kMaxTopk] = __ldg(shared.s2 + row / kBlock);

    if (threadIdx.x < pairs) {
      // Back off so the polls do not crowd the producers' counter updates in
      // L2.
      while (load_acquire(counters + threadIdx.x) < kInter)
        __nanosleep(64);
    }
    __syncthreads();
    stamp(4);
    {
      // Every thread quantizes so the shuffles see full warps; threads past the
      // rows repeat the last.
      const int slot = min(int(threadIdx.x / 8), topk);
      float v[16];
      load_bf16x16_cg(act + slot * kInter + part * 16, v);
      const float scale = quantize_group(v);
      if (threadIdx.x < pairs * 8) {
        const int dst = slot < topk ? slot : kMaxTopk;
        store16(&a_q[dst][part * 16], v);
        if (part == 0)
          a_scale[dst] = scale;
      }
    }
    __syncthreads();
    mbar_wait(&bars[kSlots1], 0);
    stamp(5);

    float routed = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxTopk; ++k) {
      if (k < topk) {
        const uint4 w = *reinterpret_cast<const uint4 *>(
            g2_tiles + k * kGemm2TileBytes + threadIdx.x * 16);
        const float value = group8_sum(dot_fp8x16(w, a_q[k] + part * 16)) *
                            (a_scale[k] * w_scale[k]);
        // The fused GEMM2 applies the routed weight before its BF16 store; the
        // sum reduces those in FP32.
        routed += __bfloat162float(__float2bfloat16(value * route[k]));
      }
    }
    const uint4 ws = *reinterpret_cast<const uint4 *>(
        g2_tiles + kMaxTopk * kGemm2TileBytes + threadIdx.x * 16);
    const float shared_out = __bfloat162float(
        __float2bfloat16(group8_sum(dot_fp8x16(ws, a_q[kMaxTopk] + part * 16)) *
                         a_scale[kMaxTopk] * w_scale[kMaxTopk]));
    float logit = 0.f;
#pragma unroll
    for (int i = 0; i < kGemm1Threads / 32; ++i)
      logit += gate_partial[i];
    const float gate = 1.f / (1.f + __expf(-logit));
    if (part == 0) {
      const float routed_bf16 = __bfloat162float(__float2bfloat16(routed));
      out[row] = __float2bfloat16(gate * shared_out + routed_bf16);
    }
  }

  __syncthreads();
  stamp(6);
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(counters + kCounterWords - 1, 1) == int(gridDim.x) - 1) {
      for (int i = 0; i < kCounterWords; ++i)
        counters[i] = 0;
      __threadfence();
    }
  }
}

} // namespace

std::vector<torch::Tensor>
lowm_moe_se_debug(torch::Tensor x, torch::Tensor topk_ids,
                  torch::Tensor topk_weights, torch::Tensor w13,
                  torch::Tensor s13, torch::Tensor w2, torch::Tensor s2,
                  torch::Tensor shared_w13, torch::Tensor shared_s13,
                  torch::Tensor shared_w2, torch::Tensor shared_s2,
                  torch::Tensor gate, c10::optional<torch::Tensor> counters,
                  c10::optional<torch::Tensor> stamps) {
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
  if (tokens == 1 && counters.has_value()) {
    const int ctas =
        at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    TORCH_CHECK(ctas >= kTiles2 &&
                    ctas * kSlots1 >= (topk + 1) * kUnitsPerPair1,
                "too few SMs for one wave");
    TORCH_CHECK(counters->numel() >= kCounterWords &&
                counters->scalar_type() == at::kInt);
    auto out = torch::empty({tokens, kHidden}, x.options());
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        lowm_moe_se_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(kPersistentSmem)));
    lowm_moe_se_persistent<<<ctas, kGemm1Threads, kPersistentSmem, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
        reinterpret_cast<const uint8_t *>(w13.data_ptr()),
        s13.data_ptr<float>(), reinterpret_cast<const uint8_t *>(w2.data_ptr()),
        s2.data_ptr<float>(),
        SharedExpert{reinterpret_cast<const uint8_t *>(shared_w13.data_ptr()),
                     shared_s13.data_ptr<float>(),
                     reinterpret_cast<const uint8_t *>(shared_w2.data_ptr()),
                     shared_s2.data_ptr<float>(),
                     reinterpret_cast<const __nv_bfloat16 *>(gate.data_ptr())},
        reinterpret_cast<__nv_bfloat16 *>(act.data_ptr()),
        counters->data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), topk,
        stamps.has_value()
            ? reinterpret_cast<unsigned long long *>(stamps->data_ptr())
            : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {act, out};
  }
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
  return {act, out};
}

torch::Tensor lowm_moe_se(torch::Tensor x, torch::Tensor topk_ids,
                          torch::Tensor topk_weights, torch::Tensor w13,
                          torch::Tensor s13, torch::Tensor w2, torch::Tensor s2,
                          torch::Tensor shared_w13, torch::Tensor shared_s13,
                          torch::Tensor shared_w2, torch::Tensor shared_s2,
                          torch::Tensor gate,
                          c10::optional<torch::Tensor> counters) {
  return lowm_moe_se_debug(x, topk_ids, topk_weights, w13, s13, w2, s2,
                           shared_w13, shared_s13, shared_w2, shared_s2, gate,
                           counters, c10::nullopt)[1];
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lowm_moe_se", &lowm_moe_se, py::arg("x"), py::arg("topk_ids"),
        py::arg("topk_weights"), py::arg("w13"), py::arg("s13"), py::arg("w2"),
        py::arg("s2"), py::arg("shared_w13"), py::arg("shared_s13"),
        py::arg("shared_w2"), py::arg("shared_s2"), py::arg("gate"),
        py::arg("counters") = py::none());
  m.def("lowm_moe_se_debug", &lowm_moe_se_debug, py::arg("x"),
        py::arg("topk_ids"), py::arg("topk_weights"), py::arg("w13"),
        py::arg("s13"), py::arg("w2"), py::arg("s2"), py::arg("shared_w13"),
        py::arg("shared_s13"), py::arg("shared_w2"), py::arg("shared_s2"),
        py::arg("gate"), py::arg("counters") = py::none(),
        py::arg("stamps") = py::none());
}

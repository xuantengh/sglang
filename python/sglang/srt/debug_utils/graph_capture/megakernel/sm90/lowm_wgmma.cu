// Block-FP8 linear y = x . W^T at a few rows (MTP verify), one launch on SM90
// tensor cores: the weight is the 64-wide M operand of wgmma and the rows are
// its N (8), so a CTA streams a [64, K / splits] weight slab with TMA
// while it quantizes its K-slice of x in place of per_token_group_quant. The
// splits of one channel tile form a cluster and sum their partials over DSMEM.
// The weight loads are issued before griddepcontrol.wait, so they overlap the
// tail of the kernel that produces x. Extra CTAs past the FP8 tiles compute a
// small BF16 projection of the same x (GDN in_proj_ba) on CUDA cores.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

namespace cg = cooperative_groups;

constexpr int kBlock = 128;
constexpr int kTileN = 64;
// A CTA's K-blocks: activations and scales sized for kMaxKb, the weights
// streamed through a ring of kStages TMA stages.
constexpr int kMaxKb = 16;
constexpr int kStages = 8;
constexpr int kThreads = 128;
constexpr int kWeightStageBytes = kTileN * kBlock;
// BF16 channels of one aux CTA; its K-slice of them fits the weight stages.
constexpr int kAuxTile = 1;
static_assert(kAuxTile * kMaxKb * kBlock * 2 <= kStages * kWeightStageBytes);
constexpr float kFp8Max = 448.0f;

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)),
               "r"(count)
               : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   smem_u32(bar)),
               "r"(bytes)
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

// `bytes` a multiple of 16, both addresses 16-byte aligned.
__device__ __forceinline__ void bulk_load(void *dst, const void *src,
                                          uint32_t bytes, uint64_t *bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
               "bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
               "l"(src), "r"(bytes), "r"(smem_u32(bar))
               : "memory");
}

__device__ __forceinline__ void tma_load_2d(void *dst, const CUtensorMap *map,
                                            int x, int y, uint64_t *bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::"
      "bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_u32(dst)),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar))
      : "memory");
}

// K-major operand in 128-byte swizzled rows: 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t smem_desc(const void *p) {
  const uint64_t addr = smem_u32(p);
  return ((addr & 0x3FFFF) >> 4) | (uint64_t(1) << 16) |
         (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}

// Debug phase stamps (globaltimer ns): [0] earliest CTA start, [1] latest CTA
// start, then the latest CTA to pass each phase; null outside measurements.
__device__ unsigned long long *g_stamps = nullptr;

__device__ __forceinline__ void stamp(int phase) {
  if (g_stamps != nullptr && threadIdx.x == 0) {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (phase == 0) {
      atomicMin(&g_stamps[0], now);
      atomicMax(&g_stamps[1], now);
    } else {
      atomicMax(&g_stamps[phase + 1], now);
    }
  }
}

template <int kN> struct Wgmma;

template <> struct Wgmma<8> {
  __device__ __forceinline__ static void mma(float (&d)[4], uint64_t a,
                                             uint64_t b, int accumulate) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                 "{%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "l"(a), "l"(b), "r"(accumulate));
  }
};

__device__ __forceinline__ float group8_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  return v;
}

// Optional gated RMSNorm of x before the quantization (GDN norm before
// out_proj): per 128-wide head, y = x * rsqrt(mean(x^2) + eps) * weight, times
// z * sigmoid(z) (activation 1) or sigmoid(z) (activation 2), rounded to BF16
// as layernorm_gated.py:_layer_norm_fwd_1pass_kernel writes it.
struct Gate {
  const __nv_bfloat16 *z = nullptr;
  const __nv_bfloat16 *weight = nullptr;
  float eps = 0.f;
  int activation = 0;
};

__device__ __forceinline__ void bf16x16_to_float(const uint4 (&raw)[2],
                                                 float (&v)[16]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat162 *p = reinterpret_cast<const __nv_bfloat162 *>(&raw[h]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      v[8 * h + 2 * i] = f.x;
      v[8 * h + 2 * i + 1] = f.y;
    }
  }
}

template <int kRows> struct Smem {
  static constexpr int kActStage = kRows * kBlock;
  static constexpr int kWeight = 0;
  static constexpr int kAct = kWeight + kStages * kWeightStageBytes;
  static constexpr int kActScale = kAct + kMaxKb * kActStage;
  static constexpr int kPartial = kActScale + kMaxKb * kRows * 4;
  static constexpr int kBars = kPartial + kTileN * kRows * 4;
  static constexpr int kBytes = kBars + kStages * 8;
  // Dynamic shared memory is only 16-byte aligned; the swizzle needs 1024.
  static constexpr int kAlloc = kBytes + 1024;
};

// Split-K over a cluster: every split stores its partial of (row, channel)
// into the smem of the channel's owner (channel % splits), one cluster
// barrier publishes them, and each owner sums its channels in split order.
// recv holds [splits][kRows * kTileN / splits] floats.
__device__ __forceinline__ void push_partial(float *recv, float value, int row,
                                             int channel, int split, int splits,
                                             int per_split) {
  const int owner = channel % splits;
  const int slot = row * (kTileN / splits) + channel / splits;
  cg::this_cluster().map_shared_rank(recv, owner)[split * per_split + slot] =
      value;
}

__device__ __forceinline__ void reduce_owned(const float *recv,
                                             __nv_bfloat16 *out, int ld,
                                             int rows, int channels, int split,
                                             int splits, int per_split) {
  stamp(6);
  asm volatile("barrier.cluster.arrive.release.aligned;\n"
               "barrier.cluster.wait.acquire.aligned;" ::
                   : "memory");
  stamp(7);
  const int width = kTileN / splits;
  for (int s = threadIdx.x; s < rows * width; s += kThreads) {
    const int row = s / width, channel = (s % width) * splits + split;
    if (channel >= channels)
      continue;
    float sum = 0.f;
    for (int r = 0; r < splits; ++r)
      sum += recv[r * per_split + s];
    out[size_t(row) * ld + channel] = __float2bfloat16(sum);
  }
}

// kAuxTile BF16 channels over this split's K-slice, a warp per (channel, row).
template <int kRows>
__device__ __forceinline__ void
aux_tile(uint8_t *smem, const __nv_bfloat16 *x, const __nv_bfloat16 *aux_weight,
         __nv_bfloat16 *aux_out, int rows, int n_aux, int k, int tile, int kb0,
         int kb_per_cta, int split, int splits) {
  using S = Smem<kRows>;
  const __nv_bfloat16 *w_smem = reinterpret_cast<const __nv_bfloat16 *>(smem);
  float *partial = reinterpret_cast<float *>(smem + S::kPartial);
  uint64_t *bar = reinterpret_cast<uint64_t *>(smem + S::kBars);
  const int c0 = tile * kAuxTile;
  const int channels = min(kAuxTile, n_aux - c0);
  const int slice = kb_per_cta * kBlock;

  if (threadIdx.x == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bar, channels * slice * 2);
    for (int c = 0; c < channels; ++c)
      bulk_load(smem + c * slice * 2,
                aux_weight + size_t(c0 + c) * k + kb0 * kBlock, slice * 2, bar);
  }
  __syncthreads();

  asm volatile("griddepcontrol.wait;" ::: "memory");
  mbar_wait(bar, 0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int pair = warp; pair < channels * rows; pair += kThreads / 32) {
    const int c = pair % channels, row = pair / channels;
    const __nv_bfloat16 *xr = x + size_t(row) * k + kb0 * kBlock;
    const __nv_bfloat16 *wr = w_smem + c * slice;
    float acc = 0.f;
    for (int e = lane * 8; e < slice; e += 32 * 8) {
      const uint4 xv = __ldcg(reinterpret_cast<const uint4 *>(xr + e));
      const uint4 wv = *reinterpret_cast<const uint4 *>(wr + e);
      const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&xv);
      const __nv_bfloat162 *wp = reinterpret_cast<const __nv_bfloat162 *>(&wv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(xp[i]);
        const float2 b = __bfloat1622float2(wp[i]);
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    if (lane == 0)
      push_partial(partial, acc, row, c, split, splits,
                   kRows * kTileN / splits);
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  reduce_owned(partial, aux_out + c0, n_aux, rows, channels, split, splits,
               kRows * kTileN / splits);
}

// kKb bounds the CTA's K-blocks and sizes its register arrays; kGated
// compiles the norm's loads in.
template <int kRows, int kKb, bool kGated>
__global__ void __launch_bounds__(kThreads)
    lowm_wgmma_linear(const __grid_constant__ CUtensorMap weight_map,
                      const __nv_bfloat16 *x, const float *weight_scale,
                      __nv_bfloat16 *out, const __nv_bfloat16 *aux_weight,
                      __nv_bfloat16 *aux_out, const Gate gate, int rows, int n,
                      int n_aux, int k, int kb_per_cta) {
  using S = Smem<kRows>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t *smem = reinterpret_cast<uint8_t *>(
      (reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint8_t *w_smem = smem + S::kWeight;
  uint8_t *a_smem = smem + S::kAct;
  float *a_scale = reinterpret_cast<float *>(smem + S::kActScale);
  float *partial = reinterpret_cast<float *>(smem + S::kPartial);
  uint64_t *bars = reinterpret_cast<uint64_t *>(smem + S::kBars);

  stamp(0);
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * kTileN;
  const int split = blockIdx.y;
  const int kb0 = split * kb_per_cta;
  const int splits = gridDim.y;

  if (n0 >= n) {
    aux_tile<kRows>(smem, x, aux_weight, aux_out, rows, n_aux, k,
                    blockIdx.x - n / kTileN, kb0, kb_per_cta, split, splits);
    return;
  }

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(
                     reinterpret_cast<uint64_t>(&weight_map))
                 : "memory");
    for (int s = 0; s < kStages; ++s)
      mbar_init(&bars[s], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int kb = 0; kb < min(kb_per_cta, kStages); ++kb) {
      mbar_expect_tx(&bars[kb], kWeightStageBytes);
      tma_load_2d(w_smem + kb * kWeightStageBytes, &weight_map,
                  (kb0 + kb) * kBlock, n0, &bars[kb]);
    }
  }

  // Weight scales are constants, read before the wait like the weights.
  float w_scale[kKb];
  const float *scale_row = weight_scale + (n0 / kBlock) * (k / kBlock) + kb0;
#pragma unroll
  for (int kb = 0; kb < kKb; ++kb)
    w_scale[kb] = kb < kb_per_cta ? scale_row[kb] : 0.f;

  asm volatile("griddepcontrol.wait;" ::: "memory");
  stamp(1);

  // 8 lanes quantize one (row, K-block) group, 16 values each: one 16-byte
  // chunk of the swizzled row. Rows past `rows` are zeros. Every load issues
  // before the first quantization, so the CTA pays one L2 round trip.
  constexpr int kIters = (kRows * kKb * 8 + kThreads - 1) / kThreads;
  const int tasks = kRows * kb_per_cta * 8;
  constexpr bool gated = kGated;
  uint4 raw[kIters][2], zraw[kGated ? kIters : 1][2];
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int t = it * kThreads + tid;
    const int group = t >> 3, chunk = t & 7;
    const int row = group % kRows, kb = group / kRows;
    raw[it][0] = raw[it][1] = make_uint4(0, 0, 0, 0);
    if constexpr (kGated)
      zraw[it][0] = zraw[it][1] = make_uint4(0, 0, 0, 0);
    if (t < tasks && row < rows) {
      const size_t offset = size_t(row) * k + (kb0 + kb) * kBlock + chunk * 16;
      const uint4 *src = reinterpret_cast<const uint4 *>(x + offset);
      raw[it][0] = __ldcg(src);
      raw[it][1] = __ldcg(src + 1);
      if constexpr (kGated) {
        const uint4 *zsrc = reinterpret_cast<const uint4 *>(gate.z + offset);
        zraw[it][0] = __ldcg(zsrc);
        zraw[it][1] = __ldcg(zsrc + 1);
      }
    }
  }
  float norm_w[16];
  if constexpr (kGated) {
    const uint4 *wsrc =
        reinterpret_cast<const uint4 *>(gate.weight + (tid & 7) * 16);
    const uint4 wraw[2] = {wsrc[0], wsrc[1]};
    bf16x16_to_float(wraw, norm_w);
  }
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int t = it * kThreads + tid;
    const int group = t >> 3, chunk = t & 7;
    const int row = group % kRows, kb = group / kRows;
    float v[16];
    bf16x16_to_float(raw[it], v);
    if constexpr (kGated) {
      float zf[16];
      bf16x16_to_float(zraw[kGated ? it : 0], zf);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        ss = fmaf(v[i], v[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rstd = rsqrtf(ss * (1.f / kBlock) + gate.eps);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float sig = 1.f / (1.f + __expf(-zf[i]));
        const float g = gate.activation == 1 ? zf[i] * sig : sig;
        v[i] = __bfloat162float(__float2bfloat16(v[i] * rstd * norm_w[i] * g));
      }
    }

    // Same arithmetic as lowm_moe_se.cu:quantize_group.
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(group8_max(amax), 1e-10f);
    const float quant = kFp8Max / amax;
    uint32_t packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t word = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __nv_fp8_e4m3 q(fminf(v[4 * i + j] * quant, kFp8Max));
        word |= uint32_t(q.__x) << (8 * j);
      }
      packed[i] = word;
    }
    if (t < tasks) {
      uint8_t *dst = a_smem + kb * S::kActStage + row * kBlock +
                     ((chunk ^ (row & 7)) << 4);
      *reinterpret_cast<uint4 *>(dst) =
          make_uint4(packed[0], packed[1], packed[2], packed[3]);
      if (chunk == 0)
        a_scale[kb * kRows + row] = amax * (1.f / kFp8Max);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  stamp(2);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // m64nNk32 accumulator: warp w holds channels 16w + lane/4 (+8); each n8
  // slice j holds rows 8j + 2 * (lane % 4) + {0, 1}. Each K-block gets its
  // own accumulator, so every block's wgmma issues before the first wait.
  constexpr int kAcc = kRows / 2;
  const int warp = tid >> 5, lane = tid & 31;
  float tmp[kKb][kAcc];
#pragma unroll
  for (int kb = 0; kb < kKb; ++kb) {
    if (kb >= kb_per_cta)
      break;
    const int stage = kb % kStages;
    mbar_wait(&bars[stage], (kb / kStages) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int step = 0; step < kBlock / 32; ++step) {
      Wgmma<kRows>::mma(
          tmp[kb], smem_desc(w_smem + stage * kWeightStageBytes + step * 32),
          smem_desc(a_smem + kb * S::kActStage + step * 32), step);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    // The stage is refilled once this block's wgmma has read it.
    if (kb + kStages < kb_per_cta) {
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      __syncthreads();
      if (tid == 0) {
        mbar_expect_tx(&bars[stage], kWeightStageBytes);
        tma_load_2d(w_smem + stage * kWeightStageBytes, &weight_map,
                    (kb0 + kb + kStages) * kBlock, n0, &bars[stage]);
      }
    }
  }
  stamp(3);
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  stamp(4);

  float acc[kAcc];
#pragma unroll
  for (int i = 0; i < kAcc; ++i)
    acc[i] = 0.f;
#pragma unroll
  for (int kb = 0; kb < kKb; ++kb) {
    if (kb >= kb_per_cta)
      break;
#pragma unroll
    for (int i = 0; i < kAcc; ++i) {
      const int row = 8 * (i / 4) + 2 * (lane & 3) + (i & 1);
      acc[i] += tmp[kb][i] * (w_scale[kb] * a_scale[kb * kRows + row]);
    }
  }

  const int per_split = kRows * kTileN / splits;
#pragma unroll
  for (int i = 0; i < kAcc; ++i) {
    const int channel = 16 * warp + (lane >> 2) + 8 * ((i >> 1) & 1);
    const int row = 8 * (i / 4) + 2 * (lane & 3) + (i & 1);
    if (row < rows)
      push_partial(partial, acc[i], row, channel, split, splits, per_split);
  }
  reduce_owned(partial, out + n0, n, rows, kTileN, split, splits, per_split);
  stamp(5);
}

using EncodeTiled = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t,
                                 void *, const cuuint64_t *, const cuuint64_t *,
                                 const cuuint32_t *, const cuuint32_t *,
                                 CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion,
                                 CUtensorMapFloatOOBfill);

EncodeTiled encode_tiled() {
  static EncodeTiled fn = [] {
    void *ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result));
    TORCH_CHECK(result == cudaDriverEntryPointSuccess && ptr != nullptr);
    return reinterpret_cast<EncodeTiled>(ptr);
  }();
  return fn;
}

// Weights are fixed for the process, so their maps are encoded once.
const CUtensorMap &weight_map(const torch::Tensor &w) {
  static std::mutex mutex;
  static std::unordered_map<const void *, CUtensorMap> maps;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = maps.find(w.data_ptr());
  if (it != maps.end())
    return it->second;

  CUtensorMap map;
  const cuuint64_t dims[2] = {cuuint64_t(w.size(1)), cuuint64_t(w.size(0))};
  const cuuint64_t strides[1] = {cuuint64_t(w.size(1))};
  const cuuint32_t box[2] = {kBlock, kTileN};
  const cuuint32_t element_strides[2] = {1, 1};
  const CUresult status = encode_tiled()(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, w.data_ptr(), dims, strides, box,
      element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(status == CUDA_SUCCESS,
              "cuTensorMapEncodeTiled failed: ", int(status));
  return maps.emplace(w.data_ptr(), map).first->second;
}

template <int kRows, int kKb, bool kGated>
void launch(const torch::Tensor &x, const torch::Tensor &w,
            const torch::Tensor &scale, torch::Tensor &out,
            const torch::Tensor *aux_weight, torch::Tensor *aux_out,
            const Gate &gate, int splits) {
  const int rows = x.size(0), k = x.size(1), n = w.size(0);
  const int n_aux = aux_weight ? aux_weight->size(0) : 0;
  const int kb_per_cta = k / kBlock / splits;
  auto kernel = lowm_wgmma_linear<kRows, kKb, kGated>;
  constexpr int smem = Smem<kRows>::kAlloc;
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    configured = true;
  }

  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(n / kTileN + (n_aux + kAuxTile - 1) / kAuxTile, splits);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = smem;
  config.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attributes[2];
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim.x = 1;
  attributes[0].val.clusterDim.y = splits;
  attributes[0].val.clusterDim.z = 1;
  attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attributes;
  config.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &config, kernel, weight_map(w),
      reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()),
      scale.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()),
      aux_weight
          ? reinterpret_cast<const __nv_bfloat16 *>(aux_weight->data_ptr())
          : nullptr,
      aux_out ? reinterpret_cast<__nv_bfloat16 *>(aux_out->data_ptr())
              : nullptr,
      gate, rows, n, n_aux, k, kb_per_cta));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fewest splits that fill the GPU, keeping each CTA's slab within kMaxKb.
int pick_splits(int n, int k, int override_splits) {
  const int kbs = k / kBlock, tiles = n / kTileN;
  if (override_splits > 0)
    return override_splits;
  int splits = 1;
  while (splits < 8 && (kbs / splits > kMaxKb || tiles * splits < 128) &&
         kbs % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

std::vector<torch::Tensor> lowm_wgmma(torch::Tensor x, torch::Tensor w,
                                      torch::Tensor scale,
                                      c10::optional<torch::Tensor> aux_weight,
                                      c10::optional<torch::Tensor> gate_z,
                                      c10::optional<torch::Tensor> norm_weight,
                                      double norm_eps, int64_t activation,
                                      int64_t splits_override) {
  const int rows = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
              x.dim() == 2);
  TORCH_CHECK(w.element_size() == 1 && w.is_contiguous() && w.size(1) == k);
  TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous());
  TORCH_CHECK(n % kTileN == 0 && k % kBlock == 0 && rows >= 1 && rows <= 8);
  const int splits = pick_splits(n, k, int(splits_override));
  TORCH_CHECK((k / kBlock) % splits == 0 && k / kBlock / splits <= kMaxKb,
              "lowm_wgmma: K ", k, " does not split ", splits, " ways");

  if (aux_weight.has_value())
    TORCH_CHECK(aux_weight->scalar_type() == at::kBFloat16 &&
                aux_weight->is_contiguous() && aux_weight->size(1) == k);

  Gate gate;
  if (gate_z.has_value()) {
    TORCH_CHECK(gate_z->scalar_type() == at::kBFloat16 &&
                gate_z->is_contiguous() && gate_z->numel() == x.numel());
    TORCH_CHECK(norm_weight.has_value() &&
                norm_weight->scalar_type() == at::kBFloat16 &&
                norm_weight->numel() == kBlock && norm_weight->is_contiguous());
    TORCH_CHECK(activation == 1 || activation == 2);
    gate.z = reinterpret_cast<const __nv_bfloat16 *>(gate_z->data_ptr());
    gate.weight =
        reinterpret_cast<const __nv_bfloat16 *>(norm_weight->data_ptr());
    gate.eps = float(norm_eps);
    gate.activation = int(activation);
  }

  const c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({rows, n}, x.options());
  std::vector<torch::Tensor> outs = {out};
  torch::Tensor aux_out;
  if (aux_weight.has_value()) {
    aux_out = torch::empty({rows, aux_weight->size(0)}, x.options());
    outs.push_back(aux_out);
  }
  const torch::Tensor *aux_w = aux_weight.has_value() ? &*aux_weight : nullptr;
  torch::Tensor *aux_o = aux_weight.has_value() ? &aux_out : nullptr;
  const int kb_per_cta = k / kBlock / splits;
  const bool gated = gate.z != nullptr;
#define LOWM_WGMMA_LAUNCH(ROWS, KB, GATED)                                     \
  launch<ROWS, KB, GATED>(x, w, scale, out, aux_w, aux_o, gate, splits)
#define LOWM_WGMMA_KB(ROWS, GATED)                                             \
  if (kb_per_cta <= 4)                                                         \
    LOWM_WGMMA_LAUNCH(ROWS, 4, GATED);                                         \
  else if (kb_per_cta <= 8)                                                    \
    LOWM_WGMMA_LAUNCH(ROWS, 8, GATED);                                         \
  else                                                                         \
    LOWM_WGMMA_LAUNCH(ROWS, 16, GATED);
  if (gated) {
    LOWM_WGMMA_KB(8, true)
  } else {
    LOWM_WGMMA_KB(8, false)
  }
#undef LOWM_WGMMA_KB
#undef LOWM_WGMMA_LAUNCH
  return outs;
}

void set_stamps(c10::optional<torch::Tensor> stamps) {
  unsigned long long *ptr =
      stamps.has_value()
          ? reinterpret_cast<unsigned long long *>(stamps->data_ptr())
          : nullptr;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_stamps, &ptr, sizeof(ptr)));
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_stamps", &set_stamps, py::arg("stamps"));
  m.def("lowm_wgmma", &lowm_wgmma, py::arg("x"), py::arg("weight"),
        py::arg("weight_scale"), py::arg("aux_weight") = py::none(),
        py::arg("gate_z") = py::none(), py::arg("norm_weight") = py::none(),
        py::arg("norm_eps") = 0.0, py::arg("activation") = 0,
        py::arg("splits") = 0);
}

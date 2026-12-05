// The receiving half of FlashInfer's one-shot Lamport all-reduce
// (trtllm_allreduce_fusion.cuh:allreduce_fusion_kernel_oneshot_lamport with
// kARResidualRMSNorm, FP32 accumulation) for a producer that already pushed its
// BF16 rows into every rank's Lamport buffer (lowm_moe_se.cu's hop): the same
// workspace, flags and buffer rotation, so FlashInfer's own all-reduces
// interleave with it. A CTA per token, 8 values a thread.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <vector>

namespace {

constexpr int kHidden = 4096;
constexpr int kVec = 8;
constexpr int kThreads = kHidden / kVec;
constexpr uint16_t kNegZero = 0x8000;

__device__ __forceinline__ bool has_neg_zero(const uint4 &v) {
  const uint16_t *h = reinterpret_cast<const uint16_t *>(&v);
  bool any = false;
#pragma unroll
  for (int i = 0; i < kVec; ++i)
    any |= h[i] == kNegZero;
  return any;
}

__device__ __forceinline__ uint4 load_volatile(const uint4 *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <int kRanks>
__global__ void __launch_bounds__(kThreads)
    lowm_hop_reduce(void **workspace, int rank,
                    const __nv_bfloat16 *residual_in,
                    const __nv_bfloat16 *gamma, float eps,
                    __nv_bfloat16 *residual_out, __nv_bfloat16 *norm_out,
                    int tokens) {
  // LamportComm: counter, flag, comm size and clear size in workspace[3N].
  int *control = reinterpret_cast<int *>(workspace[kRanks * 3]);
  const int flag = control[2];
  const int comm_size = control[3];
  const int clear_size = control[4];
  uint8_t *local = reinterpret_cast<uint8_t *>(workspace[2 * kRanks + rank]);
  const uint4 *data =
      reinterpret_cast<const uint4 *>(local + int64_t(flag % 3) * comm_size);
  uint4 *clear =
      reinterpret_cast<uint4 *>(local + int64_t((flag + 2) % 3) * comm_size);
  __syncthreads();
  if (threadIdx.x == 0)
    atomicAdd(&control[0], 1);

  const uint4 neg_zero =
      make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
  for (int i = blockIdx.x * kThreads + threadIdx.x; i < clear_size / kVec;
       i += gridDim.x * kThreads)
    clear[i] = neg_zero;

  const int size = tokens * kHidden;
  const int idx = blockIdx.x * kThreads + threadIdx.x;
  uint4 vals[kRanks];
  bool done = false;
  while (!done) {
    done = true;
#pragma unroll
    for (int r = 0; r < kRanks; ++r) {
      vals[r] = load_volatile(data + (r * size) / kVec + idx);
      done &= !has_neg_zero(vals[r]);
    }
  }

  const uint4 res = *reinterpret_cast<const uint4 *>(residual_in + idx * kVec);
  const uint4 gam =
      *reinterpret_cast<const uint4 *>(gamma + threadIdx.x * kVec);
  __nv_bfloat16 summed[kVec];
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    float acc =
        __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(&vals[0])[i]);
#pragma unroll
    for (int r = 1; r < kRanks; ++r)
      acc += __bfloat162float(
          reinterpret_cast<const __nv_bfloat16 *>(&vals[r])[i]);
    const float reduced = __bfloat162float(__float2bfloat16(acc));
    summed[i] = __float2bfloat16(
        reduced +
        __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(&res)[i]));
    const float v = __bfloat162float(summed[i]);
    squares += v * v;
  }
  *reinterpret_cast<uint4 *>(residual_out + idx * kVec) =
      *reinterpret_cast<const uint4 *>(summed);

  __shared__ float warp_sums[kThreads / 32];
  __shared__ float rstd;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    squares += __shfl_xor_sync(0xffffffffu, squares, offset);
  if ((threadIdx.x & 31) == 0)
    warp_sums[threadIdx.x >> 5] = squares;
  __syncthreads();
  // FlashInfer's order at <= 33 tokens: a cluster of 4 CTAs x 4 warps per
  // token, butterfly over each CTA's warps, then the CTAs summed serially from
  // zero.
  if (threadIdx.x == 0) {
    float total = 0.f;
    for (int b = 0; b < kThreads / 128; ++b) {
      const float *w = warp_sums + b * 4;
      total += (w[0] + w[2]) + (w[1] + w[3]);
    }
    rstd = rsqrtf(total / kHidden + eps);
  }
  __syncthreads();
  __nv_bfloat16 normed[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i)
    normed[i] = __float2bfloat16(
        __bfloat162float(summed[i]) * rstd *
        __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(&gam)[i]));
  *reinterpret_cast<uint4 *>(norm_out + idx * kVec) =
      *reinterpret_cast<const uint4 *>(normed);

  // LamportComm::update: rotate the buffers once every CTA has arrived.
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    while (*reinterpret_cast<volatile int *>(&control[0]) != gridDim.x) {
    }
    control[2] = (flag + 1) % 3;
    control[4] = size * kRanks;
    control[0] = 0;
  }
}

std::vector<torch::Tensor> lowm_hop_reduce_launch(torch::Tensor workspace,
                                                  int64_t rank, int64_t ranks,
                                                  torch::Tensor residual,
                                                  torch::Tensor gamma,
                                                  double eps) {
  const int tokens = residual.size(0);
  TORCH_CHECK(ranks == 8, "lowm_hop_reduce: TP8 only");
  TORCH_CHECK(residual.scalar_type() == at::kBFloat16 &&
              residual.is_contiguous() && residual.size(1) == kHidden);
  TORCH_CHECK(gamma.scalar_type() == at::kBFloat16 && gamma.is_contiguous() &&
              gamma.numel() == kHidden);
  const c10::cuda::CUDAGuard guard(residual.device());
  auto residual_out = torch::empty_like(residual);
  auto norm_out = torch::empty_like(residual);
  lowm_hop_reduce<8><<<tokens, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<void **>(workspace.data_ptr()), int(rank),
      reinterpret_cast<const __nv_bfloat16 *>(residual.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(gamma.data_ptr()), float(eps),
      reinterpret_cast<__nv_bfloat16 *>(residual_out.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(norm_out.data_ptr()), tokens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {norm_out, residual_out};
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lowm_hop_reduce", &lowm_hop_reduce_launch, py::arg("workspace"),
        py::arg("rank"), py::arg("ranks"), py::arg("residual"),
        py::arg("gamma"), py::arg("eps"));
}

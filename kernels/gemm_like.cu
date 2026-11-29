// Kernels modelled on DeepGEMM bugs reported by TensorLean.
#include "tensorlean.h"
#define BM 64
#define N 256   // DeepGEMM JIT-compiles kernels with SHAPE_N as a constant

// DeepGEMM #514: masked grouped GEMM epilogue writes a group's partial last M block into the
// next group's rows, racing with that group's stores (wrong d when M % BLOCK_M != 0).
#define GROUPED(NAME, MASK, HINTS)                                                       \
extern "C" __global__ void NAME(const float* acc, float* d, int G, int M) {              \
  int nmb = (M + BM - 1) / BM;                                                           \
  int g = blockIdx.x / nmb, mb = blockIdx.x % nmb;                                       \
  tensorlean_assert(g < G && mb < nmb);                                                  \
  int m = mb * BM + threadIdx.x;                                                         \
  MASK                                                                                   \
  long long src = ((long long)g * nmb * BM + m) * N, dst = ((long long)g * M + m) * N;   \
  HINTS                                                                                  \
  _Pragma("unroll 1")                                                                    \
  for (int n = threadIdx.y; n < N; n += 4) d[dst + n] = acc[src + n];                    \
}
GROUPED(grouped_store_buggy, , )
GROUPED(grouped_store_fixed, if (m >= M) return;,
)

// DeepGEMM #524 / #518: float4 path reads up to 12 bytes past the end when n % 4 != 0 and
// faults on 4-byte-aligned (but not 16-byte-aligned) slices.
extern "C" __global__ void scale_vec4_buggy(const float* x, float* y, int n, float a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (4 * i >= n) return;
  float4 v = reinterpret_cast<const float4*>(x)[i];
  v.x *= a; v.y *= a; v.z *= a; v.w *= a;
  reinterpret_cast<float4*>(y)[i] = v;
}

extern "C" __global__ void scale_vec4_fixed(const float* x, float* y, int n, float a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (4 * i >= n) return;
  bool aligned = (((unsigned long long)x | (unsigned long long)y) & 15) == 0;
  if (aligned && 4 * i + 3 < n) {
    float4 v = reinterpret_cast<const float4*>(x)[i];
    v.x *= a; v.y *= a; v.z *= a; v.w *= a;
    reinterpret_cast<float4*>(y)[i] = v;
  } else {
    #pragma unroll 1
    for (int k = 4 * i; k < n && k < 4 * i + 4; ++k) y[k] = x[k] * a;
  }
}

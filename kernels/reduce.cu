// Reductions and shared memory.  Bug analogs:
//   block_sum_nosync   : missing barrier between smem write and read      (TileOPs #1727 BatchNormFwdTrain)
//   tile_stride_buggy  : wrong stride in smem tile indexing -> WW race    (TileOPs #1584 MHCPostKernel)
//   partial_sync_buggy : __syncthreads() under a thread-dependent branch  (barrier divergence / deadlock)
//   linear_nobias      : bias silently dropped                            (DeepGEMM #476 fp8_einsum drops c)

extern "C" __global__ void rowsum(const float* x, float* out, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float acc = 0.f;
  #pragma unroll 1
  for (int c = 0; c < cols; ++c) acc += x[(long long)r * cols + c];
  out[r] = acc;
}

extern "C" __global__ void linear_nobias(const float* x, const float* w, const float* bias, float* out, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float acc = 0.f;
  #pragma unroll 1
  for (int c = 0; c < cols; ++c) acc += x[(long long)r * cols + c] * w[c];
  out[r] = acc;                                   // forgot "+ bias[r]"
}

extern "C" __global__ void linear_bias(const float* x, const float* w, const float* bias, float* out, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float acc = 0.f;
  #pragma unroll 1
  for (int c = 0; c < cols; ++c) acc += x[(long long)r * cols + c] * w[c];
  out[r] = acc + bias[r];
}

#define BLOCK_SUM(NAME, SYNC_AFTER_STORE)                                         \
extern "C" __global__ void NAME(const float* x, float* out, int n) {              \
  __shared__ float s[256];                                                         \
  int i = blockIdx.x * 256 + threadIdx.x;                                          \
  s[threadIdx.x] = i < n ? x[i] : 0.f;                                             \
  SYNC_AFTER_STORE                                                                 \
  _Pragma("unroll 1")                                                              \
  for (int k = 128; k > 0; k >>= 1) {                                              \
    if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];                     \
    __syncthreads();                                                               \
  }                                                                                \
  if (threadIdx.x == 0) out[blockIdx.x] = s[0];                                    \
}
BLOCK_SUM(block_sum_nosync, )
BLOCK_SUM(block_sum, __syncthreads();)

// 32x8 thread block stages a 32x8 tile through shared memory, then writes it transposed.
#define TILE(NAME, STRIDE)                                                         \
extern "C" __global__ void NAME(const float* x, float* y, int n) {                \
  __shared__ float t[8 * 33];                                                      \
  int tx = threadIdx.x, ty = threadIdx.y;                                          \
  long long base = (long long)blockIdx.x * 256;                                    \
  t[ty * STRIDE + tx] = x[base + ty * 32 + tx];                                    \
  __syncthreads();                                                                 \
  int f = ty * 32 + tx, r = f % 8, c = f / 8;                                      \
  y[base + f] = t[r * STRIDE + c];                                                 \
}
TILE(tile_stride_buggy, 16)
TILE(tile_stride_fixed, 33)

extern "C" __global__ void partial_sync_buggy(const float* x, float* out, int n, int valid) {
  __shared__ float s[256];
  int t = threadIdx.x;
  if (t < valid) {                                  // valid may be < blockDim.x
    s[t] = x[blockIdx.x * 256 + t];
    __syncthreads();
    out[blockIdx.x * 256 + t] = s[255 - t < valid ? 255 - t : t];
  }
}

// Kernels modelled on FlashAttention / Liger bugs reported by TensorLean.
#include <math.h>

// numerically-stable row softmax, one thread per row: (max,+) and (+,*) semiring loops
extern "C" __global__ void softmax_rows(const float* x, float* y, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* xr = x + (long long)r * cols;
  float* yr = y + (long long)r * cols;
  float m = -INFINITY;
  #pragma unroll 1
  for (int c = 0; c < cols; ++c) m = fmaxf(m, xr[c]);
  float s = 0.f;
  #pragma unroll 1
  for (int c = 0; c < cols; ++c) s += __expf(xr[c] - m);
  #pragma unroll 1
  for (int c = 0; c < cols; ++c) yr[c] = __expf(xr[c] - m) / s;
}

// FA3 #3243: standalone flash_attn_combine returns without writing `out` when num_splits == 1
extern "C" __global__ void combine_buggy(const float* partial, float* out, int num_splits, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  if (num_splits <= 1) return;                       // "nothing to combine"
  float acc = 0.f;
  #pragma unroll 1
  for (int s = 0; s < num_splits; ++s) acc += partial[(long long)s * n + i];
  out[i] = acc;
}

extern "C" __global__ void combine_fixed(const float* partial, float* out, int num_splits, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  float acc = 0.f;
  #pragma unroll 1
  for (int s = 0; s < num_splits; ++s) acc += partial[(long long)s * n + i];
  out[i] = acc;
}

// FA3 #3192: int overflow in ceil_div(seqlen * num_heads, kBlockM) leaves `out` unwritten
extern "C" __global__ void rows_ceildiv_buggy(const float* x, float* out, int seqlen, int num_heads) {
  int total = seqlen * num_heads;
  int num_blocks = (total + 127) / 128;
  if ((int)blockIdx.x >= num_blocks) return;
  int i = blockIdx.x * 128 + threadIdx.x;
  if (i < total) out[i] = x[i];
}

extern "C" __global__ void rows_ceildiv_fixed(const float* x, float* out, int seqlen, int num_heads) {
  long long total = (long long)seqlen * num_heads;
  long long num_blocks = (total + 127) / 128;
  if ((long long)blockIdx.x >= num_blocks) return;
  long long i = (long long)blockIdx.x * 128 + threadIdx.x;
  if (i < total) out[i] = x[i];
}

// FA3 #3184: prepare_varlen_num_blocks divides by zero when no batch has a key
extern "C" __global__ void varlen_blocks_buggy(const int* seqlen_k, int* num_n_blocks, int batch, int total_blocks, int nnz) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch) return;
  int per = total_blocks / nnz;
  num_n_blocks[b] = min(seqlen_k[b], per);
}

extern "C" __global__ void varlen_blocks_fixed(const int* seqlen_k, int* num_n_blocks, int batch, int total_blocks, int nnz) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch) return;
  if (nnz == 0) { num_n_blocks[b] = 0; return; }
  num_n_blocks[b] = min(seqlen_k[b], total_blocks / nnz);
}

// Liger #1573: `for (int i = tid; i < n_cols; i += BLOCK)` wraps its int32 counter near 2^31
extern "C" __global__ void row_max_buggy(const float* x, float* part, int rows, int n_cols) {
  long long row = blockIdx.x;
  float m = -INFINITY;
  #pragma unroll 1
  for (int i = threadIdx.x; i < n_cols; i += 256) m = fmaxf(m, x[row * n_cols + i]);
  part[row * 256 + threadIdx.x] = m;
}

extern "C" __global__ void row_max_fixed(const float* x, float* part, int rows, int n_cols) {
  long long row = blockIdx.x;
  float m = -INFINITY;
  #pragma unroll 1
  for (long long i = threadIdx.x; i < n_cols; i += 256) m = fmaxf(m, x[row * n_cols + i]);
  part[row * 256 + threadIdx.x] = m;
}

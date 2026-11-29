// Element-wise kernels.  Bug analogs:
//   row_scale_buggy  : int32 `row * stride` overflows   (Liger #1659/#1570, FA2 #3162/#3096)
//   tail_store_buggy : missing bounds check on the last block (FA2 #3190 combine stores lse past its end)
extern "C" __global__ void vec_add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

extern "C" __global__ void row_scale_buggy(const float* x, float* y, int rows, int cols, int stride, float alpha) {
  int row = blockIdx.x;
  #pragma unroll 1
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    y[row * stride + c] = alpha * x[row * stride + c];          // int * int: wraps past 2^31
}

extern "C" __global__ void row_scale_fixed(const float* x, float* y, int rows, int cols, int stride, float alpha) {
  long long row = blockIdx.x;
  #pragma unroll 1
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    y[row * stride + c] = alpha * x[row * stride + c];
}

extern "C" __global__ void tail_store_buggy(const float* lse_partial, float* lse, int total) {
  int i = blockIdx.x * 256 + threadIdx.x;
  lse[i] = lse_partial[i] * 0.5f;                               // no `if (i < total)`
}

extern "C" __global__ void tail_store_fixed(const float* lse_partial, float* lse, int total) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < total) lse[i] = lse_partial[i] * 0.5f;
}

import numpy as np

from tensorlean.spec import Spec, Sum, Tensor, ceil_div


def _transpose_idx():
    f = np.arange(256)
    return (f % 8) * 32 + f // 8      # y[f] = tile[r = f % 8][c = f / 8], tile[ty][tx] = x[ty*32 + tx]


def _rowsum():
    return Spec(
        kernel="rowsum", source="reduce.cu", description="out[r] = sum_c x[r, c]",
        params=[("x", "ptr"), ("out", "ptr"), ("rows", "i32"), ("cols", "i32")],
        tensors=lambda P: [Tensor("X", "x", (P.rows, P.cols), lambda r, c: r * P.cols + c, bound=1.0),
                           Tensor("Out", "out", (P.rows,), lambda r: r, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.rows, 128), 1, 1), block=(128, 1, 1)),
        requires=lambda P: [P.rows >= 1, P.cols >= 1, P.cols <= 4096, P.rows <= 2 ** 20],
        math={"Out": lambda P, X, r: Sum(P.cols, lambda c: X.X[r, c])},
        tol={"Out": ("abs", 1.0)},
    )


def _linear(kernel, expect):
    return Spec(
        kernel=kernel, source="reduce.cu", description="out = x @ w + bias",
        params=[("x", "ptr"), ("w", "ptr"), ("bias", "ptr"), ("out", "ptr"), ("rows", "i32"), ("cols", "i32")],
        tensors=lambda P: [Tensor("X", "x", (P.rows, P.cols), lambda r, c: r * P.cols + c, bound=1.0),
                           Tensor("W", "w", (P.cols,), lambda c: c, bound=1.0),
                           Tensor("Bias", "bias", (P.rows,), lambda r: r, bound=1.0),
                           Tensor("Out", "out", (P.rows,), lambda r: r, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.rows, 128), 1, 1), block=(128, 1, 1)),
        requires=lambda P: [P.rows >= 1, P.cols >= 1, P.cols <= 8192, P.rows <= 2 ** 20],
        math={"Out": lambda P, X, r: Sum(P.cols, lambda c: X.X[r, c] * X.W[c]) + X.Bias[r]},
        tol={"Out": ("abs", 5.0)},
        expect=expect,
        reference=lambda p, a: {"Out": a["X"].reshape(p["rows"], p["cols"]) @ a["W"] + a["Bias"]},
    )


def _block_sum(kernel, expect):
    return Spec(
        kernel=kernel, source="reduce.cu", description="out[b] = sum of x[256b : 256b+256] (smem tree)",
        params=[("x", "ptr"), ("out", "ptr"), ("n", "i32")],
        tensors=lambda P: [Tensor("X", "x", (P.n,), lambda i: i),
                           Tensor("Out", "out", (ceil_div(P.n, 256),), lambda b: b, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.n, 256), 1, 1), block=(256, 1, 1)),
        requires=lambda P: [P.n >= 1, P.n <= 2 ** 30],
        expect=expect,
        reference=lambda p, a: {"Out": np.add.reduceat(a["X"], np.arange(0, p["n"], 256))},
    )


def _tile(kernel, expect):
    return Spec(
        kernel=kernel, source="reduce.cu", description="per-256 block: y = transpose-through-smem(x)",
        params=[("x", "ptr"), ("y", "ptr"), ("n", "i32")],
        tensors=lambda P: [Tensor("X", "x", (P.n * 256,), lambda i: i),
                           Tensor("Y", "y", (P.n * 256,), lambda i: i, role="output")],
        launch=lambda P: dict(grid=(P.n, 1, 1), block=(32, 8, 1)),
        requires=lambda P: [P.n >= 1, P.n <= 2 ** 20],
        expect=expect,
        reference=lambda p, a: {"Y": a["X"].reshape(-1, 8, 32).reshape(-1, 256)[:, _transpose_idx()].ravel()},
    )


SPECS = [
    _rowsum(),
    _linear("linear_nobias", ["functional"]),
    _linear("linear_bias", []),
    _block_sum("block_sum_nosync", ["race"]),
    _block_sum("block_sum", []),
    _tile("tile_stride_buggy", ["race"]),
    _tile("tile_stride_fixed", []),
    Spec(kernel="partial_sync_buggy", source="reduce.cu", description="barrier under `if (t < valid)`",
         params=[("x", "ptr"), ("out", "ptr"), ("n", "i32"), ("valid", "i32")],
         tensors=lambda P: [Tensor("X", "x", (P.n * 256,), lambda i: i),
                            Tensor("Out", "out", (P.n * 256,), lambda i: i, role="output")],
         launch=lambda P: dict(grid=(P.n, 1, 1), block=(256, 1, 1)),
         requires=lambda P: [P.n >= 1, P.n <= 2 ** 20, P.valid >= 1, P.valid <= 256],
         expect=["coverage", "divergence"]),
]

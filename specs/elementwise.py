import numpy as np

from tensorlean.spec import Spec, Tensor, ceil_div

vec_add = Spec(
    kernel="vec_add", source="elementwise.cu", description="c = a + b",
    params=[("a", "ptr"), ("b", "ptr"), ("c", "ptr"), ("n", "i32")],
    tensors=lambda P: [Tensor("A", "a", (P.n,), lambda i: i),
                       Tensor("B", "b", (P.n,), lambda i: i),
                       Tensor("C", "c", (P.n,), lambda i: i, role="output")],
    launch=lambda P: dict(grid=(ceil_div(P.n, 256), 1, 1), block=(256, 1, 1)),
    requires=lambda P: [P.n >= 1],
    math={"C": lambda P, X, i: X.A[i] + X.B[i]},
    tol={"C": ("abs", 2e-3)},
)


def row_scale(kernel, expect):
    return Spec(
        kernel=kernel, source="elementwise.cu", description="y[r, :] = alpha * x[r, :]  (strided rows)",
        params=[("x", "ptr"), ("y", "ptr"), ("rows", "i32"), ("cols", "i32"), ("stride", "i32"), ("alpha", "f32")],
        tensors=lambda P: [
            Tensor("X", "x", (P.rows, P.cols), lambda r, c: r * P.stride + c, extent=P.rows * P.stride),
            Tensor("Y", "y", (P.rows, P.cols), lambda r, c: r * P.stride + c, extent=P.rows * P.stride, role="output")],
        launch=lambda P: dict(grid=(P.rows, 1, 1), block=(128, 1, 1)),
        # realistic shapes: up to 2^34 elements per tensor (64 GiB), ints fit in int32
        requires=lambda P: [P.rows >= 1, P.cols >= 1, P.cols <= P.stride, P.stride <= 2 ** 24,
                            P.rows <= 2 ** 20, P.rows * P.stride <= 2 ** 34],
        math={"Y": lambda P, X, r, c: P.alpha * X.X[r, c]},
        tol={"Y": ("rel", 1e-6)},
        expect=expect,
    )


def tail_store(kernel, expect):
    return Spec(
        kernel=kernel, source="elementwise.cu", description="lse = 0.5 * lse_partial",
        params=[("lse_partial", "ptr"), ("lse", "ptr"), ("total", "i32")],
        tensors=lambda P: [Tensor("LP", "lse_partial", (P.total,), lambda i: i),
                           Tensor("LSE", "lse", (P.total,), lambda i: i, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.total, 256), 1, 1), block=(256, 1, 1)),
        requires=lambda P: [P.total >= 1],
        math={"LSE": lambda P, X, i: 0.5 * X.LP[i]},
        expect=expect,
        reference=lambda p, a: {"LSE": np.float32(0.5) * a["LP"]},
    )


SPECS = [vec_add,
         row_scale("row_scale_buggy", ["coverage", "oob", "overflow", "race"]),
         row_scale("row_scale_fixed", []),
         tail_store("tail_store_buggy", ["oob"]),
         tail_store("tail_store_fixed", [])]

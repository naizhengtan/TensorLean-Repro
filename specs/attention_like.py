import numpy as np

from tensorlean.spec import Max, Spec, Sum, Tensor, ceil_div, exp


def softmax():
    def row_max(P, X, r):
        return Max(P.cols, lambda j: X.X[r, j])
    return Spec(
        kernel="softmax_rows", source="attention_like.cu", description="y = softmax(x, dim=-1)",
        params=[("x", "ptr"), ("y", "ptr"), ("rows", "i32"), ("cols", "i32")],
        tensors=lambda P: [Tensor("X", "x", (P.rows, P.cols), lambda r, c: r * P.cols + c, bound=30.0),
                           Tensor("Y", "y", (P.rows, P.cols), lambda r, c: r * P.cols + c, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.rows, 128), 1, 1), block=(128, 1, 1)),
        requires=lambda P: [P.rows >= 1, P.cols >= 1, P.cols <= 4096, P.rows <= 2 ** 20],
        math={"Y": lambda P, X, r, c: exp(X.X[r, c] - row_max(P, X, r)) /
              Sum(P.cols, lambda j: exp(X.X[r, j] - row_max(P, X, r)))},
        tol={"Y": ("rel", 1e-3)},
    )


def combine(kernel, expect):
    return Spec(
        kernel=kernel, source="attention_like.cu", description="out[i] = sum_s partial[s, i]",
        params=[("partial", "ptr"), ("out", "ptr"), ("num_splits", "i32"), ("n", "i32")],
        tensors=lambda P: [Tensor("Part", "partial", (P.num_splits, P.n), lambda s, i: s * P.n + i, bound=1.0),
                           Tensor("Out", "out", (P.n,), lambda i: i, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.n, 256), 1, 1), block=(256, 1, 1)),
        requires=lambda P: [P.n >= 1, P.n <= 2 ** 26, P.num_splits >= 1, P.num_splits <= 128],
        math={"Out": lambda P, X, i: Sum(P.num_splits, lambda s: X.Part[s, i])},
        tol={"Out": ("abs", 1e-3)},
        expect=expect,
        reference=lambda p, a: {"Out": a["Part"].reshape(p["num_splits"], p["n"]).sum(0)},
    )


def ceildiv(kernel, expect):
    return Spec(
        kernel=kernel, source="attention_like.cu", description="out = x over seqlen*num_heads rows",
        params=[("x", "ptr"), ("out", "ptr"), ("seqlen", "i32"), ("num_heads", "i32")],
        tensors=lambda P: [Tensor("X", "x", (P.seqlen * P.num_heads,), lambda i: i),
                           Tensor("Out", "out", (P.seqlen * P.num_heads,), lambda i: i, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.seqlen * P.num_heads, 128), 1, 1), block=(128, 1, 1)),
        # every shape whose element count fits an int32 index is accepted by the host code
        requires=lambda P: [P.seqlen >= 1, P.num_heads >= 1, P.num_heads <= 256,
                            P.seqlen * P.num_heads <= 2 ** 31 - 1],
        math={"Out": lambda P, X, i: X.X[i]},
        expect=expect,
        reference=lambda p, a: {"Out": a["X"]},
    )


def varlen(kernel, expect):
    return Spec(
        kernel=kernel, source="attention_like.cu", description="num_n_blocks[b] = min(seqlen_k[b], total/nnz)",
        params=[("seqlen_k", "ptr"), ("num_n_blocks", "ptr"), ("batch", "i32"), ("total_blocks", "i32"), ("nnz", "i32")],
        tensors=lambda P: [Tensor("SeqK", "seqlen_k", (P.batch,), lambda b: b, dtype="i32"),
                           Tensor("NB", "num_n_blocks", (P.batch,), lambda b: b, dtype="i32", role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.batch, 128), 1, 1), block=(128, 1, 1)),
        requires=lambda P: [P.batch >= 1, P.batch <= 65536, P.nnz >= 0, P.nnz <= P.batch,
                            P.total_blocks >= 0],
        expect=expect,
    )


def row_max(kernel, expect):
    return Spec(
        kernel=kernel, source="attention_like.cu", description="part[r, t] = max_{i = t mod 256} x[r, i]",
        params=[("x", "ptr"), ("part", "ptr"), ("rows", "i32"), ("n_cols", "i32")],
        tensors=lambda P: [Tensor("X", "x", (P.rows, P.n_cols), lambda r, c: r * P.n_cols + c),
                           Tensor("Part", "part", (P.rows, 256), lambda r, t: r * 256 + t, role="output")],
        launch=lambda P: dict(grid=(P.rows, 1, 1), block=(256, 1, 1)),
        requires=lambda P: [P.rows >= 1, P.rows <= 8, P.n_cols >= 1],   # any int32 column count
        expect=expect,
    )


SPECS = [softmax(),
         combine("combine_buggy", ["coverage"]), combine("combine_fixed", []),
         ceildiv("rows_ceildiv_buggy", ["coverage", "overflow"]), ceildiv("rows_ceildiv_fixed", []),
         varlen("varlen_blocks_buggy", ["divzero", "overflow"]), varlen("varlen_blocks_fixed", []),
         row_max("row_max_buggy", ["overflow"]), row_max("row_max_fixed", [])]

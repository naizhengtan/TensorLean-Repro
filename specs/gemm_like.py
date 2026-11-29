import numpy as np

from tensorlean.spec import Spec, Tensor, ceil_div

N = 256   # SHAPE_N, a compile-time constant in DeepGEMM's JIT kernels


def grouped(kernel, expect):
    def nmb(P):
        return ceil_div(P.M, 64)
    return Spec(
        kernel=kernel, source="gemm_like.cu", description="d[g, m, :] = acc[g, m, :] (packed groups)",
        params=[("acc", "ptr"), ("d", "ptr"), ("G", "i32"), ("M", "i32")],
        tensors=lambda P: [
            Tensor("Acc", "acc", (P.G, nmb(P) * 64, N), lambda g, m, n: (g * nmb(P) * 64 + m) * N + n),
            Tensor("D", "d", (P.G, P.M, N), lambda g, m, n: (g * P.M + m) * N + n, role="output")],
        launch=lambda P: dict(grid=(P.G * ceil_div(P.M, 64), 1, 1), block=(64, 4, 1)),
        requires=lambda P: [P.G >= 1, P.G <= 64, P.M >= 1, P.M <= 4096],
        math={"D": lambda P, X, g, m, n: X.Acc[g, m, n]},
        expect=expect,
        # CTA -> (group, M-block) goes through div/mod: no affine inverse layout to synthesise
        expect_unknown=["coverage"],
        reference=lambda p, a: {"D": a["Acc"].reshape(p["G"], -1, N)[:, : p["M"], :].ravel()},
    )


def vec4(kernel, expect):
    return Spec(
        kernel=kernel, source="gemm_like.cu", description="y = a * x (float4 vectorised)",
        params=[("x", "ptr"), ("y", "ptr"), ("n", "i32"), ("a", "f32")],
        # x / y may be slices of larger tensors: only element (4-byte) alignment is guaranteed
        tensors=lambda P: [Tensor("X", "x", (P.n,), lambda i: i, align=4),
                           Tensor("Y", "y", (P.n,), lambda i: i, align=4, role="output")],
        launch=lambda P: dict(grid=(ceil_div(P.n, 512), 1, 1), block=(128, 1, 1)),
        requires=lambda P: [P.n >= 1, P.n <= 2 ** 28],
        math={"Y": lambda P, X, i: P.a * X.X[i]},
        expect=expect,
        reference=lambda p, a: {"Y": np.float32(1.5) * a["X"]},
    )


SPECS = [grouped("grouped_store_buggy", ["functional", "oob", "race"]), grouped("grouped_store_fixed", []),
         vec4("scale_vec4_buggy", ["align", "oob"]), vec4("scale_vec4_fixed", [])]

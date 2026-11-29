# TensorLean (reproduction)

A from-scratch reproduction of the core techniques behind
[TensorLean](https://tensorlean.ai/) (Qiang, Yang, Rong, Gu, Li; Nov 2026): **verify
production-style GPU kernels at the PTX level against a tensor-level specification**, for
*all* shapes accepted by the precondition, *all* threads and *every* interleaving.
TensorLean's code and paper had not been released when this was written, so everything
here was rebuilt from the blog's description and its published bug list
([TensorLean/TensorLean](https://github.com/TensorLean/TensorLean)).

The pipeline is the one in the blog, with z3 standing in for Lean + z3/cvc5:

```
CUDA source ──nvcc──▶ PTX ──parse──▶ symbolic execution of ONE symbolic thread
   (unmodified)                         │  (tid, ctaid, every shape param symbolic)
                                        │  loops summarised by semiring closed forms
tensor spec (5 parts) ──lower──▶        ▼
   math / layout / tol / requires   event trace (loads, stores, barriers, int ops)
                                        │
                     happens-before (barrier intervals, 2 symbolic threads)
                                        ▼
            SMT verification conditions  ──▶  PROVED  /  BUG + concrete witness
                                                         │
                                         GPU replay on the real device (RTX 4090)
```

## What is reproduced

| TensorLean technique (blog) | Here |
|---|---|
| Verify **compiled PTX**, not source | `tensorlean/ptx.py` parses `nvcc -ptx -O3` output; source is unmodified CUDA |
| Tensor-level spec: `spec_math`, `spec_layout`, `spec_tol`, `requires` (`spec_mut` not modelled) | `tensorlean/spec.py`; specs in `specs/*.py` |
| Spec over **reals** and **ideal integers**; layout lowering to PTX memory | spec ints are 128-bit ideal integers that never wrap; reals are exact; `X.T[i, j]` lowers to a read at `ptr + esize*layout(i, j)` |
| **Concurrency reduced to sequential execution**: happens-before from PTX barriers, symbolic over every CTA/thread/iteration | one symbolic thread is executed; events carry *barrier intervals*; race and divergence checks instantiate two symbolic threads (`checks.py`) |
| **Loop invariants over semirings** f(k+1)=a⊗f(k)⊕b, proved by induction, one SMT query | `symexec.summarize`: affine ints (+,×), float sums (+,×), maxima (max,+) → closed forms `Sum_{j<k}` / `Max_{j<k}`; concrete-trip loops are unrolled |
| **Algebraic error = 0** (kernel_Real vs spec) + **round-off bound** \|kernel_Float − kernel_Real\| ≤ ε | `check_functional` (fold-congruence lemma + structural congruence) and `roundoff.py` (linear-time propagation over the computation tree; recursive-summation closed forms) |
| **Assertions as proof hints** (`tensorlean_assert`, cut rule) | `kernels/tensorlean.h`: compiles to a PTX marker under `-DTENSORLEAN`; proved once, then assumed |
| Bug classes: OOB, races, uninitialized memory, deadlock, UB (div-by-0), numerical/overflow, incorrect algorithm | `launch`, `overflow`, `divzero`, `align`, `oob`, `race`, `divergence`, `coverage`, `functional`, `tolerance` checks |

Two ideas I had to add to make this tractable without Lean:

* **Dual integer semantics.** Every integer carries its machine bit-vector *and* its ideal
  value. Since machine ≡ ideal (mod 2ʷ) for ring ops, "no wraparound" reduces to *range*
  obligations at interpretation points (sign-extension, signed compare/divide, addresses).
  These are discharged over **mathematical integers** (`intlift.py`), along ideal paths;
  the first wrap is always found because all earlier operations agreed with the ideal.
  Once `overflow` is proved, every other check runs over ideal integers (nonlinear
  shape arithmetic like `row*stride < rows*stride` goes from timeout to milliseconds).
* **Coverage via synthesised inverse layouts.** "Every output element is written" is
  ∃idx ∀thread ¬writes. z3's MBQI does not terminate on it, so the tool synthesises an
  inverse `idx → (thread, iteration)` by mixed-radix decomposition of the store's affine
  address, proves it quantifier-free, and confirms any counterexample concretely. Loop
  trip counts are treated as Skolem functions defined by the loop exit.

## Bug analogs and results

Each `*_buggy` kernel is a small CUDA analog of a bug in the TensorLean list. Each has a
fixed twin that must verify. `python -m tensorlean` runs the whole suite and checks the
expected verdicts.

| Kernel (analog of) | Bug class | Verdict | Fixed twin |
|---|---|---|---|
| `row_scale_buggy` — Liger #1659/#1570, FA2 #3162/#3096: `int` row offset `row*stride` | numerical / memory access | **BUG** overflow (`mul.lo.s32` reaches 17179852800), oob, inter-CTA race, uninitialized output | `row_scale_fixed` **VERIFIED** (functional + rel. round-off 5.96e-8) |
| `tail_store_buggy` — FA2 #3190: combine stores `softmax_lse` past its end | memory access | **BUG** oob (load + store) | **VERIFIED** |
| `combine_buggy` — FA3 #3243: `flash_attn_combine` returns without writing when `num_splits == 1` | uninitialized memory | **BUG** coverage (witness `num_splits=1`) | **VERIFIED** (Σ over splits, round-off ≤ 1e-3) |
| `rows_ceildiv_buggy` — FA3 #3192: `int` overflow in `ceil_div(seqlen*num_heads, kBlockM)` | UB / uninitialized | **BUG** overflow (`seqlen=2147483521`), coverage | **VERIFIED** |
| `varlen_blocks_buggy` — FA3 #3184: divide by zero when no batch has a key | undefined behaviour | **BUG** divzero (`nnz=0`) | **VERIFIED** |
| `row_max_buggy` — Liger #1573: `for (int i = tid; i < n_cols; i += BLOCK)` wraps near 2³¹ | numerical / memory access | **BUG** overflow at `setp.lt.s32` (`n_cols=2147483393`) | **VERIFIED** |
| `grouped_store_buggy` — DeepGEMM #514: masked grouped GEMM writes a partial M block into the next group | memory access / data race | **BUG** inter-CTA write-write race (G=8, M=66), oob, wrong `d` | **PARTIAL**: oob, race, functional proved; coverage beyond the tool (div/mod CTA mapping) |
| `scale_vec4_buggy` — DeepGEMM #524 / #518: float4 path reads past the end; faults on 4-byte-aligned slices | memory access | **BUG** align (16 B access at 4-aligned ptr), oob | **VERIFIED** |
| `linear_nobias` — DeepGEMM #476: `fp8_einsum` silently drops `c` | incorrect algorithm | **BUG** functional (sum proved equal, bias missing) | `linear_bias` **VERIFIED** |
| `block_sum_nosync` — TileOPs #1727: missing barrier between smem write and read | data race | **BUG** intra-CTA read-write race | `block_sum` **VERIFIED** (682 access pairs ordered) |
| `tile_stride_buggy` — TileOPs #1584: wrong stride in shared-tile indexing | data race | **BUG** write-write smem race | **VERIFIED** |
| `partial_sync_buggy` — `__syncthreads()` under `if (t < valid)` | deadlock / UB | **BUG** barrier divergence, coverage | n/a |
| `softmax_rows` — numerically stable softmax | (positive control) | **VERIFIED**: `Y == exp(X − max)/Σexp(X − max)` over the reals with nested (max,+) and (+,×) folds; relative round-off ≤ 2.66e-4 vs. spec_tol 1e-3 | |
| `vec_add`, `rowsum` | (positive controls) | **VERIFIED** incl. round-off bounds | |

26/26 kernels match their expected verdict (`results/suite.txt`). Every BUG comes with a
concrete witness (shapes, thread/CTA ids, iteration, address). Per-kernel time ranges from
0.2 s to about 12 min (softmax). Most time goes to nonlinear queries that time out once and
then succeed on a retry with another seed.

## GPU replay

`python -m tensorlean.replay specs/*.py` re-solves each bug's query while minimising the
total tensor footprint, launches the unmodified kernel on the GPU (CUDA driver API via
ctypes, PTX JIT), optionally under `compute-sanitizer`, and records what the hardware
actually does: faults, sanitizer reports, outputs left unwritten (sentinel-filled), or
mismatches against a NumPy oracle.

| Bug | Minimised witness | What the RTX 4090 did |
|---|---|---|
| `tail_store_buggy` (oob) | `total=1` | `CUDA_ERROR_LAUNCH_FAILED`; compute-sanitizer: 193 × *Invalid `__global__` read of size 4* |
| `row_max_buggy` (overflow, Liger #1573) | `n_cols=2147483393` | **`CUDA_ERROR_ILLEGAL_ADDRESS`**, the symptom in the upstream issue |
| `rows_ceildiv_buggy` (overflow, FA3 #3192) | `seqlen=2147483521, num_heads=1` | no error, but **all 2147483521 outputs left unwritten** |
| `combine_buggy` (coverage, FA3 #3243) | `num_splits=1, n=1` | output never written |
| `varlen_blocks_buggy` (divzero, FA3 #3184) | `nnz=0` | no fault; garbage result `-1` |
| `grouped_store_buggy` (DeepGEMM #514) | `G=1, M=1` / `G=2, M=1` | memcheck: 249 × *Invalid `__global__` write*; with 2 groups, 5 elements of `d` are wrong |
| `scale_vec4_buggy` (DeepGEMM #524/#518) | `n=1` (pointer offset by 4 B for align) | launch failure; *Invalid `__global__` read of size 16* |
| `linear_nobias` (DeepGEMM #476) | `rows=1, cols=1` | output differs from the NumPy reference |
| `block_sum_nosync` (TileOPs #1727) | `n=1` | racecheck: *Race reported between Write access … reduce.cu:47* |
| `tile_stride_buggy` (TileOPs #1584) | `n=1` | racecheck: race reported; 112/256 outputs wrong |
| `partial_sync_buggy` | `valid=1` | 255 outputs never written |
| `row_scale_buggy` | needs ≥ 2·2³¹ floats | skipped: the minimised witness (≥ 32 GiB) doesn't fit on the device |

Raw data: `results/replay*.json`, `results/replay*.txt`.

## Layout

```
kernels/        CUDA sources (bug analogs + fixed versions), tensorlean.h (assert hint)
specs/          tensor-level specifications, one Spec per kernel, with expected verdicts
tensorlean/
  ptx.py        PTX parser
  symexec.py    symbolic executor, barrier intervals, semiring loop summarisation
  terms.py      z3 vocabulary: dual-semantics values, memory, folds (aggregates)
  intlift.py    ideal bit-vectors -> mathematical integers
  checks.py     verification conditions, inverse-layout coverage, functional proofs
  roundoff.py   floating-point error bounds
  gpu.py        ctypes CUDA driver binding
  replay.py     counterexample minimisation + GPU replay
results/        suite and replay outputs
```

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install z3-solver numpy
.venv/bin/python -m tensorlean                 # whole suite
.venv/bin/python -m tensorlean specs/attention_like.py -k softmax
.venv/bin/python -m tensorlean.replay specs/gemm_like.py -k buggy
```

Needs `nvcc` (tested with 12.9, `-arch=sm_89`). Replay needs a GPU; set `TL_SANITIZER` to
a recent `compute-sanitizer`.

## Limitations (honest differences from TensorLean)

* **No Lean.** Proof obligations go straight to z3. The trusted base is therefore larger:
  my PTX semantics, the loop-summarisation soundness argument and the fold-congruence
  lemma are argued in comments, not machine-checked.
* **PTX subset.** Enough for what nvcc emits for these kernels: integer/float ALU,
  global/shared ld/st (incl. `.v2/.v4`), `bar.sync 0`, predicates, branches, loops.
  No tensor cores (mma/wgmma/tcgen05), TMA, mbarriers, async copies, atomics or warp
  shuffles, so the FA-3/FA-4/DeepGEMM-scale kernels themselves are out of reach. The
  bugs are reproduced on faithful small analogs instead.
* **`spec_mut` (in-place state such as KV caches) is not modelled.** Tensors are
  read-only inputs or write-only outputs.
* **Loops** must have a single header/latch. Carried values that are not affine/semiring
  are havocked (sound, may cause false alarms). Online-softmax style rescaling
  (a ≠ 1 in f(k+1)=a·f(k)+b) is not supported. Barriers inside summarised loops need a
  path-independent count. Shared-memory *values* are havocked (no last-writer resolution),
  so smem kernels get safety checks (race, bounds, divergence, coverage) but no functional
  proof.
* **Incompleteness.** Like TensorLean, the tool is sound but can fail on correct
  kernels: SMT timeouts on nonlinear index arithmetic, conservative round-off bounds.
  These show up as `UNKNOWN`, never as `VERIFIED`.
* NaN/Inf special-value reasoning (e.g. Liger #1660, FA2 #3191) is not implemented: reals
  have no NaN.
# TensorLean-Rep

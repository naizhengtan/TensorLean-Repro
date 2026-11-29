// tensorlean_assert(c): a proof hint (TensorLean's assertion / cut rule).  Under verification
// (-DTENSORLEAN) it becomes a marker instruction in the PTX: the verifier proves `c` once from
// the precondition and PTX semantics, then assumes it on the rest of the path.  For real
// builds it compiles to nothing.
#pragma once
#ifdef TENSORLEAN
#define tensorlean_assert(c) asm volatile("tl.assert.b32 %0;" ::"r"((int)(c)))
#else
#define tensorlean_assert(c) ((void)0)
#endif

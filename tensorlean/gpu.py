"""Tiny CUDA driver-API binding (ctypes) to launch PTX kernels on the real GPU."""
from __future__ import annotations

import ctypes

_cuda = None


class CudaError(Exception):
    def __init__(self, code, what):
        name = ctypes.c_char_p()
        _cuda.cuGetErrorName(code, ctypes.byref(name))
        self.code, self.name = code, (name.value or b"?").decode()
        super().__init__(f"{what}: {self.name} ({code})")


def _chk(r, what):
    if r != 0:
        raise CudaError(r, what)


class GPU:
    def __init__(self):
        global _cuda
        _cuda = _cuda or ctypes.CDLL("libcuda.so.1")
        _chk(_cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        _chk(_cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        _chk(_cuda.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev), "ctx")
        _chk(_cuda.cuCtxSetCurrent(self.ctx), "ctx")
        self.allocs = []

    def module(self, ptx: str):
        mod = ctypes.c_void_p()
        _chk(_cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(ptx.encode() + b"\0")), "load PTX")
        return mod

    def function(self, mod, name):
        f = ctypes.c_void_p()
        _chk(_cuda.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()), "get function")
        return f

    def alloc(self, nbytes):
        p = ctypes.c_uint64()
        _chk(_cuda.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(max(nbytes, 4))), f"cuMemAlloc({nbytes})")
        self.allocs.append(p.value)
        return p.value

    def h2d(self, dptr, buf: bytes):
        _chk(_cuda.cuMemcpyHtoD_v2(ctypes.c_uint64(dptr), ctypes.c_char_p(buf), ctypes.c_size_t(len(buf))), "HtoD")

    def d2h(self, dptr, nbytes) -> bytes:
        out = ctypes.create_string_buffer(nbytes)
        _chk(_cuda.cuMemcpyDtoH_v2(out, ctypes.c_uint64(dptr), ctypes.c_size_t(nbytes)), "DtoH")
        return out.raw

    def fill32(self, dptr, word, n):
        _chk(_cuda.cuMemsetD32_v2(ctypes.c_uint64(dptr), ctypes.c_uint(word), ctypes.c_size_t(n)), "memset")

    def launch(self, f, grid, block, args):
        """args: list of ctypes scalars (c_uint64 for pointers, c_int32, c_float)."""
        arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        _chk(_cuda.cuLaunchKernel(f, *[ctypes.c_uint(g) for g in grid], *[ctypes.c_uint(b) for b in block],
                                  ctypes.c_uint(0), None, arr, None), "launch")
        _chk(_cuda.cuCtxSynchronize(), "kernel execution")

"""Small CUDA driver + NVRTC binding. Only Python stdlib, NumPy and NVIDIA libraries."""
from __future__ import annotations

import ctypes as C
import hashlib
import os
from pathlib import Path
import sys

import atexit
from functools import lru_cache


I = C.c_int
U = C.c_uint
P = C.c_void_p
S = C.c_size_t
DEV = C.c_uint64
REF = C.byref


def _nvrtc():
    paths = [os.getenv("NVRTC_LIBRARY"), "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"]
    for base in sys.path:
        lib = Path(base) / "nvidia"
        for suffix in ("cu13/lib/libnvrtc.so.*", "cuda_nvrtc/lib/libnvrtc.so.*"):
            paths.extend(sorted(lib.glob(suffix), reverse=True))
    for path in filter(None, paths):
        try:
            return C.CDLL(str(path))
        except OSError:
            pass
    raise RuntimeError("Cannot load NVRTC. Set NVRTC_LIBRARY to libnvrtc.so.13 or libnvrtc.so.12.")


def _check(err):
    if err:
        raise RuntimeError(f"NVRTC error {err}")


def compile_module(source: str, sm: int, options=()):
    args = [f"--gpu-architecture=sm_{sm}", "--std=c++17", "--use_fast_math", *options]
    key = hashlib.sha256((source+repr(args)).encode()).hexdigest()[:20]
    dest = Path(__file__).parent / ".cache" / (key+".cubin")
    if dest.exists():
        return dest.read_bytes(), key
    # Reuse the same CUDA binary on Linux and Windows. This PC already has
    # NVRTC under WSL. Only first compilation needs it, never training.
    if os.name == "nt":
        import json
        import subprocess
        cmd=["wsl.exe","--distribution",os.environ.get("FAST_SIX_WSL","Ubuntu-24.04"),
             "--cd",str(dest.parent.parent),"--exec","bash","run.sh","--compile-cuda"]
        payload=json.dumps([source,sm,options]).encode("utf-8")
        subprocess.run(cmd,input=payload,check=True)
        return dest.read_bytes(),key
    lib = _nvrtc()
    options_c = (C.c_char_p * len(args))(*(s.encode() for s in args))
    program = P()
    _check(lib.nvrtcCreateProgram(REF(program), source.encode(), b"six.cu", 0, None, None))
    try:
        err = lib.nvrtcCompileProgram(program, len(options_c), options_c)
        length = S()
        _check(lib.nvrtcGetProgramLogSize(program, REF(length)))
        if length.value > 1:
            buf = C.create_string_buffer(length.value)
            _check(lib.nvrtcGetProgramLog(program, buf))
            print(buf.value.decode(errors="replace"), file=sys.stderr)
        _check(err)
        _check(lib.nvrtcGetCUBINSize(program, REF(length)))
        buf = C.create_string_buffer(length.value)
        _check(lib.nvrtcGetCUBIN(program, buf))
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(buf.raw)
        temp.replace(dest)
        return buf.raw, key
    finally:
        lib.nvrtcDestroyProgram(REF(program))


@lru_cache(maxsize=None)
def primary_context(device=0):
    lib = C.WinDLL("nvcuda.dll") if os.name=="nt" else C.CDLL("libcuda.so.1")
    dev,ctx = I(),P()
    if lib.cuInit(0) or lib.cuDeviceGet(REF(dev),device) or lib.cuDevicePrimaryCtxRetain(REF(ctx),dev):
        raise RuntimeError(f"CUDA initialization failed for device {device}")
    atexit.register(lib.cuDevicePrimaryCtxRelease_v2,dev)
    return lib,dev,ctx


class Cuda:
    def __init__(self, device=0):
        self.api,dev,self.ctx = primary_context(device)
        self.call("cuCtxSetCurrent", self.ctx)
        name = C.create_string_buffer(180)
        self.call("cuDeviceGetName", name, len(name), dev)
        self.name = name.value.decode()
        def attrib(key):
            number = I()
            self.call("cuDeviceGetAttribute", REF(number), key, dev)
            return number.value
        self.sm = 10*attrib(75) + attrib(76)
        self.multiprocessors = attrib(16)
        self.ptrs = []
        self.module = P()

    def call(self, name, *args):
        rc = getattr(self.api, name)(*args)
        if rc:
            message = C.c_char_p()
            self.api.cuGetErrorString(rc, REF(message))
            raise RuntimeError(f"{name}: CUDA {rc} {message.value!r}")

    def build(self, source, options=()):
        data, self.build_id = compile_module(source, self.sm, options)
        self.call("cuModuleLoadData", REF(self.module), data)

    def alloc(self, size, clear=True):
        ptr = DEV()
        self.call("cuMemAlloc_v2", REF(ptr), S(size))
        self.ptrs.append(ptr)
        if clear:
            self.clear(ptr, size)
        return ptr

    def clear(self, ptr, size):
        self.call("cuMemsetD8_v2", ptr, 0, S(size))

    def upload(self, array, ptr=None):
        import numpy as np
        a = np.ascontiguousarray(array)
        ptr = self.alloc(a.nbytes, False) if ptr is None else ptr
        self.call("cuMemcpyHtoD_v2", ptr, P(a.ctypes.data), S(a.nbytes))
        return ptr

    def download(self, ptr, shape, dtype='int32'):
        import numpy as np
        a = np.empty(shape, dtype=dtype)
        self.call("cuMemcpyDtoH_v2", P(a.ctypes.data), ptr, S(a.nbytes))
        return a

    def upload_global(self, name, data):
        ptr, size = DEV(), S()
        self.call("cuModuleGetGlobal_v2", REF(ptr), REF(size), self.module, name.encode())
        if size.value != data.nbytes:
            raise ValueError(f"{name}: {size.value} bytes in CUDA, {data.nbytes} bytes in host table")
        self.upload(data, ptr)

    def sync(self):
        self.call("cuCtxSynchronize")

    def prepare(self, name, nblocks, threads, *args, smem=0):
        return Kernel(self, name, nblocks, threads, args, smem)

    def close(self):
        self.sync()
        for ptr in self.ptrs:
            self.call("cuMemFree_v2", ptr)
        self.ptrs.clear()
        if self.module:
            self.call("cuModuleUnload", self.module)
            self.module = P()


class Kernel:
    def __init__(self, ctx, name, nblocks, threads, args, smem):
        fn = P()
        ctx.call("cuModuleGetFunction", REF(fn), ctx.module, name.encode())
        self.params = args
        self.ptrs = (P*len(args))(*(C.addressof(a) for a in args))
        self.launch_args = (fn, nblocks, 1, 1, threads, 1, 1, smem, None, self.ptrs, None)
        self.call = ctx.api.cuLaunchKernel
        self.ctx, self.name = ctx, name
        def prop(key):
            v = I()
            ctx.call("cuFuncGetAttribute", REF(v), key, fn)
            return v.value
        self.regs, self.local = prop(4), prop(3)

    def __call__(self):
        err = self.call(*self.launch_args)
        if err:
            raise RuntimeError(f"{self.name}: cuLaunchKernel failed with {err}")

if __name__=="__main__":
    import json
    settings=json.load(sys.stdin)
    compile_module(*settings)

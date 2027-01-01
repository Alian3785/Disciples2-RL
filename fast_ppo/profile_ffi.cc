// Thin host launch stub. All state, actions, observations and rewards stay on
// the XLA device and the CUDA kernels use the stream owned by the caller.
#include <cstdint>
#include <string>
#include <cuda.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Out = ffi::Result<ffi::AnyBuffer>;

static ffi::Error launch(CUstream stream, int64_t step, int64_t grid, int64_t lanes,
                         ffi::AnyBuffer before, ffi::AnyBuffer action,
                         Out state, Out observation, Out mask, Out stats, Out terminal) {
    auto error = [](CUresult code) {
        const char* message = nullptr;
        cuGetErrorString(code, &message);
        return ffi::Error::Internal(message ? message : "CUDA launch failed");
    };
    if (before.untyped_data() != state->untyped_data())
        return ffi::Error::Internal("Step state must use the declared input/output alias");
    for (auto buf : {&*observation, &*mask, &*stats, &*terminal}) {
        auto rc = cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(buf->untyped_data()),
                                  0, buf->size_bytes(), stream);
        if (rc != CUDA_SUCCESS) return error(rc);
    }
    int count = static_cast<int>(action.element_count());
    void *s = state->untyped_data(), *a = action.untyped_data(),
         *o = observation->untyped_data(), *m = mask->untyped_data(),
         *r = stats->untyped_data(), *t = terminal->untyped_data();
    void *args[] = {&count, &s, &a, &o, &m, &r, &t};
    if (lanes < 1 || lanes > 32) return ffi::Error::InvalidArgument("Invalid block size");
    auto rc = cuLaunchKernel(reinterpret_cast<CUfunction>(step), (count+lanes-1)/lanes,1,1,
                             lanes,1,1,0,stream,args,nullptr);
    if (rc != CUDA_SUCCESS) return error(rc);
    void *grid_args[] = {&s, &o};
    rc = cuLaunchKernel(reinterpret_cast<CUfunction>(grid), count,1,1,
                        128,1,1,0,stream,grid_args,nullptr);
    return rc == CUDA_SUCCESS ? ffi::Error::Success() : error(rc);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    march_profile, launch,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
    .Attr<int64_t>("step").Attr<int64_t>("grid").Attr<int64_t>("lanes")
    .Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>()
    .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()
    .Ret<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

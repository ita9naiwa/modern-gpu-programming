#pragma once
#include <cuda_runtime.h>

// These kernels spin on work from other blocks. An occupancy calculation alone
// cannot turn an ordinary launch into a cooperative grid. Propagate failures
// rather than falling back to a launch that may never complete.
template<class Kernel, class... Args>
inline cudaError_t launch_cooperative(dim3 grid, dim3 block, size_t smem,
                                      cudaStream_t stream, Kernel kernel, Args... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeCooperative;
  attr.val.cooperative = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}

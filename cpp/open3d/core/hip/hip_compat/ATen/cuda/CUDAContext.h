// PyTorch include shim for the HIP build: a ROCm build of PyTorch ships its
// CUDA context API (at::cuda, c10::cuda) in the hipified ATen/hip headers. On
// the NVIDIA build this dir is not on the include path.
#pragma once
#include <ATen/hip/HIPContext.h>

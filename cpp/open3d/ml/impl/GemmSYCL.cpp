// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Implementation of the shared column-major GEMM shim declared in GemmSYCL.h,
// used exactly like the CUDA path's
// `cutlass::gemm::device::Gemm<float, ColumnMajor, ...>`:
//     D = alpha * op(A) * op(B) + beta * C          (all matrices ColumnMajor)
//
// All sycl-tla template instantiation is confined to this single translation
// unit (see GemmSYCL.h) so the conv op TUs do not each recompile a full set of
// GEMM kernels through both the host and SPIR-V device passes.
//
// Backend: sycl-tla (Intel's SYCL fork of CUTLASS, CUTLASS v4.2.1 API,
// CuTe/`CollectiveBuilder`/`GemmUniversalAdapter`). This is the *only* GEMM
// backend for SYCL conv ops (no oneMKL/CPU fallback exists or is used).
//
// Three design points, all verified against the actual sycl-tla v0.9.1 source
// (downloaded and syntax-checked with `icpx -fsycl -fsyntax-only` against a
// prototype using this exact API before writing this file):
//
// 1. Intel Xe DPAS (the XMX tensor-core instruction) has no plain fp32 x fp32
//    MMA mode (see cute/arch/mma_xe.hpp: only tf32/bf16/fp16/int8 combinations
//    are declared). This mirrors NVIDIA Ampere's "TF32" GEMM acceleration
//    trick: `cutlass::tfloat32_t` is a 4-byte type with the same in-memory
//    bit layout as `float` (see cutlass/tfloat32.h — it stores a plain
//    `uint32_t`), so `float*` device buffers can be `reinterpret_cast` to
//    `const tfloat32_t*` with no data conversion/copy; the DPAS unit then
//    reads the full float32 bit pattern and internally truncates the mantissa
//    for the multiply (~10 bit mantissa vs. fp32's 23 bits). This is the
//    standard, precedented way to accelerate fp32 GEMM on tensor-core
//    hardware and keeps accumulation (`ElementAccumulator`) and the output
//    (`ElementC`/`ElementD`) as full `float` — i.e. only the A/B multiply
//    inputs lose precision, not the accumulated result. This is an accepted
//    speed/precision trade-off for ML conv ops. The default IEEE path below
//    remains available when bit-exact fp32 semantics are required.
// 2. The default IEEE path uses sycl-tla's device-agnostic
//    `OpMultiplyAdd` collective with float32 inputs, accumulation, and output.
//    This is the non-tensor/SIMT path and preserves IEEE float32 semantics.
//    Its aliases accept both operand layout combinations used by convolution.
// 3. sycl-tla's Xe epilogue collective builder only supports row-major
//    (N-major) output D/C (verified: `xe_builder.inl` static_asserts on this).
//    To still expose a *column-major* C/D (matching the CUDA calling
//    convention used throughout Open3D's conv kernels) with zero extra data
//    movement, this shim uses the standard row/column-major transpose
//    duality: a ColumnMajor(M,N) matrix with leading dimension ld is
//    bit-identical in memory to a RowMajor(N,M) matrix with the same leading
//    dimension. So `D_colmajor(M,N) = A*B` is computed instead as
//    `D_rowmajor(N,M) = B^T * A^T`, i.e. by swapping the A/B operands (and
//    transposing their layout tags — ColumnMajor<->RowMajor, no data change)
//    and swapping M/N, then telling sycl-tla to produce a RowMajor output
//    with the original `ldc`. The public API still takes/returns column-major
//    A/B/C exactly like the CUDA path.
//
// GEMM tile shape (workgroup-level tile) is a compile-time performance
// parameter (see plan §9 hyperparameter tuning); the defaults below are
// portable, safe choices and are not Xe3-specific tuned.

// open3d/utility/Logging.h (via fmt) must be included before any cutlass/cute
// header: cute/util/print.hpp #defines a function-like `printf` macro that
// breaks fmt's own `printf()` declaration in fmt/printf.h if fmt is parsed
// afterwards.
#include "open3d/ml/impl/GemmSYCL.h"

#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/kernel_hardware_info.h>
#include <cutlass/layout/matrix.h>

#include <array>
#include <cstdint>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <vector>

// sycl-tla's print header defines printf globally for device code. Do not let
// that macro rewrite fmt or Open3D logging declarations below.
#ifdef printf
#undef printf
#endif

#include "open3d/core/SYCLContext.h"
#include "open3d/utility/Logging.h"

namespace open3d {
namespace ml {
namespace impl {

namespace sycl_gemm_detail {

/// Maps a CUTLASS layout tag to its transpose (ColumnMajor <-> RowMajor);
/// re-interpreting the same buffer/leading-dimension with the transposed tag
/// yields the mathematical transpose with no data movement.
template <class Layout>
struct TransposeLayout;
template <>
struct TransposeLayout<cutlass::layout::ColumnMajor> {
    using type = cutlass::layout::RowMajor;
};
template <>
struct TransposeLayout<cutlass::layout::RowMajor> {
    using type = cutlass::layout::ColumnMajor;
};

/// Builds the CuTe stride for the A operand (canonical CuTe modes [M,K,L])
/// from a runtime leading dimension, matching
/// cutlass::detail::TagToStrideA_t's convention (unit-stride dim is a
/// compile-time cute::Int<1>): RowMajor -> (ld, 1, batch), ColumnMajor ->
/// (1, ld, batch).
template <class Layout>
auto MakeStrideA(int64_t ld) {
    if constexpr (cute::is_same_v<Layout, cutlass::layout::RowMajor>) {
        return cute::make_stride(ld, cute::Int<1>{}, int64_t(0));
    } else {
        return cute::make_stride(cute::Int<1>{}, ld, int64_t(0));
    }
}

/// Builds the CuTe stride for the B operand. Note: cutlass::detail::
/// TagToStrideB_t is in *canonical CuTe modes [N,K,L]* — the *opposite*
/// convention from A/C/D — so RowMajor/ColumnMajor map to the reverse
/// stride pattern compared to MakeStrideA: RowMajor -> (1, ld, batch),
/// ColumnMajor -> (ld, 1, batch). (Verified against
/// cutlass/detail/layout.hpp; this asymmetry is intentional in CUTLASS/CuTe,
/// reflecting that B's mathematical (K,N) shape is expressed as a (N,K)
/// CuTe tensor.)
template <class Layout>
auto MakeStrideB(int64_t ld) {
    if constexpr (cute::is_same_v<Layout, cutlass::layout::RowMajor>) {
        return cute::make_stride(cute::Int<1>{}, ld, int64_t(0));
    } else {
        return cute::make_stride(ld, cute::Int<1>{}, int64_t(0));
    }
}

/// Runs alpha * op(A) * op(B) + beta * C on the Intel Xe DPAS path via
/// sycl-tla, producing a RowMajor (M x N) output D (D may alias C).
/// A is (M x K, LayoutA), B is (K x N, LayoutB). GEMM element type is
/// cutlass::tfloat32_t (see file header); accumulation/output stay `float`.
/// Returns {status, completion_event}; does not block. The event is a
/// barrier over all commands previously submitted to `queue` (see
/// GemmColumnMajorSYCL's doc comment for why sycl-tla leaves no tighter
/// option).
template <class TileShape, class LayoutA, class LayoutB>
std::pair<cutlass::Status, sycl::event> RunGemmXmxTf32RowMajorOutput(
        sycl::queue& queue,
        int m,
        int n,
        int k,
        float alpha,
        const float* A,
        int64_t lda,
        const float* B,
        int64_t ldb,
        float beta,
        const float* C,
        int64_t ldc,
        float* D,
        int64_t ldd,
        const std::vector<sycl::event>& deps = {}) {
    using ElementA = cutlass::tfloat32_t;
    using ElementB = cutlass::tfloat32_t;
    using ElementAccumulator = float;
    using ElementC = float;
    using ElementOutput = float;
    using ElementComputeEpilogue = float;

    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;

    // Alignment is expressed in elements, not bytes: sycl-tla requires the
    // operand's contiguous extent to be aligned to 128 bits (see
    // `xe_mma.hpp`'s `copy_alignment_bits`); with 4-byte tfloat32_t/float
    // elements, 128 bits / 32 bits = 4 elements.
    constexpr int AlignmentA = 4;
    constexpr int AlignmentB = 4;
    constexpr int AlignmentC = 4;
    constexpr int AlignmentD = 4;

    using CollectiveMainloop = cutlass::gemm::collective::CollectiveBuilder<
            cutlass::arch::IntelXe, cutlass::arch::OpClassTensorOp, ElementA,
            LayoutA, AlignmentA, ElementB, LayoutB, AlignmentB,
            ElementAccumulator, TileShape,
            cute::Shape<cute::_1, cute::_1, cute::_1>,
            cutlass::gemm::collective::StageCountAuto,
            cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

    using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveBuilder<
            cutlass::arch::IntelXe, cutlass::arch::OpClassTensorOp, TileShape,
            cute::Shape<cute::_1, cute::_1, cute::_1>,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementComputeEpilogue, ElementAccumulator, ElementC, LayoutC,
            AlignmentC, ElementOutput, LayoutD, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
            cute::Shape<int, int, int, int>, CollectiveMainloop,
            CollectiveEpilogue>;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    // Build CuTe strides directly from the caller-provided leading
    // dimensions (general strided case, not just the packed/contiguous
    // case): ColumnMajor (rows x cols) -> stride (1, ld); RowMajor
    // (rows x cols) -> stride (ld, 1); batch (L=1) stride is unused (0).
    // The unit-stride dimension's type is a compile-time cute::C<1> (fixed
    // by TagToStrideA_t/TagToStrideB_t), so it must be constructed in place
    // per-layout rather than through a single runtme-typed helper.
    StrideA stride_A = MakeStrideA<LayoutA>(lda);
    StrideB stride_B = MakeStrideB<LayoutB>(ldb);
    // C/D are always RowMajor here (rows=m, cols=n) -> stride (ld, 1).
    StrideC stride_C = cute::make_stride(ldc, cute::Int<1>{}, int64_t(0));
    StrideD stride_D = cute::make_stride(ldd, cute::Int<1>{}, int64_t(0));

    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = static_cast<int>(
            open3d::core::sy::SYCLContext::GetInstance().GetComputeUnits(
                    queue.get_device()));

    typename Gemm::GemmKernel::Arguments arguments{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {m, n, k, 1},
            {reinterpret_cast<const ElementA*>(A), stride_A,
             reinterpret_cast<const ElementB*>(B), stride_B},
            {{alpha, beta}, C, stride_C, D, stride_D},
            hw_info};

    Gemm gemm_op;
    size_t workspace_size = Gemm::get_workspace_size(arguments);
    void* workspace = nullptr;
    if (workspace_size > 0) {
        workspace = sycl::malloc_device(workspace_size, queue);
        if (!workspace) {
            return {cutlass::Status::kErrorInternal, sycl::event()};
        }
    }

    auto status = gemm_op.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
        if (workspace) sycl::free(workspace, queue);
        return {status, sycl::event()};
    }
    status = gemm_op.initialize(arguments, workspace, &queue);
    if (status != cutlass::Status::kSuccess) {
        if (workspace) sycl::free(workspace, queue);
        return {status, sycl::event()};
    }
    // sycl-tla's GemmUniversalAdapter::run() takes only a sycl::queue*, with
    // no event-dependency parameter, so an explicit barrier is needed to
    // make the GEMM's kernels wait for `deps` on a possibly out-of-order
    // queue (submission order alone would not guarantee this).
    if (!deps.empty()) {
        queue.ext_oneapi_submit_barrier(deps);
    }
    status = gemm_op.run(&queue);
    // sycl-tla's GemmUniversalAdapter::run() returns only a cutlass::Status,
    // not a sycl::event, so there is no per-kernel completion event to
    // return directly. A no-arg submit_barrier() is a correct (if coarser)
    // substitute: on this in-order queue it completes only after every
    // command submitted so far -- including the GEMM just launched -- has
    // finished, so a caller chaining depends_on({done}) is still correctly
    // serialized after this GEMM. This lets the function return without
    // blocking the host thread here.
    sycl::event done = queue.ext_oneapi_submit_barrier();
    if (workspace) {
        // Free the scratch workspace only once the GEMM (and hence all its
        // reads of it) has completed; never free while a kernel may still
        // be running (see Phase 2 buffer-lifetime rule).
        queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(done);
            cgh.host_task(
                    [workspace, queue]() mutable { sycl::free(workspace, queue); });
        });
    }
    return {status, done};
}

/// Runs IEEE float32 GEMM through sycl-tla's device-agnostic path. Returns
/// {status, completion_event}; does not block (see
/// RunGemmXmxTf32RowMajorOutput above for the barrier/workspace-free
/// rationale).
template <class TileShape, class LayoutA, class LayoutB>
std::pair<cutlass::Status, sycl::event> RunGemmIeeeFp32RowMajorOutput(
        sycl::queue& queue,
        int m,
        int n,
        int k,
        float alpha,
        const float* A,
        int64_t lda,
        const float* B,
        int64_t ldb,
        float beta,
        const float* C,
        int64_t ldc,
        float* D,
        int64_t ldd,
        const std::vector<sycl::event>& deps = {}) {
    using ElementA = float;
    using ElementB = float;
    using ElementAccumulator = float;
    using ElementC = float;
    using ElementOutput = float;
    using ElementComputeEpilogue = float;
    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;

    constexpr int AlignmentA = sizeof(ElementA);
    constexpr int AlignmentB = sizeof(ElementB);
    constexpr int AlignmentC = sizeof(ElementC);
    constexpr int AlignmentD = sizeof(ElementOutput);

    using CollectiveMainloop =
            typename cutlass::gemm::collective::CollectiveBuilder<
                    cutlass::arch::Agnostic, cutlass::arch::OpMultiplyAdd,
                    ElementA, LayoutA, AlignmentA, ElementB, LayoutB,
                    AlignmentB, ElementAccumulator, TileShape,
                    cute::Shape<cute::_1, cute::_1, cute::_1>,
                    cutlass::gemm::collective::StageCountAuto,
                    cutlass::gemm::collective::KernelScheduleAuto>::
                    CollectiveOp;

    using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<
            ElementOutput, ElementComputeEpilogue, ElementAccumulator,
            ElementAccumulator>;
    using CollectiveEpilogue =
            typename cutlass::epilogue::collective::CollectiveBuilder<
                    cutlass::arch::Agnostic, cutlass::arch::OpMultiplyAdd,
                    TileShape, cute::Shape<cute::_1, cute::_1, cute::_1>,
                    cutlass::epilogue::collective::EpilogueTileAuto,
                    ElementComputeEpilogue, ElementAccumulator, ElementC,
                    LayoutC, AlignmentC, ElementOutput, LayoutD, AlignmentD,
                    cutlass::epilogue::collective::EpilogueScheduleAuto,
                    EpilogueOp>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
            cute::Shape<int, int, int, int>, CollectiveMainloop,
            CollectiveEpilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    StrideA stride_A = MakeStrideA<LayoutA>(lda);
    StrideB stride_B = MakeStrideB<LayoutB>(ldb);
    StrideC stride_C = cute::make_stride(ldc, cute::Int<1>{}, int64_t(0));
    StrideD stride_D = cute::make_stride(ldd, cute::Int<1>{}, int64_t(0));

    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = static_cast<int>(
            open3d::core::sy::SYCLContext::GetInstance().GetComputeUnits(
                    queue.get_device()));

    typename Gemm::GemmKernel::Arguments arguments{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {m, n, k, 1},
            {A, stride_A, B, stride_B},
            {{alpha, beta}, C, stride_C, D, stride_D},
            hw_info};

    Gemm gemm_op;
    size_t workspace_size = Gemm::get_workspace_size(arguments);
    void* workspace = nullptr;
    if (workspace_size > 0) {
        workspace = sycl::malloc_device(workspace_size, queue);
        if (!workspace) {
            return {cutlass::Status::kErrorInternal, sycl::event()};
        }
    }

    auto status = gemm_op.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
        if (workspace) sycl::free(workspace, queue);
        return {status, sycl::event()};
    }
    status = gemm_op.initialize(arguments, workspace, &queue);
    if (status != cutlass::Status::kSuccess) {
        if (workspace) sycl::free(workspace, queue);
        return {status, sycl::event()};
    }
    // See the analogous comment in RunGemmXmxTf32RowMajorOutput above: an
    // explicit barrier is needed since run() has no event-dependency param.
    if (!deps.empty()) {
        queue.ext_oneapi_submit_barrier(deps);
    }
    status = gemm_op.run(&queue);
    // See the analogous comment in RunGemmXmxTf32RowMajorOutput above: a
    // no-arg submit_barrier() stands in for sycl-tla's missing per-kernel
    // completion event, letting this function return without blocking here.
    sycl::event done = queue.ext_oneapi_submit_barrier();
    if (workspace) {
        queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(done);
            cgh.host_task(
                    [workspace, queue]() mutable { sycl::free(workspace, queue); });
        });
    }
    return {status, done};
}

/// Runs alpha * op(A) * op(B) + beta * C on the Intel Xe DPAS path via
/// sycl-tla for 16-bit fp16/bf16 inputs and outputs with float32 accumulation,
/// producing a RowMajor (M x N) output D (D may alias C).
template <class TileShape, class LayoutA, class LayoutB, class CutlassT, class T>
std::pair<cutlass::Status, sycl::event> RunGemmXmxHalfRowMajorOutput(
        sycl::queue& queue,
        int m,
        int n,
        int k,
        float alpha,
        const T* A,
        int64_t lda,
        const T* B,
        int64_t ldb,
        float beta,
        const T* C,
        int64_t ldc,
        T* D,
        int64_t ldd,
        const std::vector<sycl::event>& deps = {}) {
    using ElementA = CutlassT;
    using ElementB = CutlassT;
    using ElementAccumulator = float;
    using ElementC = CutlassT;
    using ElementOutput = CutlassT;
    using ElementComputeEpilogue = float;

    using LayoutC = cutlass::layout::RowMajor;
    using LayoutD = cutlass::layout::RowMajor;

    // 128-bit alignment = 8 elements for 16-bit fp16/bf16.
    constexpr int AlignmentA = 8;
    constexpr int AlignmentB = 8;
    constexpr int AlignmentC = 8;
    constexpr int AlignmentD = 8;

    using CollectiveMainloop = cutlass::gemm::collective::CollectiveBuilder<
            cutlass::arch::IntelXe, cutlass::arch::OpClassTensorOp, ElementA,
            LayoutA, AlignmentA, ElementB, LayoutB, AlignmentB,
            ElementAccumulator, TileShape,
            cute::Shape<cute::_1, cute::_1, cute::_1>,
            cutlass::gemm::collective::StageCountAuto,
            cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

    using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveBuilder<
            cutlass::arch::IntelXe, cutlass::arch::OpClassTensorOp, TileShape,
            cute::Shape<cute::_1, cute::_1, cute::_1>,
            cutlass::epilogue::collective::EpilogueTileAuto,
            ElementComputeEpilogue, ElementAccumulator, ElementC, LayoutC,
            AlignmentC, ElementOutput, LayoutD, AlignmentD,
            cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
            cute::Shape<int, int, int, int>, CollectiveMainloop,
            CollectiveEpilogue>;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    StrideA stride_A = MakeStrideA<LayoutA>(lda);
    StrideB stride_B = MakeStrideB<LayoutB>(ldb);
    StrideC stride_C = cute::make_stride(ldc, cute::Int<1>{}, int64_t(0));
    StrideD stride_D = cute::make_stride(ldd, cute::Int<1>{}, int64_t(0));

    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = static_cast<int>(
            open3d::core::sy::SYCLContext::GetInstance().GetComputeUnits(
                    queue.get_device()));

    typename Gemm::GemmKernel::Arguments arguments{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {m, n, k, 1},
            {reinterpret_cast<const ElementA*>(A), stride_A,
             reinterpret_cast<const ElementB*>(B), stride_B},
            {{alpha, beta},
             reinterpret_cast<const ElementC*>(C),
             stride_C,
             reinterpret_cast<ElementOutput*>(D),
             stride_D},
            hw_info};

    Gemm gemm_op;
    size_t workspace_size = Gemm::get_workspace_size(arguments);
    void* workspace = nullptr;
    if (workspace_size > 0) {
        workspace = sycl::malloc_device(workspace_size, queue);
        if (!workspace) {
            return {cutlass::Status::kErrorInternal, sycl::event()};
        }
    }

    auto status = gemm_op.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
        if (workspace) sycl::free(workspace, queue);
        return {status, sycl::event()};
    }
    status = gemm_op.initialize(arguments, workspace, &queue);
    if (status != cutlass::Status::kSuccess) {
        if (workspace) sycl::free(workspace, queue);
        return {status, sycl::event()};
    }
    if (!deps.empty()) {
        queue.ext_oneapi_submit_barrier(deps);
    }
    status = gemm_op.run(&queue);
    sycl::event done = queue.ext_oneapi_submit_barrier();
    if (workspace) {
        queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(done);
            cgh.host_task(
                    [workspace, queue]() mutable { sycl::free(workspace, queue); });
        });
    }
    return {status, done};
}

/// Fallback for unaligned 16-bit fp16/bf16 GEMM shapes: widens operands to
/// float32, runs the device-agnostic IEEE fp32 GEMM, and narrows the output
/// back to T. Keeps all shapes (including odd channel/column counts) working.
template <class LayoutA, class LayoutB, class T>
std::pair<cutlass::Status, sycl::event> RunGemmHalfViaFp32Fallback(
        sycl::queue& queue,
        int m,
        int n,
        int k,
        float alpha,
        const T* A,
        int64_t lda,
        const T* B,
        int64_t ldb,
        float beta,
        T* C,
        int64_t ldc,
        const std::vector<sycl::event>& deps = {}) {
    const int64_t rows_a =
            cute::is_same_v<LayoutA, cutlass::layout::RowMajor> ? m : k;
    const int64_t cols_a =
            cute::is_same_v<LayoutA, cutlass::layout::RowMajor> ? k : m;
    const int64_t rows_b =
            cute::is_same_v<LayoutB, cutlass::layout::RowMajor> ? k : n;
    const int64_t cols_b =
            cute::is_same_v<LayoutB, cutlass::layout::RowMajor> ? n : k;

    const size_t size_a = static_cast<size_t>(rows_a) * cols_a;
    const size_t size_b = static_cast<size_t>(rows_b) * cols_b;
    const size_t size_c = static_cast<size_t>(m) * n;

    float* A_f = sycl::malloc_device<float>(size_a, queue);
    float* B_f = sycl::malloc_device<float>(size_b, queue);
    float* C_f = sycl::malloc_device<float>(size_c, queue);
    if (!A_f || !B_f || !C_f) {
        if (A_f) sycl::free(A_f, queue);
        if (B_f) sycl::free(B_f, queue);
        if (C_f) sycl::free(C_f, queue);
        return {cutlass::Status::kErrorInternal, sycl::event()};
    }

    sycl::event cast_out;
    try {
        auto cast_in_a = queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(deps);
            cgh.parallel_for(sycl::range<1>(size_a), [=](sycl::id<1> idx) {
                const int64_t r = static_cast<int64_t>(idx[0]) / cols_a;
                const int64_t c = static_cast<int64_t>(idx[0]) % cols_a;
                A_f[idx[0]] = static_cast<float>(A[r * lda + c]);
            });
        });
        auto cast_in_b = queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(deps);
            cgh.parallel_for(sycl::range<1>(size_b), [=](sycl::id<1> idx) {
                const int64_t r = static_cast<int64_t>(idx[0]) / cols_b;
                const int64_t c = static_cast<int64_t>(idx[0]) % cols_b;
                B_f[idx[0]] = static_cast<float>(B[r * ldb + c]);
            });
        });
        sycl::event cast_in_c;
        if (beta != 0.0f) {
            cast_in_c = queue.submit([&](sycl::handler& cgh) {
                cgh.depends_on(deps);
                cgh.parallel_for(sycl::range<1>(size_c), [=](sycl::id<1> idx) {
                    const int64_t r = static_cast<int64_t>(idx[0]) / n;
                    const int64_t c = static_cast<int64_t>(idx[0]) % n;
                    C_f[idx[0]] = static_cast<float>(C[r * ldc + c]);
                });
            });
        } else {
            cast_in_c = queue.fill(C_f, 0.0f, size_c, deps);
        }

        auto gemm_res = RunGemmIeeeFp32RowMajorOutput<
                cute::Shape<cute::_16, cute::_16, cute::_8>, LayoutA, LayoutB>(
                queue, m, n, k, alpha, A_f, cols_a, B_f, cols_b, beta, C_f, n,
                C_f, n, {cast_in_a, cast_in_b, cast_in_c});

        if (gemm_res.first != cutlass::Status::kSuccess) {
            queue.wait();
            sycl::free(A_f, queue);
            sycl::free(B_f, queue);
            sycl::free(C_f, queue);
            return gemm_res;
        }

        cast_out = queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(gemm_res.second);
            cgh.parallel_for(sycl::range<1>(size_c), [=](sycl::id<1> idx) {
                const int64_t r = static_cast<int64_t>(idx[0]) / n;
                const int64_t c = static_cast<int64_t>(idx[0]) % n;
                C[r * ldc + c] = static_cast<T>(C_f[idx[0]]);
            });
        });

        queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(cast_out);
            cgh.host_task([A_f, B_f, C_f, queue]() mutable {
                sycl::free(A_f, queue);
                sycl::free(B_f, queue);
                sycl::free(C_f, queue);
            });
        });
    } catch (...) {
        queue.wait();
        sycl::free(A_f, queue);
        sycl::free(B_f, queue);
        sycl::free(C_f, queue);
        throw;
    }

    return {cutlass::Status::kSuccess, cast_out};
}

/// Collective (work-group) tile shapes.
/// - Small tiles (`Tile`, `TileHalf`) serve tiny point-cloud convs where M or N
///   is small (<64), avoiding wasted padded lanes.
/// - Medium/large Xe2 XMX tiles (`128x64x16`/`128x128x16` for TF32 and
///   `128x64x32`/`128x128x32` for fp16/bf16) saturate Intel Xe2 XMX workgroups
///   (32 subgroups, deeper K-step, high register/L1 reuse) on dense sparse-conv
///   GEMMs (measured 56.8 TFLOP/s TF32 and 131.8 TFLOP/s fp16 on Arc Pro B70).
using Tile = cute::Shape<cute::_16, cute::_16, cute::_8>;
using TileHalf = cute::Shape<cute::_16, cute::_16, cute::_16>;
using TileLargeTf32 = cute::Shape<cute::_128, cute::_64, cute::_16>;
using TileXLTf32 = cute::Shape<cute::_128, cute::_128, cute::_16>;
using TileLargeHalf = cute::Shape<cute::_128, cute::_64, cute::_32>;
using TileXLHalf = cute::Shape<cute::_128, cute::_128, cute::_32>;

/// GEMM arguments bundled to keep the dispatch below readable. Holds
/// references/pointers to caller-owned data; scoped to a single
/// GemmColumnMajorSYCL call.
struct GemmArgs {
    sycl::queue& queue;
    int m, n, k;
    float alpha;
    const float* A;
    int64_t lda;
    const float* B;
    int64_t ldb;
    float beta;
    const float* C;
    int64_t ldc;
    float* D;
    int64_t ldd;
    const std::vector<sycl::event>& deps;
};

/// Runs the TF32/XMX path, selecting the largest fitting Xe2 tile.
template <class LayoutA, class LayoutB>
std::pair<cutlass::Status, sycl::event> RunTf32(const GemmArgs& a) {
    if (a.m >= 128 && a.n >= 128 && a.k >= 16) {
        return RunGemmXmxTf32RowMajorOutput<TileXLTf32, LayoutA, LayoutB>(
                a.queue, a.m, a.n, a.k, a.alpha, a.A, a.lda, a.B, a.ldb, a.beta,
                a.C, a.ldc, a.D, a.ldd, a.deps);
    }
    if (a.m >= 64 && a.n >= 64 && a.k >= 16) {
        return RunGemmXmxTf32RowMajorOutput<TileLargeTf32, LayoutA, LayoutB>(
                a.queue, a.m, a.n, a.k, a.alpha, a.A, a.lda, a.B, a.ldb, a.beta,
                a.C, a.ldc, a.D, a.ldd, a.deps);
    }
    return RunGemmXmxTf32RowMajorOutput<Tile, LayoutA, LayoutB>(
            a.queue, a.m, a.n, a.k, a.alpha, a.A, a.lda, a.B, a.ldb, a.beta,
            a.C, a.ldc, a.D, a.ldd, a.deps);
}

/// Runs the IEEE fp32 path.
template <class LayoutA, class LayoutB>
std::pair<cutlass::Status, sycl::event> RunIeee(const GemmArgs& a) {
    return RunGemmIeeeFp32RowMajorOutput<Tile, LayoutA, LayoutB>(
            a.queue, a.m, a.n, a.k, a.alpha, a.A, a.lda, a.B, a.ldb, a.beta,
            a.C, a.ldc, a.D, a.ldd, a.deps);
}

/// True if `value` is a multiple of `align` elements.
bool IsAligned(int64_t value, int64_t align) { return value % align == 0; }

template <class T>
struct SyclToCutlassType;
template <>
struct SyclToCutlassType<sycl::half> {
    using type = cutlass::half_t;
};
template <>
struct SyclToCutlassType<sycl::ext::oneapi::bfloat16> {
    using type = cutlass::bfloat16_t;
};

}  // namespace sycl_gemm_detail

template <class LayoutA, class LayoutB, class T>
sycl::event GemmColumnMajorSYCL(sycl::queue& queue,
                                int m,
                                int n,
                                int k,
                                float alpha,
                                const T* A,
                                int64_t lda,
                                const T* B,
                                int64_t ldb,
                                float beta,
                                T* C,
                                int64_t ldc,
                                bool allow_tf32,
                                const std::vector<sycl::event>& deps) {
    using namespace sycl_gemm_detail;
    // D_colmajor(M,N) = A*B  <=>  D_rowmajor(N,M) = B^T * A^T (same memory,
    // ld=ldc; see the file header). Swap the operands, swap M/N and transpose
    // the layout tags; C aliases D so we accumulate in place as CUDA does.
    using SwappedLayoutA = typename TransposeLayout<LayoutB>::type;
    using SwappedLayoutB = typename TransposeLayout<LayoutA>::type;

    if constexpr (std::is_same_v<T, float>) {
        const GemmArgs args{queue, n,    m, k,   alpha, B,   ldb, A,
                            lda,   beta, C, ldc, C,     ldc, deps};

        // TF32/XMX requires every contiguous operand extent (lda, ldb, ldc,
        // and m/n/k themselves -- the un-swapped, caller-facing values) to be
        // a multiple of 4 elements (see AlignmentA/B/C/D above); anything else
        // silently fails `can_implement`, so check up front and fall back to
        // the IEEE fp32 path with a warning rather than relying on that
        // failure.
        if (allow_tf32 &&
            !(IsAligned(lda, 4) && IsAligned(ldb, 4) && IsAligned(ldc, 4) &&
              IsAligned(m, 4) && IsAligned(n, 4) && IsAligned(k, 4))) {
            static std::once_flag warned_once;
            std::call_once(warned_once, [&]() {
                utility::LogWarning(
                        "GemmSYCL: allow_tf32 was requested, but the operand "
                        "shape/strides (m={}, n={}, k={}, lda={}, ldb={}, "
                        "ldc={}) are not all multiples of 4 elements, which "
                        "the TF32/XMX path requires. Falling back to the IEEE "
                        "fp32 path for this and all other unaligned problem "
                        "shapes.",
                        m, n, k, lda, ldb, ldc);
            });
            allow_tf32 = false;
        }

        std::pair<cutlass::Status, sycl::event> result{
                cutlass::Status::kErrorNotSupported, sycl::event()};
        if (allow_tf32) {
            result = RunTf32<SwappedLayoutA, SwappedLayoutB>(args);
        }
        if (result.first != cutlass::Status::kSuccess) {
            result = RunIeee<SwappedLayoutA, SwappedLayoutB>(args);
        }
        if (result.first != cutlass::Status::kSuccess) {
            std::ostringstream msg;
            msg << "GemmSYCL: sycl-tla GEMM cannot implement problem m=" << m
                << ", n=" << n << ", k=" << k << ", lda=" << lda
                << ", ldb=" << ldb << ", ldc=" << ldc
                << (allow_tf32 ? " (TF32 XMX)" : " (IEEE fp32)");
            throw std::runtime_error(msg.str());
        }
        return result.second;
    } else {
        (void)allow_tf32;
        using CutlassT = typename SyclToCutlassType<T>::type;
        std::pair<cutlass::Status, sycl::event> result{
                cutlass::Status::kErrorNotSupported, sycl::event()};
        const bool ptrs_aligned =
                (reinterpret_cast<uintptr_t>(A) % 16 == 0) &&
                (reinterpret_cast<uintptr_t>(B) % 16 == 0) &&
                (reinterpret_cast<uintptr_t>(C) % 16 == 0);
        if (ptrs_aligned && IsAligned(lda, 8) && IsAligned(ldb, 8) &&
            IsAligned(ldc, 8) && IsAligned(m, 8) && IsAligned(n, 8) &&
            IsAligned(k, 8)) {
            // Note: swapped dimensions are (rows=n, cols=m, inner=k).
            if (n >= 128 && m >= 128 && k >= 32) {
                result = RunGemmXmxHalfRowMajorOutput<TileXLHalf,
                                                      SwappedLayoutA,
                                                      SwappedLayoutB, CutlassT,
                                                      T>(
                        queue, n, m, k, alpha, B, ldb, A, lda, beta, C, ldc, C,
                        ldc, deps);
            } else if (n >= 64 && m >= 64 && k >= 32) {
                result = RunGemmXmxHalfRowMajorOutput<TileLargeHalf,
                                                      SwappedLayoutA,
                                                      SwappedLayoutB, CutlassT,
                                                      T>(
                        queue, n, m, k, alpha, B, ldb, A, lda, beta, C, ldc, C,
                        ldc, deps);
            }
            if (result.first != cutlass::Status::kSuccess) {
                result = RunGemmXmxHalfRowMajorOutput<TileHalf, SwappedLayoutA,
                                                      SwappedLayoutB, CutlassT,
                                                      T>(
                        queue, n, m, k, alpha, B, ldb, A, lda, beta, C, ldc, C,
                        ldc, deps);
            }
        }
        if (result.first != cutlass::Status::kSuccess) {
            static std::once_flag warned_half_fp32_fallback;
            std::call_once(warned_half_fp32_fallback, [&]() {
                utility::LogWarning(
                        "GemmSYCL: half/bf16 XMX GEMM path unavailable for "
                        "problem (m={}, n={}, k={}, lda={}, ldb={}, ldc={}, "
                        "ptrs_aligned={}); falling back to FP32 widened GEMM.",
                        m, n, k, lda, ldb, ldc, ptrs_aligned);
            });
            result = RunGemmHalfViaFp32Fallback<SwappedLayoutA, SwappedLayoutB,
                                                T>(queue, n, m, k, alpha, B,
                                                   ldb, A, lda, beta, C, ldc,
                                                   deps);
        }
        if (result.first != cutlass::Status::kSuccess) {
            std::ostringstream msg;
            msg << "GemmSYCL: sycl-tla half/bf16 GEMM cannot implement "
                   "problem m="
                << m << ", n=" << n << ", k=" << k << ", lda=" << lda
                << ", ldb=" << ldb << ", ldc=" << ldc;
            throw std::runtime_error(msg.str());
        }
        return result.second;
    }
}

// The only two layout combinations used by Open3D's conv ops: forward ops
// pass both operands column-major (ContinuousConv.cuh), backprop-filter ops
// pass A column-major and B row-major (ContinuousConvBackpropFilter.cuh).
#define OPEN3D_INSTANTIATE_GEMM_SYCL(LAYOUT_A, LAYOUT_B, T)                   \
    template sycl::event GemmColumnMajorSYCL<LAYOUT_A, LAYOUT_B, T>(          \
            sycl::queue&, int, int, int, float, const T*, int64_t, const T*,  \
            int64_t, float, T*, int64_t, bool,                                \
            const std::vector<sycl::event>&);

OPEN3D_INSTANTIATE_GEMM_SYCL(cutlass::layout::ColumnMajor,
                             cutlass::layout::ColumnMajor,
                             float)
OPEN3D_INSTANTIATE_GEMM_SYCL(cutlass::layout::ColumnMajor,
                             cutlass::layout::RowMajor,
                             float)
OPEN3D_INSTANTIATE_GEMM_SYCL(cutlass::layout::ColumnMajor,
                             cutlass::layout::ColumnMajor,
                             sycl::half)
OPEN3D_INSTANTIATE_GEMM_SYCL(cutlass::layout::ColumnMajor,
                             cutlass::layout::RowMajor,
                             sycl::half)
OPEN3D_INSTANTIATE_GEMM_SYCL(cutlass::layout::ColumnMajor,
                             cutlass::layout::ColumnMajor,
                             sycl::ext::oneapi::bfloat16)
OPEN3D_INSTANTIATE_GEMM_SYCL(cutlass::layout::ColumnMajor,
                             cutlass::layout::RowMajor,
                             sycl::ext::oneapi::bfloat16)

#undef OPEN3D_INSTANTIATE_GEMM_SYCL

}  // namespace impl
}  // namespace ml
}  // namespace open3d

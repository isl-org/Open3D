# Open3D SYCL & Integration Update Plan (for TRELLIS.2 & 3D Generative Pipelines)

**Status:** P0 & P1 implemented, built, and verified on branch `sycl-trellis2-p0-p1` (oneAPI `2026.0.0` + `torch==2.13.0+xpu` on Arc Pro B70)  
**Active Scope:** **P0 and P1 only** (**P2 is on hold**; `libtbb` packaging is **no-change / deferred**)  
**Last updated:** 2026-11-27  
**Target Repository:** `/home/ssheorey/code/Open3D` (`v0.20.0+`, `main`)  
**Target Hardware:** Intel Arc Pro B70 (`Xe2` dGPU, SYCL / Level-Zero) and portable CPU + CUDA + SYCL tensor APIs (`cpp/open3d/{core,t,ml}`)

---

## Locked Decisions (from User Review)

1. **`libtbb.so` packaging (former WS1.2):** **No change for now** (keep existing bundling as-is; deferred).
2. **Toolchain ABI (`oneAPI / libsycl` + `torch-xpu`):** Standardize on **oneAPI `2026.0.0` (`libsycl.so.9`) + `torch==2.13.0+xpu`** (minimal-churn path — see §Toolchain Alignment below).
3. **WS2 (`SparseConvSYCL` `fp16`/`bf16` & `allow_tf32`):** **Include backward passes** (`SparseConvBackpropFilterSYCL`, `SparseConvTransposeSYCL`, `FillColumnTransposeSYCL`, `MultiplyColumnsSYCL`, `ReduceSubarraysSumSYCL`) so it stays aligned with existing Open3D ML ops.
4. **WS4 (`RaycastingScene::ComputeClosestPoints` on `SYCL:0`):** **Do NOT build a custom SYCL LBVH** without first evaluating HW ray-tracing alternatives (Level Zero RT vs Vulkan `VK_KHR_ray_query`). See §WS4 Technical Comparison below — **neither Level Zero RT nor Vulkan `VK_KHR_ray_query` natively supports exact closest-point queries**, so user decision is needed on whether to defer GPU `ComputeClosestPoints` or revisit a minimal BVH later.

---

## Toolchain Alignment (Minimal-Churn Recommendation)

**Verified state on this machine:**
- `/opt/intel/oneapi/2025.2` and `/opt/intel/oneapi/2025.3` (`icpx 2025.3.3`) both link **`libsycl.so.8`**.
- `/home/ssheorey/code/trellis.venv` already has `torch==2.13.0+xpu`, `open3d-xpu==0.20.0`, `dpcpp-cpp-rt==2026.0.0`, `onemkl-sycl-blas==2026.0.0`, `onemkl-sycl-lapack==2026.0.0` (**`libsycl.so.9`**), plus all TRELLIS.2 packages.
- Open3D's own `python/requirements_sycl.txt` is already pinned to **`2026.0.0`** (`libsycl.so.9`).
- The Intel APT repo (`https://apt.repos.intel.com/oneapi`) is already configured on this machine and provides `intel-oneapi-compiler-dpcpp-cpp=2026.0.0-947`.

| Option | Installs / Churn | ABI & Upstream Alignment |
| --- | --- | --- |
| **Option A (Recommended): Install oneAPI `2026.0.0` (`libsycl.so.9`) via `apt` + keep `trellis.venv` (`torch==2.13.0+xpu`)** | **1 `apt` install** (compiler + MKL/DPL/TBB devel `2026.0.0`); **0 venv reinstalls** | Exact match with `trellis.venv` (`torch==2.13.0+xpu`) AND upstream `python/requirements_sycl.txt` (`2026.0.0`) |
| **Option B: Keep oneAPI `2025.3` (`libsycl.so.8`) + downgrade `torch-xpu` (`2.5–2.9+xpu`)** | Requires new venv or downgrading `torch`, `torchvision`, `dpcpp-cpp-rt`, `onemkl-sycl-*`, `mkl`, `tbb`, and re-installing TRELLIS.2 deps | Diverges from `trellis.venv` and upstream `requirements_sycl.txt` (`2026.0.0`); older PyTorch XPU lacks Xe2/B70 fixes |

**Recommendation:** Use **Option A** — install oneAPI `2026.0.0` via `apt` and build Open3D directly against the existing `trellis.venv` (`torch==2.13.0+xpu`, `libsycl.so.9`).

---

## Workstreams at a Glance

| Priority | WS | Area | Verified State (`main` @ `2ce4f7e02`) | Target State | Effort | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **P0** | WS1 | Stability & PyTorch XPU Interop | `VtkUtils.cpp:90` reversed `memcpy`; `FillHoles` (& VTK filters) UAF; missing `sycl.synchronize()`; DLPack ignores stream sync | Fixed `VtkUtils` + `FillHoles` (& VTK wrappers); `sycl.synchronize()`; safe `kDLOneAPI` DLPack sync *(no `libtbb` change)* | Small | **Ready for approval** |
| **P0** | WS2 | `SparseConvSYCL` `fp16`/`bf16` & `allow_tf32` (Fwd + Bwd) | `float` only (`GemmSYCL`, `SparseConv{,BackpropFilter,Transpose}SYCL.h`, `TorchHelper.h`, `SparseConv{,Transpose}Ops.cpp`, `ReduceSubarraysSumSYCL`); 16×16×8 tile; `n % 4 != 0` falls back to IEEE fp32 | Native `fp16`, `bf16`, and verified/tuned `allow_tf32=True` XMX GEMM for **both forward and backward** (`SparseConv`, `SparseConvBackpropFilter`, `SparseConvTranspose`) | Medium | **Ready for approval** |
| **P1** | WS3 | Fused SYCL Sparse Hash Ops (`build_submanifold_neighbors_3d`, `sparse_grid_sample_3d`) | No fused submanifold neighbor builder or sparse trilinear grid sampler in `cpp/open3d/ml/`; `SYCLHashBackend.h` exists in `core/hashmap/SYCL/` | Single-kernel SYCL PyTorch ops on `c10::xpu::getCurrentXPUStream().queue()` reusing `SYCLHashBackend` primitives | Medium | **Ready for approval** |
| **P1** | WS4 | `RaycastingScene` on `SYCL:0` (`ComputeClosestPoints` HW RT evaluation) | `SYCLImpl::ComputeClosestPoints` throws `logic_error` (`:785`); neither Embree 4 SYCL, Level Zero RT, nor Vulkan `VK_KHR_ray_query` natively supports exact closest-point queries; `RaycastingScene.h:29` docs stale | See §WS4 comparison — recommend keeping Embree 4 SYCL for ray casting, updating stale docs, and deciding whether to keep CPU Embree for `ComputeClosestPoints` | Small / Decision | **Needs decision** |
| **P2** | WS5 | SYCL UV Texture Baking (`BakeVertexAttrTextures`) | CPU-only rasterizer (`TriangleMesh.cpp`) | *(On hold)* | Medium | **ON HOLD** |
| **P2** | WS6 | SYCL Mesh Decimation, Cleanup & Narrow-Band DC Remeshing | CPU-only VTK (`SimplifyQuadricDecimation`, `FillHoles`, `CreateIsosurfaces`) | *(On hold)* | High | **ON HOLD** |

---

## Detailed Workstream Plans (P0 & P1)

### WS1 — Stability & PyTorch XPU Interop (P0)

#### 1.1 Fix `VtkUtils.cpp` `memcpy` bug and `TriangleMesh::FillHoles` (and VTK filter) UAF
- **Exact files & lines:**
  - `cpp/open3d/t/geometry/VtkUtils.cpp:89-91` — **BUG:** `memcpy(array->GetVoidPointer(0), result.GetDataPtr(), ...)` has `dst` and `src` swapped! Must be `memcpy(result.GetDataPtr(), array->GetVoidPointer(0), ...)`.
  - `cpp/open3d/t/geometry/VtkUtils.cpp:446-510` (`CreateTriangleMeshFromVtkPolyData`, `CreateLineSetFromVtkPolyData`) & `VtkUtils.h:68-79` — default `copy = false` wraps `vtkDataArray` in a `core::Blob` keeping only `vtkSmartPointer<vtkDataArray>` alive, NOT the input Open3D `core::Blob` when the VTK array was created via `SetVoidArray(..., 1 /*dont delete*/)` (`VtkUtils.cpp:154`).
  - `cpp/open3d/t/geometry/TriangleMesh.cpp:834-846` (`FillHoles`), plus all other callers of `CreateVtkPolyDataFromGeometry(..., false)` + `Create{TriangleMesh,LineSet}FromVtkPolyData(...)`:
    - `TriangleMesh.cpp:677` (`ClipPlane`), `:715` (`SlicePlane`), `:737` (`SimplifyQuadricDecimation`), `:767` (`BooleanOperation`)
    - `VtkUtils.cpp:551, 562` (`ExtrudeRotation*`), `:598, 606` (`ExtrudeLinear*`), `:630` (`ComputeNormals`)
- **Implementation:**
  1. Fix `memcpy` argument order at `cpp/open3d/t/geometry/VtkUtils.cpp:90`.
  2. Pass `/*copy=*/true` to `CreateTriangleMeshFromVtkPolyData` / `CreateLineSetFromVtkPolyData` at the VTK filter return sites where input `polydata` was constructed with `copy=false`.
- **Tests:**
  - C++ (`cpp/tests/t/geometry/TriangleMesh.cpp`) + Python (`python/test/t/geometry/test_trianglemesh.py`): verify `copy=true` data integrity (catches `memcpy` regression) and `mesh = mesh.fill_holes(); gc.collect()` returns independent buffers (`new_ptr != orig_ptr`) with valid indices (`max < num_vertices`).

#### 1.2 Expose `open3d.core.sycl.synchronize(device=None)` & fix `kDLOneAPI` DLPack stream sync
- **Exact files & lines:**
  - `cpp/open3d/core/SYCLUtils.h:70-82`, `cpp/open3d/core/SYCLUtils.cpp:179-200` — add `void Synchronize()` and `void Synchronize(const Device& device)` (mirroring `CUDAUtils.{h,cpp}`).
  - `cpp/pybind/core/sycl_utils.cpp:17-78` — bind `m_sycl.def("synchronize", ..., "device"_a = py::none())` mirroring `cpp/pybind/core/cuda_utils.cpp:30-43`.
  - `cpp/pybind/core/tensor.cpp:574-620` (`to_dlpack` / `__dlpack__`) & `704-718` (`from_dlpack`) — synchronize Open3D's SYCL queue on `kDLOneAPI` export (respecting DLPack `stream` semantics: `stream=-1` skips sync; otherwise sync Open3D's queue for `tensor.GetDevice()`).
  - *(Note: `core::sy::SYCLScopedQueue` and `core::sy::GetQueue(device)` already exist in `SYCLContext.{h,cpp}` and `open3d_torch_ops` already runs on `c10::xpu::getCurrentXPUStream().queue()`.)*
- **Tests:**
  - C++ (`cpp/tests/core/SYCLUtils.cpp`) + Python (`python/test/core/test_sycl.py` or `test_tensor.py`): test `sycl.synchronize()`, `sycl.synchronize(Device("SYCL:0"))`, no-op on `CPU:0`, and `torch.xpu` ↔ `o3d.core.Tensor` DLPack round-trip without race.

*(Deferred / no-change: `libtbb.so` wheel packaging remains unchanged per user decision.)*

---

### WS2 — `SparseConvSYCL`: `allow_tf32`, Native `fp16` & `bf16` (Forward + Backward) (P0)

- **Exact files & lines:**
  - `cpp/open3d/ml/impl/GemmSYCL.{h,cpp}` — templatize `GemmColumnMajorSYCL` on element type `T` (`float`, `sycl::half`, `sycl::ext::oneapi::bfloat16`) for **both** `<ColumnMajor, ColumnMajor>` (forward & transpose) and `<ColumnMajor, RowMajor>` (backprop-filter).
  - `cpp/open3d/ml/impl/sparse_conv/SparseConvSYCL.h:133-145` — replace hardcoded `float*` with `const TFeat*` / `TOut*`.
  - `cpp/open3d/ml/impl/sparse_conv/SparseConvBackpropFilterSYCL.h:129-144` — replace hardcoded `float*` with `const TFeat*` / `TOut*`.
  - `cpp/open3d/ml/impl/sparse_conv/SparseConvTransposeSYCL.h:132-143` — replace hardcoded `float*` with `const TFeat*` / `TOut*`.
  - `cpp/open3d/ml/impl/sparse_conv/SparseConvSYCLKernels.cpp`:
    - `FillColumnSYCL` (`:72-87`): accumulate `local_sum` and `normalizer` in `float` so `sycl::reduce_over_group` always runs on `float` (accurate + supported for `fp16`/`bf16`), then cast to `TReal` on store.
    - `FillColumnTransposeSYCL` (`:153-214`): each work-group owns a unique `out_idx` (`out_column`), work-items stride over distinct `ic` (`lid + k * lsize`), and the `n_idx` loop is sequential per work-item — **zero concurrent writers** to `out_column[kernel_idx * in_channels + ic]`. Replace the unnecessary `sycl::atomic_ref<TReal>::fetch_add` (which is unsupported for 16-bit `half`/`bfloat16` in SYCL 2020) with `float`-accumulated read-modify-write (`out_column[idx] = TReal(float(out_column[idx]) + float(infeat))`) — faster and cleanly supports `float`, `sycl::half`, and `sycl::ext::oneapi::bfloat16`.
    - Instantiate both `FillColumnSYCL` and `FillColumnTransposeSYCL` for `sycl::half` and `sycl::ext::oneapi::bfloat16` (`(int32_t, uint8_t)` and `(int32_t, int16_t)`).
  - `cpp/open3d/ml/impl/continuous_conv/ContinuousConvSYCLKernels.{h,cpp}` (`MultiplyColumnsSYCL` used by `SparseConvTransposeSYCL.h:150`) — instantiate for `sycl::half` and `sycl::ext::oneapi::bfloat16` (compute multiply in `float`, cast to `T`).
  - `cpp/open3d/ml/impl/misc/ReduceSubarraysSumSYCL.h` + `cpp/open3d/ml/pytorch/misc/ReduceSubarraysSum{Ops,OpKernelSYCL}.cpp` — called by `SparseConvFunction::backward` (`SparseConvOps.cpp:189`) on `neighbors_importance` (`feat_dtype`). Accumulate in `float` inside `sycl::reduce_over_group` for `sycl::half` / `sycl::ext::oneapi::bfloat16` and add `at::Half` / `at::BFloat16` dispatch.
  - `cpp/open3d/ml/pytorch/TorchHelper.h:61-93` — add `ToTorchDtype<at::Half>()` (`torch::kFloat16`) and `ToTorchDtype<at::BFloat16>()` (`torch::kBFloat16`).
  - `cpp/open3d/ml/pytorch/sparse_conv/SparseConv{,BackpropFilter,Transpose}OpKernelSYCL.cpp` — instantiate for `at::Half` and `at::BFloat16` (casting pointers to `sycl::half*` / `sycl::ext::oneapi::bfloat16*` at the SYCL boundary).
  - `cpp/open3d/ml/pytorch/sparse_conv/SparseConvOps.cpp` (forward `:111` & backward `:217`) and `SparseConvTransposeOps.cpp` (forward & backward) — add `CALL(at::Half, ...)` and `CALL(at::BFloat16, ...)` under `BUILD_SYCL_MODULE`.
- **Implementation steps:**
  1. Benchmark & tune `allow_tf32=True` in `GemmColumnMajorSYCL` on B70 (evaluate `16×16×8` vs larger Xe2 tiles at `C = 64..1024, K = 27 * C`; check `IsTf32Aligned` fallback on final chunk `n % 4 != 0`).
  2. Templatize `GemmColumnMajorSYCL` for `float`, `sycl::half` (`cutlass::half_t`), and `sycl::ext::oneapi::bfloat16` (`cutlass::bfloat16_t`) on `cutlass::arch::IntelXe` / `OpClassTensorOp` (`ElementAccumulator = float`, `Alignment = 8`) with unaligned fallback (`Agnostic` / `OpMultiplyAdd` or fp32-cast) for both `<ColumnMajor, ColumnMajor>` and `<ColumnMajor, RowMajor>`.
  3. Update `SparseConv{,BackpropFilter,Transpose}SYCL.h`, `SparseConvSYCLKernels.cpp`, `ContinuousConvSYCLKernels.cpp`, `ReduceSubarraysSumSYCL.h`, `TorchHelper.h`, and PyTorch op kernels/dispatchers.
- **Test method:**
  - Python pytest (`python/test/ml_ops/test_sparse_conv.py`): test **forward + backward** (`loss.backward()` checking `filters.grad` and `inp_features.grad`) and `sparse_conv_transpose` in `fp32`, `tf32`, `fp16`, and `bf16` against `float64` CPU reference on aligned and unaligned shapes (`C = 64..1024`).
  - Benchmark B70 speedup vs `fp16 → fp32 → fp16` cast path.

---

### WS3 — Fused SYCL Sparse Hash PyTorch Ops (P1)

Replaces `flex_gemm` (`sparse_submanifold_conv3d` neighbor builder & `grid_sample_3d`) and `o-voxel` CUDA hashmap with two zero-copy SYCL PyTorch ops executing directly on `c10::xpu::getCurrentXPUStream().queue()`:

1. **`open3d.ml.torch.ops.build_submanifold_neighbors_3d(coords, kernel_size, dilation)`:**
   - **Files:** New `cpp/open3d/ml/impl/misc/SubmanifoldNeighborsSYCL.h` (reusing the wait-free linear-probing open-addressing hash design from `cpp/open3d/core/hashmap/SYCL/SYCLHashBackend.h` directly on `sycl::queue&`), `cpp/open3d/ml/pytorch/misc/SubmanifoldNeighborsOps.cpp` + `SubmanifoldNeighborsOpKernelSYCL.cpp` + CPU kernel, registered in `cpp/open3d/ml/pytorch/CMakeLists.txt`.
   - **Algorithm:** Insert `[N, 4]` `int32` `(batch, x, y, z)` coordinates into a power-of-two linear-probing table on `queue`, count valid neighbors per active voxel across `kD × kH × kW` (pass 1), exclusive prefix-sum into `neighbors_row_splits` (`int64`, length `N + 1`, with explicit barrier per `SYCLUtils.h:15-34`), and scatter `(neighbors_index: int32, neighbors_kernel_index: uint8)` (pass 2) — 100% on `xpu:0`, zero host transfers.

2. **`open3d.ml.torch.ops.sparse_grid_sample_3d(feats, coords, query_points, mode='trilinear')`:**
   - **Files:** New `cpp/open3d/ml/impl/misc/SparseGridSample3DSYCL.h` (combining trilinear weights from `cpp/open3d/ml/contrib/TrilinearDevoxelizeSYCL.h:55-92` with device-side hash lookup from `SubmanifoldNeighborsSYCL.h` / `SYCLHashBackend.h`), `cpp/open3d/ml/pytorch/misc/SparseGridSample3DOps.cpp` + `SparseGridSample3DOpKernelSYCL.cpp` + CPU kernel, registered in `cpp/open3d/ml/pytorch/CMakeLists.txt`.
   - **Algorithm:** Build hash table of `coords` → row index, then in a single `core::ParallelFor(queue, B * L, ...)` kernel probe all 8 surrounding voxel corners, compute normalized trilinear interpolation (ignoring empty voxels), and write `[B, L, C]` (`float`, `at::Half`, `at::BFloat16`) directly on `xpu:0`.

- **Test method:** Parity against dense `torch.nn.functional.conv3d` and dense `F.grid_sample` / CPU reference on `xpu:0` with `PYTORCH_DEBUG_XPU_FALLBACK=1` (0 fallbacks).

---

### WS4 — `RaycastingScene` on `SYCL:0`: HW Ray-Tracing Technical Comparison (P1)

**Core Technical Finding:** Hardware ray-tracing engines (Intel Xe Level Zero RTAS, Vulkan `VK_KHR_ray_query`, NVIDIA OptiX, DXR) keep their BVH node layout **opaque** and only expose **directional ray-intersection traversal** (`ray → triangle/AABB`), NOT **point-to-AABB / point-to-triangle closest-point traversal**.

| Alternative | HW `CastRays` / `TestOcclusions` | Native Exact `ComputeClosestPoints`? | Complexity & Open3D Fit |
| --- | --- | --- | --- |
| **1. Embree 4.4.0 SYCL (current Open3D `SYCLImpl`)** | **Already works** on `SYCL:0` (uses Intel Level Zero `ZE_extension_raytracing` / `zeRTASBuilderExp` under the hood via `rtcNewSYCLDevice` + `rtcTraversableIntersect1`). | **No** — Embree 4's `rtcPointQuery` / `rtcTraversablePointQuery` is CPU-only because Level Zero RTAS does not expose point-to-BVH traversal. | **0 new dependencies**; already built & tested in Open3D. |
| **2. Direct Level Zero RT (`ZE_extension_raytracing` / `zeRTASBuilderExp`)** | Redundant with Embree 4 SYCL (Embree already wraps Level Zero RTAS). | **No** — same hardware limitation: Level Zero RTAS only accelerates ray intersection, not point queries. | High (raw Level Zero RTAS C API + SPIR-V RT intrinsics) with **no benefit** over Embree 4 SYCL for `ComputeClosestPoints`. |
| **3. Switch Embree → Vulkan Compute (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`)** | Portable across Intel/NVIDIA/AMD via Vulkan `rayQueryEXT`. | **No** — `VK_KHR_ray_query` only traces directional rays; approximate multi-ray / fixed-radius workarounds either miss the true closest point or require iterative radius guessing. Exact closest-point in Vulkan still requires a **separate user-built BVH in SSBOs** traversed by a compute shader. | **Very High:** Open3D has **no** headless Vulkan compute/tensor backend (Vulkan is only embedded inside Filament GUI for rendering). Switching requires a new Vulkan compute device/command-buffer/SPIR-V shader stack + SYCL↔Vulkan external memory interop (`VK_KHR_external_memory_fd`) + shader compilation in CMake. |

#### Verdict & Recommended Path for WS4
- **Between Level Zero RT vs Vulkan vs Embree 4 SYCL:** **Keep Embree 4 SYCL** — it is dramatically simpler, already uses Level Zero HW RT under the hood for `CastRays`/`TestOcclusions`/`CountIntersections`/`ListIntersections`, and requires zero new GPU runtime/interop stack. Switching to Vulkan adds huge complexity without solving `ComputeClosestPoints`.
- **For `ComputeClosestPoints` (since custom SYCL LBVH is ruled out for now):**
  - **Recommended immediate WS4 scope (small & clean):**
    1. Update stale docstring in `cpp/open3d/t/geometry/RaycastingScene.h:29` (and Python pybind docs) to accurately document `SYCL:0` support for ray-casting methods (`CastRays`, `TestOcclusions`, `CountIntersections`, `ListIntersections`) and CPU-only status of `ComputeClosestPoints` / `ComputeDistance`.
    2. Keep `ComputeClosestPoints` on CPU Embree (already SIMD + TBB parallelized) for now — defer GPU `ComputeClosestPoints` unless profiling TRELLIS.2 shows CPU `ComputeClosestPoints` is a real bottleneck (at which point an in-tree BVH in SYCL/CUDA or an external GPU BVH library can be revisited).

---

## On Hold (P2 — Deferred)

- **WS5 — SYCL UV-Space Texture Baking (`BakeVertexAttrTextures`)**: Deferred until P0/P1 complete.
- **WS6 — SYCL Mesh Decimation, Cleanup & Narrow-Band Dual Contouring**: Deferred until P0/P1 complete.

---

## P0 / P1 Implementation Checklist (Completed)

- [x] **Env:** Built with oneAPI `2026.0.0` (`icpx 2026.0.0`, `libsycl.so.9`) matching `trellis.venv` (`torch==2.13.0+xpu`)
- [x] **WS1.1:** Fixed `VtkUtils.cpp:90` reversed `memcpy` + `FillHoles` (& VTK wrapper) `copy=true` UAF + C++/Python tests (`6/6` C++ tests, `7/7` VTK Python tests passed)
- [x] **WS1.2 (`libtbb.so`):** No change (deferred per user decision)
- [x] **WS1.3:** Added `sy::Synchronize` (`SYCLUtils.{h,cpp}`, `SYCLContext.{h,cpp}`) + `open3d.core.sycl.synchronize` (`sycl_utils.cpp`) + `kDLOneAPI` DLPack sync (`tensor.cpp`) + tests
- [x] **WS2:** Added native `fp16` (`sycl::half`/`at::Half`) & `bf16` (`sycl::ext::oneapi::bfloat16`/`at::BFloat16`) + verified `allow_tf32=True` across `GemmSYCL` (`<Col,Col>` & `<Col,Row>`), `SparseConv{,BackpropFilter,Transpose,TransposeBackpropFilter}SYCL`, `SparseConvSYCLKernels`, `ContinuousConvSYCLKernels`, `ReduceSubarraysSumSYCL`, `TorchHelper.h`, and PyTorch ops (`8/8` aligned+unaligned fwd+bwd tests + `sparse_conv_transpose` fp16/bf16 fwd+bwd passed on B70)
- [x] **WS3:** Implemented `build_submanifold_neighbors_3d` and `sparse_grid_sample_3d` (SYCL + CPU) reusing `SYCLHashBackend` + `SYCLScopedQueue` (`8/8` CPU+XPU tests passed on B70 with 0 XPU fallbacks)
- [x] **WS4:** Updated `RaycastingScene.h` & `raycasting_scene.cpp` docs for `SYCL:0` ray casting; kept `ComputeClosestPoints` on CPU Embree

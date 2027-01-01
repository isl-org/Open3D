// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "open3d/t/geometry/PointCloud.h"

#include <gmock/gmock.h>

#include <limits>
#include <numeric>

#include "core/CoreTest.h"
#include "open3d/core/EigenConverter.h"
#include "open3d/core/SYCLUtils.h"
#include "open3d/core/Tensor.h"
#include "open3d/data/Dataset.h"
#include "open3d/geometry/PointCloud.h"
#include "open3d/t/geometry/TriangleMesh.h"
#include "open3d/t/io/PointCloudIO.h"
#include "open3d/utility/FileSystem.h"
#include "tests/Tests.h"

namespace open3d {
namespace tests {

class PointCloudPermuteDevices : public PermuteDevicesWithSYCL {};
INSTANTIATE_TEST_SUITE_P(
        PointCloud,
        PointCloudPermuteDevices,
        testing::ValuesIn(PermuteDevicesWithSYCL::TestCases()));

class PointCloudPermuteDevicePairs : public PermuteDevicePairsWithSYCL {};
INSTANTIATE_TEST_SUITE_P(
        PointCloud,
        PointCloudPermuteDevicePairs,
        testing::ValuesIn(PointCloudPermuteDevicePairs::TestCases()));

TEST_P(PointCloudPermuteDevices, DefaultConstructor) {
    t::geometry::PointCloud pcd;

    // Inherited from Geometry3D.
    EXPECT_EQ(pcd.GetGeometryType(),
              t::geometry::Geometry::GeometryType::PointCloud);
    EXPECT_EQ(pcd.Dimension(), 3);

    // Public members.
    EXPECT_TRUE(pcd.IsEmpty());
    EXPECT_FALSE(pcd.HasPointPositions());
    EXPECT_FALSE(pcd.HasPointColors());
    EXPECT_FALSE(pcd.HasPointNormals());

    // Default device.
    EXPECT_EQ(pcd.GetDevice(), core::Device("CPU:0"));

    // ToString
    EXPECT_EQ(pcd.ToString(),
              "PointCloud on CPU:0 [0 points].\nAttributes: None.");
}

TEST_P(PointCloudPermuteDevices, ConstructFromPoints) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;
    core::Tensor points = core::Tensor::Ones({10, 3}, dtype, device);
    core::Tensor single_point = core::Tensor::Ones({3}, dtype, device);

    t::geometry::PointCloud pcd(points);
    EXPECT_TRUE(pcd.HasPointPositions());
    EXPECT_EQ(pcd.GetPointPositions().GetLength(), 10);
}

TEST_P(PointCloudPermuteDevices, SmoothLaplacianUnitCubeReference) {
    const core::Device device = GetParam();
    const core::Tensor points = core::Tensor::Init<double>({{0, 0, 0},
                                                            {1, 0, 0},
                                                            {0, 1, 0},
                                                            {1, 1, 0},
                                                            {0, 0, 1},
                                                            {1, 0, 1},
                                                            {0, 1, 1},
                                                            {1, 1, 1}},
                                                           device);
    const t::geometry::PointCloud pcd(points);
    const auto smoothed = pcd.SmoothLaplacian(1, 0.5, 7, true);

    // Same hand-derived unit-cube reference as the legacy smoothing test.
    const core::Tensor ref =
            core::Tensor::Init<double>({{2.0 / 7.0, 2.0 / 7.0, 2.0 / 7.0},
                                        {5.0 / 7.0, 2.0 / 7.0, 2.0 / 7.0},
                                        {2.0 / 7.0, 5.0 / 7.0, 2.0 / 7.0},
                                        {5.0 / 7.0, 5.0 / 7.0, 2.0 / 7.0},
                                        {2.0 / 7.0, 2.0 / 7.0, 5.0 / 7.0},
                                        {5.0 / 7.0, 2.0 / 7.0, 5.0 / 7.0},
                                        {2.0 / 7.0, 5.0 / 7.0, 5.0 / 7.0},
                                        {5.0 / 7.0, 5.0 / 7.0, 5.0 / 7.0}},
                                       device);
    EXPECT_TRUE(smoothed.GetPointPositions().AllClose(ref, 1e-12, 1e-12));
}

TEST_P(PointCloudPermuteDevices, SmoothTaubinUnitCubeReference) {
    const core::Device device = GetParam();
    const t::geometry::PointCloud pcd(core::Tensor::Init<double>({{0, 0, 0},
                                                                  {1, 0, 0},
                                                                  {0, 1, 0},
                                                                  {1, 1, 0},
                                                                  {0, 0, 1},
                                                                  {1, 0, 1},
                                                                  {0, 1, 1},
                                                                  {1, 1, 1}},
                                                                 device));
    const auto smoothed = pcd.SmoothTaubin(1, 0.5, -0.53, 7, true);

    // The lambda and mu passes scale the centered cube by
    // (1 - 8 * 0.5 / 7) * (1 + 8 * 0.53 / 7).
    const core::Tensor ref = core::Tensor::Init<double>(
            {{0.155918367347, 0.155918367347, 0.155918367347},
             {0.844081632653, 0.155918367347, 0.155918367347},
             {0.155918367347, 0.844081632653, 0.155918367347},
             {0.844081632653, 0.844081632653, 0.155918367347},
             {0.155918367347, 0.155918367347, 0.844081632653},
             {0.844081632653, 0.155918367347, 0.844081632653},
             {0.155918367347, 0.844081632653, 0.844081632653},
             {0.844081632653, 0.844081632653, 0.844081632653}},
            device);
    EXPECT_TRUE(smoothed.GetPointPositions().AllClose(ref, 1e-11, 1e-11));
}

TEST_P(PointCloudPermuteDevices, SmoothMLSUnitCubeReference) {
    const core::Device device = GetParam();
    // A displaced 111 corner removes the perfect cube's repeated covariance
    // eigenvalues. Hybrid MLS uses exp(-squared_distance / radius^2).
    const t::geometry::PointCloud pcd(core::Tensor::Init<double>({{0, 0, 0},
                                                                  {1, 0, 0},
                                                                  {0, 1, 0},
                                                                  {1, 1, 0},
                                                                  {0, 0, 1},
                                                                  {1, 0, 1},
                                                                  {0, 1, 1},
                                                                  {1, 1, 1.25}},
                                                                 device));
    const auto smoothed = pcd.SmoothMLS(2.0, 8);

    const core::Tensor ref = core::Tensor::Init<double>(
            {{0.304746210477, 0.304746210477, -0.132659817770},
             {0.962061030395, -0.048714601256, 0.018144543922},
             {-0.048714601256, 0.962061030395, 0.018144543922},
             {0.502675138804, 0.502675138804, 0.192711663191},
             {0.464796679444, 0.464796679444, 0.665611708183},
             {1.134384696129, 0.172553365443, 0.895019947109},
             {0.172553365443, 1.134384696129, 0.895019947109},
             {0.830319771401, 0.830319771401, 1.373654459775}},
            device);
    EXPECT_TRUE(smoothed.GetPointPositions().AllClose(ref, 1e-6, 1e-6));
}

TEST_P(PointCloudPermuteDevices, SmoothBilateralUnitCubeReference) {
    const core::Device device = GetParam();
    t::geometry::PointCloud pcd(core::Tensor::Init<double>({{0, 0, 0},
                                                            {1, 0, 0},
                                                            {0, 1, 0},
                                                            {1, 1, 0},
                                                            {0, 0, 1},
                                                            {1, 0, 1},
                                                            {0, 1, 1},
                                                            {1, 1, 1}},
                                                           device));
    pcd.SetPointNormals(core::Tensor::Init<double>({{-1, -1, -1},
                                                    {1, -1, -1},
                                                    {-1, 1, -1},
                                                    {1, 1, -1},
                                                    {-1, -1, 1},
                                                    {1, -1, 1},
                                                    {-1, 1, 1},
                                                    {1, 1, 1}},
                                                   device));
    const auto smoothed = pcd.SmoothBilateral(2.0, 8, 1.0, 1.0);

    // Summing the hamming-distance weight groups at 000 gives
    // 0.298085265092; all other corners follow by symmetry.
    constexpr double low = 0.298085265092;
    constexpr double high = 1.0 - low;
    const core::Tensor ref = core::Tensor::Init<double>({{low, low, low},
                                                         {high, low, low},
                                                         {low, high, low},
                                                         {high, high, low},
                                                         {low, low, high},
                                                         {high, low, high},
                                                         {low, high, high},
                                                         {high, high, high}},
                                                        device);
    EXPECT_TRUE(smoothed.GetPointPositions().AllClose(ref, 1e-9, 1e-9));
}

TEST_P(PointCloudPermuteDevices, SmoothingBoundaryCases) {
    const core::Device device = GetParam();
    const t::geometry::PointCloud empty(
            core::Tensor::Empty({0, 3}, core::Float32, device));
    EXPECT_EQ(empty.SmoothMLS().GetPointPositions().GetLength(), 0);
    EXPECT_EQ(empty.SmoothLaplacian().GetPointPositions().GetLength(), 0);
    EXPECT_EQ(empty.SmoothTaubin().GetPointPositions().GetLength(), 0);
    EXPECT_EQ(empty.SmoothBilateral().GetPointPositions().GetLength(), 0);

    const core::Tensor two_points =
            core::Tensor::Init<float>({{0, 0, 0}, {1, 0, 0}}, device);
    const t::geometry::PointCloud pcd(two_points);
    EXPECT_TRUE(pcd.SmoothMLS(2.0, 2).GetPointPositions().AllClose(two_points,
                                                                   1e-6, 1e-6));
    EXPECT_TRUE(pcd.SmoothLaplacian(0).GetPointPositions().AllClose(
            two_points, 1e-6, 1e-6));
    EXPECT_TRUE(pcd.SmoothTaubin(0).GetPointPositions().AllClose(two_points,
                                                                 1e-6, 1e-6));
    EXPECT_ANY_THROW(pcd.SmoothBilateral(2.0, 2, 0.0, 1.0));
    EXPECT_ANY_THROW(pcd.SmoothBilateral(2.0, 2, 1.0, 0.0));
}

TEST_P(PointCloudPermuteDevices, SmoothingKernelsPreserveTensorAttributes) {
    const core::Device device = GetParam();
    const core::Tensor points = core::Tensor::Init<float>({{0, 0, 0},
                                                           {1, 0, 0},
                                                           {0, 1, 0},
                                                           {1, 1, 0},
                                                           {0, 0, 1},
                                                           {1, 0, 1},
                                                           {0, 1, 1},
                                                           {1, 1, 1}},
                                                          device);
    t::geometry::PointCloud pcd(points);
    pcd.SetPointAttr("labels",
                     core::Tensor::Arange(0, 8, 1, core::Int32, device));

    const auto mls = pcd.SmoothMLS(2.0, 8);
    EXPECT_EQ(mls.GetDevice(), device);
    EXPECT_FALSE(mls.HasPointNormals());
    EXPECT_TRUE(
            mls.GetPointAttr("labels").AllClose(pcd.GetPointAttr("labels")));

    const auto laplacian = pcd.SmoothLaplacian(1, 0.5, 7, true);
    const auto taubin = pcd.SmoothTaubin(1, 0.5, -0.53, 7, true);
    EXPECT_EQ(laplacian.GetDevice(), device);
    EXPECT_EQ(taubin.GetDevice(), device);
    EXPECT_TRUE(laplacian.GetPointAttr("labels").AllClose(
            pcd.GetPointAttr("labels")));
    EXPECT_TRUE(
            taubin.GetPointAttr("labels").AllClose(pcd.GetPointAttr("labels")));

    const auto bilateral = pcd.SmoothBilateral(2.0, 8, 0.5, 0.5);
    EXPECT_EQ(bilateral.GetDevice(), device);
    EXPECT_TRUE(bilateral.HasPointNormals());
    EXPECT_TRUE(bilateral.GetPointAttr("labels").AllClose(
            pcd.GetPointAttr("labels")));
}

TEST_P(PointCloudPermuteDevices, ConstructFromPointDict) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    core::Tensor points = core::Tensor::Ones({10, 3}, dtype, device);
    core::Tensor colors = core::Tensor::Ones({10, 3}, dtype, device) * 0.5;
    core::Tensor normals = core::Tensor::Ones({10, 3}, dtype, device) * 0.25;
    std::unordered_map<std::string, core::Tensor> point_dict{
            {"positions", points},
            {"colors", colors},
            {"normals", normals},
    };

    t::geometry::PointCloud pcd(point_dict);
    EXPECT_TRUE(pcd.HasPointPositions());
    EXPECT_TRUE(pcd.HasPointColors());
    EXPECT_TRUE(pcd.HasPointNormals());

    EXPECT_TRUE(pcd.GetPointPositions().AllClose(
            core::Tensor::Ones({10, 3}, dtype, device)));
    EXPECT_TRUE(pcd.GetPointColors().AllClose(
            core::Tensor::Ones({10, 3}, dtype, device) * 0.5));
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(
            core::Tensor::Ones({10, 3}, dtype, device) * 0.25));
}

TEST_P(PointCloudPermuteDevices, GetMinBound_GetMaxBound_GetCenter) {
    core::Device device = GetParam();
    t::geometry::PointCloud pcd(device);

    core::Tensor points = core::Tensor(std::vector<float>{1, 2, 3, 4, 5, 6},
                                       {2, 3}, core::Float32, device);
    pcd.SetPointPositions(points);

    EXPECT_FALSE(pcd.IsEmpty());
    EXPECT_TRUE(pcd.HasPointPositions());
    EXPECT_EQ(pcd.GetMinBound().ToFlatVector<float>(),
              std::vector<float>({1, 2, 3}));
    EXPECT_EQ(pcd.GetMaxBound().ToFlatVector<float>(),
              std::vector<float>({4, 5, 6}));
    EXPECT_EQ(pcd.GetCenter().ToFlatVector<float>(),
              std::vector<float>({2.5, 3.5, 4.5}));
}

TEST_P(PointCloudPermuteDevicePairs, CopyDevice) {
    core::Device dst_device;
    core::Device src_device;
    std::tie(dst_device, src_device) = GetParam();

    core::Dtype dtype = core::Float32;

    core::Tensor points = core::Tensor::Ones({2, 3}, dtype, src_device);
    core::Tensor colors = core::Tensor::Ones({2, 3}, dtype, src_device) * 2;
    core::Tensor labels = core::Tensor::Ones({2, 3}, dtype, src_device) * 3;

    t::geometry::PointCloud pcd(src_device);

    pcd.SetPointPositions(points);
    pcd.SetPointColors(colors);
    pcd.SetPointAttr("labels", labels);

    // Copy is created on the dst_device.
    t::geometry::PointCloud pcd_copy = pcd.To(dst_device, /*copy=*/true);

    EXPECT_EQ(pcd_copy.GetDevice(), dst_device);
    EXPECT_EQ(pcd_copy.GetPointPositions().GetDtype(),
              pcd.GetPointPositions().GetDtype());
}

TEST_P(PointCloudPermuteDevices, Copy) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    core::Tensor points = core::Tensor::Ones({2, 3}, dtype, device);
    core::Tensor colors = core::Tensor::Ones({2, 3}, dtype, device) * 2;
    core::Tensor labels = core::Tensor::Ones({2, 3}, dtype, device) * 3;

    t::geometry::PointCloud pcd(device);

    pcd.SetPointPositions(points);
    pcd.SetPointColors(colors);
    pcd.SetPointAttr("labels", labels);

    // Copy is on the same device as source.
    t::geometry::PointCloud pcd_copy = pcd.Clone();

    // Copy does not share the same memory with source (deep copy).
    EXPECT_FALSE(pcd_copy.GetPointPositions().IsSame(pcd.GetPointPositions()));
    EXPECT_FALSE(pcd_copy.GetPointColors().IsSame(pcd.GetPointColors()));
    EXPECT_FALSE(
            pcd_copy.GetPointAttr("labels").IsSame(pcd.GetPointAttr("labels")));

    // Copy has the same attributes and values as source.
    EXPECT_TRUE(pcd_copy.GetPointPositions().AllClose(pcd.GetPointPositions()));
    EXPECT_TRUE(pcd_copy.GetPointPositions().AllClose(pcd.GetPointPositions()));
    EXPECT_TRUE(pcd_copy.GetPointAttr("labels").AllClose(
            pcd.GetPointAttr("labels")));
    EXPECT_ANY_THROW(pcd_copy.GetPointNormals());
}

TEST_P(PointCloudPermuteDevices, Transform) {
    core::Device device = GetParam();

    core::Dtype dtype = core::Float32;
    t::geometry::PointCloud pcd(device);
    core::Tensor transformation(
            std::vector<float>{1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1},
            {4, 4}, dtype, device);

    pcd.SetPointPositions(
            core::Tensor(std::vector<float>{1, 1, 1}, {1, 3}, dtype, device));
    pcd.SetPointNormals(
            core::Tensor(std::vector<float>{1, 1, 1}, {1, 3}, dtype, device));
    pcd.Transform(transformation);
    EXPECT_EQ(pcd.GetPointPositions().ToFlatVector<float>(),
              std::vector<float>({3, 3, 2}));
    EXPECT_EQ(pcd.GetPointNormals().ToFlatVector<float>(),
              std::vector<float>({2, 2, 1}));
}

TEST_P(PointCloudPermuteDevices, Translate) {
    core::Device device = GetParam();
    t::geometry::PointCloud pcd(device);
    core::Tensor translation(std::vector<float>{10, 20, 30}, {3}, core::Float32,
                             device);

    // Relative.
    pcd.SetPointPositions(core::Tensor(std::vector<float>{0, 1, 2, 6, 7, 8},
                                       {2, 3}, core::Float32, device));
    pcd.Translate(translation, /*relative=*/true);
    EXPECT_EQ(pcd.GetPointPositions().ToFlatVector<float>(),
              std::vector<float>({10, 21, 32, 16, 27, 38}));

    // Non-relative.
    pcd.SetPointPositions(core::Tensor(std::vector<float>{0, 1, 2, 6, 7, 8},
                                       {2, 3}, core::Float32, device));
    pcd.Translate(translation, /*relative=*/false);
    EXPECT_EQ(pcd.GetPointPositions().ToFlatVector<float>(),
              std::vector<float>({7, 17, 27, 13, 23, 33}));
}

TEST_P(PointCloudPermuteDevices, Scale) {
    core::Device device = GetParam();
    t::geometry::PointCloud pcd(device);
    core::Tensor points =
            core::Tensor(std::vector<float>{0, 0, 0, 1, 1, 1, 2, 2, 2}, {3, 3},
                         core::Float32, device);
    pcd.SetPointPositions(points);
    core::Tensor center(std::vector<float>{1, 1, 1}, {3}, core::Float32,
                        device);
    float scale = 4;
    pcd.Scale(scale, center);
    EXPECT_EQ(points.ToFlatVector<float>(),
              std::vector<float>({-3, -3, -3, 1, 1, 1, 5, 5, 5}));
}

TEST_P(PointCloudPermuteDevices, Rotate) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;
    t::geometry::PointCloud pcd(device);
    core::Tensor rotation(std::vector<float>{1, 1, 0, 0, 1, 1, 0, 1, 0}, {3, 3},
                          dtype, device);
    core::Tensor center = core::Tensor::Ones({3}, dtype, device);

    pcd.SetPointPositions(
            core::Tensor(std::vector<float>{2, 2, 2}, {1, 3}, dtype, device));
    pcd.SetPointNormals(
            core::Tensor(std::vector<float>{1, 1, 1}, {1, 3}, dtype, device));

    pcd.Rotate(rotation, center);
    EXPECT_EQ(pcd.GetPointPositions().ToFlatVector<float>(),
              std::vector<float>({3, 3, 2}));
    EXPECT_EQ(pcd.GetPointNormals().ToFlatVector<float>(),
              std::vector<float>({2, 2, 1}));
}

// ---------------------------------------------------------------------------
// Gaussian splat transform tests
// ---------------------------------------------------------------------------

// Helper: build a minimal two-splat GS cloud with configurable SH data.
// Positions: [[0,0,0], [1,0,0]]
// scale: [[1,1,1], [1,1,1]] (linear, isotropic)
// rot: [[1,0,0,0], [1,0,0,0]] (identity quaternion, w-first)
// opacity: [[0], [0]]
// f_dc: [[0,0,0], [0,0,0]]
// f_rest: {2, Nc, 3} flattened row-major, where Nc = ((sh_degree+1)^2 - 1).
static t::geometry::PointCloud MakeGSSplatCloud(
        const std::vector<float>& f_rest_data = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1,
                                                 0, 0, 0, 1, 0, 0, 0, 1}) {
    core::Device cpu("CPU:0");
    const int64_t num_rest_coeffs =
            static_cast<int64_t>(f_rest_data.size() / (2 * 3));
    auto positions =
            core::Tensor::Init<float>({{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}}, cpu);
    auto scale =
            core::Tensor::Init<float>({{1.f, 1.f, 1.f}, {1.f, 1.f, 1.f}}, cpu);
    auto rot = core::Tensor::Init<float>(
            {{1.f, 0.f, 0.f, 0.f}, {1.f, 0.f, 0.f, 0.f}}, cpu);
    auto opacity = core::Tensor::Init<float>({{0.f}, {0.f}}, cpu);
    auto f_dc =
            core::Tensor::Init<float>({{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}}, cpu);
    auto f_rest = core::Tensor(f_rest_data, {2, num_rest_coeffs, 3},
                               core::Float32, cpu);

    t::geometry::PointCloud pcd(positions);
    pcd.SetPointAttr("scale", scale);
    pcd.SetPointAttr("rot", rot);
    pcd.SetPointAttr("opacity", opacity);
    pcd.SetPointAttr("f_dc", f_dc);
    pcd.SetPointAttr("f_rest", f_rest);
    return pcd;
}

TEST(GaussianSplatTransform, RotateProper90Z_UpdatesQuatAndSH) {
    // 90° rotation around Z: R = [[0,-1,0],[1,0,0],[0,0,1]]
    // Quaternion: (cos45°, 0, 0, sin45°) = (√2/2, 0, 0, √2/2)
    // IR degree-1 matrix for this R in (y,z,x) ordering:
    //   R1[i,j] = R[idx[i], idx[j]], idx={1,2,0}
    //   R1 = [[0,0,1],[0,1,0],[-1,0,0]]
    // Applied to old f_rest[n,0:3,c] = [c0, c1, c2]:
    //   new = R1 @ old = [c2, c1, -c0]
    auto pcd = MakeGSSplatCloud();

    core::Tensor R = core::Tensor::Init<float>(
            {{0.f, -1.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 0.f, 1.f}},
            core::Device("CPU:0"));
    auto center =
            core::Tensor::Zeros({3}, core::Float32, core::Device("CPU:0"));
    pcd.Rotate(R, center);

    // Quaternion: q_R * identity = q_R = (√2/2, 0, 0, √2/2)
    auto rot_data = pcd.GetPointAttr("rot").ToFlatVector<float>();
    const float s = static_cast<float>(std::sqrt(2.0) / 2.0);
    EXPECT_NEAR(rot_data[0], s, 1e-5f);    // w
    EXPECT_NEAR(rot_data[1], 0.f, 1e-5f);  // x
    EXPECT_NEAR(rot_data[2], 0.f, 1e-5f);  // y
    EXPECT_NEAR(rot_data[3], s, 1e-5f);    // z
    // Both splats have same rot, check second splat too.
    EXPECT_NEAR(rot_data[4], s, 1e-5f);

    // f_rest: old [1,0,0] per (k,c)=(0,R), (1,G), (2,B) → apply R1:
    // new[k=0,R] = old[k=2,R] = 0  (R1 row0 = [0,0,1] → picks k=2)
    // new[k=1,R] = old[k=1,R] = 0  (R1 row1 = [0,1,0])
    // new[k=2,R] = -old[k=0,R] = -1 (R1 row2 = [-1,0,0])
    // f_rest[n, k, c]: n=0, k=0,1,2, c=0(R),1(G),2(B)
    // Old f_rest for splat 0: [[1,0,0],[0,1,0],[0,0,1]]
    // After R1: [[0,0,1],[0,1,0],[-1,0,0]] @ [[1,0,0],[0,1,0],[0,0,1]]
    // row0: 0*[1,0,0] + 0*[0,1,0] + 1*[0,0,1] = [0,0,1]
    // row1: 0*[1,0,0] + 1*[0,1,0] + 0*[0,0,1] = [0,1,0]
    // row2: -1*[1,0,0] + 0*[0,1,0] + 0*[0,0,1] = [-1,0,0]
    auto f_rest_data = pcd.GetPointAttr("f_rest").ToFlatVector<float>();
    // Splat 0: f_rest[0,0,0..2] = [0,0,1], [0,1,0], [-1,0,0]
    EXPECT_NEAR(f_rest_data[0], 0.f, 1e-5f);   // [0,0,R]
    EXPECT_NEAR(f_rest_data[1], 0.f, 1e-5f);   // [0,0,G]
    EXPECT_NEAR(f_rest_data[2], 1.f, 1e-5f);   // [0,0,B]
    EXPECT_NEAR(f_rest_data[3], 0.f, 1e-5f);   // [0,1,R]
    EXPECT_NEAR(f_rest_data[4], 1.f, 1e-5f);   // [0,1,G]
    EXPECT_NEAR(f_rest_data[5], 0.f, 1e-5f);   // [0,1,B]
    EXPECT_NEAR(f_rest_data[6], -1.f, 1e-5f);  // [0,2,R]
    EXPECT_NEAR(f_rest_data[7], 0.f, 1e-5f);   // [0,2,G]
    EXPECT_NEAR(f_rest_data[8], 0.f, 1e-5f);   // [0,2,B]

    // Linear scales must be unchanged.
    auto scale_data = pcd.GetPointAttr("scale").ToFlatVector<float>();
    EXPECT_NEAR(scale_data[0], 1.f, 1e-5f);
    EXPECT_NEAR(scale_data[3], 1.f, 1e-5f);
}

TEST(GaussianSplatTransform, ScaleUniformUpdatesLinearScales) {
    auto pcd = MakeGSSplatCloud();
    auto rot_before = pcd.GetPointAttr("rot").Clone();
    auto f_rest_before = pcd.GetPointAttr("f_rest").Clone();
    auto opacity_before = pcd.GetPointAttr("opacity").Clone();

    double s = 3.0;
    auto center =
            core::Tensor::Zeros({3}, core::Float32, core::Device("CPU:0"));
    pcd.Scale(s, center);

    // Linear scales multiplied by 3.
    auto scale_data = pcd.GetPointAttr("scale").ToFlatVector<float>();
    for (float v : scale_data) {
        EXPECT_NEAR(v, 3.f, 1e-5f);
    }

    // Quaternion, SH, opacity unchanged.
    EXPECT_TRUE(pcd.GetPointAttr("rot").AllClose(rot_before, 1e-5, 1e-5));
    EXPECT_TRUE(pcd.GetPointAttr("f_rest").AllClose(f_rest_before, 1e-5, 1e-5));
    EXPECT_TRUE(
            pcd.GetPointAttr("opacity").AllClose(opacity_before, 1e-5, 1e-5));

    // Positions scaled: [0,0,0] stays, [1,0,0] → [3,0,0].
    auto pos_data = pcd.GetPointPositions().ToFlatVector<float>();
    EXPECT_NEAR(pos_data[0], 0.f, 1e-5f);
    EXPECT_NEAR(pos_data[3], 3.f, 1e-5f);
}

TEST(GaussianSplatTransform, ScaleNegativeUsesAbsValueAndNegatesOddSHDegrees) {
    std::vector<float> f_rest_data(2 * 15 * 3);
    std::iota(f_rest_data.begin(), f_rest_data.end(), 1.0f);
    auto pcd = MakeGSSplatCloud(f_rest_data);
    auto rot_before = pcd.GetPointAttr("rot").Clone();
    auto f_dc_before = pcd.GetPointAttr("f_dc").Clone();
    auto opacity_before = pcd.GetPointAttr("opacity").Clone();
    auto center =
            core::Tensor::Zeros({3}, core::Float32, core::Device("CPU:0"));
    // s = -2 means point inversion plus positive scaling. Linear scales use
    // |s| and odd-degree SH blocks (l = 1, 3) negate under -I.
    pcd.Scale(-2.0, center);

    auto scale_data = pcd.GetPointAttr("scale").ToFlatVector<float>();
    for (float v : scale_data) {
        EXPECT_NEAR(v, 2.f, 1e-5f);  // |−2| = 2
    }

    std::vector<float> expected = f_rest_data;
    for (int l : {1, 3}) {
        const int offset = l * l - 1;
        const int size_l = 2 * l + 1;
        for (int n = 0; n < 2; ++n) {
            for (int k = 0; k < size_l; ++k) {
                for (int c = 0; c < 3; ++c) {
                    expected[((n * 15) + offset + k) * 3 + c] *= -1.0f;
                }
            }
        }
    }
    core::Tensor expected_f_rest(expected, {2, 15, 3}, core::Float32,
                                 core::Device("CPU:0"));
    EXPECT_TRUE(
            pcd.GetPointAttr("f_rest").AllClose(expected_f_rest, 1e-5, 1e-5));
    EXPECT_TRUE(pcd.GetPointAttr("rot").AllClose(rot_before, 1e-5, 1e-5));
    EXPECT_TRUE(pcd.GetPointAttr("f_dc").AllClose(f_dc_before, 1e-5, 1e-5));
    EXPECT_TRUE(
            pcd.GetPointAttr("opacity").AllClose(opacity_before, 1e-5, 1e-5));

    auto pos_data = pcd.GetPointPositions().ToFlatVector<float>();
    EXPECT_NEAR(pos_data[0], 0.f, 1e-5f);
    EXPECT_NEAR(pos_data[3], -2.f, 1e-5f);
}

TEST_P(PointCloudPermuteDevices, NormalizeNormals) {
    core::Device device = GetParam();

    core::Tensor points = core::Tensor::Init<double>({{0, 0, 0},
                                                      {0, 0, 1},
                                                      {0, 1, 0},
                                                      {0, 1, 1},
                                                      {1, 0, 0},
                                                      {1, 0, 1},
                                                      {1, 1, 0}},
                                                     device);
    core::Tensor normals = core::Tensor::Init<double>({{2, 2, 2},
                                                       {1, 1, 1},
                                                       {-1, -1, -1},
                                                       {0, 0, 1},
                                                       {0, 1, 0},
                                                       {1, 0, 0},
                                                       {0, 0, 0}},
                                                      device);
    t::geometry::PointCloud pcd(points);
    pcd.SetPointNormals(normals);
    pcd.NormalizeNormals();
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(
            core::Tensor::Init<double>({{0.57735, 0.57735, 0.57735},
                                        {0.57735, 0.57735, 0.57735},
                                        {-0.57735, -0.57735, -0.57735},
                                        {0, 0, 1},
                                        {0, 1, 0},
                                        {1, 0, 0},
                                        {0, 0, 0}},
                                       device)));
}

TEST_P(PointCloudPermuteDevices, EstimateNormals) {
    core::Device device = GetParam();

    core::Tensor points = core::Tensor::Init<double>({{0, 0, 0},
                                                      {0, 0, 1},
                                                      {0, 1, 0},
                                                      {0, 1, 1},
                                                      {1, 0, 0},
                                                      {1, 0, 1},
                                                      {1, 1, 0},
                                                      {1, 1, 1}},
                                                     device);
    t::geometry::PointCloud pcd(points);

    // Estimate normals using Hybrid Search.
    pcd.EstimateNormals(4, 2.0);

    core::Tensor normals =
            core::Tensor::Init<double>({{0.57735, 0.57735, 0.57735},
                                        {-0.57735, -0.57735, 0.57735},
                                        {0.57735, -0.57735, 0.57735},
                                        {-0.57735, 0.57735, 0.57735},
                                        {-0.57735, 0.57735, 0.57735},
                                        {0.57735, -0.57735, 0.57735},
                                        {-0.57735, -0.57735, 0.57735},
                                        {0.57735, 0.57735, 0.57735}},
                                       device);

    EXPECT_TRUE(pcd.GetPointNormals().AllClose(normals, 1e-4, 1e-4));
    pcd.RemovePointAttr("normals");

    // Estimate normals using KNN Search.
    pcd.EstimateNormals(4);
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(normals, 1e-4, 1e-4));

    // Estimate normals using Radius Search.
    pcd.EstimateNormals(std::nullopt, 1.1);
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(normals, 1e-4, 1e-4));
}

TEST_P(PointCloudPermuteDevices, OrientNormalsToAlignWithDirection) {
    core::Device device = GetParam();

    core::Tensor points = core::Tensor::Init<double>({{0, 0, 0},
                                                      {0, 0, 1},
                                                      {0, 1, 0},
                                                      {0, 1, 1},
                                                      {1, 0, 0},
                                                      {1, 0, 1},
                                                      {1, 1, 0},
                                                      {1, 1, 1}},
                                                     device);
    t::geometry::PointCloud pcd(points);
    pcd.EstimateNormals(4);
    pcd.NormalizeNormals();
    double v = 1.0 / std::sqrt(3.0);
    pcd.OrientNormalsToAlignWithDirection(
            core::Tensor::Init<double>({0, 0, -1}, device));

    EXPECT_TRUE(pcd.GetPointNormals().AllClose(
            core::Tensor::Init<double>({{-v, -v, -v},
                                        {v, v, -v},
                                        {-v, v, -v},
                                        {v, -v, -v},
                                        {v, -v, -v},
                                        {-v, v, -v},
                                        {v, v, -v},
                                        {-v, -v, -v}},
                                       device)));

    // Test with normal norm == 0 case.
    pcd.SetPointPositions(core::Tensor::Init<double>({{10, 10, 10}}, device));
    pcd.SetPointNormals(core::Tensor::Init<double>({{0, 0, 0}}, device));
    pcd.OrientNormalsToAlignWithDirection(
            core::Tensor::Init<double>({0, 0, -1}, device));
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(
            core::Tensor::Init<double>({{0, 0, -1}}, device)));
}

TEST_P(PointCloudPermuteDevices, OrientNormalsTowardsCameraLocation) {
    core::Device device = GetParam();

    core::Tensor points = core::Tensor::Init<double>(
            {{0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {1, 1, 0}}, device);
    t::geometry::PointCloud pcd(points);
    pcd.EstimateNormals(4);
    pcd.NormalizeNormals();

    core::Tensor ref_normals = core::Tensor::Init<double>(
            {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}}, device);
    core::Tensor ref_normals_rev = core::Tensor::Init<double>(
            {{0, 0, -1}, {0, 0, -1}, {0, 0, -1}, {0, 0, -1}}, device);

    // Camera outside.
    pcd.OrientNormalsTowardsCameraLocation(
            core::Tensor::Init<double>({2, 3, 4}, device));
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(ref_normals));
    // Camera inside.
    pcd.OrientNormalsTowardsCameraLocation(
            core::Tensor::Init<double>({-2, -3, -4}, device));
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(ref_normals_rev));
    // Camera is on one of the points.
    pcd.SetPointPositions(core::Tensor::Init<double>({{0, 0, 0}}, device));
    pcd.SetPointNormals(core::Tensor::Init<double>({{0, 0, 0}}, device));
    pcd.OrientNormalsTowardsCameraLocation(
            core::Tensor::Init<double>({0, 0, 0}, device));
    EXPECT_TRUE(pcd.GetPointNormals().AllClose(
            core::Tensor::Init<double>({{0, 0, 1}}, device)));
}

TEST_P(PointCloudPermuteDevices, OrientNormalsConsistentTangentPlane) {
    core::Device device = GetParam();

    open3d::geometry::PointCloud pcd({
            {0, 0, 0},
            {0, 0, 1},
            {0, 1, 0},
            {0, 1, 1},
            {1, 0, 0},
            {1, 0, 1},
            {1, 1, 0},
            {1, 1, 1},
            {0.5, 0.5, -0.25},
            {0.5, 0.5, 1.25},
            {0.5, -0.25, 0.5},
            {0.5, 1.25, 0.5},
            {-0.25, 0.5, 0.5},
            {1.25, 0.5, 0.5},
    });

    // Hard-coded test.
    pcd.EstimateNormals(geometry::KDTreeSearchParamKNN(/*knn=*/4));
    double a = 0.57735;
    double b = 0.0927618;
    double c = 0.991358;

    t::geometry::PointCloud t_pcd =
            t::geometry::PointCloud::FromLegacy(pcd, core::Float64, device);

    t_pcd.OrientNormalsConsistentTangentPlane(4);
    EXPECT_TRUE(t_pcd.GetPointNormals().AllClose(
            core::Tensor::Init<double>({{-a, -a, -a},
                                        {-a, -a, a},
                                        {-a, a, -a},
                                        {-a, a, a},
                                        {a, -a, -a},
                                        {a, -a, a},
                                        {a, a, -a},
                                        {a, a, a},
                                        {-b, -b, -c},
                                        {-b, -b, c},
                                        {-b, -c, -b},
                                        {-b, c, -b},
                                        {-c, -b, -b},
                                        {c, -b, -b}},
                                       device)));
}

TEST_P(PointCloudPermuteDevices, FromLegacy) {
    core::Device device = GetParam();
    geometry::PointCloud legacy_pcd;
    legacy_pcd.points_ = std::vector<Eigen::Vector3d>{Eigen::Vector3d(0, 0, 0),
                                                      Eigen::Vector3d(0, 0, 0)};
    legacy_pcd.colors_ = std::vector<Eigen::Vector3d>{Eigen::Vector3d(1, 1, 1),
                                                      Eigen::Vector3d(1, 1, 1)};

    // Float32: vector3d will be converted to float32.
    core::Dtype dtype = core::Float32;
    t::geometry::PointCloud pcd =
            t::geometry::PointCloud::FromLegacy(legacy_pcd, dtype, device);
    EXPECT_TRUE(pcd.HasPointPositions());
    EXPECT_TRUE(pcd.HasPointColors());
    EXPECT_FALSE(pcd.HasPointNormals());
    EXPECT_TRUE(pcd.GetPointPositions().AllClose(
            core::Tensor::Zeros({2, 3}, dtype, device)));
    EXPECT_TRUE(pcd.GetPointColors().AllClose(
            core::Tensor::Ones({2, 3}, dtype, device)));

    // Float64 case.
    dtype = core::Float64;
    pcd = t::geometry::PointCloud::FromLegacy(legacy_pcd, dtype, device);
    EXPECT_TRUE(pcd.HasPointPositions());
    EXPECT_TRUE(pcd.HasPointColors());
    EXPECT_FALSE(pcd.HasPointNormals());
    EXPECT_TRUE(pcd.GetPointPositions().AllClose(
            core::Tensor::Zeros({2, 3}, dtype, device)));
    EXPECT_TRUE(pcd.GetPointColors().AllClose(
            core::Tensor::Ones({2, 3}, dtype, device)));
}

TEST_P(PointCloudPermuteDevices, ToLegacy) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    t::geometry::PointCloud pcd({
            {"positions", core::Tensor::Ones({2, 3}, dtype, device)},
            {"colors", core::Tensor::Ones({2, 3}, dtype, device) * 2},
    });

    geometry::PointCloud legacy_pcd = pcd.ToLegacy();
    EXPECT_TRUE(legacy_pcd.HasPoints());
    EXPECT_TRUE(legacy_pcd.HasColors());
    EXPECT_FALSE(legacy_pcd.HasNormals());
    EXPECT_EQ(legacy_pcd.points_.size(), 2);
    EXPECT_EQ(legacy_pcd.colors_.size(), 2);
    EXPECT_EQ(legacy_pcd.normals_.size(), 0);
    ExpectEQ(legacy_pcd.points_,
             std::vector<Eigen::Vector3d>{Eigen::Vector3d(1, 1, 1),
                                          Eigen::Vector3d(1, 1, 1)});
    ExpectEQ(legacy_pcd.colors_,
             std::vector<Eigen::Vector3d>{Eigen::Vector3d(2, 2, 2),
                                          Eigen::Vector3d(2, 2, 2)});
}

TEST_P(PointCloudPermuteDevices, Getters) {
    using ::testing::AnyOf;
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    t::geometry::PointCloud pcd({
            {"positions", core::Tensor::Ones({2, 3}, dtype, device)},
            {"colors", core::Tensor::Ones({2, 3}, dtype, device) * 2},
            {"labels", core::Tensor::Ones({2, 3}, dtype, device) * 3},
    });

    EXPECT_TRUE(pcd.GetPointPositions().AllClose(
            core::Tensor::Ones({2, 3}, dtype, device)));
    EXPECT_TRUE(pcd.GetPointColors().AllClose(
            core::Tensor::Ones({2, 3}, dtype, device) * 2));
    EXPECT_TRUE(pcd.GetPointAttr("labels").AllClose(
            core::Tensor::Ones({2, 3}, dtype, device) * 3));
    EXPECT_ANY_THROW(pcd.GetPointNormals());

    // Const getters. (void)tl gets rid of the unused variables warning.
    EXPECT_NO_THROW(const core::Tensor& tl = pcd.GetPointPositions(); (void)tl);
    EXPECT_NO_THROW(const core::Tensor& tl = pcd.GetPointColors(); (void)tl);
    EXPECT_NO_THROW(const core::Tensor& tl = pcd.GetPointAttr("labels");
                    (void)tl);
    EXPECT_ANY_THROW(const core::Tensor& tl = pcd.GetPointNormals(); (void)tl);

    // ToString
    std::string text = "PointCloud on " + device.ToString() +
                       " [2 points (Float32)].\nAttributes: ";
    EXPECT_THAT(pcd.ToString(),  // Compiler dependent output
                AnyOf(text + "colors (dtype = Float32, shape = {2, 3}), labels "
                             "(dtype = Float32, shape = {2, 3}).",
                      text + "labels (dtype = Float32, shape = (2, 3)), colors "
                             "(dtype = Float32, shape = {2, 3})."));
}

TEST_P(PointCloudPermuteDevices, Setters) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    core::Tensor points = core::Tensor::Ones({2, 3}, dtype, device);
    core::Tensor colors = core::Tensor::Ones({2, 3}, dtype, device) * 2;
    core::Tensor labels = core::Tensor::Ones({2, 3}, dtype, device) * 3;

    t::geometry::PointCloud pcd(device);

    pcd.SetPointPositions(points);
    pcd.SetPointColors(colors);
    pcd.SetPointAttr("labels", labels);

    EXPECT_TRUE(pcd.GetPointPositions().AllClose(
            core::Tensor::Ones({2, 3}, dtype, device)));
    EXPECT_TRUE(pcd.GetPointColors().AllClose(
            core::Tensor::Ones({2, 3}, dtype, device) * 2));
    EXPECT_TRUE(pcd.GetPointAttr("labels").AllClose(
            core::Tensor::Ones({2, 3}, dtype, device) * 3));
    EXPECT_ANY_THROW(pcd.GetPointNormals());

    // Mismatched device should throw an exception. This test is only
    // effective if device is a CUDA device.
    core::Device cpu_device = core::Device("CPU:0");
    if (cpu_device != device) {
        core::Tensor cpu_points = core::Tensor::Ones({2, 3}, dtype, cpu_device);
        core::Tensor cpu_colors =
                core::Tensor::Ones({2, 3}, dtype, cpu_device) * 2;
        core::Tensor cpu_labels =
                core::Tensor::Ones({2, 3}, dtype, cpu_device) * 3;

        EXPECT_ANY_THROW(pcd.SetPointPositions(cpu_points));
        EXPECT_ANY_THROW(pcd.SetPointColors(cpu_colors));
        EXPECT_ANY_THROW(pcd.SetPointAttr("labels", cpu_labels));
    }
}

TEST_P(PointCloudPermuteDevices, Append) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    core::Tensor points = core::Tensor::Ones({2, 3}, dtype, device);
    core::Tensor colors = core::Tensor::Ones({2, 3}, dtype, device);
    core::Tensor labels = core::Tensor::Ones({2, 3}, dtype, device);

    t::geometry::PointCloud pcd(device);

    pcd.SetPointPositions(points);
    pcd.SetPointColors(colors);

    t::geometry::PointCloud pcd2(device);

    pcd2 = pcd.Clone();
    pcd2.SetPointAttr("labels", labels);

    // Here pcd2 is being added to pcd, therefore it must have all the
    // attributes present in pcd and the resulting pointcloud will contain the
    // attributes of pcd only.
    t::geometry::PointCloud pcd3(device);
    pcd3 = pcd + pcd2;

    EXPECT_TRUE(pcd3.GetPointPositions().AllClose(
            core::Tensor::Ones({4, 3}, dtype, device)));
    EXPECT_TRUE(pcd3.GetPointColors().AllClose(
            core::Tensor::Ones({4, 3}, dtype, device)));

    EXPECT_ANY_THROW(pcd3.GetPointAttr("labels"));

    // pcd2 has an extra attribute "labels" which is missing in pcd, therefore
    // adding pcd to pcd2 will throw an error for missing attribute "labels"
    EXPECT_ANY_THROW(pcd2 + pcd);
}

TEST_P(PointCloudPermuteDevices, Has) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    t::geometry::PointCloud pcd(device);
    EXPECT_FALSE(pcd.HasPointPositions());
    EXPECT_FALSE(pcd.HasPointColors());
    EXPECT_FALSE(pcd.HasPointAttr("labels"));

    pcd.SetPointPositions(core::Tensor::Ones({10, 3}, dtype, device));
    EXPECT_TRUE(pcd.HasPointPositions());

    // Different size.
    pcd.SetPointColors(core::Tensor::Ones({5, 3}, dtype, device));
    EXPECT_FALSE(pcd.HasPointColors());

    // Same size.
    pcd.SetPointColors(core::Tensor::Ones({10, 3}, dtype, device));
    EXPECT_TRUE(pcd.HasPointColors());
}

TEST_P(PointCloudPermuteDevices, RemovePointAttr) {
    core::Device device = GetParam();
    core::Dtype dtype = core::Float32;

    t::geometry::PointCloud pcd({
            {"positions", core::Tensor::Ones({2, 3}, dtype, device)},
            {"colors", core::Tensor::Ones({2, 3}, dtype, device) * 2},
            {"labels", core::Tensor::Ones({2, 3}, dtype, device) * 3},
    });

    EXPECT_NO_THROW(pcd.GetPointAttr("labels"));
    pcd.RemovePointAttr("labels");
    EXPECT_ANY_THROW(pcd.GetPointAttr("labels"));

    // Not allowed to delete "positions" attribute.
    EXPECT_ANY_THROW(pcd.RemovePointAttr("positions"));
}

TEST_P(PointCloudPermuteDevices, CreateFromRGBDImage) {
    using ::testing::ElementsAre;
    using ::testing::UnorderedElementsAreArray;

    core::Device device = GetParam();
    float depth_scale = 1000.f, depth_max = 3.f;
    int stride = 1;
    core::Tensor im_depth =
            core::Tensor::Init<uint16_t>({{1000, 0}, {1000, 1000}}, device);
    core::Tensor im_color =
            core::Tensor::Init<float>({{{0.0, 0.0, 0.0}, {0.2, 0.2, 0.2}},
                                       {{0.1, 0.1, 0.1}, {0.3, 0.3, 0.3}}},
                                      device);
    core::Tensor intrinsics = core::Tensor::Init<float>(
            {{10, 0, 1}, {0, 10, 1}, {0, 0, 1}}, device);
    core::Tensor extrinsics = core::Tensor::Eye(4, core::Float32, device);
    t::geometry::PointCloud pcd_ref(
            {{"positions",
              core::Tensor::Init<float>(
                      {{-0.1, -0.1, 1.0}, {0.0, -0.1, 1.0}, {0.0, 0.0, 1.0}},
                      device)},
             {"colors",
              core::Tensor::Init<float>(
                      {{0.0, 0.0, 0.0}, {0.1, 0.1, 0.1}, {0.3, 0.3, 0.3}},
                      device)},
             {"normals",
              core::Tensor::Init<float>(
                      {{0.0, 0.0, 0.0}, {0.1, 0.1, 0.1}, {0.3, 0.3, 0.3}},
                      device)}});

    // UnProject, no normals
    const bool with_normals = false;
    t::geometry::PointCloud pcd_out =
            t::geometry::PointCloud::CreateFromRGBDImage(
                    t::geometry::RGBDImage(im_color, im_depth), intrinsics,
                    extrinsics, depth_scale, depth_max, stride, with_normals);

    EXPECT_THAT(pcd_out.GetPointPositions().GetShape(), ElementsAre(3, 3));
    // Unordered check since output point cloud order is non-deterministic
    EXPECT_THAT(pcd_out.GetPointPositions().ToFlatVector<float>(),
                UnorderedElementsAreArray(
                        pcd_ref.GetPointPositions().ToFlatVector<float>()));
    EXPECT_TRUE(pcd_out.HasPointColors());
    EXPECT_THAT(pcd_out.GetPointColors().GetShape(), ElementsAre(3, 3));
    EXPECT_THAT(pcd_out.GetPointColors().ToFlatVector<float>(),
                UnorderedElementsAreArray(
                        pcd_ref.GetPointColors().ToFlatVector<float>()));
    EXPECT_FALSE(pcd_out.HasPointNormals());
}

TEST_P(PointCloudPermuteDevices, CreateFromRGBDOrDepthImageWithNormals) {
    core::Device device = GetParam();
    if (device.IsSYCL()) GTEST_SKIP() << "Not Implemented!";

    if (!t::geometry::Image::HAVE_IPP &&
        device.GetType() ==
                core::Device::DeviceType::CPU) {  // FilterBilateral on CPU
                                                  // needs IPP
        return;
    }

    core::Tensor extrinsics = core::Tensor::Eye(4, core::Float32, device);
    int stride = 1;
    float depth_scale = 10.f, depth_max = 2.5f;
    core::Tensor t_depth(
            std::vector<uint16_t>{1, 2,  3, 2, 1, 1, 3, 5, 3, 1, 1, 4, 7,
                                  4, 30, 1, 3, 5, 3, 1, 1, 2, 3, 2, 1},
            {5, 5, 1}, core::UInt16, device);
    core::Tensor t_color(
            std::vector<float>{0,   0,   0,   0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.1,
                               0.1, 0.1, 0.0, 0.0, 0.0, 0,   0,   0,   0.2, 0.2,
                               0.2, 0.4, 0.4, 0.4, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0,
                               0,   0,   0,   0.3, 0.3, 0.3, 0.6, 0.6, 0.6, 0.3,
                               0.3, 0.3, 0.9, 0.9, 0.9, 0,   0,   0,   0.2, 0.2,
                               0.2, 0.4, 0.4, 0.4, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0,
                               0,   0,   0,   0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.1,
                               0.1, 0.1, 0.0, 0.0, 0.0},
            {5, 5, 3}, core::Float32, device);
    core::Tensor intrinsics(
            std::vector<double>{1.f, 0.f, 2.f, 0.f, 1.f, 2.f, 0.f, 0.f, 1.f},
            {3, 3}, core::Float64, device);
    core::Tensor t_vertex_ref, t_color_ref, t_normal_ref;
    // CUDA has slightly different output due to NPP vs IPP differences.
    if (device.IsCUDA()) {
        t_vertex_ref =
                core::Tensor::Init<float>({{-0.288695, -0.288695, 0.144348},
                                           {-0.233266, -0.466531, 0.233266},
                                           {0.0, -0.555697, 0.277849},
                                           {-0.333081, -0.166541, 0.166541},
                                           {-0.299973, -0.299973, 0.299973},
                                           {-0.355337, 0.0, 0.177669},
                                           {-0.33346, 0.0, 0.33346},
                                           {-0.333081, 0.166541, 0.166541},
                                           {-0.299973, 0.299973, 0.299973}},
                                          device);
        t_color_ref = core::Tensor::Init<float>({{0.0, 0.0, 0.0},
                                                 {0.1, 0.1, 0.1},
                                                 {0.2, 0.2, 0.2},
                                                 {0.0, 0.0, 0.0},
                                                 {0.2, 0.2, 0.2},
                                                 {0.0, 0.0, 0.0},
                                                 {0.3, 0.3, 0.3},
                                                 {0.0, 0.0, 0.0},
                                                 {0.2, 0.2, 0.2}},
                                                device);
        t_normal_ref =
                core::Tensor::Init<float>({{0.941573, 0.329163, 0.071364},
                                           {0.333815, 0.462634, -0.821302},
                                           {-0.318447, 0.404408, -0.857348},
                                           {0.984687, 0.138649, -0.105676},
                                           {0.24427, 0.134471, -0.960338},
                                           {0.980499, -0.140229, -0.137689},
                                           {0.226005, -0.132954, -0.965010},
                                           {0.941147, -0.325299, 0.0917771},
                                           {0.289271, -0.453489, -0.843012}},
                                          device);
    } else {
        t_vertex_ref =
                core::Tensor::Init<float>({{-0.292137, -0.292137, 0.146069},
                                           {-0.230743, -0.461487, 0.230743},
                                           {0.0, -0.569164, 0.284582},
                                           {-0.353444, -0.176722, 0.176722},
                                           {-0.277117, -0.277117, 0.277117},
                                           {-0.399304, 0.0, 0.199652},
                                           {-0.353444, 0.176722, 0.176722},
                                           {-0.277117, 0.277117, 0.277117}},
                                          device);
        t_color_ref = core::Tensor::Init<float>({{0.0, 0.0, 0.0},
                                                 {0.1, 0.1, 0.1},
                                                 {0.2, 0.2, 0.2},
                                                 {0.0, 0.0, 0.0},
                                                 {0.2, 0.2, 0.2},
                                                 {0.0, 0.0, 0.0},
                                                 {0.0, 0.0, 0.0},
                                                 {0.2, 0.2, 0.2}},
                                                device);
        t_normal_ref =
                core::Tensor::Init<float>({{0.886676, 0.419108, 0.195331},
                                           {0.351009, 0.310485, -0.883398},
                                           {-0.303793, 0.183558, -0.934888},
                                           {0.878084, 0.27837, -0.389203},
                                           {0.209566, 0.0993332, -0.972736},
                                           {0.687868, -0.266128, -0.675287},
                                           {0.854888, -0.495199, -0.154739},
                                           {0.238257, -0.29284, -0.926001}},
                                          device);
    }
    t::geometry::Image im_depth{t_depth}, im_color{t_color};

    // with normals: go through CreateVertexMap() and CreateNormalMap()
    const bool with_normals = true;
    // test without color
    t::geometry::PointCloud pcd_out =
            t::geometry::PointCloud::CreateFromDepthImage(
                    im_depth, intrinsics, extrinsics, depth_scale, depth_max,
                    stride, with_normals);

    EXPECT_TRUE(pcd_out.GetPointPositions().AllClose(t_vertex_ref));
    EXPECT_TRUE(pcd_out.HasPointNormals());
    EXPECT_TRUE(pcd_out.GetPointNormals().AllClose(t_normal_ref));
    EXPECT_FALSE(pcd_out.HasPointColors());

    // test with color
    pcd_out = t::geometry::PointCloud::CreateFromRGBDImage(
            t::geometry::RGBDImage(im_color, im_depth), intrinsics, extrinsics,
            depth_scale, depth_max, stride, with_normals);

    EXPECT_TRUE(pcd_out.GetPointPositions().AllClose(t_vertex_ref));
    EXPECT_TRUE(pcd_out.HasPointColors());
    EXPECT_TRUE(pcd_out.GetPointColors().AllClose(t_color_ref));
    EXPECT_TRUE(pcd_out.HasPointNormals());
    EXPECT_TRUE(pcd_out.GetPointNormals().AllClose(t_normal_ref));
}

TEST_P(PointCloudPermuteDevices, ProjectToDepthImage) {
    core::Device device = GetParam();
    if (device.IsSYCL()) GTEST_SKIP() << "Not Implemented!";

    const int width = 8, height = 8;
    float depth_scale = 1.f, depth_max = 10.f;
    core::Tensor positions = core::Tensor::Init<float>(
            {{0.f, 0.f, 1.f}, {0.1f, 0.1f, 1.f}}, device);
    t::geometry::PointCloud pcd(positions);
    core::Tensor intrinsics = core::Tensor::Init<double>(
            {{10., 0., 4.}, {0., 10., 4.}, {0., 0., 1.}}, device);
    core::Tensor extrinsics = core::Tensor::Eye(4, core::Float64, device);

    t::geometry::Image depth_img = pcd.ProjectToDepthImage(
            width, height, intrinsics, extrinsics, depth_scale, depth_max);

    EXPECT_EQ(depth_img.AsTensor().GetShape(),
              core::SizeVector({height, width, 1}));
    std::vector<float> depth_flat = depth_img.AsTensor().ToFlatVector<float>();
    EXPECT_GT(*std::max_element(depth_flat.begin(), depth_flat.end()), 0.f);
}

TEST_P(PointCloudPermuteDevices, ProjectToRGBDImage) {
    using ::testing::ElementsAre;

    core::Device device = GetParam();
    if (device.IsSYCL()) GTEST_SKIP() << "Not Implemented!";

    const int width = 8, height = 8;
    float depth_scale = 1.f, depth_max = 10.f;
    core::Tensor positions = core::Tensor::Init<float>(
            {{0.f, 0.f, 1.f}, {0.1f, 0.f, 1.f}, {0.f, 0.1f, 1.f}}, device);
    core::Tensor colors = core::Tensor::Init<float>(
            {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}}, device);
    t::geometry::PointCloud pcd(device);
    pcd.SetPointPositions(positions);
    pcd.SetPointColors(colors);
    core::Tensor intrinsics = core::Tensor::Init<double>(
            {{10., 0., 4.}, {0., 10., 4.}, {0., 0., 1.}}, device);
    core::Tensor extrinsics = core::Tensor::Eye(4, core::Float64, device);

    t::geometry::RGBDImage rgbd = pcd.ProjectToRGBDImage(
            width, height, intrinsics, extrinsics, depth_scale, depth_max);

    EXPECT_THAT(rgbd.depth_.AsTensor().GetShape(),
                ElementsAre(height, width, 1));
    EXPECT_THAT(rgbd.color_.AsTensor().GetShape(),
                ElementsAre(height, width, 3));
    std::vector<float> depth_flat =
            rgbd.depth_.AsTensor().ToFlatVector<float>();
    std::vector<float> color_flat =
            rgbd.color_.AsTensor().ToFlatVector<float>();
    EXPECT_GT(*std::max_element(depth_flat.begin(), depth_flat.end()), 0.f);
    EXPECT_GT(*std::max_element(color_flat.begin(), color_flat.end()), 0.f);
}

TEST_P(PointCloudPermuteDevices, SelectByMask) {
    core::Device device = GetParam();

    const t::geometry::PointCloud pcd_small(
            core::Tensor::Init<float>({{0.1, 0.3, 0.9},
                                       {0.9, 0.2, 0.4},
                                       {0.3, 0.6, 0.8},
                                       {0.2, 0.4, 0.2}},
                                      device));
    const core::Tensor boolean_mask =
            core::Tensor::Init<bool>({true, false, false, true}, device);

    const auto pcd_select = pcd_small.SelectByMask(boolean_mask, false);
    EXPECT_TRUE(
            pcd_select.GetPointPositions().AllClose(core::Tensor::Init<float>(
                    {{0.1, 0.3, 0.9}, {0.2, 0.4, 0.2}}, device)));

    const auto pcd_select_invert = pcd_small.SelectByMask(boolean_mask, true);
    EXPECT_TRUE(pcd_select_invert.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0.9, 0.2, 0.4}, {0.3, 0.6, 0.8}},
                                      device)));
}

TEST_P(PointCloudPermuteDevices, SelectByIndex) {
    core::Device device = GetParam();

    const t::geometry::PointCloud pcd_small(
            core::Tensor::Init<float>({{0.1, 0.3, 0.9},
                                       {0.9, 0.2, 0.4},
                                       {0.3, 0.6, 0.8},
                                       {0.2, 0.4, 0.2}},
                                      device));
    // Test indices without duplicated value.
    const core::Tensor indices = core::Tensor::Init<int64_t>({0, 3}, device);

    const auto pcd_select = pcd_small.SelectByIndex(indices, false);
    EXPECT_TRUE(
            pcd_select.GetPointPositions().AllClose(core::Tensor::Init<float>(
                    {{0.1, 0.3, 0.9}, {0.2, 0.4, 0.2}}, device)));

    const auto pcd_select_invert = pcd_small.SelectByIndex(indices, true);
    EXPECT_TRUE(pcd_select_invert.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0.9, 0.2, 0.4}, {0.3, 0.6, 0.8}},
                                      device)));

    // Test indices with duplicated value.
    const core::Tensor duplicated_indices =
            core::Tensor::Init<int64_t>({0, 0, 3, 3}, device);

    const auto pcd_select_no_remove =
            pcd_small.SelectByIndex(duplicated_indices, false, false);
    EXPECT_TRUE(pcd_select_no_remove.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0.1, 0.3, 0.9},
                                       {0.1, 0.3, 0.9},
                                       {0.2, 0.4, 0.2},
                                       {0.2, 0.4, 0.2}},
                                      device)));

    const auto pcd_select_remove =
            pcd_small.SelectByIndex(duplicated_indices, false, true);
    EXPECT_TRUE(pcd_select_remove.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0.1, 0.3, 0.9}, {0.2, 0.4, 0.2}},
                                      device)));

    const auto pcd_select_invert_no_remove =
            pcd_small.SelectByIndex(duplicated_indices, true, false);
    EXPECT_TRUE(pcd_select_invert_no_remove.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0.9, 0.2, 0.4}, {0.3, 0.6, 0.8}},
                                      device)));

    const auto pcd_select_invert_remove =
            pcd_small.SelectByIndex(duplicated_indices, true, true);
    EXPECT_TRUE(pcd_select_invert_remove.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0.9, 0.2, 0.4}, {0.3, 0.6, 0.8}},
                                      device)));
}

TEST_P(PointCloudPermuteDevices, VoxelDownSample) {
    core::Device device = GetParam();
    if (core::sy::IsCPUDevice(device)) GTEST_SKIP();

    // Value test
    t::geometry::PointCloud pcd_small(
            core::Tensor::Init<float>({{0.1, 0.3, 0.9},
                                       {0.9, 0.2, 0.4},
                                       {0.3, 0.6, 0.8},
                                       {0.2, 0.4, 0.2}},
                                      device));
    auto pcd_small_down = pcd_small.VoxelDownSample(1);
    EXPECT_TRUE(pcd_small_down.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0.375, 0.375, 0.575}}, device)));
}

TEST_P(PointCloudPermuteDevices, UniformDownSample) {
    core::Device device = GetParam();

    // Value test.
    t::geometry::PointCloud pcd_small(core::Tensor::Init<float>({{0, 0, 0},
                                                                 {1, 0, 0},
                                                                 {2, 0, 0},
                                                                 {3, 0, 0},
                                                                 {4, 0, 0},
                                                                 {5, 0, 0},
                                                                 {6, 0, 0},
                                                                 {7, 0, 0}},
                                                                device));
    auto pcd_small_down = pcd_small.UniformDownSample(3);
    EXPECT_TRUE(pcd_small_down.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{0, 0, 0}, {3, 0, 0}, {6, 0, 0}},
                                      device)));
}

TEST_P(PointCloudPermuteDevices, RandomDownSample) {
    core::Device device = GetParam();

    // Value test.
    t::geometry::PointCloud pcd_small(core::Tensor::Init<float>({{0, 0, 0},
                                                                 {1, 0, 0},
                                                                 {2, 0, 0},
                                                                 {3, 0, 0},
                                                                 {4, 0, 0},
                                                                 {5, 0, 0},
                                                                 {6, 0, 0},
                                                                 {7, 0, 0}},
                                                                device));
    auto pcd_small_down = pcd_small.RandomDownSample(0.5);
    EXPECT_TRUE(pcd_small_down.GetPointPositions().GetLength() == 4);
}

TEST_P(PointCloudPermuteDevices, FarthestPointDownSample) {
    core::Device device = GetParam();

    // Value test.
    t::geometry::PointCloud pcd_small(
            core::Tensor::Init<float>({{0, 2.0, 0},
                                       {1.0, 1.5, 0},
                                       {0, 1.0, 0},
                                       {1.0, 1.0, 0},
                                       {0, 0, 1.0},
                                       {1.0, 0, 1.0},
                                       {0, 1.0, 1.0},
                                       {1.0, 1.0, 1.5}},
                                      device));

    auto pcd_small_down = pcd_small.FarthestPointDownSample(4);
    auto expected = core::Tensor::Init<float>(
            {{0, 2.0, 0}, {1.0, 1.0, 0}, {1.0, 0, 1.0}, {0, 1.0, 1.0}}, device);

    auto pcd_small_down_2 = pcd_small.FarthestPointDownSample(4, 4);
    auto expected_2 = core::Tensor::Init<float>(
            {{0, 2.0, 0}, {1.0, 1.0, 0}, {0, 0, 1.0}, {1.0, 1.0, 1.5}}, device);

    EXPECT_TRUE(pcd_small_down.GetPointPositions().AllClose(expected));
    EXPECT_TRUE(pcd_small_down_2.GetPointPositions().AllClose(expected_2));
}

TEST_P(PointCloudPermuteDevices, RemoveRadiusOutliers) {
    core::Device device = GetParam();

    const t::geometry::PointCloud pcd_small(
            core::Tensor::Init<float>({{1.0, 1.0, 1.0},
                                       {1.1, 1.1, 1.1},
                                       {1.2, 1.2, 1.2},
                                       {1.3, 1.3, 1.3},
                                       {5.0, 5.0, 5.0},
                                       {5.1, 5.1, 5.1}},
                                      device));

    t::geometry::PointCloud output_pcd;
    core::Tensor selected_boolean_mask;
    std::tie(output_pcd, selected_boolean_mask) =
            pcd_small.RemoveRadiusOutliers(3, 0.5);

    EXPECT_TRUE(output_pcd.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{1.0, 1.0, 1.0},
                                       {1.1, 1.1, 1.1},
                                       {1.2, 1.2, 1.2},
                                       {1.3, 1.3, 1.3}},
                                      device)));
}

TEST_P(PointCloudPermuteDevices, RemoveStatisticalOutliers) {
    core::Device device = GetParam();

    data::PCDPointCloud sample_pcd_data;
    geometry::PointCloud pcd_legacy;
    io::ReadPointCloud(sample_pcd_data.GetPath(), pcd_legacy);

    auto down_pcd = pcd_legacy.VoxelDownSample(0.02);
    auto res = down_pcd->RemoveStatisticalOutliers(20, 2.0);

    t::geometry::PointCloud pcd = t::geometry::PointCloud::FromLegacy(
            *down_pcd, core::Float64, device);
    auto res_t = pcd.RemoveStatisticalOutliers(20, 2.0);
    EXPECT_TRUE(std::get<0>(res_t).GetPointPositions().AllClose(
            core::eigen_converter::EigenVector3dVectorToTensor(
                    std::get<0>(res)->points_, core::Float64, device)));
}

TEST_P(PointCloudPermuteDevices, RemoveDuplicatedPoints) {
    core::Device device = GetParam();
    if (core::sy::IsCPUDevice(device)) GTEST_SKIP();

    const t::geometry::PointCloud pcd_small(
            core::Tensor::Init<float>({{1.0, 1.0, 1.0},
                                       {1.0, 1.0, 1.0},
                                       {1.1, 1.1, 1.1},
                                       {1.1, 1.1, 1.1},
                                       {1.2, 1.2, 1.2},
                                       {1.3, 1.3, 1.3}},
                                      device));

    t::geometry::PointCloud output_pcd;
    core::Tensor selected_boolean_mask;
    std::tie(output_pcd, selected_boolean_mask) =
            pcd_small.RemoveDuplicatedPoints();

    EXPECT_TRUE(output_pcd.GetPointPositions().AllClose(
            core::Tensor::Init<float>({{1.0, 1.0, 1.0},
                                       {1.1, 1.1, 1.1},
                                       {1.2, 1.2, 1.2},
                                       {1.3, 1.3, 1.3}},
                                      device)));
}

TEST_P(PointCloudPermuteDevices, RemoveNonFinitePoints) {
    core::Device device = GetParam();

    const t::geometry::PointCloud pcd_small(core::Tensor::Init<float>(
            {{std::numeric_limits<float>::infinity(), 1.0, 1.0},
             {1.1, 1.1, 1.1},
             {-std::numeric_limits<float>::infinity(), 1.2, 1.2},
             {1.3, 1.3, 1.3},
             {std::numeric_limits<float>::quiet_NaN(), 5.0, 5.0},
             {5.1, 5.1, 5.1}},
            device));

    t::geometry::PointCloud output_pcd;
    core::Tensor selected_boolean_mask;
    // Remove NaN and Inf.
    std::tie(output_pcd, selected_boolean_mask) =
            pcd_small.RemoveNonFinitePoints(true, true);
    EXPECT_TRUE(
            output_pcd.GetPointPositions().AllClose(core::Tensor::Init<float>(
                    {{1.1, 1.1, 1.1}, {1.3, 1.3, 1.3}, {5.1, 5.1, 5.1}},
                    device)));
    EXPECT_TRUE(selected_boolean_mask.AllClose(core::Tensor::Init<bool>(
            {false, true, false, true, false, true}, device)));

    // 2. Remove NaN only.
    std::tie(output_pcd, selected_boolean_mask) =
            pcd_small.RemoveNonFinitePoints(true, false);
    EXPECT_TRUE(selected_boolean_mask.AllClose(core::Tensor::Init<bool>(
            {true, true, true, true, false, true}, device)));

    // 3. Remove Inf only.
    std::tie(output_pcd, selected_boolean_mask) =
            pcd_small.RemoveNonFinitePoints(false, true);
    EXPECT_TRUE(selected_boolean_mask.AllClose(core::Tensor::Init<bool>(
            {false, true, false, true, true, true}, device)));

    // 4. Return original pcd.
    std::tie(output_pcd, selected_boolean_mask) =
            pcd_small.RemoveNonFinitePoints(false, false);
    EXPECT_TRUE(selected_boolean_mask.AllClose(core::Tensor::Init<bool>(
            {true, true, true, true, true, true}, device)));
}

TEST_P(PointCloudPermuteDevices, HiddenPointRemoval) {
    core::Device device = GetParam();

    t::geometry::PointCloud pcd;
    data::PLYPointCloud pointcloud_ply;
    t::io::ReadPointCloud(pointcloud_ply.GetPath(), pcd);
    EXPECT_EQ(pcd.GetPointPositions().GetLength(), 196133);

    // Hard-coded test
    pcd = pcd.To(device);
    t::geometry::TriangleMesh mesh;
    core::Tensor pt_map;
    std::tie(mesh, pt_map) = pcd.HiddenPointRemoval(
            core::Tensor::Init<double>({0, 0, 5}, device), 5 * 100);

    EXPECT_TRUE(mesh.GetVertexPositions().AllClose(
            pcd.SelectByIndex(pt_map).GetPointPositions()));
    EXPECT_EQ(mesh.GetVertexPositions().GetLength(), 24581);
}

TEST_P(PointCloudPermuteDevices, PaintUniformColor) {
    core::Device device = GetParam();

    t::geometry::PointCloud pcd_small(
            core::Tensor::Init<double>({{1.0, 1.0, 1.0},
                                        {1.1, 1.1, 1.1},
                                        {1.2, 1.2, 1.2},
                                        {5.1, 5.1, 5.1}},
                                       device));

    const core::Tensor color =
            core::Tensor::Init<float>({0.5, 2.3, -1.3}, device);

    t::geometry::PointCloud output_pcd = pcd_small.PaintUniformColor(color);

    EXPECT_TRUE(output_pcd.GetPointColors().AllClose(
            core::Tensor::Init<float>({{0.5, 1.0, 0.0},
                                       {0.5, 1.0, 0.0},
                                       {0.5, 1.0, 0.0},
                                       {0.5, 1.0, 0.0}},
                                      device)));
}

TEST_P(PointCloudPermuteDevices, ClusterDBSCAN) {
    core::Device device = GetParam();

    t::geometry::PointCloud pcd;
    data::PLYPointCloud pointcloud_ply;
    t::io::ReadPointCloud(pointcloud_ply.GetPath(), pcd);
    EXPECT_EQ(pcd.GetPointPositions().GetLength(), 196133);

    // Hard-coded test
    pcd = pcd.To(device);
    core::Tensor cluster = pcd.ClusterDBSCAN(0.02, 10, false);

    cluster = cluster.To(core::Device("CPU:0"));
    EXPECT_EQ(cluster.GetDtype(), core::Int32);
    EXPECT_EQ(cluster.GetLength(), 196133);
    std::unordered_set<int> cluster_set(
            cluster.GetDataPtr<int>(),
            cluster.GetDataPtr<int>() + cluster.GetLength());
    EXPECT_EQ(cluster_set.size(), 11);
    int cluster_sum = cluster.Sum({0}).Item<int>();
    EXPECT_EQ(cluster_sum, 398580);
}

TEST_P(PointCloudPermuteDevices, SegmentPlane) {
    core::Device device = GetParam();

    t::geometry::PointCloud pcd;
    data::PCDPointCloud pointcloud_ply;
    t::io::ReadPointCloud(pointcloud_ply.GetPath(), pcd);
    EXPECT_EQ(pcd.GetPointPositions().GetLength(), 113662);

    // Hard-coded test
    pcd = pcd.To(device);
    core::Tensor plane_model;
    core::Tensor inliers;
    std::tie(plane_model, inliers) = pcd.SegmentPlane(0.01, 3, 1000);
    EXPECT_TRUE(plane_model.AllClose(
            core::Tensor::Init<double>({-0.06, -0.10, 0.99, -1.06}, device),
            0.1, 0.1));

    std::tie(plane_model, inliers) = pcd.SegmentPlane(0.01, 10, 1000);
    EXPECT_TRUE(plane_model.AllClose(
            core::Tensor::Init<double>({-0.06, -0.10, 0.99, -1.06}, device),
            0.1, 0.1));
}

TEST_P(PointCloudPermuteDevices, ComputeConvexHull) {
    core::Device device = GetParam();

    t::geometry::PointCloud pcd(device);
    t::geometry::TriangleMesh mesh(device);

    // Needs at least 4 points
    pcd.SetPointPositions(core::Tensor({0, 3}, core::Float32, device));
    EXPECT_ANY_THROW(pcd.ComputeConvexHull());
    pcd.SetPointPositions(core::Tensor::Init<float>({{0, 0, 0}}, device));
    EXPECT_ANY_THROW(pcd.ComputeConvexHull());
    pcd.SetPointPositions(
            core::Tensor::Init<float>({{0, 0, 0}, {0, 0, 1}}, device));
    EXPECT_ANY_THROW(pcd.ComputeConvexHull());
    pcd.SetPointPositions(core::Tensor::Init<float>(
            {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}}, device));
    EXPECT_ANY_THROW(pcd.ComputeConvexHull());

    // Degenerate input
    pcd.SetPointPositions(core::Tensor::Init<float>(
            {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, device));
    EXPECT_ANY_THROW(pcd.ComputeConvexHull());
    // Allow adding random noise to fix the degenerate input
    EXPECT_NO_THROW(pcd.ComputeConvexHull(true));

    // Hard-coded test
    pcd.SetPointPositions(core::Tensor::Init<double>(
            {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {1, 0, 0}}, device));
    mesh = pcd.ComputeConvexHull();
    auto point_indices = mesh.GetVertexAttr("point_indices");
    EXPECT_EQ(point_indices.GetDtype(), core::Int32);
    EXPECT_EQ(point_indices.ToFlatVector<int>(),
              std::vector<int>({2, 3, 0, 1}));
    EXPECT_TRUE(mesh.GetVertexPositions().AllEqual(
            pcd.GetPointPositions().IndexGet({point_indices.To(core::Int64)})));

    // Hard-coded test
    pcd.SetPointPositions(core::Tensor::Init<double>({{0.5, 0.5, 0.5},
                                                      {0, 0, 0},
                                                      {0, 0, 1},
                                                      {0, 1, 0},
                                                      {0, 1, 1},
                                                      {1, 0, 0},
                                                      {1, 0, 1},
                                                      {1, 1, 0},
                                                      {1, 1, 1}},
                                                     device));
    mesh = pcd.ComputeConvexHull();
    point_indices = mesh.GetVertexAttr("point_indices");
    EXPECT_EQ(point_indices.ToFlatVector<int>(),
              std::vector<int>({7, 3, 1, 5, 6, 2, 8, 4}));
    EXPECT_TRUE(mesh.GetVertexPositions().AllEqual(
            pcd.GetPointPositions().IndexGet({point_indices.To(core::Int64)})));
    ExpectEQ(mesh.GetTriangleIndices().ToFlatVector<int>(),
             std::vector<int>{1, 0, 2,  //
                              0, 3, 2,  //
                              3, 4, 2,  //
                              4, 5, 2,  //
                              0, 4, 3,  //
                              4, 0, 6,  //
                              7, 1, 2,  //
                              5, 7, 2,  //
                              7, 0, 1,  //
                              0, 7, 6,  //
                              4, 7, 5,  //
                              7, 4, 6});
}

TEST(PointCloudMetrics, NormalConsistencyAndPercentiles) {
    auto box = t::geometry::TriangleMesh::CreateBox();
    core::Tensor pos = box.GetVertexPositions();
    t::geometry::PointCloud pcd1(pos.Clone());
    t::geometry::PointCloud pcd2(pos * 1.1f);

    // Without normals, NormalConsistency must throw.
    EXPECT_ANY_THROW(
            pcd1.ComputeMetrics(pcd2, {t::geometry::Metric::NormalConsistency}));

    // Empty percentiles preserve backward-compatible output length.
    t::geometry::MetricParameters params_default;
    params_default.fscore_radius = {0.01f, 0.11f, 0.15f, 0.18f};
    auto m_default = pcd1.ComputeMetrics(
            pcd2,
            {t::geometry::Metric::ChamferDistance,
             t::geometry::Metric::HausdorffDistance,
             t::geometry::Metric::FScore},
            params_default);
    EXPECT_EQ(m_default.GetLength(), 6);

    // Percentiles append [p1, p2, ...] after base metric for CD & HD.
    t::geometry::MetricParameters params_pct;
    params_pct.percentiles = {50.0f, 100.0f};
    auto m_pct = pcd1.ComputeMetrics(
            pcd2,
            {t::geometry::Metric::ChamferDistance,
             t::geometry::Metric::HausdorffDistance},
            params_pct);
    // 8 vertices shifted by (0, 0.1, 0.1, 0.1, 0.1*sqrt(2), 0.1*sqrt(2),
    // 0.1*sqrt(2), 0.1*sqrt(3)): p50 = 0.1 (idx 3), p100 = 0.1*sqrt(3).
    ASSERT_EQ(m_pct.GetLength(), 6);
    auto v = m_pct.ToFlatVector<float>();
    EXPECT_NEAR(v[0], m_default[0].Item<float>(), 1e-5f);  // CD mean
    EXPECT_NEAR(v[1], 0.2f, 1e-5f);                        // CD p50
    EXPECT_NEAR(v[2], 2.0f * v[3], 1e-5f);                 // CD p100 == 2*max
    EXPECT_NEAR(v[3], m_default[1].Item<float>(), 1e-5f);  // HD max
    EXPECT_NEAR(v[4], 0.1f, 1e-5f);                        // HD p50
    EXPECT_NEAR(v[5], v[3], 1e-5f);                        // HD p100 == max

    // Invalid percentiles (<=0, >100, NaN) throw.
    for (float bad : {0.0f, 100.1f, std::numeric_limits<float>::quiet_NaN()}) {
        t::geometry::MetricParameters bad_pct;
        bad_pct.percentiles = {bad};
        EXPECT_ANY_THROW(pcd1.ComputeMetrics(
                pcd2, {t::geometry::Metric::HausdorffDistance}, bad_pct));
    }

    // NormalConsistency: 1.0 on identical/antiparallel normals, 0.0 orthogonal.
    core::Tensor n_z = core::Tensor::Init<float>({{0, 0, 1},
                                                  {0, 0, 1},
                                                  {0, 0, 1},
                                                  {0, 0, 1},
                                                  {0, 0, 1},
                                                  {0, 0, 1},
                                                  {0, 0, 1},
                                                  {0, 0, 1}});
    pcd1.SetPointNormals(n_z.Clone());
    pcd2.SetPointNormals(n_z.Clone());
    auto nc_same = pcd1.ComputeMetrics(
            pcd2, {t::geometry::Metric::NormalConsistency});
    EXPECT_NEAR(nc_same[0].Item<float>(), 1.0f, 1e-5f);

    pcd2.SetPointNormals(-n_z);
    auto nc_anti = pcd1.ComputeMetrics(
            pcd2, {t::geometry::Metric::NormalConsistency});
    EXPECT_NEAR(nc_anti[0].Item<float>(), 1.0f, 1e-5f);

    core::Tensor n_x = core::Tensor::Init<float>({{1, 0, 0},
                                                  {1, 0, 0},
                                                  {1, 0, 0},
                                                  {1, 0, 0},
                                                  {1, 0, 0},
                                                  {1, 0, 0},
                                                  {1, 0, 0},
                                                  {1, 0, 0}});
    pcd2.SetPointNormals(n_x);
    auto nc_orth = pcd1.ComputeMetrics(
            pcd2, {t::geometry::Metric::NormalConsistency});
    EXPECT_NEAR(nc_orth[0].Item<float>(), 0.0f, 1e-5f);
}

}  // namespace tests
}  // namespace open3d

// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "open3d/pipelines/registration/Registration.h"

#include <tbb/global_control.h>

#include <random>

#include "open3d/geometry/PointCloud.h"
#include "open3d/pipelines/registration/TransformationEstimation.h"
#include "tests/Tests.h"

namespace open3d {
namespace tests {

TEST(Registration, DISABLED_ICPConvergenceCriteria) { NotImplemented(); }

TEST(Registration, DISABLED_Destructor) { NotImplemented(); }

TEST(Registration, DISABLED_Constructor) { NotImplemented(); }

TEST(Registration, DISABLED_MemberData) { NotImplemented(); }

TEST(Registration, DISABLED_RANSACConvergenceCriteria) { NotImplemented(); }

TEST(Registration, DISABLED_RegistrationResult) { NotImplemented(); }

TEST(Registration, DISABLED_EvaluateRegistration) { NotImplemented(); }

TEST(Registration, DISABLED_RegistrationICP) { NotImplemented(); }

TEST(Registration, DISABLED_TransformationEstimationPointToPoint) {
    NotImplemented();
}

TEST(Registration, DISABLED_RegistrationRANSACBasedOnCorrespondence) {
    NotImplemented();
}

TEST(Registration, DISABLED_RegistrationRANSACBasedOnFeatureMatching) {
    NotImplemented();
}

TEST(Registration, DISABLED_GetInformationMatrixFromPointClouds) {
    NotImplemented();
}

// Legacy ICP must give bit-identical results across repeated runs and thread
// counts. That needs deterministic parallel reductions (#7644).
TEST(Registration, RegistrationICPIsRepeatable) {
    std::mt19937 gen(0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 0.05);
    std::vector<Eigen::Vector3d> pts(20000);
    for (auto& p : pts) {
        p = Eigen::Vector3d(60 * uni(gen), 30 * uni(gen), 10 * uni(gen));
    }
    geometry::PointCloud target(pts);
    target.EstimateNormals();
    std::vector<Eigen::Vector3d> sub;
    for (size_t i = 0; i < pts.size(); i += 8) {
        sub.push_back(pts[i] +
                      Eigen::Vector3d(noise(gen), noise(gen), noise(gen)));
    }
    geometry::PointCloud source(sub);
    Eigen::Matrix4d init = Eigen::Matrix4d::Identity();
    init.block<3, 1>(0, 3) = Eigen::Vector3d(0.3, -0.2, 0.1);

    auto run = [&](int threads) {
        tbb::global_control limit(tbb::global_control::max_allowed_parallelism,
                                  threads);
        return pipelines::registration::RegistrationICP(
                source, target, 2.0, init,
                pipelines::registration::TransformationEstimationPointToPlane(),
                pipelines::registration::ICPConvergenceCriteria(1e-6, 1e-6,
                                                                30));
    };

    const auto ref = run(8);
    for (int i = 0; i < 10; ++i) {
        for (int threads : {1, 2, 8}) {
            const auto res = run(threads);
            // Exact equality on purpose, not ExpectEQ.
            EXPECT_TRUE(res.transformation_ == ref.transformation_);
            EXPECT_EQ(res.inlier_rmse_, ref.inlier_rmse_);
            EXPECT_EQ(res.fitness_, ref.fitness_);
        }
    }
}

}  // namespace tests
}  // namespace open3d

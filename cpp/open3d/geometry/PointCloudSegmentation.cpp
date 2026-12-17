// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <tbb/parallel_for.h>
#include <tbb/spin_mutex.h>
#include <tbb/spin_rw_mutex.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <numeric>
#include <unordered_set>

#include "open3d/geometry/PointCloud.h"
#include "open3d/geometry/TriangleMesh.h"
#include "open3d/utility/Logging.h"
#include "open3d/utility/Random.h"

namespace open3d {
namespace geometry {

/// \class RandomSampler
///
/// \brief Helper class for random sampling
template <typename T>
class RandomSampler {
public:
    explicit RandomSampler(const std::size_t total_size)
        : dist(0, total_size - 1) {}

    std::vector<T> operator()(std::size_t sample_size) {
        std::vector<T> indices;
        indices.reserve(sample_size);

        std::scoped_lock lock(utility::random::GetMutex());
        while (indices.size() < sample_size) {
            const T idx = dist(utility::random::GetEngine());
            // Well, this is slow. But typically the sample_size is small.
            if (std::find(indices.begin(), indices.end(), idx) ==
                indices.end()) {
                indices.emplace_back(idx);
            }
        }

        return indices;
    }

private:
    std::uniform_int_distribution<T> dist;
};

/// \class RANSACResult
///
/// \brief Stores the current best result in the RANSAC algorithm.
class RANSACResult {
public:
    RANSACResult() : fitness_(0), inlier_rmse_(0) {}
    ~RANSACResult() {}

    bool IsBetterRANSACThan(const RANSACResult &other) {
        // Treat fitness values that agree to within a small tolerance as
        // a tie, so the inlier RMSE decides between them. Comparing two
        // doubles with == only triggers the tie-break when the values are
        // bit-identical, which is fragile once fitness is computed from
        // floating-point quantities.
        const double kFitnessEpsilon = 1e-8;
        return fitness_ > other.fitness_ ||
               (std::abs(fitness_ - other.fitness_) < kFitnessEpsilon &&
                inlier_rmse_ < other.inlier_rmse_);
    }

public:
    double fitness_;
    double inlier_rmse_;
};

// Calculates the number of inliers given a list of points and a plane model,
// and the total squared point-to-plane distance.
// These numbers are then used to evaluate how well the plane model fits the
// given points.
RANSACResult EvaluateRANSACBasedOnDistance(
        const std::vector<Eigen::Vector3d> &points,
        const Eigen::Vector4d plane_model,
        std::vector<size_t> &inliers,
        double distance_threshold) {
    RANSACResult result;

    double error = 0;
    for (size_t idx = 0; idx < points.size(); ++idx) {
        Eigen::Vector4d point(points[idx](0), points[idx](1), points[idx](2),
                              1);
        double distance = std::abs(plane_model.dot(point));

        if (distance < distance_threshold) {
            error += distance * distance;
            inliers.emplace_back(idx);
        }
    }

    size_t inlier_num = inliers.size();
    if (inlier_num == 0) {
        result.fitness_ = 0;
        result.inlier_rmse_ = 0;
    } else {
        result.fitness_ = (double)inlier_num / (double)points.size();
        result.inlier_rmse_ = std::sqrt(error / (double)inlier_num);
    }
    return result;
}

// Find the plane such that the summed squared distance from the
// plane to all points is minimized.
//
// Reference:
// https://www.ilikebigbits.com/2015_03_04_plane_from_points.html
Eigen::Vector4d GetPlaneFromPoints(const std::vector<Eigen::Vector3d> &points,
                                   const std::vector<size_t> &inliers) {
    Eigen::Vector3d centroid(0, 0, 0);
    for (size_t idx : inliers) {
        centroid += points[idx];
    }
    centroid /= double(inliers.size());

    double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;

    for (size_t idx : inliers) {
        Eigen::Vector3d r = points[idx] - centroid;
        xx += r(0) * r(0);
        xy += r(0) * r(1);
        xz += r(0) * r(2);
        yy += r(1) * r(1);
        yz += r(1) * r(2);
        zz += r(2) * r(2);
    }

    double det_x = yy * zz - yz * yz;
    double det_y = xx * zz - xz * xz;
    double det_z = xx * yy - xy * xy;

    Eigen::Vector3d abc;
    if (det_x > det_y && det_x > det_z) {
        abc = Eigen::Vector3d(det_x, xz * yz - xy * zz, xy * yz - xz * yy);
    } else if (det_y > det_z) {
        abc = Eigen::Vector3d(xz * yz - xy * zz, det_y, xy * xz - yz * xx);
    } else {
        abc = Eigen::Vector3d(xy * yz - xz * yy, xy * xz - yz * xx, det_z);
    }

    double norm = abc.norm();
    // Return invalid plane if the points don't span a plane.
    if (norm == 0) {
        return Eigen::Vector4d(0, 0, 0, 0);
    }
    abc /= abc.norm();
    double d = -abc.dot(centroid);
    return Eigen::Vector4d(abc(0), abc(1), abc(2), d);
}

std::tuple<Eigen::Vector4d, std::vector<size_t>> PointCloud::SegmentPlane(
        const double distance_threshold /* = 0.01 */,
        const int ransac_n /* = 3 */,
        const int num_iterations /* = 100 */,
        const double probability /* = 0.99999999 */) const {
    if (probability <= 0 || probability > 1) {
        utility::LogError("Probability must be > 0 and <= 1.0");
    }

    size_t num_points = points_.size();
    // Return if ransac_n is less than the required plane model parameters.
    if (ransac_n < 3) {
        utility::LogError(
                "ransac_n should be set to higher than or equal to 3.");
        return std::make_tuple(Eigen::Vector4d(0, 0, 0, 0),
                               std::vector<size_t>{});
    }
    if (num_points < size_t(ransac_n)) {
        utility::LogError("There must be at least 'ransac_n' points.");
        return std::make_tuple(Eigen::Vector4d(0, 0, 0, 0),
                               std::vector<size_t>{});
    }

    RANSACResult result;
    Eigen::Vector4d best_plane_model = Eigen::Vector4d(0, 0, 0, 0);

    // Pre-generate all random samples before entering the parallel region. This
    // keeps results reproducible for a given seed (independent of thread
    // scheduling) and avoids serializing on the global random engine mutex.
    RandomSampler<size_t> sampler(num_points);
    std::vector<std::vector<size_t>> all_sampled_indices;
    all_sampled_indices.reserve(num_iterations);
    for (int i = 0; i < num_iterations; ++i) {
        all_sampled_indices.push_back(sampler(ransac_n));
    }

    // Use size_t here to avoid large integer which exceed max of int.
    // Both are read outside the mutex, so they must be atomic.
    std::atomic<std::size_t> break_iteration =
            std::numeric_limits<std::size_t>::max();
    std::atomic<std::size_t> iteration_count = 0;

    tbb::spin_rw_mutex mtx;
    tbb::parallel_for(
            tbb::blocked_range<int>(0, num_iterations, 1),
            [&](const tbb::blocked_range<int> &range) {
                for (int i = range.begin(); i < range.end(); ++i) {
                    if (iteration_count > break_iteration) {
                        continue;
                    }

                    // Access the pre-generated sampled indices.
                    std::vector<std::size_t> inliers = all_sampled_indices[i];

                    // Fit model to num_model_parameters randomly selected
                    // points among the inliers.
                    Eigen::Vector4d plane_model;
                    if (ransac_n == 3) {
                        plane_model = TriangleMesh::ComputeTrianglePlane(
                                points_[inliers[0]], points_[inliers[1]],
                                points_[inliers[2]]);
                    } else {
                        plane_model = GetPlaneFromPoints(points_, inliers);
                    }

                    if (plane_model.isZero(0)) {
                        continue;
                    }

                    inliers.clear();
                    auto this_result = EvaluateRANSACBasedOnDistance(
                            points_, plane_model, inliers, distance_threshold);
                    {
                        tbb::spin_rw_mutex::scoped_lock lock(mtx, false);
                        if (this_result.IsBetterRANSACThan(result)) {
                            lock.upgrade_to_writer();
                            // Have to recheck after upgrading lock because
                            // upgrading requires releasing the lock
                            if (this_result.IsBetterRANSACThan(result)) {
                                result = this_result;
                                best_plane_model = plane_model;
                                if (result.fitness_ < 1.0) {
                                    break_iteration = std::min(
                                            log(1 - probability) /
                                                    log(1 - pow(result.fitness_,
                                                                ransac_n)),
                                            (double)num_iterations);
                                } else {
                                    // Set break_iteration to 0 so we break the
                                    // loop.
                                    break_iteration = 0;
                                }
                            }
                        }
                    }
                    iteration_count++;
                }
            });

    // Find the final inliers using best_plane_model.
    std::vector<size_t> final_inliers;
    if (!best_plane_model.isZero(0)) {
        for (size_t idx = 0; idx < points_.size(); ++idx) {
            Eigen::Vector4d point(points_[idx](0), points_[idx](1),
                                  points_[idx](2), 1);
            double distance = std::abs(best_plane_model.dot(point));

            if (distance < distance_threshold) {
                final_inliers.emplace_back(idx);
            }
        }
    }

    // Improve best_plane_model using the final inliers.
    best_plane_model = GetPlaneFromPoints(points_, final_inliers);

    utility::LogDebug(
            "RANSAC | Inliers: {:d}, Fitness: {:e}, RMSE: {:e}, Iteration: "
            "{:d}",
            final_inliers.size(), result.fitness_, result.inlier_rmse_,
            iteration_count.load());
    return std::make_tuple(best_plane_model, final_inliers);
}

}  // namespace geometry
}  // namespace open3d

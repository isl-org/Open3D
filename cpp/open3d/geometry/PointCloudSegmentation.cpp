// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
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
        return fitness_ > other.fitness_ || (fitness_ == other.fitness_ &&
                                             inlier_rmse_ < other.inlier_rmse_);
    }

public:
    double fitness_;
    double inlier_rmse_;
};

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

namespace {

/// Number of evaluated samples after which RANSAC may stop, given the best
/// fitness so far: log(1 - probability) / log(1 - fitness^ransac_n), capped at
/// num_iterations. This is the same expression as before, so the stopping
/// point is unchanged. When fitness^ransac_n is too small to change
/// 1 - fitness^ransac_n, the ratio is -inf or NaN and casting it to size_t
/// would be undefined; no early termination is applied in that case.
std::size_t ComputeBreakIteration(double fitness,
                                  int ransac_n,
                                  double probability,
                                  int num_iterations) {
    if (fitness >= 1.0) {
        return 0;
    }
    const double iterations =
            std::min(std::log(1 - probability) /
                             std::log(1 - std::pow(fitness, ransac_n)),
                     static_cast<double>(num_iterations));
    if (!(iterations >= 0)) {
        return static_cast<std::size_t>(num_iterations);
    }
    return static_cast<std::size_t>(iterations);
}

/// Scores a candidate plane: the fraction of points closer than
/// distance_threshold (fitness) and the RMSE of their distances. Points are
/// visited in index order, so the score never depends on scheduling.
///
/// Returns false and stops scanning as soon as the candidate provably ends up
/// with fewer than min_inliers inliers, i.e. even if every remaining point
/// were an inlier. Such a candidate has a strictly lower fitness than a model
/// with min_inliers inliers, so it can never replace that model and skipping
/// the rest of the scan does not change the RANSAC result.
bool ScorePlaneCandidate(const std::vector<Eigen::Vector3d> &points,
                         const Eigen::Vector4d &plane_model,
                         double distance_threshold,
                         std::size_t min_inliers,
                         RANSACResult &result,
                         std::size_t &inlier_num) {
    // The bound is checked once per chunk to keep the inner loop simple.
    constexpr std::size_t kChunkSize = 1024;
    const std::size_t num_points = points.size();
    double error = 0;
    std::size_t count = 0;
    for (std::size_t begin = 0; begin < num_points; begin += kChunkSize) {
        if (count + (num_points - begin) < min_inliers) {
            return false;
        }
        const std::size_t end = std::min(begin + kChunkSize, num_points);
        for (std::size_t idx = begin; idx < end; ++idx) {
            const Eigen::Vector4d point(points[idx](0), points[idx](1),
                                        points[idx](2), 1);
            const double distance = std::abs(plane_model.dot(point));
            if (distance < distance_threshold) {
                error += distance * distance;
                ++count;
            }
        }
    }

    inlier_num = count;
    if (count == 0) {
        result.fitness_ = 0;
        result.inlier_rmse_ = 0;
    } else {
        result.fitness_ = (double)count / (double)num_points;
        result.inlier_rmse_ = std::sqrt(error / (double)count);
    }
    return true;
}

}  // namespace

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

    // Pre-generate all random samples before entering the parallel region, so
    // the candidate planes depend only on the seed.
    RandomSampler<size_t> sampler(num_points);
    std::vector<std::vector<size_t>> all_sampled_indices;
    all_sampled_indices.reserve(num_iterations);
    for (int i = 0; i < num_iterations; ++i) {
        all_sampled_indices.push_back(sampler(ransac_n));
    }

    // Samples are processed in blocks. Within a block, every sample is
    // evaluated in parallel into its own slot. The slots are then committed
    // strictly in sample order, applying the same best-model update and
    // early-termination rule as a sequential RANSAC loop. The result is
    // therefore identical to a single-threaded run for any thread count and
    // any block size, so the block size can scale with the thread count.
    //
    // Two things only ever move in one direction, and both are used to skip
    // work that cannot affect the result:
    // - break_iteration only decreases as the best fitness improves, so a
    //   block never needs to extend past the stopping point already known
    //   when it starts.
    // - The best inlier count only increases, so a candidate that provably
    //   has fewer inliers than the best model committed before its block
    //   can never be committed as the new best. Its scan is cut short.
    // The first block is kept small, so that bound is available early.
    struct Slot {
        RANSACResult result;
        Eigen::Vector4d plane_model;
        std::size_t inlier_num = 0;
        bool valid = false;     // false: degenerate sample (zero plane).
        bool rejected = false;  // true: provably worse than the best model.
    };
    const int concurrency = tbb::this_task_arena::max_concurrency();
    const int block_size = std::max(16, 4 * concurrency);
    const int first_block_size = std::max(1, concurrency);
    std::vector<Slot> slots(block_size);

    constexpr std::size_t kNoBreak = std::numeric_limits<std::size_t>::max();
    std::size_t break_iteration = kNoBreak;
    std::size_t iteration_count = 0;
    std::size_t best_inlier_num = 0;
    bool stop = false;

    for (int begin = 0; begin < num_iterations && !stop;) {
        if (iteration_count > break_iteration) {
            break;
        }
        std::size_t count = static_cast<std::size_t>(
                begin == 0 ? first_block_size : block_size);
        if (break_iteration != kNoBreak) {
            // At most this many further samples can still be committed.
            count = std::min(count, break_iteration - iteration_count + 1);
        }
        count = std::min(count,
                         static_cast<std::size_t>(num_iterations - begin));
        const int end = begin + static_cast<int>(count);
        const std::size_t min_inliers = best_inlier_num;

        tbb::parallel_for(
                tbb::blocked_range<int>(begin, end, 1),
                [&](const tbb::blocked_range<int> &range) {
                    for (int i = range.begin(); i < range.end(); ++i) {
                        Slot &slot = slots[i - begin];
                        const std::vector<std::size_t> &sample =
                                all_sampled_indices[i];
                        // Fit model to num_model_parameters randomly selected
                        // points among the inliers.
                        if (ransac_n == 3) {
                            slot.plane_model =
                                    TriangleMesh::ComputeTrianglePlane(
                                            points_[sample[0]],
                                            points_[sample[1]],
                                            points_[sample[2]]);
                        } else {
                            slot.plane_model =
                                    GetPlaneFromPoints(points_, sample);
                        }
                        slot.valid = !slot.plane_model.isZero(0);
                        if (!slot.valid) {
                            continue;
                        }
                        slot.rejected = !ScorePlaneCandidate(
                                points_, slot.plane_model, distance_threshold,
                                min_inliers, slot.result, slot.inlier_num);
                    }
                });

        // Commit in sample order, exactly as a sequential loop would.
        for (int i = begin; i < end; ++i) {
            if (iteration_count > break_iteration) {
                stop = true;
                break;
            }
            Slot &slot = slots[i - begin];
            if (!slot.valid) {
                continue;
            }
            if (!slot.rejected && slot.result.IsBetterRANSACThan(result)) {
                result = slot.result;
                best_plane_model = slot.plane_model;
                best_inlier_num = slot.inlier_num;
                break_iteration = ComputeBreakIteration(
                        result.fitness_, ransac_n, probability, num_iterations);
            }
            ++iteration_count;
        }
        begin = end;
    }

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
            iteration_count);
    return std::make_tuple(best_plane_model, final_inliers);
}

}  // namespace geometry
}  // namespace open3d

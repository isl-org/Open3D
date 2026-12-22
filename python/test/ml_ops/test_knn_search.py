# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import open3d as o3d
import numpy as np
from scipy.spatial import cKDTree
import pytest
import mltest
if o3d._build_config['BUILD_PYTORCH_OPS']:
    import torch
if o3d._build_config['BUILD_TENSORFLOW_OPS']:
    import tensorflow as tf

# skip all tests if the ml ops were not built
pytestmark = mltest.default_marks

# the supported dtypes for the point coordinates
dtypes = pytest.mark.parametrize('dtype', [np.float32, np.float64])

# GPU (CUDA/XPU) support for KnnSearch is currently only implemented for the
# PyTorch op, and only for metric='L2' with ignore_query_point=False. Other
# ml modules/combinations remain CPU-only, so GPU ml modules are only
# included here; unsupported combinations are skipped inside the test.
_gpu_l2_ml_modules = [
    v for v in mltest._ml_modules.values()
    if not v.device_is_gpu or v.module.__name__ == 'torch'
]
ml_gpu_l2 = pytest.mark.parametrize('ml', _gpu_l2_ml_modules)


def l2_distance_rtol(ml, dtype):
    # The GPU kernel computes the squared distance with fused multiply-adds, so
    # on ROCm the float32 results may differ from the reference by up to 2 ulp.
    if (dtype == np.float32 and ml.device_is_gpu and
            getattr(ml.module.version, 'hip', None)):
        return 2 * np.finfo(np.float32).eps
    return 1e-7


@dtypes
@ml_gpu_l2
@pytest.mark.parametrize('num_points_queries', [(2, 5), (31, 33), (33, 31),
                                                (123, 345)])
@pytest.mark.parametrize('metric', ['L1', 'L2'])
@pytest.mark.parametrize('ignore_query_point', [False, True])
@pytest.mark.parametrize('return_distances', [False, True])
@pytest.mark.parametrize('index_dtype', ['int32', 'int64'])
def test_knn_search(dtype, ml, num_points_queries, metric, ignore_query_point,
                    return_distances, index_dtype):
    if ml.device_is_gpu and (metric != 'L2' or ignore_query_point):
        pytest.skip("KnnSearch on GPU only supports metric='L2' and "
                    "ignore_query_point=False")
    rng = np.random.RandomState(123)

    num_points, num_queries = num_points_queries

    points = rng.random(size=(num_points, 3)).astype(dtype)
    if ignore_query_point:
        queries = points
    else:
        queries = rng.random(size=(num_queries, 3)).astype(dtype)

    k = rng.randint(1, 11)

    # kd tree for computing the ground truth
    tree = cKDTree(points, copy_data=True)
    p_norm = {'L1': 1, 'L2': 2, 'Linf': np.inf}[metric]
    if k > num_points:
        gt_neighbors_index = [tree.query(q, k, p=p_norm) for q in queries]
        gt_neighbors_index = [
            idxs[np.isfinite(dists)] for dists, idxs in gt_neighbors_index
        ]
    else:
        gt_neighbors_index = [tree.query(q, k, p=p_norm)[1] for q in queries]

    if ml.module.__name__ == 'tensorflow':
        index_dtype_ = {'int32': tf.int32, 'int64': tf.int64}[index_dtype]
    elif ml.module.__name__ == 'torch':
        index_dtype_ = {'int32': torch.int32, 'int64': torch.int64}[index_dtype]
    else:
        raise Exception('Unsupported ml framework')

    layer = ml.layers.KNNSearch(metric=metric,
                                ignore_query_point=ignore_query_point,
                                return_distances=return_distances,
                                index_dtype=index_dtype_)
    ans = mltest.run_op(
        ml,
        ml.device,
        True,
        layer,
        points,
        queries=queries,
        k=k,
    )

    index_dtype_np = {'int32': np.int32, 'int64': np.int64}[index_dtype]
    assert ans.neighbors_index.dtype == index_dtype_np

    for i, q in enumerate(queries):
        # check neighbors
        start = ans.neighbors_row_splits[i]
        end = ans.neighbors_row_splits[i + 1]
        q_neighbors_index = ans.neighbors_index[start:end]

        if k == 1:
            gt_set = set([gt_neighbors_index[i]])
        else:
            gt_set = set(gt_neighbors_index[i])

        if ignore_query_point:
            gt_set.remove(i)
        assert gt_set == set(q_neighbors_index)

        # check distances
        if return_distances:
            q_neighbors_dist = ans.neighbors_distance[start:end]
            for j, dist in zip(q_neighbors_index, q_neighbors_dist):
                if metric == 'L2':
                    gt_dist = np.sum((q - points[j])**2)
                else:
                    gt_dist = np.linalg.norm(q - points[j], ord=p_norm)

                np.testing.assert_allclose(dist,
                                           gt_dist,
                                           rtol=l2_distance_rtol(ml, dtype),
                                           atol=1e-8)


@ml_gpu_l2
def test_knn_search_empty_point_sets(ml):
    rng = np.random.RandomState(123)

    dtype = np.float32

    # no query points
    points = rng.random(size=(100, 3)).astype(dtype)
    queries = rng.random(size=(0, 3)).astype(dtype)
    k = rng.randint(1, 11)

    layer = ml.layers.KNNSearch(return_distances=True)
    ans = mltest.run_op(
        ml,
        ml.device,
        True,
        layer,
        points,
        queries=queries,
        k=k,
    )

    assert ans.neighbors_index.shape == (0,)
    assert ans.neighbors_row_splits.shape == (1,)
    assert ans.neighbors_distance.shape == (0,)

    # no input points
    points = rng.random(size=(0, 3)).astype(dtype)
    queries = rng.random(size=(100, 3)).astype(dtype)

    layer = ml.layers.KNNSearch(return_distances=True)
    ans = mltest.run_op(
        ml,
        ml.device,
        True,
        layer,
        points,
        queries=queries,
        k=k,
    )

    assert ans.neighbors_index.shape == (0,)
    assert ans.neighbors_row_splits.shape == (101,)
    np.testing.assert_array_equal(np.zeros_like(ans.neighbors_row_splits),
                                  ans.neighbors_row_splits)
    assert ans.neighbors_distance.shape == (0,)


@ml_gpu_l2
@pytest.mark.parametrize('batch_size', [2, 3, 8])
def test_knn_search_batches(ml, batch_size):

    dtype = np.float32
    metric = 'L2'
    p_norm = {'L1': 1, 'L2': 2, 'Linf': np.inf}[metric]
    ignore_query_point = False
    return_distances = True
    rng = np.random.RandomState(123)

    # create array defining start and end of each batch
    points_row_splits = np.zeros(shape=(batch_size + 1,), dtype=np.int64)
    queries_row_splits = np.zeros(shape=(batch_size + 1,), dtype=np.int64)
    for i in range(batch_size):
        points_row_splits[i + 1] = rng.randint(15) + points_row_splits[i]
        queries_row_splits[i + 1] = rng.randint(15) + queries_row_splits[i]

    num_points = points_row_splits[-1]
    num_queries = queries_row_splits[-1]

    points = rng.random(size=(num_points, 3)).astype(dtype)
    if ignore_query_point:
        queries = points
        queries_row_splits = points_row_splits
    else:
        queries = rng.random(size=(num_queries, 3)).astype(dtype)

    k = rng.randint(1, 11)

    # kd tree for computing the ground truth
    gt_neighbors_index = []
    for i in range(batch_size):
        points_i = points[points_row_splits[i]:points_row_splits[i + 1]]
        queries_i = queries[queries_row_splits[i]:queries_row_splits[i + 1]]

        tree = cKDTree(points_i, copy_data=True)
        if k > points_i.shape[0]:
            tmp = [tree.query(q, k, p=p_norm) for q in queries_i]
            tmp = [
                list(idxs[np.isfinite(dists)] + points_row_splits[i])
                for dists, idxs in tmp
            ]
        else:
            tmp = [
                list(tree.query(q, k, p=p_norm)[1] + points_row_splits[i])
                for q in queries_i
            ]
        gt_neighbors_index.extend(tmp)

    layer = ml.layers.KNNSearch(metric=metric,
                                ignore_query_point=ignore_query_point,
                                return_distances=return_distances)
    ans = mltest.run_op(ml,
                        ml.device,
                        True,
                        layer,
                        points,
                        queries=queries,
                        k=k,
                        points_row_splits=points_row_splits,
                        queries_row_splits=queries_row_splits)

    for i, q in enumerate(queries):
        # check neighbors
        start = ans.neighbors_row_splits[i]
        end = ans.neighbors_row_splits[i + 1]
        q_neighbors_index = ans.neighbors_index[start:end]

        if k == 1:
            gt_set = set([gt_neighbors_index[i]])
        else:
            gt_set = set(gt_neighbors_index[i])

        if ignore_query_point:
            gt_set.remove(i)
        assert gt_set == set(q_neighbors_index)

        # check distances
        if return_distances:
            q_neighbors_dist = ans.neighbors_distance[start:end]
            for j, dist in zip(q_neighbors_index, q_neighbors_dist):
                if metric == 'L2':
                    gt_dist = np.sum((q - points[j])**2)
                else:
                    gt_dist = np.linalg.norm(q - points[j], ord=p_norm)

                np.testing.assert_allclose(dist,
                                           gt_dist,
                                           rtol=l2_distance_rtol(ml, dtype),
                                           atol=1e-8)


# GPU KnnSearch only supports metric='L2' and ignore_query_point=False;
# other combinations should raise instead of silently computing a wrong
# result. Only PyTorch has a GPU KnnSearch implementation.
_torch_gpu_modules = [
    v for v in mltest._ml_modules.values()
    if v.device_is_gpu and v.module.__name__ == 'torch'
]


@pytest.mark.parametrize('ml', _torch_gpu_modules)
@pytest.mark.parametrize('metric', ['L1', 'L2'])
@pytest.mark.parametrize('ignore_query_point', [False, True])
def test_knn_search_gpu_unsupported_options(ml, metric, ignore_query_point):
    if metric == 'L2' and not ignore_query_point:
        pytest.skip('This combination is supported on GPU')

    rng = np.random.RandomState(123)
    points = rng.random(size=(10, 3)).astype(np.float32)
    queries = points if ignore_query_point else rng.random(
        size=(5, 3)).astype(np.float32)

    layer = ml.layers.KNNSearch(metric=metric,
                                ignore_query_point=ignore_query_point)
    with pytest.raises(Exception):
        mltest.run_op(ml, ml.device, True, layer, points, queries=queries, k=1)


@pytest.mark.parametrize('ml', _torch_gpu_modules)
def test_knn_search_gpu_row_splits_device(ml):
    """neighbors_row_splits must be allocated on the same device as the
    input points/queries, not silently default to the CPU device (regression
    test for KnnSearchOps.cpp's CUDA branch and KnnSearchOpKernelSYCL.cpp,
    which used to allocate it without specifying a device). Calls the layer
    directly (rather than going through mltest.run_op, which converts all
    outputs to numpy) so the returned tensors' .device can still be
    inspected."""
    rng = np.random.RandomState(123)
    points = torch.from_numpy(rng.random(size=(20, 3)).astype(np.float32)).to(
        ml.device)
    queries = torch.from_numpy(rng.random(size=(5, 3)).astype(np.float32)).to(
        ml.device)

    layer = ml.layers.KNNSearch(return_distances=True)
    ans = layer(points, queries, 3)

    assert ans.neighbors_index.device == points.device
    assert ans.neighbors_row_splits.device == points.device
    assert ans.neighbors_distance.device == points.device

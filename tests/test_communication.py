import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import inspect
import pytest

from CommuSpace import cal_K_neighboorhood, cal_cell_L_R, louvain_clustering_adata
from CommuSpace.communication import (
    aggregate_cell_pair_scores,
    build_communication_tensor,
    build_spatial_graph,
    compute_cell_type_abundance,
    transform_distance_kernel,
)


def _fixture(seed=7, n=18):
    rng = np.random.default_rng(seed)
    data = ad.AnnData(rng.poisson(2, (n, 4)).astype(np.float32))
    data.var_names = ["L1", "R1", "L2", "R2"]
    data.obs_names = [f"cell_{i}" for i in range(n)]
    data.obs["cell_type"] = np.asarray(["A", "B", "C"] * (n // 3))
    data.obsm["spatial"] = rng.normal(size=(n, 2))
    lr = pd.DataFrame({"from": ["L1", "L2"], "to": ["R1", "R2"]})
    return data, lr


def test_default_tensor_axes_and_defaults():
    adata, lr = _fixture()
    tensor, cells, types, pairs = cal_cell_L_R(adata, lr, "cell_type")
    assert tensor.shape == (len(cells), len(types), len(pairs))
    assert tensor.shape[2] == 2
    assert np.isfinite(tensor).all()
    assert (tensor >= 0).all()

    result = build_communication_tensor(adata, lr)
    assert result.metadata["estimator"] == "stmlnet"
    assert result.metadata["kernel"] == "exponential"
    assert result.metadata["sigma_factor"] == 1 / 3
    assert result.metadata["smooth"] is True
    assert result.metadata["alpha"] == 0.5
    assert result.metadata["isolated_policy"] == "preserve_input"
    parameters = inspect.signature(cal_cell_L_R).parameters
    assert "normalization_dist" not in parameters
    assert "append_abundance" not in parameters
    assert "abundance_normalized" not in parameters
    assert "weights_joint" not in parameters


def test_graphs_kernels_and_estimators():
    adata, lr = _fixture()
    for spatial_method, kwargs in (
        ("knn", {"k": 4}),
        ("radius", {"spatial_radius": 1.5}),
        ("delaunay", {}),
    ):
        for kernel in ("exponential", "gaussian", "diffusion", "flat"):
            tensor, cells, types, pairs = cal_cell_L_R(
                adata,
                lr,
                "cell_type",
                spatial_method=spatial_method,
                kernel=kernel,
                **kwargs,
            )
            assert tensor.shape == (len(cells), len(types), len(pairs))
            assert np.isfinite(tensor).all()
            assert (tensor >= 0).all()

    for estimator in ("stMLnet", "commuspace", "liana_inflow", "spatialcellchat_hill", "niches_knn"):
        tensor, cells, types, pairs = cal_cell_L_R(
            adata, lr, "cell_type", estimator=estimator, k=4
        )
        assert tensor.shape == (len(cells), len(types), len(pairs))

    both = build_communication_tensor(adata, lr, k=4, mode="both")
    assert both.tensor.shape[-1] == 2 * len(lr)
    assert both.lr_pairs == ["L1_R1_sender", "L2_R2_sender", "L1_R1_receiver", "L2_R2_receiver"]


def test_sparse_commot_keeps_lr_only_axes():
    adata, lr = _fixture()
    n = adata.n_obs
    scores = [sp.eye(n, k=1, format="csr"), sp.eye(n, k=2, format="csr")]
    support = sp.csr_matrix(np.ones((n, n), dtype=np.float32) - np.eye(n))
    tensor, cells, types, pairs = cal_cell_L_R(
        adata,
        lr,
        "cell_type",
        estimator="commot",
        cell_pair_scores=scores,
        receiver_adjacency=support,
    )
    assert tensor.shape == (len(cells), len(types), len(pairs))
    result = build_communication_tensor(
        adata, lr, estimator="commot", cell_pair_scores=scores,
        receiver_adjacency=support,
    )
    assert result.metadata["native_commot_solver"] is False
    assert result.metadata["precomputed_native_transport"] is True
    assert result.metadata["log_trans"] is False
    assert result.metadata["smooth"] is False
    assert result.metadata["k"] is None
    assert result.metadata["sigma_factor"] is None
    assert result.metadata["kernel_scale"] is None
    assert result.metadata["spatial_method"] == "precomputed"


def test_commot_support_ignores_explicit_zeros_without_mutating_input():
    labels = np.asarray(["A", "B", "C"])
    scores = sp.csr_matrix(
        (np.asarray([5.0, 0.0, 7.0]), ([0, 0, 0], [0, 1, 2])),
        shape=(3, 3),
    )
    support = sp.csr_matrix(
        (np.asarray([0.0, 1.0]), ([0, 0], [1, 2])),
        shape=(3, 3),
    )
    before = support.copy()
    tensor, type_names = aggregate_cell_pair_scores(
        [scores], labels, receiver_adjacency=support
    )
    assert np.array_equal(support.data, before.data)
    assert np.array_equal(support.indices, before.indices)
    assert np.array_equal(support.indptr, before.indptr)
    b = int(np.flatnonzero(type_names == "B")[0])
    c = int(np.flatnonzero(type_names == "C")[0])
    assert tensor[0, b, 0] == 0
    assert tensor[0, c, 0] == 7


def test_kernel_and_smoothing_boundaries():
    with pytest.raises(ValueError):
        transform_distance_kernel(np.asarray([1.0]), np.asarray([1.0]), kernel="inverse_distance")

    values = transform_distance_kernel(
        np.asarray([0.0, 1.0]), np.asarray([1.0, 1.0]), kernel="flat"
    )
    np.testing.assert_array_equal(values, np.ones(2, dtype=np.float32))

    adata, lr = _fixture()
    flat_graph = build_spatial_graph(adata.obsm["spatial"], k=4, kernel="flat")
    flat_weights = flat_graph.weights.toarray()
    flat_adjacency = flat_graph.adjacency.toarray()
    assert np.array_equal(flat_weights > 0, flat_adjacency > 0)
    assert set(np.unique(flat_weights[flat_weights > 0])).issubset({0.5, 1.0})
    smooth_off = cal_cell_L_R(adata, lr, "cell_type", k=4, smoothing_ct=False)
    alpha_zero = cal_cell_L_R(adata, lr, "cell_type", k=4, smooth_para=0.0)
    np.testing.assert_allclose(smooth_off[0], alpha_zero[0], rtol=1e-5, atol=1e-6)


def test_physical_distance_is_not_halved_and_legacy_helper_restored():
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
    graph = build_spatial_graph(coords, k=1, kernel="exponential")
    distance = graph.distances.toarray()
    assert np.isclose(distance[0, 1], 1.0)
    assert np.isclose(distance[1, 0], 1.0)
    assert np.isclose(distance[0, 2], 3.0)
    _, _, raw_distance, _, _, raw_same_distance = cal_K_neighboorhood(
        coords, k=1, cell_types=np.asarray(["A", "A", "A"]),
        normalization=False, return_format="csr"
    )
    assert np.isclose(raw_distance[0, 2], 3.0)
    assert np.isclose(raw_distance[2, 0], 3.0)
    assert np.isclose(raw_same_distance[0, 2], 3.0)
    _, _, normalized_weight, _, _, normalized_same_weight = cal_K_neighboorhood(
        coords, k=1, cell_types=np.asarray(["A", "A", "A"]),
        normalization=True, return_format="csr"
    )
    assert np.isclose(normalized_weight[0, 2], 0.5 * np.exp(-1.0))
    assert np.isclose(normalized_weight[2, 0], 0.5 * np.exp(-1.0))
    assert np.isclose(normalized_same_weight[0, 2], 0.5 * np.exp(-1.0))


def test_cell_type_count_mode_returns_counts_not_frequencies():
    labels = np.asarray(["A", "B", "B"])
    adjacency = sp.csr_matrix(
        np.asarray([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
    )
    counts, type_names = compute_cell_type_abundance(
        labels, adjacency=adjacency, mode="count"
    )
    a = int(np.flatnonzero(type_names == "A")[0])
    b = int(np.flatnonzero(type_names == "B")[0])
    assert np.array_equal(counts[0], np.asarray([0, 2], dtype=np.float32))
    assert counts[1, a] == 1 and counts[1, b] == 0


def test_niches_metadata_reports_binary_adjacency():
    adata, lr = _fixture()
    result = build_communication_tensor(adata, lr, estimator="niches_knn", k=4)
    assert result.metadata["kernel"] == "binary_adjacency"
    assert result.metadata["distance_weight"] == "binary_adjacency"
    from CommuSpace import utils
    assert callable(utils.select_ct_LR)


def test_spatialcellchat_rejects_nonfinite_hill_parameters():
    adata, lr = _fixture()
    for parameter, value in (("kh", np.nan), ("kh", np.inf), ("hill_n", np.nan), ("hill_n", np.inf)):
        kwargs = {parameter: value}
        with pytest.raises(ValueError, match=parameter):
            build_communication_tensor(
                adata, lr, estimator="spatialcellchat_hill", k=4, **kwargs
            )


def test_louvain_explicit_resolution_returns_louvain_labels_and_resolution():
    rng = np.random.default_rng(13)
    labels, used_resolution = louvain_clustering_adata(
        rng.normal(size=(12, 4)), setting_k=2, resolution=0.5, neigh=3
    )
    assert len(labels) == 12
    assert labels.name == "louvain"
    assert used_resolution == 0.5

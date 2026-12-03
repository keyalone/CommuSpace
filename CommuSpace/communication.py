"""Spatial graph, distance-kernel and communication-tensor construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import Delaunay, QhullError
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors


_KERNELS = {"exponential", "gaussian", "diffusion", "flat"}
_ESTIMATOR_ALIASES = {
    "default": "stmlnet",
    "stmlnet": "stmlnet",
    # Retain the historical spelling as a compatibility alias for stMLnet.
    "commuspace": "stmlnet",
    "liana": "liana_inflow",
    "liana_inflow": "liana_inflow",
    "spatialcellchat": "spatialcellchat_hill",
    "spatialcellchat_hill": "spatialcellchat_hill",
    "niches": "niches_knn",
    "niches_knn": "niches_knn",
    "commot": "commot",
}


@dataclass
class SpatialGraph:
    """Sparse spatial graph and its retained edge distances."""

    adjacency: sp.csr_matrix
    weights: sp.csr_matrix
    same_type_adjacency: sp.csr_matrix
    same_type_weights: sp.csr_matrix
    distances: sp.csr_matrix
    sigma: np.ndarray


@dataclass
class CommunicationTensorResult:
    """Communication tensor and its aligned axes."""

    tensor: np.ndarray
    cell_names: np.ndarray
    cell_type_names: np.ndarray
    lr_pairs: list[str]
    metadata: dict[str, Any]


def _as_dense(matrix: Any) -> np.ndarray:
    if sp.issparse(matrix):
        return matrix.toarray().astype(np.float64, copy=False)
    return np.asarray(matrix, dtype=np.float64)


def _validate_coordinates(coords: Any) -> np.ndarray:
    values = np.asarray(coords, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("coords must have shape (n_cells, n_dimensions)")
    if not np.isfinite(values).all():
        raise ValueError("coords must contain only finite values")
    return values


def transform_distance_kernel(
    distances: Any,
    sigma: Any,
    *,
    kernel: str = "exponential",
    scale: float = 1.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Transform retained edge distances into edge weights."""

    kind = str(kernel).lower().strip()
    if kind not in _KERNELS:
        raise ValueError(f"Unknown distance kernel {kernel!r}; choose from {sorted(_KERNELS)}")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    distance_values = np.asarray(distances, dtype=np.float64)
    sigma_values = np.asarray(sigma, dtype=np.float64)
    local_scale = np.maximum(sigma_values * float(scale), eps)
    safe_distance = np.maximum(distance_values, 0.0)
    if kind == "flat":
        return np.ones_like(safe_distance, dtype=np.float32)
    if kind == "exponential":
        values = np.exp(-safe_distance / local_scale)
    elif kind == "gaussian":
        values = np.exp(-(safe_distance * safe_distance) / (2.0 * local_scale * local_scale))
    elif kind == "diffusion":
        values = np.exp(-safe_distance / local_scale) / np.maximum(safe_distance, eps)
    else:
        raise ValueError(f"Unknown distance kernel {kernel!r}")
    return values.astype(np.float32, copy=False)


def _sigma_from_knn(distances: np.ndarray, quantile: float, eps: float) -> np.ndarray:
    nonzero = distances > 0
    if not 0 < quantile < 1:
        raise ValueError("sigma_factor must be in (0, 1)")
    all_nonzero = distances[nonzero]
    fallback = float(np.quantile(all_nonzero, quantile)) if all_nonzero.size else eps
    fallback = max(fallback, eps)
    counts = nonzero.sum(axis=1).astype(np.int32)
    ordered = np.sort(np.where(nonzero, distances, np.inf), axis=1)
    sigma = np.empty(distances.shape[0], dtype=np.float64)
    sigma[counts == 0] = fallback
    one = counts == 1
    if np.any(one):
        sigma[one] = np.maximum(ordered[one, 0], eps)
    many = counts >= 2
    if np.any(many):
        count_values = counts[many].astype(np.float64)
        position = quantile * (count_values - 1.0)
        low = np.floor(position).astype(np.int32)
        high = np.ceil(position).astype(np.int32)
        fraction = position - low
        rows = np.flatnonzero(many)
        sigma[many] = np.maximum(
            (1.0 - fraction) * ordered[rows, low] + fraction * ordered[rows, high],
            eps,
        )
    return sigma


def _sigma_from_edges(
    rows: np.ndarray,
    distances: np.ndarray,
    n_cells: int,
    quantile: float,
    eps: float,
) -> np.ndarray:
    """Estimate one local distance scale from an arbitrary directed edge table."""

    if not 0 < quantile < 1:
        raise ValueError("sigma_factor must be in (0, 1)")
    distances = np.asarray(distances, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int32)
    positive = distances > 0
    fallback = float(np.quantile(distances[positive], quantile)) if positive.any() else eps
    sigma = np.full(n_cells, max(fallback, eps), dtype=np.float64)
    if not positive.any():
        return sigma
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    sorted_distances = distances[order]
    counts = np.bincount(sorted_rows, minlength=n_cells)
    offset = 0
    for cell, count in enumerate(counts):
        if count:
            local = sorted_distances[offset:offset + count]
            local = local[local > 0]
            if local.size:
                sigma[cell] = max(float(np.quantile(local, quantile)), eps)
            offset += int(count)
    return sigma


def _symmetric_binary(rows: np.ndarray, cols: np.ndarray, n_cells: int) -> sp.csr_matrix:
    directed = sp.coo_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(n_cells, n_cells),
    ).tocsr()
    directed.sum_duplicates()
    result = directed.maximum(directed.T).tocsr()
    result.sum_duplicates()
    result.data[:] = 1.0
    return result


def _symmetric_weights(
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    n_cells: int,
) -> sp.csr_matrix:
    directed = sp.coo_matrix(
        (values.astype(np.float32, copy=False), (rows, cols)),
        shape=(n_cells, n_cells),
    ).tocsr()
    directed.sum_duplicates()
    result = ((directed + directed.T) * 0.5).tocsr()
    result.sum_duplicates()
    result.eliminate_zeros()
    return result


def build_spatial_graph(
    coords: Any,
    *,
    k: int = 10,
    cell_types: Optional[Sequence[Any]] = None,
    kernel: str = "exponential",
    kernel_scale: float = 1.0,
    sigma_factor: float = 1.0 / 3.0,
    eps: float = 1e-8,
    method: str = "knn",
    radius: Optional[float] = None,
    max_neighbors: Optional[int] = None,
    max_edges: Optional[int] = None,
    radius_chunk_size: int = 10000,
    delaunay_qhull_options: Optional[str] = None,
) -> SpatialGraph:
    """Build a sparse spatial graph and transformed edge weights.

    ``method='knn'`` is the original graph and remains the default.  The
    ``radius`` and ``delaunay`` branches follow the validated ``spatial_rec``
    implementation.  Binary adjacency and transformed weights are kept as
    separate matrices: adjacency is symmetrized by union, while weights are
    symmetrized by averaging directed edge values.
    """

    points = _validate_coordinates(coords)
    n_cells = points.shape[0]
    graph_method = str(method).lower().strip()
    if graph_method not in {"knn", "radius", "delaunay"}:
        raise ValueError("method must be one of: 'knn', 'radius', 'delaunay'")
    if graph_method == "knn" and (not isinstance(k, (int, np.integer)) or k < 1 or n_cells <= k):
        raise ValueError(f"k must be an integer with 1 <= k < n_cells; got {k}")
    if graph_method == "radius":
        if radius is None or not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be a positive finite number when method='radius'")
        if radius_chunk_size < 1:
            raise ValueError("radius_chunk_size must be >= 1")
    if max_neighbors is not None and (not isinstance(max_neighbors, (int, np.integer)) or max_neighbors < 1):
        raise ValueError("max_neighbors must be >= 1 when provided")
    if max_edges is not None and (not isinstance(max_edges, (int, np.integer)) or max_edges < 1):
        raise ValueError("max_edges must be >= 1 when provided")
    if graph_method == "delaunay" and points.shape[1] != 2:
        raise ValueError("method='delaunay' currently requires 2-D coordinates")
    kind = str(kernel).lower().strip()
    if kind not in _KERNELS:
        raise ValueError(f"Unknown distance kernel {kernel!r}; choose from {sorted(_KERNELS)}")
    if cell_types is not None:
        labels = np.asarray(cell_types)
        if labels.shape != (n_cells,):
            raise ValueError("cell_types must have one value per cell")
    else:
        labels = None

    if graph_method == "knn":
        neighbors = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(points)
        distances, indices = neighbors.kneighbors(points)
        distances = distances[:, 1:].astype(np.float64, copy=False)
        indices = indices[:, 1:].astype(np.int32, copy=False)
        sigma = _sigma_from_knn(distances, sigma_factor, eps)
        threshold = float(np.mean(distances) + 3.0 * np.std(distances))
        rows_full = np.repeat(np.arange(n_cells, dtype=np.int32), k)
        cols_full = indices.reshape(-1)
        distance_full = distances.reshape(-1)
        keep = (distance_full > 0) & (distance_full <= threshold)
        rows = rows_full[keep]
        cols = cols_full[keep]
        retained_distances = distance_full[keep]
    elif graph_method == "radius":
        neighbors = NearestNeighbors(radius=float(radius), algorithm="auto").fit(points)
        row_parts, col_parts, distance_parts = [], [], []
        edge_count = 0
        for start in range(0, n_cells, int(radius_chunk_size)):
            stop = min(start + int(radius_chunk_size), n_cells)
            distance_rows, index_rows = neighbors.radius_neighbors(
                points[start:stop], radius=float(radius), return_distance=True, sort_results=True
            )
            for local_index, (distance_row, index_row) in enumerate(zip(distance_rows, index_rows)):
                keep_row = np.asarray(distance_row) > 0
                distance_row = np.asarray(distance_row)[keep_row]
                index_row = np.asarray(index_row, dtype=np.int32)[keep_row]
                if max_neighbors is not None and distance_row.size > max_neighbors:
                    distance_row = distance_row[:max_neighbors]
                    index_row = index_row[:max_neighbors]
                if distance_row.size:
                    row_parts.append(np.full(distance_row.size, start + local_index, dtype=np.int32))
                    col_parts.append(index_row)
                    distance_parts.append(distance_row.astype(np.float64, copy=False))
                    edge_count += int(distance_row.size)
                    if max_edges is not None and edge_count > max_edges:
                        raise MemoryError(f"radius graph generated more than max_edges={max_edges}")
        rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int32)
        cols = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int32)
        retained_distances = np.concatenate(distance_parts) if distance_parts else np.empty(0, dtype=np.float64)
        sigma = _sigma_from_edges(rows, retained_distances, n_cells, sigma_factor, eps)
    else:
        unique_count = np.unique(points, axis=0).shape[0]
        if unique_count != n_cells and not (delaunay_qhull_options and "QJ" in delaunay_qhull_options):
            raise ValueError(
                "Duplicate coordinates are incompatible with Delaunay by default; "
                "pass delaunay_qhull_options='QJ' to enable Qhull jittering."
            )
        try:
            triangulation = Delaunay(points, qhull_options=delaunay_qhull_options)
        except QhullError as exc:
            raise ValueError("Delaunay triangulation failed for the supplied coordinates") from exc
        simplices = np.asarray(triangulation.simplices, dtype=np.int32)
        if simplices.size:
            first = np.concatenate((simplices[:, 0], simplices[:, 1], simplices[:, 2]))
            second = np.concatenate((simplices[:, 1], simplices[:, 2], simplices[:, 0]))
            pairs = np.unique(np.sort(np.column_stack((first, second)), axis=1), axis=0)
            first, second = pairs[:, 0], pairs[:, 1]
            edge_distances = np.linalg.norm(points[first] - points[second], axis=1)
            threshold = float(np.mean(edge_distances) + 3.0 * np.std(edge_distances))
            keep = (edge_distances > 0) & (edge_distances <= threshold)
            first, second, edge_distances = first[keep], second[keep], edge_distances[keep]
            rows = np.concatenate((first, second)).astype(np.int32, copy=False)
            cols = np.concatenate((second, first)).astype(np.int32, copy=False)
            retained_distances = np.concatenate((edge_distances, edge_distances)).astype(np.float64, copy=False)
        else:
            rows = np.empty(0, dtype=np.int32)
            cols = np.empty(0, dtype=np.int32)
            retained_distances = np.empty(0, dtype=np.float64)
        if max_edges is not None and rows.size > max_edges:
            raise MemoryError(f"Delaunay graph generated more than max_edges={max_edges}")
        sigma = _sigma_from_edges(rows, retained_distances, n_cells, sigma_factor, eps)

    retained_sigma = sigma[rows] if rows.size else np.empty(0, dtype=np.float64)

    if rows.size:
        adjacency = _symmetric_binary(rows, cols, n_cells)
        weights = _symmetric_weights(
            rows,
            cols,
            transform_distance_kernel(
                retained_distances,
                retained_sigma,
                kernel=kind,
                scale=kernel_scale,
                eps=eps,
            ),
            n_cells,
        )
        # Physical distance is a metric, not a communication similarity.  Keep
        # the largest directed value on the symmetrized edge so a one-sided
        # retained KNN edge is not silently halved.
        distance_directed = sp.coo_matrix(
            (retained_distances.astype(np.float32, copy=False), (rows, cols)),
            shape=(n_cells, n_cells),
        ).tocsr()
        distance_directed.sum_duplicates()
        distance_matrix = distance_directed.maximum(distance_directed.T).tocsr()
        distance_matrix.eliminate_zeros()
    else:
        adjacency = sp.csr_matrix((n_cells, n_cells), dtype=np.float32)
        weights = adjacency.copy()
        distance_matrix = adjacency.copy()

    if labels is None or rows.size == 0:
        same_adjacency = sp.csr_matrix((n_cells, n_cells), dtype=np.float32)
        same_weights = same_adjacency.copy()
    else:
        same = labels[rows] == labels[cols]
        same_rows, same_cols = rows[same], cols[same]
        same_distances = retained_distances[same]
        same_sigma = retained_sigma[same]
        if same_rows.size:
            same_adjacency = _symmetric_binary(same_rows, same_cols, n_cells)
            same_weights = _symmetric_weights(
                same_rows,
                same_cols,
                transform_distance_kernel(
                    same_distances,
                    same_sigma,
                    kernel=kind,
                    scale=kernel_scale,
                    eps=eps,
                ),
                n_cells,
            )
        else:
            same_adjacency = sp.csr_matrix((n_cells, n_cells), dtype=np.float32)
            same_weights = same_adjacency.copy()

    return SpatialGraph(
        adjacency=adjacency,
        weights=weights,
        same_type_adjacency=same_adjacency,
        same_type_weights=same_weights,
        distances=distance_matrix,
        sigma=sigma.astype(np.float32, copy=False),
    )


def smooth_expression(
    expression: Any,
    same_type_adjacency: sp.spmatrix,
    *,
    alpha: float = 0.5,
    isolated_policy: str = "preserve_input",
) -> np.ndarray:
    """Smooth expression over same-type neighbors only."""

    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if isolated_policy not in {"preserve_input", "legacy_scaled"}:
        raise ValueError("isolated_policy must be 'preserve_input' or 'legacy_scaled'")
    values = _as_dense(expression)
    if values.ndim != 2:
        raise ValueError("expression must be a two-dimensional matrix")
    adjacency = same_type_adjacency.tocsr().astype(np.float64)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv_degree = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    neighbor_mean = sp.diags(inv_degree) @ adjacency @ values
    result = (1.0 - alpha) * values + alpha * np.asarray(neighbor_mean)
    isolated = degree == 0
    if isolated_policy == "preserve_input":
        result[isolated] = values[isolated]
    return np.asarray(result, dtype=np.float32)


def compute_cell_type_abundance(
    cell_types: Sequence[Any],
    *,
    adjacency: Optional[sp.spmatrix] = None,
    weights: Optional[sp.spmatrix] = None,
    mode: str = "weighted_frequency",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute neighboring cell-type counts or row-normalized frequencies.

    ``mode='count'`` returns raw neighbor counts from the binary adjacency.
    ``mode='weighted_frequency'`` uses supplied weights and returns row-
    normalized frequencies. Neither mode applies an inverse-distance transform.
    """

    labels = np.asarray(cell_types).astype(str)
    type_names, type_ids = np.unique(labels, return_inverse=True)
    n_cells = labels.size
    onehot = sp.csr_matrix(
        (np.ones(n_cells, dtype=np.float32), (np.arange(n_cells), type_ids)),
        shape=(n_cells, len(type_names)),
    )
    if mode == "count":
        if adjacency is None:
            raise ValueError("adjacency is required for mode='count'")
        matrix = adjacency.tocsr().astype(np.float32)
    elif mode == "weighted_frequency":
        if weights is None:
            raise ValueError("weights is required for mode='weighted_frequency'")
        matrix = weights.tocsr().astype(np.float32)
    else:
        raise ValueError("mode must be 'weighted_frequency' or 'count'")
    counts = matrix @ onehot
    if mode == "count":
        return np.asarray(counts.toarray(), dtype=np.float32), type_names

    row_sums = np.asarray(counts.sum(axis=1)).ravel()
    frequencies = sp.diags(
        np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    ) @ counts
    return np.asarray(frequencies.toarray(), dtype=np.float32), type_names


def _prepare_metadata(adata: Any, lr_prior: pd.DataFrame, cell_type_col: str):
    if not hasattr(adata, "obs") or not hasattr(adata, "obs_names"):
        raise TypeError("adata must provide obs and obs_names")
    if not {"from", "to"}.issubset(lr_prior.columns):
        raise ValueError("lr_prior must contain 'from' and 'to' columns")
    pairs = lr_prior[["from", "to"]].astype(str).copy()
    if pairs.empty or pairs.duplicated().any():
        raise ValueError("lr_prior must contain non-empty unique LR pairs")
    if cell_type_col not in adata.obs:
        raise ValueError(f"Missing cell type column {cell_type_col!r}")
    cell_types = adata.obs[cell_type_col].astype(str).to_numpy()
    cell_names = np.asarray(adata.obs_names.astype(str))
    lr_pairs = [f"{ligand}_{receptor}" for ligand, receptor in pairs.to_numpy()]
    return pairs, cell_types, cell_names, lr_pairs


def _prepare_inputs(adata: Any, lr_prior: pd.DataFrame, cell_type_col: str):
    if not hasattr(adata, "X") or not hasattr(adata, "var_names"):
        raise TypeError("adata must provide X, obs, var_names, and obsm['spatial']")
    pairs, cell_types, cell_names, lr_pairs = _prepare_metadata(adata, lr_prior, cell_type_col)
    gene_names = pd.Index(adata.var_names.astype(str))
    genes = pd.Index(pd.unique(pairs.to_numpy().ravel()))
    positions = gene_names.get_indexer(genes)
    if np.any(positions < 0):
        missing = genes[positions < 0].tolist()
        raise ValueError(f"LR genes missing from adata: {missing}")
    expression = _as_dense(adata.X[:, positions])
    ligand_indices = genes.get_indexer(pairs["from"])
    receptor_indices = genes.get_indexer(pairs["to"])
    if not np.isfinite(expression).all() or (expression < 0).any():
        raise ValueError("adata.X must contain finite, nonnegative expression values")
    return expression, genes, ligand_indices, receptor_indices, cell_types, cell_names, lr_pairs


def _product_scores(
    expression: np.ndarray,
    graph: SpatialGraph,
    cell_types: np.ndarray,
    ligand_indices: np.ndarray,
    receptor_indices: np.ndarray,
    *,
    mode: str,
    adjacency_weights: sp.spmatrix,
) -> np.ndarray:
    type_names = np.unique(cell_types)
    n_cells = cell_types.size
    n_pairs = ligand_indices.size
    outputs = []
    ligand = expression[:, ligand_indices]
    receptor = expression[:, receptor_indices]
    for cell_type in type_names:
        mask = (cell_types == cell_type).astype(np.float32)
        if mode == "sender":
            aggregate = adjacency_weights @ (receptor * mask[:, None])
            outputs.append(ligand * np.asarray(aggregate))
        elif mode == "receiver":
            aggregate = adjacency_weights @ (ligand * mask[:, None])
            outputs.append(np.asarray(aggregate) * receptor)
        else:
            raise ValueError("mode must be 'sender' or 'receiver'")
    return np.stack(outputs, axis=1).reshape(n_cells, len(type_names), n_pairs)


def _hill_scores(
    expression: np.ndarray,
    graph: SpatialGraph,
    cell_types: np.ndarray,
    ligand_indices: np.ndarray,
    receptor_indices: np.ndarray,
    *,
    kh: float,
    hill_n: float,
    log_trans: bool,
) -> np.ndarray:
    if not np.isfinite(kh) or kh <= 0:
        raise ValueError("kh must be a finite positive number")
    if not np.isfinite(hill_n) or hill_n <= 0:
        raise ValueError("hill_n must be a finite positive number")
    scale = float(np.max(expression))
    ligand = expression[:, ligand_indices]
    receptor = expression[:, receptor_indices]
    type_names = np.unique(cell_types)
    result = np.zeros((cell_types.size, len(type_names), ligand_indices.size), dtype=np.float64)
    edge_graph = graph.weights.tocoo()
    edge_types = np.searchsorted(type_names, cell_types[edge_graph.col])
    edge_bins = edge_graph.row * len(type_names) + edge_types
    for pair_index, (ligand_index, receptor_index) in enumerate(zip(ligand_indices, receptor_indices)):
        if scale == 0:
            aggregate = np.zeros((cell_types.size, len(type_names)), dtype=np.float64)
        else:
            z = (
                expression[edge_graph.row, ligand_index] / scale
                * expression[edge_graph.col, receptor_index] / scale
            )
            hill = np.zeros_like(z)
            positive = z > 0
            hill[positive] = expit(hill_n * (np.log(z[positive]) - np.log(kh)))
            aggregate = np.bincount(
                edge_bins,
                weights=edge_graph.data * hill,
                minlength=cell_types.size * len(type_names),
            ).reshape(cell_types.size, len(type_names))
        result[:, :, pair_index] = aggregate
    if log_trans:
        result = np.log1p(result)
    return result.astype(np.float32)


def aggregate_cell_pair_scores(
    cell_pair_scores: Sequence[Any] | np.ndarray,
    cell_types: Sequence[Any],
    *,
    receiver_adjacency: Optional[sp.spmatrix] = None,
    log_trans: bool = False,
    exclude_self: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate precomputed native cell-pair scores by receiver type.

    This is the adapter used for native COMMOT outputs.  Native COMMOT itself
    must provide the cell-pair score matrices and their spatial candidate graph.
    Each score matrix is converted and masked once, then multiplied by a
    sparse cell-type one-hot matrix; no dense cell-by-cell support matrix is
    constructed.
    """

    labels = np.asarray(cell_types).astype(str)
    n_cells = labels.size
    if sp.issparse(cell_pair_scores):
        matrices = [cell_pair_scores]
    elif isinstance(cell_pair_scores, np.ndarray) and cell_pair_scores.ndim in (2, 3):
        matrices = [cell_pair_scores] if cell_pair_scores.ndim == 2 else list(cell_pair_scores)
    else:
        matrices = list(cell_pair_scores)
    if not matrices:
        raise ValueError("cell_pair_scores must contain at least one LR score matrix")

    type_names, type_ids = np.unique(labels, return_inverse=True)
    onehot = sp.csr_matrix(
        (np.ones(n_cells, dtype=np.float64), (np.arange(n_cells), type_ids)),
        shape=(n_cells, len(type_names)),
    )
    if receiver_adjacency is None:
        support = None
    else:
        # copy=True prevents setdiag/eliminate_zeros from mutating a caller's
        # sparse matrix, including matrices with explicitly stored zeros.
        support = sp.csr_matrix(receiver_adjacency, dtype=np.float64, copy=True)
        if support.shape != (n_cells, n_cells):
            raise ValueError("receiver_adjacency must be square with one row per cell")
        support.eliminate_zeros()
        if support.nnz and not np.all(support.data == 1):
            raise ValueError("receiver_adjacency must be a binary sparse candidate graph")
        if exclude_self:
            support.setdiag(0)
            support.eliminate_zeros()

    result = np.zeros((n_cells, len(type_names), len(matrices)), dtype=np.float64)
    for pair_index, matrix in enumerate(matrices):
        if sp.issparse(matrix):
            values = matrix.tocsr(copy=True).astype(np.float64, copy=False)
        else:
            dense_values = np.asarray(matrix, dtype=np.float64)
            if dense_values.shape != (n_cells, n_cells):
                raise ValueError("each cell_pair_scores matrix must be square with one row per cell")
            values = sp.csr_matrix(dense_values)
        if values.shape != (n_cells, n_cells):
            raise ValueError("each cell_pair_scores matrix must be square with one row per cell")
        values.eliminate_zeros()
        if not np.isfinite(values.data).all() or (values.data < 0).any():
            raise ValueError("cell_pair_scores must contain finite, nonnegative values")
        if exclude_self:
            values.setdiag(0)
            values.eliminate_zeros()
        if support is not None:
            values = values.multiply(support).tocsr()
            values.eliminate_zeros()
        result[:, :, pair_index] = np.asarray(
            (values @ onehot).toarray(), dtype=np.float64
        )
    if log_trans:
        result = np.log1p(np.maximum(result, 0))
    return result.astype(np.float32), type_names


def build_communication_tensor(
    adata: Any,
    lr_prior: pd.DataFrame,
    *,
    estimator: str = "stMLnet",
    cell_type_col: str = "cell_type",
    k: int = 10,
    kernel: str = "exponential",
    kernel_scale: float = 1.0,
    sigma_factor: float = 1.0 / 3.0,
    spatial_method: str = "knn",
    spatial_radius: Optional[float] = None,
    spatial_max_neighbors: Optional[int] = None,
    spatial_max_edges: Optional[int] = None,
    spatial_radius_chunk_size: int = 10000,
    spatial_delaunay_qhull_options: Optional[str] = None,
    smooth: Optional[bool] = None,
    alpha: float = 0.5,
    isolated_policy: str = "preserve_input",
    mode: str = "sender",
    log_trans: Optional[bool] = None,
    kh: float = 0.5,
    hill_n: float = 1.0,
    cell_pair_scores: Optional[Sequence[Any] | np.ndarray] = None,
    receiver_adjacency: Optional[sp.spmatrix] = None,
) -> CommunicationTensorResult:
    """Construct the cell × receiver-type × LR communication tensor.

    The default estimator is the paper-derived ``stMLnet`` CCI calculation.
    ``commuspace`` is retained as a spelling-compatible alias for this same
    estimator.  Other supported estimators are ``liana_inflow``,
    ``spatialcellchat_hill``, ``niches_knn``, and ``commot``.  The first four
    calculate from the selected spatial graph.  ``commot`` aggregates native
    precomputed cell-pair scores and does not reimplement the native OT solver.

    Spatial parameter applicability:
      * ``spatial_method='knn'`` uses ``k`` and the local ``sigma_factor``;
        ``spatial_radius`` and radius controls are ignored by the KNN graph.
      * ``spatial_method='radius'`` requires ``spatial_radius``; the optional
        ``spatial_max_neighbors``, ``spatial_max_edges`` and
        ``spatial_radius_chunk_size`` controls apply to this graph.
      * ``spatial_method='delaunay'`` uses 2-D coordinates and optionally
        ``spatial_delaunay_qhull_options``; radius controls do not apply.

    For ``estimator='commot'``, ``cell_pair_scores`` must contain one
    ``(N, N)`` matrix per LR pair. Matrix row and column order must be exactly
    the order of ``adata.obs_names``. The score-matrix sequence order must be
    exactly the row order of ``lr_prior[['from', 'to']]``. If supplied,
    ``receiver_adjacency`` must use the same cell order. COMMOT scores are
    treated as native transport values: no spatial graph, distance kernel,
    expression smoothing or additional log transformation is applied.
    """

    estimator_key = _ESTIMATOR_ALIASES.get(str(estimator).lower().strip())
    if estimator_key is None:
        raise ValueError(f"Unknown estimator {estimator!r}; choose from {sorted(set(_ESTIMATOR_ALIASES))}")
    if mode not in {"sender", "receiver", "both"}:
        raise ValueError("mode must be 'sender', 'receiver', or 'both'")

    if estimator_key == "commot":
        _, cell_types, cell_names, lr_pairs = _prepare_metadata(
            adata, lr_prior, cell_type_col
        )
        expression = None
        type_names = np.unique(cell_types)
        coordinates = None
    else:
        expression, genes, ligand_indices, receptor_indices, cell_types, cell_names, lr_pairs = _prepare_inputs(
            adata, lr_prior, cell_type_col
        )
        type_names = np.unique(cell_types)
        coordinates = _validate_coordinates(adata.obsm["spatial"])

    if estimator_key == "commot":
        if mode != "sender":
            raise ValueError("commot cell-pair aggregation is sender-centric")
        if spatial_method != "knn" or kernel != "exponential":
            raise ValueError("COMMOT scores are precomputed; spatial_method must be 'knn' and kernel 'exponential'")
        smooth = False if smooth is None else bool(smooth)
        log_trans = False if log_trans is None else bool(log_trans)
        if smooth:
            raise ValueError("COMMOT native scores do not support expression smoothing")
    else:
        smooth = True if smooth is None else bool(smooth)
        log_trans = True if log_trans is None else bool(log_trans)
        if estimator_key == "niches_knn":
            if kernel not in {"exponential", "flat"}:
                raise ValueError("niches_knn supports only the binary/flat aggregation")

    if estimator_key == "commot":
        if cell_pair_scores is None:
            raise ValueError("cell_pair_scores is required for estimator='commot'")
        if sp.issparse(cell_pair_scores):
            score_count = 1
        elif isinstance(cell_pair_scores, np.ndarray):
            if cell_pair_scores.ndim == 2:
                score_count = 1
            elif cell_pair_scores.ndim == 3:
                score_count = int(cell_pair_scores.shape[0])
            else:
                raise ValueError("cell_pair_scores must be a square matrix or a stack of square matrices")
        else:
            score_count = len(cell_pair_scores)
        if score_count != len(lr_pairs):
            raise ValueError(
                "cell_pair_scores count must equal the number of LR pairs: "
                f"got {score_count}, expected {len(lr_pairs)}"
            )
        tensor, type_names = aggregate_cell_pair_scores(
            cell_pair_scores,
            cell_types,
            receiver_adjacency=receiver_adjacency,
            log_trans=log_trans,
        )
        graph = None
    else:
        graph_kernel = "flat" if estimator_key == "niches_knn" else kernel
        graph = build_spatial_graph(
            coordinates,
            k=k,
            cell_types=cell_types if smooth else None,
            kernel=graph_kernel,
            kernel_scale=kernel_scale,
            sigma_factor=sigma_factor,
            method=spatial_method,
            radius=spatial_radius,
            max_neighbors=spatial_max_neighbors,
            max_edges=spatial_max_edges,
            radius_chunk_size=spatial_radius_chunk_size,
            delaunay_qhull_options=spatial_delaunay_qhull_options,
        )
        smoothed = smooth_expression(
            expression,
            graph.same_type_adjacency,
            alpha=alpha,
            isolated_policy=isolated_policy,
        ) if smooth else expression.astype(np.float32, copy=False)

        if estimator_key == "stmlnet":
            if mode == "both":
                sender = _product_scores(
                    smoothed, graph, cell_types, ligand_indices, receptor_indices,
                    mode="sender", adjacency_weights=graph.weights,
                )
                receiver = _product_scores(
                    smoothed, graph, cell_types, ligand_indices, receptor_indices,
                    mode="receiver", adjacency_weights=graph.weights,
                )
                raw = np.concatenate([sender, receiver], axis=2)
                lr_pairs = [f"{pair}_sender" for pair in lr_pairs] + [f"{pair}_receiver" for pair in lr_pairs]
            else:
                raw = _product_scores(
                    smoothed, graph, cell_types, ligand_indices, receptor_indices,
                    mode=mode, adjacency_weights=graph.weights,
                )
            tensor = np.log1p(np.maximum(raw, 0)) if log_trans else raw.astype(np.float32)
        elif estimator_key == "liana_inflow":
            if mode != "sender":
                raise ValueError("liana_inflow is implemented as sender-centric")
            ligand = smoothed[:, ligand_indices]
            receptor = smoothed[:, receptor_indices]
            receiver_degree = np.asarray(graph.weights.sum(axis=0)).ravel()
            inverse_degree = np.divide(1.0, receiver_degree, out=np.zeros_like(receiver_degree), where=receiver_degree > 0)
            outputs = []
            for cell_type in type_names:
                mask = (cell_types == cell_type).astype(np.float64)
                aggregate = graph.weights @ (receptor * (mask * inverse_degree)[:, None])
                outputs.append(ligand * np.asarray(aggregate))
            raw = np.stack(outputs, axis=1)
            tensor = np.log1p(np.maximum(raw, 0)) if log_trans else raw.astype(np.float32)
        elif estimator_key == "spatialcellchat_hill":
            if mode != "sender":
                raise ValueError("spatialcellchat_hill is implemented as sender-centric")
            tensor = _hill_scores(
                smoothed, graph, cell_types, ligand_indices, receptor_indices,
                kh=kh, hill_n=hill_n,
                log_trans=log_trans,
            )
        elif estimator_key == "niches_knn":
            if mode != "sender":
                raise ValueError("niches_knn is implemented as sender-centric")
            raw = _product_scores(
                smoothed, graph, cell_types, ligand_indices, receptor_indices,
                mode="sender", adjacency_weights=graph.adjacency,
            )
            tensor = np.log1p(np.maximum(raw, 0)) if log_trans else raw.astype(np.float32)

    tensor = np.asarray(tensor, dtype=np.float32)
    if tensor.shape != (cell_types.size, type_names.size, len(lr_pairs)):
        raise RuntimeError(
            "communication tensor axes are inconsistent with cell/type/LR names: "
            f"shape={tensor.shape}, expected={(cell_types.size, type_names.size, len(lr_pairs))}"
        )

    if estimator_key == "commot":
        effective_kernel = "native_precomputed"
        effective_kernel_scale = None
        effective_sigma_factor = None
        effective_spatial_method = "precomputed"
        effective_alpha = None
    elif estimator_key == "niches_knn":
        effective_kernel = "binary_adjacency"
        effective_kernel_scale = None
        effective_sigma_factor = None
        effective_spatial_method = str(spatial_method).lower().strip()
        effective_alpha = alpha
    else:
        effective_kernel = kernel
        effective_kernel_scale = kernel_scale
        effective_sigma_factor = sigma_factor
        effective_spatial_method = str(spatial_method).lower().strip()
        effective_alpha = alpha

    metadata = {
        "estimator": estimator_key,
        "method": "stMLnet" if estimator_key == "stmlnet" else estimator_key,
        "kernel": effective_kernel,
        "distance_weight": effective_kernel,
        "kernel_scale": effective_kernel_scale,
        "k": None if estimator_key == "commot" else k,
        "sigma_factor": effective_sigma_factor,
        "spatial_method": effective_spatial_method,
        "spatial_radius": None if estimator_key == "commot" else spatial_radius,
        "spatial_max_neighbors": None if estimator_key == "commot" else spatial_max_neighbors,
        "spatial_max_edges": None if estimator_key == "commot" else spatial_max_edges,
        "spatial_radius_chunk_size": None if estimator_key == "commot" else spatial_radius_chunk_size,
        "smooth": smooth,
        "alpha": effective_alpha,
        "smoothing_ct": smooth,
        "isolated_policy": isolated_policy,
        "mode": mode,
        "aggregation": "sum",
        "log_trans": log_trans,
        "n_cells": int(cell_types.size),
        "n_receiver_types": int(len(type_names)),
        "n_lr_pairs": int(len(lr_pairs)),
        "native_commot_solver": False,
        "precomputed_native_transport": estimator_key == "commot",
    }
    return CommunicationTensorResult(
        tensor=tensor,
        cell_names=cell_names,
        cell_type_names=type_names,
        lr_pairs=lr_pairs,
        metadata=metadata,
    )


__all__ = [
    "SpatialGraph",
    "CommunicationTensorResult",
    "aggregate_cell_pair_scores",
    "build_spatial_graph",
    "compute_cell_type_abundance",
    "smooth_expression",
    "transform_distance_kernel",
    "build_communication_tensor",
]

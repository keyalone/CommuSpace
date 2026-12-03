import numpy as np
import pandas as pd
import anndata as ad

from CommuSpace import (
    cal_cell_L_R,
    louvain_clustering_O_CC,
    normalize_then_clip,
    select_ranks,
    train_cp_decomposition,
)


def test_small_end_to_end_pipeline():
    rng = np.random.default_rng(2025)
    n_cells = 12
    data = ad.AnnData(rng.poisson(3, (n_cells, 4)).astype(np.float32))
    data.var_names = ["L1", "R1", "L2", "R2"]
    data.obs_names = [f"cell_{i}" for i in range(n_cells)]
    data.obs["cell_type"] = pd.Categorical(["A", "B", "C"] * 4)
    data.obsm["spatial"] = rng.normal(size=(n_cells, 2))
    data.obs["niche"] = pd.Categorical(["x", "y"] * 6)
    lr = pd.DataFrame({"from": ["L1", "L2"], "to": ["R1", "R2"]})

    normalize_then_clip(data, 95)
    tensor, cell_names, receiver_types, lr_names = cal_cell_L_R(
        data, lr, "cell_type", k=3
    )
    assert tensor.shape == (n_cells, len(receiver_types), len(lr_names))
    assert np.isfinite(tensor).all()
    assert (tensor >= 0).all()

    A, B, C, weights, *_ = train_cp_decomposition(
        tensor, rank=2, nmf_trials=1, epochs=2
    )
    assert weights.shape == (2,)
    assert A.shape == (n_cells, 2)
    assert B.shape[1] == C.shape[1] == 2
    assert np.isfinite(weights.detach().cpu().numpy()).all()
    assert np.isfinite(A.detach().cpu().numpy()).all()
    assert np.isfinite(B.detach().cpu().numpy()).all()
    assert np.isfinite(C.detach().cpu().numpy()).all()
    assert (A.detach().cpu().numpy() >= 0).all()
    assert (B.detach().cpu().numpy() >= 0).all()
    assert (C.detach().cpu().numpy() >= 0).all()
    U = A.detach().cpu().numpy()

    Z, labels_by_k, similarity, extra = louvain_clustering_O_CC(
        data,
        U,
        K_list=[2],
        n_pc=2,
        neighborhood=3,
        min_res=0.1,
        max_res=0.2,
        interval=0.1,
        times_random_running=1,
        plot=False,
        save_pdf=False,
        merge_small=False,
    )
    assert 2 in labels_by_k
    assert similarity.shape == (n_cells, n_cells)
    data.obs["niche"] = pd.Categorical(labels_by_k[2])

    enrichment, pval, pval_adj, significant = select_ranks(
        data,
        U,
        niche_idx="niche",
        plot_fig=False,
        save=False,
    )
    assert enrichment.shape == pval.shape == pval_adj.shape
    assert isinstance(significant, dict)

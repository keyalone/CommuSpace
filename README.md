<h1> <p align="center">
    Communication-space representation of multicellular tissue organization
</p> </h1>



**CommuSpace**,  a relational representation framework that embeds cells into a communication space defined by local intercellular communication architecture in spatial transcriptomics data. In this space, similarity reflects shared communication architecture rather than transcriptional identity or neighboring cellular composition alone, allowing transcriptionally distinct cells to converge toward shared organizational states while separating similar phenotypes across distinct communication contexts. Stable organizational states emerge within communication space as recurrent communication ecosystems.

<p align="center">
  <img src="Fig1.png" width="900"> 
</p>

## Installation

The supported release target is Python 3.10. Install directly from GitHub:

```bash
git clone https://github.com/keyalone/CommuSpace.git
cd CommuSpace
python -m pip install .
```

The manuscript environment is also provided in [`environment.yml`](environment.yml):

```bash
conda env create -f environment.yml
conda activate CommuSpace
```

Verify an installed package from outside the source checkout:

```bash
python -c "import CommuSpace as CS; print(CS.__file__)"
```

The package uses PyTorch for CP decomposition. The package and current CP
helpers run on CPU by default; GPU execution requires a CUDA-matched PyTorch
installation selected for the host. `setup.py` does not force a CUDA runtime.

## Repository Contents

The formal package is under `CommuSpace/`, focused tests are under `tests/`,
and two historical notebooks are under `demo/`. The notebooks are usage
references and are not claimed here as complete fresh reproductions of the
paper. The data and historical experiment audit is documented in
[`REPRODUCIBILITY_CHECKLIST.md`](REPRODUCIBILITY_CHECKLIST.md).

## Cell-level CCI with `cal_cell_L_R`

The formal entry point remains `cal_cell_L_R`. Its default CCI estimator is
the paper-derived `stMLnet` method. `CommuSpace` is the Python library name;
it is not the name of the default CCI estimator. The function accepts an
AnnData object whose
`obsm['spatial']` contains coordinates, an observation column with cell types,
and a ligand-receptor table with `from` and `to` columns.

```python
from CommuSpace import cal_cell_L_R

communication_tensor, cells, receiver_types, lr_names = cal_cell_L_R(
    adata,
    lr_prior,
    cell_type_col="cell_type",
    estimator="stMLnet",          # original paper-derived default
    k=100,
    kernel="exponential",         # paper default
    spatial_method="knn",         # knn, radius, or delaunay
    smoothing_ct=True,
    smooth_para=0.5,
)

```

The lower-level implementation is available as
`CommuSpace.communication.build_communication_tensor`; the public
`cal_cell_L_R()` wrapper preserves the historical library entry point.

The available expression-based estimators are `stMLnet`, `liana_inflow`,
`spatialcellchat_hill`, and `niches_knn`; `commot` is the precomputed native
transport adapter. The historical spelling
`estimator="commuspace"` is retained as an alias for `stMLnet`; it does not
select a separate original CommuSpace CCI formula. All formal estimators use
their validated sum aggregation. `kernel` supports `exponential`, `gaussian`,
`diffusion`, and `flat`. `spatial_method` supports the
original KNN graph plus the validated `radius` and 2-D `delaunay` graphs;
radius-specific controls are exposed as `spatial_radius`,
`spatial_max_neighbors`, `spatial_max_edges`, and `spatial_radius_chunk_size`.
The legacy `cal_K_neighboorhood` and `cal_cell_L_R` functions accept the same
spatial graph parameters, while calls that omit them retain the original KNN
behavior. For `spatial_method="knn"`, `k` and `sigma_factor_dist` apply. For
`spatial_method="radius"`, `spatial_radius` is required and the optional
`spatial_max_neighbors`, `spatial_max_edges`, and
`spatial_radius_chunk_size` controls apply. For `spatial_method="delaunay"`,
coordinates must be two-dimensional and only `spatial_delaunay_qhull_options`
is method-specific. Cell-type abundance remains available as an independent
utility and is not appended to the communication tensor.

Native COMMOT optimal transport is kept external: pass one precomputed
`(N, N)` cell-pair score matrix per LR pair with `estimator="commot"` and
`cell_pair_scores`. Matrix rows and columns, and any `receiver_adjacency`,
must follow `adata.obs_names` exactly. The score sequence must follow the
same LR pair order as `lr_prior[['from', 'to']]`; no reordering is performed.

The four returned objects are the communication tensor and its three aligned
axes: cell names, cell-type names and LR channel names.

### Input Requirements

`adata` must provide finite nonnegative expression values in `adata.X`, cell
labels in `adata.obs[cell_type_col]`, cell identifiers in `adata.obs_names`,
and spatial coordinates in `adata.obsm['spatial']`. `lr_prior` must be a
nonempty table with unique `from` and `to` columns whose genes occur in
`adata.var_names`.

The output tensor has shape `(n_cells, n_receiver_types, n_lr_pairs)` and is a
pure LR tensor. Cell-type abundance is not appended as a feature channel.

The supported spatial networks are KNN, radius, and 2-D Delaunay. The
supported distance kernels are exponential, gaussian, diffusion, and flat.
Formal estimators use sum aggregation. The default is KNN + stMLnet +
exponential kernel with the paper's local distance scale and expression
smoothing.

## License and Repository

CommuSpace is released under the MIT License; see [`LICENSE`](LICENSE).
Source repository: <https://github.com/keyalone/CommuSpace>.


 
## Contact information
Please do not hesitate to contact Dr. Hui-Sheng Li (<lihs@mails.ccnu.edu.cn>) or Prof. Xiao-Fei Zhang (<zhangxf@ccnu.edu.cn>) to seek any clarifications regarding any contents.

# CommuSpace

**Communication-space representation of multicellular tissue organization**

[Installation](#installation) · [Quick start](#quick-start) · [Tutorials](#tutorials) · [Contact](#contact)

## Overview

CommuSpace is a Python framework for studying multicellular organization in spatial transcriptomics data through ligand–receptor-mediated intercellular communication. Rather than representing cells by transcriptional identity or neighborhood composition alone, CommuSpace embeds cells into a **communication space** defined by their local communication architecture. In this space, transcriptionally distinct cells can share similar communication contexts, while cells of the same type can occupy distinct organizational states.

CommuSpace constructs a cell-by-neighboring-population-by-ligand–receptor communication tensor and uses nonnegative tensor decomposition to learn interpretable communication programs. The resulting cell representation enables the identification and hierarchical characterization of **communication ecosystems (CEs)**, together with the neighboring cell populations and ligand–receptor pairs that characterize them.

<p align="center">
  <img src="Fig1.png" alt="Overview of the CommuSpace framework" width="800">
</p>

## Installation

We recommend using Python 3.10 in a dedicated Conda environment.

```bash
conda create -n CommuSpace python=3.10 -y
conda activate CommuSpace

git clone https://github.com/keyalone/CommuSpace.git
cd CommuSpace
pip install .
```

Alternatively, use the supplied [`environment.yml`](environment.yml) to create the environment after cloning the repository, then run `pip install .` in the activated environment.

Verify the installation in Python:

```python
import CommuSpace as CS
```

## Quick start

CommuSpace takes two inputs:

- An `AnnData` object containing nonnegative, preprocessed gene expression in `adata.X`, cell-type annotations in `adata.obs["cell_type"]`, and spatial coordinates in `adata.obsm["spatial"]`.
- A ligand–receptor table (`lr_prior`) with `from` and `to` columns specifying unique ligand–receptor pairs whose genes are present in the expression matrix.

The following example illustrates the workflow for a small spatial transcriptomics dataset. Replace the file paths with those of your own data.

```python
import scanpy as sc
import pandas as pd
import CommuSpace as CS

adata = sc.read_h5ad("spatial_data.h5ad")
lr_prior = pd.read_csv("lr_prior.tsv", sep="\t")

# 1. Construct the communication tensor
T, cells, cell_types, lr_pairs = CS.utils.cal_cell_L_R(
    adata, lr_prior, cell_type_col="cell_type"
)

# 2. Learn communication programs and the communication space
U, V, W, weights, *_ = CS.cp.train_cp_decomposition(T, rank=6)
adata.obsm["X_commuspace"] = U.detach().cpu().numpy()

# 3. Identify communication ecosystems
Z, labels_by_K, _, _ = CS.utils.louvain_clustering_O_CC(
    adata, adata.obsm["X_commuspace"], K_list=[7],
    plot=False, save_pdf=False
)
adata.obs["CE"] = pd.Categorical(labels_by_K[7])
```

`U` represents cells in communication space, while `V` and `W` describe the contributions of neighboring cell populations and ligand–receptor pairs to each communication program, respectively. The rank and number of ecosystems above are illustrative and should be selected for each dataset.

By default, CommuSpace uses a KNN spatial graph, a locally adaptive exponential distance kernel, cell-type-restricted expression smoothing and stMLnet communication scoring. Alternative spatial graphs, distance kernels and communication estimators are available through `cal_cell_L_R()`, including support for externally computed COMMOT scores. See the tutorials for analysis of large spatial datasets.

## Tutorials

The following Jupyter notebooks demonstrate the application of CommuSpace to human breast cancer spatial transcriptomics data.

| Tutorial | Notebook |
| :--- | :--- |
| Communication ecosystems in tumor architecture and specialized boundary states | [BC_rep.ipynb](demo/BC_rep.ipynb) |
| Ecosystem-associated CD8+ T-cell heterogeneity in the tumor microenvironment | [BC_CD8.ipynb](demo/BC_CD8.ipynb) |

The notebooks are being updated to match the current package interface.

## Contact

For installation problems, bug reports or feature requests, please open an issue on [GitHub](https://github.com/keyalone/CommuSpace/issues).

For questions about the method or its biological applications, please contact:

- Dr. Hui-Sheng Li — [lihs@mails.ccnu.edu.cn](mailto:lihs@mails.ccnu.edu.cn)
- Prof. Xiao-Fei Zhang — [zhangxf@ccnu.edu.cn](mailto:zhangxf@ccnu.edu.cn)

CommuSpace is distributed under the [MIT License](LICENSE).

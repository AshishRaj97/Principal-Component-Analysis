# PCA from Scratch

This repository contains a minimal implementation of **Principal Component Analysis (PCA)** using NumPy with an API similar to scikit-learn.

The goal of this project is to understand how PCA works internally by implementing the algorithm from first principles. This project was created as preparation for implementing more advanced algorithms such as **Geographically Weighted PCA (GWPCA)**.

## Overview

Principal Component Analysis is a dimensionality reduction technique that finds orthogonal directions (principal components) capturing the maximum variance in a dataset. The data is then projected onto these components to obtain a lower-dimensional representation.

This implementation follows the standard procedure:

1. Center the data by subtracting the feature means  
2. Compute Singular Value Decomposition (SVD)  
3. Extract principal components  
4. Project the data onto the selected components  

SVD is used because it is numerically stable and commonly used in modern PCA implementations.

## Implementation

The implementation is split into two files:

- **`base.py`** – shared utilities such as input validation, centering, and fitted-state checks  
- **`pca.py`** – the main PCA estimator implementing:
  - `fit`
  - `transform`
  - `fit_transform`
  - `inverse_transform`

The estimator exposes standard PCA attributes:

- `components_`
- `explained_variance_`
- `explained_variance_ratio_`
- `singular_values_`

## Demonstration

The notebook `pca_explore.ipynb` demonstrates:

- the PCA algorithm
- how the implementation works
- comparison with scikit-learn
- visualization using the Iris dataset

Outputs match scikit-learn PCA up to sign ambiguity, which is expected because singular vectors are not unique in sign.

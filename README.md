# Principal Component Analysis from Scratch

A NumPy-based implementation of **Principal Component Analysis (PCA)** built to understand the algorithm beyond calling a library function. The project follows a scikit-learn-style estimator interface and compares the implementation with scikit-learn on a demonstration dataset.

This work was also a learning step toward understanding more advanced methods, including geographically weighted PCA.

## Why this project?

PCA transforms correlated features into a smaller set of orthogonal components that retain as much of the original variance as possible. Implementing it directly is a useful way to understand centering, singular value decomposition, projection, and reconstruction.

## How it works

1. Validate the input matrix.
2. Calculate and subtract the feature-wise mean.
3. Apply Singular Value Decomposition (SVD).
4. Select the leading principal directions.
5. Project the data into the lower-dimensional space.
6. Reconstruct an approximation of the original data when requested.

SVD is used as a numerically stable way to obtain principal directions.

## Implementation

The repository separates shared estimator utilities from the PCA implementation:

- **base.py** – shared utilities, input validation, centering, and fitted-state checks.
- **pca.py** – PCA estimator methods: fit, transform, fit_transform, and inverse_transform.

The fitted estimator exposes:
- components_
- explained_variance_
- explained_variance_ratio_
- singular_values_

## Demonstration

The pca_explore.ipynb notebook demonstrates the algorithm, applies the implementation to the Iris dataset, visualizes the reduced representation, and compares the results with scikit-learn PCA.

The principal directions can differ in sign while representing the same subspace. This sign ambiguity is expected with singular vectors and should not be mistaken for a disagreement in the PCA result.

## Run locally

~~~bash
git clone https://github.com/AshishRaj97/Principal-Component-Analysis.git
cd Principal-Component-Analysis
python -m venv .venv
pip install numpy pandas matplotlib scikit-learn jupyter
~~~

Open pca_explore.ipynb in Jupyter to run the demonstration.

## Scope and limitations

This is an educational implementation rather than a drop-in replacement for scikit-learn. Before using it in production, the implementation should be tested across edge cases such as constant columns, rank-deficient matrices, invalid component counts, non-finite values, and data with fewer samples than features.

The repository would benefit from a dedicated automated test suite and a documented estimator API.

## Possible next steps

- Add unit tests for validation, fitted-state behavior, and reconstruction.
- Compare explained variance and subspace agreement against scikit-learn.
- Document supported input shapes and component-count constraints.
- Add examples using synthetic data with known principal directions.

## Author

**Ashish Raj** · [GitHub](https://github.com/AshishRaj97) · [LinkedIn](https://www.linkedin.com/in/ashish-raj-327596306/)

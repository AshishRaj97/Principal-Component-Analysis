import numpy as np
from base import BasePCA


class PCA(BasePCA):
    """
    Principal Component Analysis (PCA)

    Parameters
    ----------
    n_components : int or None, default=None
        Number of principal components to keep.
    """

    def __init__(self, n_components=None):
        self.n_components = n_components


    def fit(self, X, y=None):
        """
        Fit the PCA model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        """

        X = self._validate_data(X)

        n_samples, n_features = X.shape
        n_components = self._validate_n_components(X)

        # Center data
        X_centered = self._center_data(X)

        # Singular Value Decomposition
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Principal components
        self.components_ = Vt[:n_components]

        # Singular values
        self.singular_values_ = S[:n_components]

        # Explained variance
        explained_variance = (S**2) / (n_samples - 1)
        self.explained_variance_ = explained_variance[:n_components]

        # Explained variance ratio
        total_variance = explained_variance.sum()
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
        )

        # Metadata
        self.n_samples_ = n_samples
        self.n_features_in_ = n_features
        self.n_components_ = n_components

        return self


    def transform(self, X):
        """
        Apply dimensionality reduction to X.
        """

        self._check_is_fitted()

        X = self._validate_data(X)
        X_centered = X - self.mean_

        return X_centered @ self.components_.T


    def fit_transform(self, X, y=None):
        """
        Fit PCA and apply dimensionality reduction.
        """

        return self.fit(X).transform(X)


    def inverse_transform(self, X):
        """
        Transform data back to its original space.
        """

        self._check_is_fitted()
        X = np.asarray(X)

        return X @ self.components_ + self.mean_
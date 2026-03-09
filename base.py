import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class BasePCA(BaseEstimator, TransformerMixin):
    """Base class providing shared PCA utilities."""

    def _validate_data(self, X):
        """Validate input array."""
        X = np.asarray(X)

        if X.ndim != 2:
            raise ValueError("Input data must be 2D.")

        if X.shape[0] < 2:
            raise ValueError("At least two samples are required.")

        return X

    def _validate_n_components(self, X):
        """Validate the n_components parameter."""
        n_samples, n_features = X.shape
        max_components = min(n_samples, n_features)

        if self.n_components is None:
            return max_components

        if not isinstance(self.n_components, int):
            raise TypeError("n_components must be an integer or None.")

        if self.n_components <= 0:
            raise ValueError("n_components must be positive.")

        if self.n_components > max_components:
            raise ValueError(
                f"n_components={self.n_components} exceeds "
                f"min(n_samples, n_features)={max_components}"
            )

        return self.n_components

    def _center_data(self, X):
        """Center the dataset."""
        self.mean_ = np.mean(X, axis=0)
        return X - self.mean_


    def _check_is_fitted(self):
        """Check if estimator has been fitted."""
        if not hasattr(self, "components_"):
            raise RuntimeError("Estimator has not been fitted yet.")
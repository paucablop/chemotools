"""Global standardization of spectral data."""

# Authors: joshconers
# License: MIT

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from chemotools._doc_mixin import DocLinkMixin


class GlobalStandardScaler(
    DocLinkMixin, TransformerMixin, OneToOneFeatureMixin, BaseEstimator
):
    """Standardize spectra using one mean and standard deviation.

    The statistics are computed over all samples and wavelengths in the
    training data. Applying the same offset and scale to every wavelength
    preserves the shape of each spectrum.

    Parameters
    ----------
    with_mean : bool, default=True
        Subtract the global mean.

    with_std : bool, default=True
        Divide by the global standard deviation.

    copy : bool, default=True
        If False, transform the input in place when possible.

    Attributes
    ----------
    mean_ : float
        Global mean of the training data.

    var_ : float
        Global population variance of the training data (ddof=0).

    scale_ : float
        Global standard deviation, or 1 for constant data.

    n_features_in_ : int
        Number of wavelengths seen during fitting.

    Examples
    --------
    >>> from chemotools.scale import GlobalStandardScaler
    >>> scaler = GlobalStandardScaler()
    >>> scaler.fit_transform([[1, 5], [1, 5]])
    array([[-1.,  1.],
           [-1.,  1.]])
    >>> scaler.transform([[3, 7]])
    array([[0., 2.]])

    See Also
    --------
    sklearn.preprocessing.StandardScaler : Standardize each feature separately.
    """

    _parameter_constraints: dict = {
        "with_mean": ["boolean"],
        "with_std": ["boolean"],
        "copy": ["boolean"],
    }

    def __init__(
        self, with_mean: bool = True, with_std: bool = True, copy: bool = True
    ):
        self.with_mean = with_mean
        self.with_std = with_std
        self.copy = copy

    def fit(self, X: np.ndarray, y=None) -> "GlobalStandardScaler":
        """Compute the mean and variance across all samples and wavelengths."""
        self._validate_params()
        X = validate_data(self, X, dtype=np.float64)

        # Treat all intensities as observations of a single feature.
        scaler = StandardScaler().fit(X.reshape(-1, 1))
        self.mean_ = scaler.mean_[0]
        self.var_ = scaler.var_[0]
        self.scale_ = scaler.scale_[0]
        return self

    def _validate_input(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "scale_")
        X = validate_data(self, X, reset=False, dtype=np.float64, copy=self.copy)
        return np.require(X, requirements=["W"])

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        """Apply the training statistics to each spectrum."""
        X = self._validate_input(X)
        if self.with_mean:
            X -= self.mean_
        if self.with_std:
            X /= self.scale_
        return X

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Restore spectra to their original scale."""
        X = self._validate_input(X)
        if self.with_std:
            X *= self.scale_
        if self.with_mean:
            X += self.mean_
        return X

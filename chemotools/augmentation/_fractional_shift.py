"""
The :mod:`chemotools.augmentation._fractional_shift` module
implements the FractionalShift transformer to shift signals
by a random fractional amount using cubic spline
interpolation.
"""

# Authors: Pau Cabaneros
# License: MIT

from typing import Literal, Optional

import numpy as np
from scipy import stats
from scipy.interpolate import CubicSpline
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, Real, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data

from chemotools._doc_mixin import DocLinkMixin
from chemotools.augmentation._base import _RandomStateMixin


class FractionalShift(
    _RandomStateMixin,
    DocLinkMixin,
    TransformerMixin,
    OneToOneFeatureMixin,
    BaseEstimator,
):
    """
    Shift signals by a random fractional amount using cubic spline interpolation.

    Parameters
    ----------
    shift : float, default=0.0
        Maximum absolute shift applied to each signal.
        A random shift is drawn uniformly from [-shift, +shift].

    min_shift : float or None, default=None
        Minimum absolute shift applied to each signal. When provided, the
        shift is drawn uniformly  from the union of [-shift, -min_shift]
        and [min_shift, shift].

    padding_mode : {'zeros', 'constant', 'extend', 'mirror',
        'linear'}, default='linear'
        Padding strategy for extrapolated values.

    pad_value : float, default=0.0
        Used when `padding_mode='constant'`.

    random_state : int, RandomState instance or None, default=None
        Controls randomness.

    Attributes
    ----------
    n_features_in_ : int
        Number of features in the training data.

    rng_ : numpy.random.RandomState
        Random number generator created from ``random_state`` in :meth:`fit`.
        Each call to :meth:`transform` draws from it.

    Examples
    --------
    >>> from chemotools.augmentation import FractionalShift
    >>> from chemotools.datasets import load_fermentation_train
    >>> # Load sample data
    >>> X, _ = load_fermentation_train()
    >>> # Instantiate the transformer
    >>> transformer = FractionalShift(shift=2.0, padding_mode="linear")
    FractionalShift()
    >>> transformer.fit(X)
    >>> # Generate shifted data
    >>> X_shifted = transformer.transform(X)
    """

    _parameter_constraints: dict = {
        "shift": [Interval(Real, 0, None, closed="both")],
        "min_shift": [None, Interval(Real, 0, None, closed="both")],
        "padding_mode": [
            StrOptions({"zeros", "constant", "extend", "mirror", "linear"})
        ],
        "pad_value": [Real],
        "random_state": [None, int, np.random.RandomState],
    }

    def __init__(
        self,
        shift: float = 0.0,
        min_shift: Optional[float] = None,
        padding_mode: Literal[
            "zeros", "constant", "extend", "mirror", "linear"
        ] = "linear",
        pad_value: float = 0.0,
        random_state: Optional[int] = None,
    ):
        self.shift = shift
        self.min_shift = min_shift
        self.padding_mode = padding_mode
        self.pad_value = pad_value
        self.random_state = random_state

    def fit(self, X: np.ndarray, y=None) -> "FractionalShift":
        """
        Fit the transformer to the input data.
        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.

        y : None
            Ignored. Present for API consistency.

        Returns
        -------
        self : FractionalShift
            Fitted transformer.

        Raises
        ------
        ValueError
            If X is not a 2D array or contains non-finite values, or if
            `min_shift` is greater than `shift`.
        """
        # Validate the input parameters
        self._validate_params()

        if self.min_shift is not None and self.min_shift > self.shift:
            raise ValueError(
                f"min_shift ({self.min_shift}) must be smaller than or equal "
                f"to shift ({self.shift})."
            )

        X = validate_data(
            self, X, y="no_validation", ensure_2d=True, reset=True, dtype=np.float64
        )
        self.rng_ = check_random_state(self.random_state)
        return self

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        """
        Transform the input data by applying a random fractional shift to each signal.
        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input data to transform.

        y : None
            Ignored. Present for API consistency.
        Returns
        -------
        X_transformed : np.ndarray of shape (n_samples, n_features)
            Transformed data with applied shifts.

        Raises
        ------
        ValueError
            If X has different number of features than the training data,
            or if an invalid padding mode is specified.
        """
        check_is_fitted(self, "n_features_in_")
        X = validate_data(
            self,
            X,
            y="no_validation",
            ensure_2d=True,
            copy=True,
            reset=False,
            dtype=np.float64,
        )
        return np.array([self._shift_signal(x) for x in X])

    def _shift_signal(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        if self.min_shift is not None:
            mag = self.rng_.uniform(self.min_shift, self.shift)
            sign = self.rng_.choice([-1.0, 1.0])
            shift = sign * mag
        else:
            shift = self.rng_.uniform(-self.shift, self.shift)
        indices = np.arange(n)
        shifted_indices = indices + shift

        spline = CubicSpline(indices, x, bc_type="not-a-knot")
        shifted = spline(shifted_indices)

        # handle padding
        if self.padding_mode == "zeros":
            shifted[shifted_indices < 0] = 0
            shifted[shifted_indices >= n - 1] = 0
        elif self.padding_mode == "constant":
            shifted[shifted_indices < 0] = self.pad_value
            shifted[shifted_indices >= n - 1] = self.pad_value
        elif self.padding_mode == "extend":
            shifted[shifted_indices < 0] = x[0]
            shifted[shifted_indices >= n - 1] = x[-1]
        elif self.padding_mode == "mirror":
            shifted = self._apply_mirror_padding(x, shifted, shifted_indices)
        elif self.padding_mode == "linear":
            shifted = self._apply_linear_padding(x, shifted, shifted_indices)
        return shifted

    def _apply_mirror_padding(self, x, shifted, shifted_indices):
        n = len(x)
        left_len = np.sum(shifted_indices < 0)
        right_len = np.sum(shifted_indices >= n - 1)
        if left_len > 0:
            pad = np.tile(x[1:][::-1], int(np.ceil(left_len / (n - 1))))[:left_len]
            shifted[shifted_indices < 0] = pad
        if right_len > 0:
            pad = np.tile(x[:-1][::-1], int(np.ceil(right_len / (n - 1))))[:right_len]
            shifted[shifted_indices >= n - 1] = pad
        return shifted

    def _apply_linear_padding(self, x, shifted, shifted_indices):
        n = len(x)
        left_len = np.sum(shifted_indices < 0)
        right_len = np.sum(shifted_indices >= n - 1)

        if left_len > 0:
            points = x[: min(5, n)]
            slope, intercept, *_ = stats.linregress(np.arange(len(points)), points)
            new_x = np.arange(-left_len, 0)
            shifted[shifted_indices < 0] = slope * new_x + intercept

        if right_len > 0:
            points = x[-min(5, n) :]
            slope, intercept, *_ = stats.linregress(np.arange(len(points)), points)
            new_x = np.arange(len(points), len(points) + right_len)
            shifted[shifted_indices >= n - 1] = slope * new_x + intercept

        return shifted

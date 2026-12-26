"""
The :mod:`chemotools.smooth._savitzky_golay_filter` module
implements the Savitzky-Golay Filter (SGF) transformation.
"""

# Authors: Nusret Emirhan Salli <nusret.emirhan.salli@gmail.com>, Pau Cabaneros
# License: MIT

from numbers import Integral
from typing import Literal, Optional

import numpy as np
from sklearn.utils._param_validation import Interval, StrOptions

from chemotools._deprecation import (
    DEPRECATED_PARAMETER,
    deprecated_parameter_constraint,
    resolve_renamed_parameter,
)

from ._base import _BaseFIRFilter, _KernelNormalizationError

_DEFAULT_MAX_WINDOW_LENGTH = 51


class SavitzkyGolayFilter(_BaseFIRFilter):
    """
    A transformer that calculates the Savitzky-Golay filter of the input data.

    Parameters
    ----------
    window_length : int or "auto", default=3
        This filter accepts odd fixed window lengths of at least 3.
        With "auto", fit selects one window across the training spectra by
        generalized cross-validation (GCV).

    polyorder : int, optional
        The order of the polynomial to use for the Savitzky-Golay filter. Must be less
        than ``window_length``. Default is 1.

    window_size : int, optional
        Deprecated alias for ``window_length``.

    polynomial_order : int, optional
        Deprecated alias for ``polyorder``.

    mode : str, optional
        The mode to use for the Savitzky-Golay filter. Can be "nearest", "constant",
        "wrap", "mirror" or "interp". Default is "nearest".

    axis : int, optional
        Axis along which the filter is applied. Default is 1 (feature axis).
        Automatic window selection requires axis 1.

    max_window_length : int, default=51
        Upper bound in channels for automatic window selection. Candidates are
        odd, greater than ``polyorder + 1``, and no longer than the spectrum.

    Attributes
    ----------
    n_features_in_ : int
        The number of features in the training data.

    window_length_ : int
        The window length used to transform spectra after fitting.

    Notes
    -----
    Automatic selection pools squared residuals in the units of the training
    spectra and uses the trace of the smoother for the selected boundary mode.
    Equal GCV scores favor the shorter window.

    Examples
    --------
    >>> import numpy as np
    >>> from chemotools.smooth import SavitzkyGolayFilter
    >>> X = np.array([[0.0, 1.0, 2.0, 4.0, 2.0, 1.0, 0.0]])
    >>> sgf = SavitzkyGolayFilter(window_length="auto", polyorder=2).fit(X)
    >>> sgf.window_length_
    7
    >>> X_smoothed = sgf.transform(X)

    """

    _parameter_constraints: dict = {
        "window_length": [
            Interval(Integral, 1, None, closed="left"),
            StrOptions({"auto"}),
        ],
        "polyorder": [Interval(Integral, 0, None, closed="left")],
        "window_size": [
            Interval(Integral, 1, None, closed="left"),
            deprecated_parameter_constraint(),
        ],
        "polynomial_order": [
            Interval(Integral, 0, None, closed="left"),
            deprecated_parameter_constraint(),
        ],
        "mode": [StrOptions({"mirror", "constant", "nearest", "wrap", "interp"})],
        "axis": [Interval(Integral, 0, None, closed="left")],
        "max_window_length": [Interval(Integral, 3, None, closed="left")],
    }

    def __init__(
        self,
        window_length: int | Literal["auto"] = 3,
        polyorder: int = 1,
        mode: Literal["mirror", "constant", "nearest", "wrap", "interp"] = "nearest",
        axis: int = 1,
        window_size=DEPRECATED_PARAMETER,
        polynomial_order=DEPRECATED_PARAMETER,
        *,
        max_window_length: int = _DEFAULT_MAX_WINDOW_LENGTH,
    ) -> None:
        super().__init__(
            window_length=window_length, mode=mode, axis=axis, window_size=window_size
        )
        self.polyorder = polyorder
        self.polynomial_order = polynomial_order
        self.max_window_length = max_window_length

    def __setstate__(self, state: dict) -> None:
        """Restore parameters missing from older pickles."""
        super().__setstate__(state)
        if "polyorder" not in self.__dict__ and "polynomial_order" in self.__dict__:
            self.polyorder = self.polynomial_order
        if "polynomial_order" not in self.__dict__:
            self.polynomial_order = DEPRECATED_PARAMETER
        if "max_window_length" not in self.__dict__:
            self.max_window_length = _DEFAULT_MAX_WINDOW_LENGTH

    def fit(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> "SavitzkyGolayFilter":
        """
        Fit the Savitzky-Golay filter to the data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            The input data to fit the transformer.

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : SavitzkyGolayFilter
            The fitted transformer.
        """
        self.polyorder_ = resolve_renamed_parameter(
            new_name="polyorder",
            new_value=self.polyorder,
            new_default=1,
            old_name="polynomial_order",
            old_value=self.polynomial_order,
        )
        return super().fit(X, y)

    def transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Transform the input data by applying the Savitzky-Golay filter.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            The input data to transform.

        y : None
            Ignored to align with API.

        Returns
        -------
        X_transformed : np.ndarray of shape (n_samples, n_features)
            The transformed data.
        """
        return super().transform(X, y)

    def _select_window_length(
        self, X: np.ndarray, window_length: int | Literal["auto"]
    ) -> int:
        if window_length != "auto":
            return window_length

        self.__dict__.pop("kernel_", None)
        if self.axis != 1:
            raise ValueError('window_length="auto" requires axis=1.')

        n_features = X.shape[1]
        minimum = max(3, self.polyorder_ + 2)
        maximum = min(self.max_window_length, n_features)
        first_odd = minimum if minimum % 2 else minimum + 1
        windows = range(first_odd, maximum + 1, 2)
        if not windows:
            raise ValueError(
                f"No eligible odd window length between {minimum} and {maximum} "
                f"(n_features={n_features}). "
                "Reduce polyorder or increase max_window_length if the spectrum allows."
            )

        # A common scale avoids overflow when squaring residuals.
        scale = np.max(np.abs(X))
        if scale > 0:
            X = X / scale

        best_window = None
        best_score = np.inf
        for window in windows:
            score = self._score_window(X, window)
            if score < best_score:
                best_score = score
                best_window = window

        if best_window is None:
            raise ValueError("Could not score any window. Try a smaller polyorder.")
        return best_window

    def _score_window(self, X: np.ndarray, window_length: int) -> float:
        candidate = SavitzkyGolayFilter(window_length, self.polyorder_, self.mode)
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                candidate.fit(X)
        except _KernelNormalizationError:
            return np.inf

        coordinates = np.linspace(-1.0, 1.0, window_length)
        powers = np.vander(coordinates, self.polyorder_ + 1, increasing=True)
        if not np.allclose(candidate.kernel_ @ powers[:, 1:], 0, atol=1e-8):
            return np.inf

        if self.mode == "interp":
            _, _, rank, _, _ = np.polyfit(
                np.arange(window_length),
                np.zeros(window_length),
                self.polyorder_,
                full=True,
            )
            if rank < self.polyorder_ + 1:
                return np.inf

        n_features = X.shape[1]
        residual_fraction = 1 - candidate._smoothing_trace(n_features) / n_features
        if residual_fraction <= np.finfo(np.float64).eps:
            return np.inf

        residuals = X - candidate.transform(X)
        return float(np.mean(residuals**2) / residual_fraction**2)

    def _smoothing_trace(self, n_features: int) -> float:
        half = self._half_
        center = self.kernel_[half]
        trace = n_features * center
        if self.mode == "nearest":
            trace += 1 - center
        elif self.mode == "mirror":
            # Only even offsets can reflect a channel onto itself.
            left = self.kernel_[:half][::-1]
            right = self.kernel_[half + 1 :]
            trace += left[1::2].sum() + right[1::2].sum()
        elif self.mode == "interp":
            # Edge leverages sum to the local projection trace minus its center.
            trace = (n_features - self.window_length_) * center + self.polyorder_ + 1
        return float(trace)

    def _compute_kernel(self) -> np.ndarray:
        if self.polyorder_ >= self.window_length_:
            raise ValueError("polyorder must be < window_length.")
        # Prefer SciPy's reference coefficients in convolution form
        try:
            from scipy.signal import savgol_coeffs

            k = np.asarray(
                savgol_coeffs(
                    self.window_length_, self.polyorder_, deriv=0, use="conv"
                ),
                dtype=np.float64,
            )
        except Exception:
            # Robust LS fallback (intercept row of (A^T A)^{-1} A^T)
            m = (self.window_length_ - 1) // 2
            i = np.arange(-m, m + 1, dtype=np.float64)
            A = np.vander(i, N=self.polyorder_ + 1, increasing=True)
            ATA_inv = np.linalg.pinv(A.T @ A)
            k = (ATA_inv @ A.T)[0, :]
            k = 0.5 * (k + k[::-1])
        k /= k.sum()
        return k

    def _get_interp_order(self) -> int:
        """
        Return polynomial order for Savitzky-Golay extrapolation.

        This enables scipy-compatible polynomial extrapolation when mode='interp'.

        Returns
        -------
        int
            The polynomial order used in the Savitzky-Golay filter.
        """
        return self.polyorder_

    def _apply_filter_1d(self, x: np.ndarray) -> np.ndarray:
        """
        Override to use scipy-compatible edge handling for mode='interp'.

        For Savitzky-Golay with mode='interp', scipy uses a special algorithm:
        - Fits polynomial to edge windows
        - Evaluates polynomial values directly at edge points (no convolution!)
        - Uses standard convolution for middle section
        """
        if self.mode == "interp":
            # Use scipy's exact algorithm for interp mode
            return self._apply_sg_interp(x)
        else:
            # Use base class pad-then-convolve for other modes
            return super()._apply_filter_1d(x)

    def _apply_sg_interp(self, x: np.ndarray) -> np.ndarray:
        """
        Apply Savitzky-Golay filter with scipy-compatible interp mode.

        Replicates scipy's _fit_edges_polyfit behavior:
        1. Fit polynomial to first window_length points,
        evaluate at first half_window positions
        2. Apply standard convolution to ALL positions
        (with padding)
        3. Replace first half_window and last half_window
        positions with polynomial values
        """
        m = self._half_
        n = len(x)
        window_len = self.window_length_

        if n < window_len:
            # Signal too short for interp mode, fall back to edge padding
            x_padded = np.pad(x, (m, m), mode="edge")
            return np.convolve(x_padded, self.kernel_, mode="valid")

        # Apply standard convolution to entire signal
        # (with edge padding for the convolution itself)
        x_padded = np.pad(x, (m, m), mode="edge")
        result = np.convolve(x_padded, self.kernel_, mode="valid")

        # Now replace edges with polynomial-fitted values

        # Left edge: fit polynomial to first window and evaluate at edge positions
        x_left_window = x[:window_len]
        poly_left = np.polyfit(
            np.arange(window_len, dtype=np.float64),
            x_left_window,
            self.polyorder_,
        )
        indices_left = np.arange(m, dtype=np.float64)
        result[:m] = np.polyval(poly_left, indices_left)

        # Right edge: fit polynomial to last window and evaluate at edge positions
        x_right_window = x[-window_len:]
        poly_right = np.polyfit(
            np.arange(window_len, dtype=np.float64),
            x_right_window,
            self.polyorder_,
        )
        # Evaluate at the last m positions: [window_len-m, ..., window_len-1]
        indices_right = np.arange(window_len - m, window_len, dtype=np.float64)
        result[-m:] = np.polyval(poly_right, indices_right)

        return result

"""
The :mod:`chemotools.baseline._air_pls` module implements the
Adaptive Iteratively Reweighted Penalized Least Squares
(AirPLS) baseline correction algorithm
"""

# Authors: Niklas Zell <nik.zoe@web.de>, Pau Cabaneros
# License: MIT

from typing import Literal

import numpy as np
from sklearn.utils._param_validation import Interval, Real, StrOptions

from chemotools.smooth._base import _BaseWhittaker
from chemotools.utils._whittaker_solvers import WhittakerSolver

from ._base import _BaselineWhittakerMixin


class AirPls(_BaselineWhittakerMixin, _BaseWhittaker):
    """
    Adaptive Iteratively Reweighted Penalized Least Squares
    (AirPls) baseline correction.

    AirPls is a widely used algorithm for removing baselines from spectroscopic
    signals. It iteratively reweights residuals to suppress positive deviations
    (peaks) while adapting baseline estimates using an exponential weight update.
    A second-order difference operator (recommended) is used as the penalty term,
    ensuring the estimated baseline is smooth.

    The Whittaker smoothing step can be solved using either:

    - a **banded solver** (fast and memory-efficient, recommended for most spectra)
    - a **sparse LU solver** (more stable for ill-conditioned problems)

    For efficiency, AirPls supports warm-starting: when processing multiple spectra
    with similar baseline structure, weights from a previous fit can be reused,
    typically reducing the number of iterations required.

    Parameters
    ----------
    lam : float, default=1e4
        Regularization parameter controlling smoothness of the baseline.
        Larger values yield smoother baselines.

    nr_iterations : int, default=100
        Maximum number of reweighting iterations.

    solver_type : Literal["banded", "sparse"], default="banded"
        Backend used to solve the Whittaker linear system. Prefer
        ``"banded"`` (the default): it exploits the pentadiagonal structure
        of :math:`D^T D` with an O(n_features) LAPACK solve and is
        consistently faster. Use ``"sparse"`` only as a numerical fallback
        for ill-conditioned problems.

    max_iter_after_warmstart : int, default=20
        Maximum iterations allowed when warm-starting from previous weights.

    n_jobs : int, default=1
        Number of parallel jobs used during :meth:`transform`. Effective for
        both solver types because each sample is processed independently
        through the iteration loop. Benchmarks show roughly **4–5× speedup**
        with ``n_jobs=-1`` on 8 cores.

    Attributes
    ----------
    n_features_in_ : int
        The number of features in the input data.

    DtD_ : np.ndarray
        The precomputed banded representation of :math:`D^T D` for the
        second-order difference operator.

        * Stored as a banded representation (``solveh_banded``
          format) if ``solver_type='banded'``
        * Stored as a ``scipy.sparse`` CSC matrix if
          ``solver_type='sparse'``

    lam_ : float
        The regularization strength used during :meth:`fit`.

    self.w_init_ : np.ndarray
        The weights set for warm-starting.

    References
    ----------
    [1] Z.-M. Zhang, S. Chen, Y.-Z. Liang.
        "Baseline correction using adaptive iteratively reweighted penalized
        least squares." Analyst 135 (5), 1138–1146 (2010).

    Examples
    --------
    >>> from chemotools.baseline import AirPls
    >>> from chemotools.datasets import load_fermentation_train
    >>> # Load sample data
    >>> X, _ = load_fermentation_train()
    >>> # Instantiate the transformer
    >>> transformer = AirPls(lam=1e4, nr_iterations=100)
    AirPls()
    >>> transformer.fit(X)
    >>> # Remove baselines
    >>> X_corrected = transformer.transform(X)
    """

    _parameter_constraints: dict = {
        "lam": [Interval(Real, 0, None, closed="both")],
        "nr_iterations": [Interval(Real, 1, None, closed="both")],
        "solver_type": [StrOptions({"banded", "sparse"})],
        "max_iter_after_warmstart": [Interval(Real, 1, None, closed="both")],
        "n_jobs": _BaseWhittaker._parameter_constraints["n_jobs"],
    }

    def __init__(
        self,
        lam: float = 1e4,
        nr_iterations: int = 100,
        solver_type: Literal["banded", "sparse"] = "banded",
        max_iter_after_warmstart: int = 20,
        n_jobs: int = 1,
    ):
        _BaseWhittaker.__init__(self, lam=lam, solver_type=solver_type, n_jobs=n_jobs)
        _BaselineWhittakerMixin.__init__(
            self,
            nr_iterations=nr_iterations,
            max_iter_after_warmstart=max_iter_after_warmstart,
        )

    def fit(self, X: np.ndarray, y=None) -> "AirPls":
        """
        Fit AirPls model to spectra.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            The input spectra to fit the model to.

        y : None
            Ignored to align with API.

        Returns
        -------
        self : AirPls
            Fitted estimator.
        """
        return super().fit(X, y)

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        """Apply AirPls baseline correction.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            The input spectra to transform.

        y : None
            Ignored to align with API.

        Returns
        -------
        X_transformed : np.ndarray of shape (n_samples, n_features)
            The baseline-corrected spectra.
        """
        return super().transform(X, y)

    def _fit_core(
        self,
        X: np.ndarray,
        y=None,
        solver: WhittakerSolver | None = None,
    ) -> "AirPls":
        """Fit core implementation: compute warm-start weights.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Input spectra.
        y : None
            Ignored.
        solver : WhittakerSolver or None
            Whittaker solver instance, provided by ``_BaseWhittaker.fit``.

        Returns
        -------
        self : AirPls
            Fitted instance.
        """
        assert solver is not None
        self.w_init_ = self._compute_warmstart_weights(X, solver)
        return self

    def _transform_block(self, X_block: np.ndarray) -> np.ndarray:
        return self._apply_baseline_correction(X_block, self.solver_)

    def _calculate_baseline(
        self, x: np.ndarray, w: np.ndarray, max_iter: int, solver
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute AirPls baseline for a single spectrum.

        Parameters
        ----------
        x : ndarray
            Input spectrum.
        w : ndarray
            Initial weights.
        max_iter : int
            Maximum iterations.

        Returns
        -------
        z : ndarray
            Estimated baseline.
        w : ndarray
            Final weights.
        """
        x_abs_sum = np.abs(x).sum()

        for i in range(max_iter):
            # Step 1: Whittaker smoothing
            z = solver.solve(x, w)

            # Step 2: Residuals
            d = x - z
            if np.all(d == 0):
                break

            # Step 3: Negative residuals only
            mask = d < 0
            d_neg = d * mask
            dssn = -d_neg.sum()

            # Stopping criterion
            if dssn < 0.001 * x_abs_sum:
                break

            # Step 4: Update weights
            new_w = np.zeros_like(w)
            if dssn > 0:
                new_w[mask] = np.exp(i * (-d_neg[mask]) / dssn)

                # Boundary handling: d_neg.min() is the most-negative residual
                # (scalar, no allocation); valid here because dssn > 0 guarantees
                # at least one negative value in d_neg.
                new_w[0] = np.exp(i * (-d_neg.min()) / dssn)
                new_w[-1] = new_w[0]

            w = new_w

        return z, w

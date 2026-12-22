"""
The :mod:`chemotools.regression._kernel_pls_regression` module implements
Kernel PLS regression.
"""

# Authors: Ruggero Guerrini
# License: MIT

import warnings
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data


class KernelPLSRegression(RegressorMixin, TransformerMixin, BaseEstimator):
    """
    Kernel Partial Least Squares (KernelPLSRegression) regression.

    Implements non-linear regression by applying the kernel trick to map
    input data into a feature space, followed by PLS regression in that space.
    Latent variables are extracted by iteratively deflating the centered kernel
    matrix and the centered targets, following the algorithm in [1]_.

    Parameters
    ----------
    n_components : int, default=2
        Maximum number of PLS components to extract. Must not exceed the
        number of training samples.

    kernel : str, default="rbf"
        Kernel function to use. Supported: ``"rbf"``, ``"linear"``,
        ``"poly"``, ``"sigmoid"``.

    gamma : float, default=1.0
        Kernel coefficient for ``"rbf"``, ``"poly"``, and ``"sigmoid"``.

    degree : int, default=3
        Degree for the ``"poly"`` kernel. Ignored by other kernels.

    coef0 : float, default=1.0
        Independent term for ``"poly"`` and ``"sigmoid"`` kernels.
        Ignored by other kernels.

    scale_X : bool, default=False
        If True, standardize each feature of X before computing the kernel,
        using the population standard deviation. Constant features use a
        scale of one.

    scale : bool, default=False
        If True, scale each centered target to unit sample standard deviation.
        The kernel matrix is centered but not scaled.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during fit.

    X_train_ : ndarray of shape (n_samples, n_features)
        Training data stored for kernel computation at predict time, after
        optional input scaling.

    X_mean_ : ndarray of shape (n_features,)
        Per-feature mean used for input scaling. A zero vector when
        ``scale_X=False``.

    X_std_ : ndarray of shape (n_features,)
        Per-feature scale used for input scaling. A vector of ones when
        ``scale_X=False``; constant features have a scale of one.

    K_fit_rows_ : ndarray of shape (n_samples,)
        Per-column mean of the training kernel matrix, used for centering.

    K_fit_all_ : float
        Global mean of the training kernel matrix, used for centering.

    K_train_c_ : ndarray of shape (n_samples, n_samples)
        Centered training kernel matrix.

    x_scores_ : ndarray of shape (n_samples, n_components)
        PLS X scores on the training data. Columns are zero when extraction
        stops before the requested number of components.

    y_scores_ : ndarray of shape (n_samples, n_components)
        PLS Y scores on the training data. Columns are zero when extraction
        stops before the requested number of components.

    x_rotations_ : ndarray of shape (n_samples, n_components)
        Kernel-space projection used to compute scores with ``transform``.

    y_loadings_ : ndarray of shape (n_targets, n_components)
        PLS Y loadings in the centered and optionally scaled target space.

    coef_ : ndarray of shape (n_targets, n_samples)
        Dual regression coefficients in the original target units.

    intercept_ : ndarray of shape (n_targets,)
        Mean of each target used as the prediction intercept.

    y_mean_ : ndarray of shape (n_targets,)
        Mean of each target computed during fit.

    y_std_ : ndarray of shape (n_targets,)
        Per-target scale used during fit. A vector of ones when ``scale=False``;
        constant targets have a scale of one.

    y_was_1d_ : bool
        True if y was passed as a 1D array in fit.

    n_iter_ : list of int
        Number of iterations for each extracted component.

    n_components_ : int
        Number of components actually extracted.

    Notes
    -----
    Coefficients and rotations refer to training samples, not original input
    features, and must not be interpreted as spectral loadings or coefficients.
    The centered kernel requires quadratic storage in the number of samples.
    The sigmoid kernel is not positive semidefinite for all parameter choices,
    so it does not always define a reproducing kernel Hilbert space.

    References
    ----------
    .. [1] Rosipal, R. & Trejo, L. J. (2001).
        Kernel Partial Least Squares Regression in Reproducing Kernel
        Hilbert Space. Journal of Machine Learning Research, 2, 97-123.
        https://www.jmlr.org/papers/volume2/rosipal01a/rosipal01a.pdf

    Examples
    --------
    >>> import numpy as np
    >>> from chemotools.regression import KernelPLSRegression
    >>> rng = np.random.default_rng(42)
    >>> X = rng.normal(size=(100, 20))
    >>> X_test = rng.normal(size=(10, 20))
    >>> y = np.sin(X[:, 0]) + 0.5 * X[:, 1]**2 + 0.1 * rng.normal(size=100)
    >>> model = KernelPLSRegression(n_components=2, kernel="rbf", gamma=0.5)
    >>> model.fit(X, y)
    KernelPLSRegression(gamma=0.5)
    >>> y_hat = model.predict(X_test)
    >>> y_hat.shape
    (10,)
    """

    _parameter_constraints = {
        "n_components": [Interval(Integral, 1, None, closed="left")],
        "kernel": [StrOptions({"rbf", "linear", "poly", "sigmoid"})],
        "gamma": [Interval(Real, 0, None, closed="neither")],
        "degree": [Interval(Integral, 1, None, closed="left")],
        "coef0": [Interval(Real, None, None, closed="neither")],
        "scale_X": ["boolean"],
        "scale": ["boolean"],
    }

    def __init__(
        self,
        n_components: int = 2,
        kernel: str = "rbf",
        gamma: float = 1.0,
        degree: int = 3,
        coef0: float = 1.0,
        scale_X: bool = False,
        scale: bool = False,
    ):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.scale_X = scale_X
        self.scale = scale

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

    def apply_kernel(self, X: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        Compute the kernel matrix between two sets of samples.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            First set of input samples.

        X2 : ndarray of shape (n_samples_2, n_features)
            Second set of input samples.

        Returns
        -------
        K : ndarray of shape (n_samples, n_samples_2)
            Kernel matrix between X and X2.
        """
        params = {}
        if self.kernel in {"rbf", "poly", "sigmoid"}:
            params["gamma"] = self.gamma
        if self.kernel in {"poly", "sigmoid"}:
            params["coef0"] = self.coef0
        if self.kernel == "poly":
            params["degree"] = self.degree
        return pairwise_kernels(X, X2, metric=self.kernel, **params)

    def center_kernel(self, K: np.ndarray) -> np.ndarray:
        """
        Center a kernel matrix using the training kernel statistics.

        Parameters
        ----------
        K : ndarray of shape (n_samples, n_samples_train)
            Kernel matrix between input samples and training samples.

        Returns
        -------
        K_centered : ndarray of shape (n_samples, n_samples_train)
            Centered kernel matrix.
        """
        return K - self.K_fit_rows_ - K.mean(axis=1, keepdims=True) + self.K_fit_all_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelPLSRegression":
        """
        Fit the KernelPLSRegression model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training input data.

        y : ndarray of shape (n_samples,) or (n_samples, n_targets)
            Target values.

        Returns
        -------
        self : KernelPLSRegression
            Fitted estimator.
        """
        self._validate_params()
        X, y = validate_data(
            self, X, y, dtype=np.float64, multi_output=True, y_numeric=True, reset=True
        )
        self.y_was_1d_ = y.ndim == 1
        if self.y_was_1d_:
            y = y[:, None]
        n_samples, n_features = X.shape
        if self.n_components > n_samples:
            raise ValueError(
                f"n_components={self.n_components} must be <= n_samples={n_samples}."
            )

        self.X_mean_ = X.mean(axis=0) if self.scale_X else np.zeros(n_features)
        self.X_std_ = X.std(axis=0) if self.scale_X else np.ones(n_features)
        self.X_std_[self.X_std_ == 0] = 1.0
        self.X_train_ = (X - self.X_mean_) / self.X_std_
        self.y_mean_ = y.mean(axis=0)
        self.y_std_ = y.std(axis=0, ddof=1) if self.scale else np.ones(y.shape[1])
        self.y_std_[self.y_std_ == 0] = 1.0
        F = (y - self.y_mean_) / self.y_std_

        K = self.apply_kernel(self.X_train_, self.X_train_)
        self.K_fit_rows_ = K.mean(axis=0)
        self.K_fit_all_ = K.mean()
        self.K_train_c_ = self.center_kernel(K)
        T, U, Q = self._extract_components(F)

        self.n_components_ = len(self.n_iter_)
        self.x_scores_, self.y_scores_, self.y_loadings_ = T, U, Q
        self.x_rotations_ = np.zeros_like(T)
        if self.n_components_:
            k = self.n_components_
            # Solve on the right, allowing a rank-deficient projected kernel.
            M = T[:, :k].T @ self.K_train_c_ @ U[:, :k]
            self.x_rotations_[:, :k] = np.linalg.lstsq(M.T, U[:, :k].T, rcond=None)[0].T
        self.coef_ = (
            (self.x_rotations_ @ T.T @ ((y - self.y_mean_) / self.y_std_)) * self.y_std_
        ).T
        self.intercept_ = self.y_mean_.copy()
        return self

    def _extract_components(self, F):
        n_samples = F.shape[0]
        E = self.K_train_c_.copy()
        T = np.zeros((n_samples, self.n_components))
        U = np.zeros_like(T)
        Q = np.zeros((F.shape[1], self.n_components))
        self.n_iter_ = []
        eps = np.finfo(float).eps
        initial_y_norm = np.linalg.norm(F)
        initial_kernel_norm = np.linalg.norm(E)
        for i in range(self.n_components):
            u = F[:, np.argmax(np.std(F, axis=0))].copy()
            if np.linalg.norm(u) <= eps * initial_y_norm:
                break
            norm_u = 0.0
            u_limit = eps * initial_y_norm**2
            for iteration in range(1, 2001):
                t = E @ u
                norm_t = np.linalg.norm(t)
                t_limit = eps * initial_kernel_norm * np.linalg.norm(u)
                if norm_t <= t_limit:
                    break
                t /= norm_t
                q = F.T @ t
                u_new = F @ q
                norm_u = np.linalg.norm(u_new)
                if norm_u <= u_limit:
                    break
                u_new /= norm_u
                crit = np.linalg.norm(u_new - u) / np.linalg.norm(u)
                u = u_new
                if crit <= 1e-9:
                    break
            else:
                warnings.warn("Kernel PLS did not converge.", ConvergenceWarning)
            if norm_t <= t_limit or norm_u <= u_limit:
                break
            T[:, i], U[:, i], Q[:, i] = t, u, q
            self.n_iter_.append(iteration)
            # (I - tt') E (I - tt'), without allocating an identity matrix.
            Et = E @ t
            tE = t @ E
            E = E - np.outer(t, tE) - np.outer(Et, t) + (t @ Et) * np.outer(t, t)
            F = F - np.outer(t, t @ F)

        return T, U, Q

    def _centered_kernel(self, X):
        check_is_fitted(self, "coef_")
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self.center_kernel(
            self.apply_kernel((X - self.X_mean_) / self.X_std_, self.X_train_)
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project X into the PLS latent space (kernel scores).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data to project.

        Returns
        -------
        T : ndarray of shape (n_samples, n_components)
            Kernel scores (latent variables).
        """
        return self._centered_kernel(X) @ self.x_rotations_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the trained model.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data for prediction.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,) or (n_samples, n_targets)
            Predicted values. The shape follows the target passed to fit.
        """
        y_pred = self._centered_kernel(X) @ self.coef_.T + self.intercept_
        return y_pred[:, 0] if self.y_was_1d_ else y_pred

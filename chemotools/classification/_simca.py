"""Soft Independent Modeling of Class Analogy (SIMCA) classification."""

# Author: Pau Cabaneros & Ruggero Guerrini
# License: MIT

from collections.abc import Sequence
from numbers import Integral
from typing import overload

import numpy as np
from numpy.typing import NDArray
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    MetaEstimatorMixin,
    clone,
    is_outlier_detector,
)
from sklearn.utils._param_validation import HasMethods
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted, validate_data


def _validate_class_name(name: object) -> None:
    """Validate class names are strings"""
    if isinstance(name, (bool, np.bool_)) or not isinstance(name, str):
        raise TypeError("Each class name must be a string.")

    if "__" in name:
        raise ValueError("Class names must not contain '__'.")


def _validate_detector_type(estimator: BaseEstimator) -> None:
    """Validate that the model type is a valid outlier detector"""
    # Require an outlier detector that can predict new observations.
    if not is_outlier_detector(estimator) or not callable(
        getattr(estimator, "predict", None)
    ):
        raise TypeError("estimator must be an outlier detector supporting predict(X).")


def _validate_estimators_tuple_pairs(pair: tuple) -> None:
    """Validate that the pair is a tuple containing two entries"""
    if not isinstance(pair, tuple):
        raise TypeError(f"class_name, estimator pair ({pair}) must be a tuple.")
    if len(pair) != 2:
        raise ValueError(f"Invalid length in {pair}. Length should be two.")


class SIMCA(ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Generalized Soft Independent Modeling of Class Analogy (SIMCA) classifier.

    Fit one outlier detector per class using only members of that class.
    A sample can match several classes or none. Provide exactly one of
    ``estimator`` (one template for all classes) or ``estimators`` (a
    named template per class).

    Parameters
    ----------
    estimator : estimator object or None, default=None
        Shared scikit-learn outlier detector. :meth:`fit` clones it once
        per target column. Each detector must support ``fit(X)`` and
        ``predict(X)`` on new samples. A prediction of 1 means membership.

    class_names : sequence of str or None, default=None
        Unique names in target-column order, for use with ``estimator``.
        None or an empty sequence generates ``"class_0"``, ``"class_1"``,
        and so on. Names must not contain ``"__"``.

    estimators : sequence of (str, estimator) tuples or None, default=None
        One ``(name, detector)`` pair per target column, in column order.
        Each detector is cloned before fitting and must meet the same
        requirements as ``estimator``. Names must be unique, must not
        contain ``"__"`` and must not match a SIMCA constructor parameter.
        Omit ``class_names`` because the pairs supply the names.

    n_jobs : int or None, default=None
        Parallel jobs for :meth:`fit`, also used by :meth:`fit_predict_labels`.
        None means 1 unless overridden by :obj:`joblib.parallel_config`.
        Use 1 for serial execution, -1 for all CPUs, or -2 for all but one;
        0 is invalid. Does not affect prediction, scoring, :meth:`add_model`,
        or the underlying estimator's parallelism settings.

    Attributes
    ----------
    classes_ : ndarray of shape (max(2, n_classes),)
        Class labels following scikit-learn's binary and multilabel
        classification conventions.

        When a single class is modeled, membership is treated as a binary
        classification problem. In this case ``classes_`` contains the two
        possible membership outcomes, ``[0, 1]``, representing rejection and
        acceptance, respectively.

        When two or more classes are modeled, membership is treated as a
        multilabel classification problem. In this case, ``classes_`` contains
        the zero-based indices of the modeled classes, in output-column order.

        In both cases, use ``class_names_`` to identify the modeled classes and
        ``n_classes_`` to determine their number.

    class_names_ : ndarray of shape (n_classes,)
        Supplied or generated names in output-column order.

    class_count_ : ndarray of shape (n_classes,)
        Number of training samples per class, in output-column order.

    estimators_ : list of estimator objects
        One fitted estimator per class, in output-column order.

    feature_names_in_ : ndarray of shape (n_features,)
        Feature names seen during :meth:`fit`, defined only when all names
        are strings.

    n_classes_ : int
        Number of fitted class models.

    n_features_in_ : int
        Number of features seen during :meth:`fit`.


    See Also
    --------
    chemotools.classification.OneClassPCA : PCA-based one-class classifier.
    sklearn.svm.OneClassSVM : SVM-based one-class classifier.

    Notes
    -----
    Each column of ``y`` is a binary membership indicator. Keep ``y``
    two-dimensional even for one class. :meth:`predict` returns the same
    column layout. Use :meth:`predict_labels` for names instead of indicators.

    To tune all classes together, use ``estimator__<parameter>``. To tune
    named detectors independently, use ``<name>__<parameter>`` and supply
    separate detector instances. If two names refer to the same object,
    changing its parameters with :meth:`set_params` affects both names.

    :meth:`add_model` appends a fitted model without changing the constructor
    parameters. A successful call to :meth:`fit` replaces all fitted models,
    including any added with :meth:`add_model`.

    Decision values and sample scores retain the underlying estimator's
    meaning and scale; they are not class probabilities.

    Examples
    --------
    Fit one PCA model per material using synthetic three-wavelength spectra.

    >>> import numpy as np
    >>> from chemotools.classification import OneClassPCA, SIMCA
    >>> rng = np.random.default_rng(42)
    >>> profiles = np.array([[0.7, 0.4, 0.2], [0.4, 0.7, 0.2]])
    >>> material = np.repeat(["A", "B"], 40)
    >>> X = np.repeat(profiles, 40, axis=0) + rng.normal(0, 0.10, (80, 3))

    >>> names = ["A", "B"]
    >>> y = (material[:, None] == names).astype(int)  # One column per material
    >>> detector = OneClassPCA(n_components=1, method="classic")
    >>> library = SIMCA(detector, class_names=names).fit(X, y)

    A new spectrum can match one, both, or neither material:

    >>> X_test = [[0.69, 0.42, 0.21], [0.55, 0.55, 0.20], [0.40, 0.40, 0.80]]
    >>> library.predict_labels(X_test)
    [('A',), ('A', 'B'), ()]

    To choose a detector for A while keeping B fixed, supply named
    templates in the same order as the columns of ``y``. Use separate
    grids so that only the PCA detector receives ``n_components`` and
    only the SVM receives ``nu``.

    >>> from sklearn.model_selection import GridSearchCV, KFold
    >>> from sklearn.svm import OneClassSVM
    >>> library = SIMCA(estimators=[
    ...     ("A", OneClassPCA(n_components=1)),
    ...     ("B", OneClassPCA(n_components=1)),
    ... ])
    >>> grid = [
    ...     {"A": [OneClassPCA()], "A__n_components": [1, 2]},
    ...     {"A": [OneClassSVM()], "A__nu": [0.05, 0.1]},
    ... ]
    >>> cv = KFold(n_splits=4, shuffle=True, random_state=42)
    >>> search = GridSearchCV(library, grid, cv=cv, error_score="raise")
    >>> search.fit(X, y).best_estimator_.predict(X_test).shape
    (3, 2)

    Choose splits that leave at least one member of every class in each
    training fold. Individual detectors may require more samples.
    """

    _parameter_constraints = {
        "estimator": [HasMethods(["predict"]), None],
        "class_names": ["array-like", None],
        "estimators": [Sequence, None],
        "n_jobs": [Integral, None],
    }

    def __sklearn_is_fitted__(self):
        """Return whether all class estimators have been fitted."""
        return hasattr(self, "estimators_")

    def __sklearn_tags__(self):
        """Return scikit-learn estimator tags.

        Returns
        -------
        tags : sklearn.utils.Tags
            Tags declaring support for two-dimensional multilabel targets.
        """
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        tags.classifier_tags.multi_class = False
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        tags.target_tags.two_d_labels = True
        return tags

    @overload
    def __init__(
        self,
        estimator: BaseEstimator,
        class_names: Sequence[str] | None = None,
        *,
        estimators: None = None,
        n_jobs: int | None = None,
    ): ...

    @overload
    def __init__(
        self,
        estimator: None = None,
        class_names: None = None,
        *,
        estimators: Sequence[tuple[str, BaseEstimator]],
        n_jobs: int | None = None,
    ): ...

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        class_names: Sequence[str] | None = None,
        *,
        estimators: Sequence[tuple[str, BaseEstimator]] | None = None,
        n_jobs: int | None = None,
    ):
        """Initialize SIMCA; see the class docstring for parameters."""
        self.estimator = estimator
        self.class_names = class_names
        self.estimators = estimators
        self.n_jobs = n_jobs

    def fit(self, X: NDArray, y: NDArray) -> "SIMCA":
        """Fit one class model per target column.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training samples.

        y : array-like of shape (n_samples, n_classes)
            Dense indicators: 1 for membership, 0 otherwise. Each column
            must contain at least one member.

        Returns
        -------
        self : SIMCA
            Fitted classifier.

        Raises
        ------
        TypeError
            If a class name is not a string, a named pair is not a tuple,
            or a detector does not support outlier prediction on new samples.

        ValueError
            If data or parameters are invalid, a class has no members, or
            class names are duplicated or do not match the target columns.
        """
        # 1. Validation
        # Validate parameters
        self._validate_params()

        # Validate constructor configuration
        self._validate_constructor_configuration()

        # Allow y to be multioutput
        # Validate on an estimator clone to avoid writing metadata before fitting models
        schema = clone(self)
        X, y = validate_data(schema, X, y, multi_output=True)

        check_classification_targets(y)

        # Require a dense indicator matrix containing only zeros and ones.
        if not isinstance(y, np.ndarray) or y.ndim != 2 or not np.isin(y, [0, 1]).all():
            raise ValueError(
                "y must be a dense 2D binary class-membership indicator matrix."
            )

        if y.shape[1] == 0 or not np.any(y == 1, axis=0).all():
            raise ValueError("Every class must have at least one training sample.")

        classes = np.arange(y.shape[1])

        # Validate number of classes
        class_names, estimators = self._resolve_estimators(n_classes=y.shape[1])

        # 2. Set attributes
        class_count = np.count_nonzero(y, axis=0)
        n_classes = y.shape[1]

        # 3. Clone and estimate
        estimators = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_class_model)(
                estimators[k],
                X,
                y[:, k] == 1,
            )
            for k in classes
        )

        # Publish the feature count only after all class models fit successfully.
        # A single membership column represents a binary classification
        # problem with two possible outcomes (rejected or accepted).
        # Multiple columns represent a multilabel classification problem.
        self.classes_ = np.arange(max(2, len(estimators)))
        self.class_names_ = class_names
        self.class_count_ = class_count
        self.n_classes_ = n_classes
        self.estimators_ = estimators
        self.n_features_in_ = schema.n_features_in_

        if hasattr(schema, "feature_names_in_"):
            # Use the feature names from this fit.
            self.feature_names_in_ = schema.feature_names_in_
        elif hasattr(self, "feature_names_in_"):
            # Clear feature names from previous fits
            del self.feature_names_in_

        return self

    def predict(self, X: NDArray) -> NDArray:
        """Predict binary class memberships.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        memberships : ndarray of shape (n_samples, n_classes), dtype=int
            Membership indicators in ``class_names_`` order: 1 where a class
            model predicts 1, otherwise 0. Multiple or no classes may match.
        """
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, ensure_2d=True, reset=False)

        return np.column_stack(
            [estimator.predict(X.copy()) == 1 for estimator in self.estimators_]
        ).astype(int)

    def predict_labels(self, X: NDArray) -> list:
        """Return accepted class names per sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to classify.

        Returns
        -------
        labels : list of tuple
            One tuple per sample, containing accepted names in
            ``class_names_`` order. Tuples may be empty or contain multiple
            names.

        See Also
        --------
        predict : Return class memberships as a binary indicator matrix.
        """
        masks = np.asarray(self.predict(X), dtype=bool)
        return [tuple(self.class_names_[mask].tolist()) for mask in masks]

    def fit_predict_labels(self, X: NDArray, y: NDArray):
        """Fit and predict class names for the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples used for both fitting and prediction.

        y : array-like of shape (n_samples, n_classes)
            Dense membership indicators with at least one member per class.

        Returns
        -------
        labels : list of tuple
            One tuple of accepted names per sample, as in
            :meth:`predict_labels`. Predictions may differ from ``y``.

        See Also
        --------
        fit : Fit one class model per target column.
        predict_labels : Predict class names using the fitted models.

        Notes
        -----
        Equivalent to ``self.fit(X, y).predict_labels(X)``; replaces existing
        models.
        """
        return self.fit(X, y).predict_labels(X)

    def get_class_model(self, class_name: str) -> BaseEstimator:
        """Retrieve a fitted model by class name.

        Parameters
        ----------
        class_name : str
            Name in ``class_names_``, for example ``"class_0"`` when
            names were generated automatically.

        Returns
        -------
        estimator : estimator object
            First matching stored estimator, not a copy. Changes to it
            affect this classifier.

        Raises
        ------
        NotFittedError
            If the classifier is not fitted.

        ValueError
            If ``class_name`` is not present in ``class_names_``.

        TypeError
            If ``class_name`` is not a string.
        """
        check_is_fitted(self, "estimators_")
        _validate_class_name(class_name)
        if class_name not in self.class_names_:
            raise ValueError(
                f"Selected class: {class_name} not in model classes. "
                f"Available options are: {self.class_names_}"
            )

        return self.estimators_[np.where(self.class_names_ == class_name)[0][0]]

    def add_model(
        self,
        X: NDArray,
        class_name: str | None = None,
        *,
        estimator: BaseEstimator | None = None,
    ) -> "SIMCA":
        """Append a class model without refitting existing models.

        Fit a clone of ``estimator`` to all supplied samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New class members, with the same features and order as in
            :meth:`fit`.

        class_name : str or None, default=None
            New class name without ``"__"``. None or an empty string generates
            ``"class_<n>"``, where ``n`` is the current number of models.
            The resolved name must not already exist.

        estimator : BaseEstimator or None, default=None
            Outlier detector to clone and fit on the new samples. Defaults to
            the shared detector when the classifier was built with ``estimator``.
            Required when the classifier was built with ``estimators``.

        Returns
        -------
        self : SIMCA
            Classifier updated in place.

        Raises
        ------
        NotFittedError
            If the classifier is not fitted.

        TypeError
            If an explicit name is not a string or the detector does not
            support outlier prediction on new samples.

        ValueError
            If no detector is supplied and there is no shared detector,
            the name is invalid or already exists, or the training data
            are invalid, including mismatched features.

        See Also
        --------
        fit : Fit all class models from a binary target matrix.
        get_class_model : Retrieve a fitted estimator by class name.

        Notes
        -----
        Appends to the fitted model, index, name, and sample-count collections
        and increments ``n_classes_``. The new class is the last output column.

        """
        check_is_fitted(self, "estimators_")

        # Validate data
        X = validate_data(
            self, X, y="no_validation", ensure_2d=True, reset=False, copy=True
        )

        # Resolve estimator
        if estimator is None:
            if self.estimator is not None:
                estimator = self.estimator
            else:
                raise ValueError("A valid BaseEstimator must be provided")

        # Validate estimator
        _validate_detector_type(estimator)

        # Resolve new class name
        if class_name is None or (isinstance(class_name, str) and class_name == ""):
            new_class_name = f"class_{self.n_classes_}"
        else:
            _validate_class_name(class_name)
            new_class_name = class_name

        if new_class_name in self.class_names_:
            raise ValueError(f"Class name {new_class_name!r} already exists")

        # Fit & clone the estimator
        estimator = clone(estimator)
        estimator.fit(X)

        # Update attributes
        self.estimators_.append(estimator)
        self.classes_ = np.arange(max(2, len(self.estimators_)))
        self.class_names_ = np.append(self.class_names_, new_class_name)
        self.class_count_ = np.append(self.class_count_, X.shape[0])
        self.n_classes_ += 1

        return self

    @available_if(
        lambda self: self._evaluate_estimators_supplied_methods("decision_function")
    )
    def decision_function(self, X: NDArray) -> NDArray:
        """Compute per-class decision values.
        Positive values indicate membership; negative values indicate rejection.

        Before fitting, all configured detectors must expose ``decision_function``.
        After fitting, all fitted detectors must expose it.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to evaluate.

        Returns
        -------
        decisions : ndarray of shape (n_samples, n_classes)
            Values in ``class_names_`` order, using the underlying estimator's
            scale and threshold. Not class probabilities.
        """
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, reset=False)

        return np.column_stack(
            [estimator.decision_function(X.copy()) for estimator in self.estimators_]
        )

    @available_if(
        lambda self: self._evaluate_estimators_supplied_methods("score_samples")
    )
    def score_samples(self, X: NDArray) -> NDArray:
        """Compute per-class sample scores.

        Before fitting, all configured detectors must expose ``score_samples``.
        After fitting, all fitted detectors must expose it.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to score.

        Returns
        -------
        scores : ndarray of shape (n_samples, n_classes)
            Scores in ``class_names_`` order, on the underlying estimator's scale.
            Not probabilities or necessarily comparable across classes.
        """
        check_is_fitted(self, "estimators_")
        X = validate_data(self, X, reset=False)

        return np.column_stack(
            [estimator.score_samples(X.copy()) for estimator in self.estimators_]
        )

    def get_params(self, deep=True):
        """Get constructor parameters and optionally detector parameters.

        Parameters
        ----------
        deep : bool, default=True
            If False, return only constructor parameters. If True, also
            include nested parameters such as ``estimator__n_components``
            for a shared detector, or ``A`` and ``A__n_components`` for
            a named detector.

        Returns
        -------
        params : dict
            Parameter names mapped to their values, including detector
            templates rather than fitted models.
        """
        params = super().get_params(deep=deep)

        entries = self.estimators
        if (
            not deep
            or not isinstance(entries, Sequence)
            or isinstance(entries, (str, bytes))
        ):
            return params

        if not all(
            isinstance(pair, tuple)
            and len(pair) == 2
            and isinstance(pair[0], str)
            and pair[0] not in params
            and "__" not in pair[0]
            for pair in entries
        ):
            return params

        for name, detector in entries:
            params[name] = detector
            get_detector_params = getattr(detector, "get_params", None)
            if callable(get_detector_params):
                for key, value in get_detector_params(deep=True).items():
                    params[f"{name}__{key}"] = value
        return params

    def set_params(self, **params):
        """Set classifier parameters, replace detectors or tune their parameters.

        Parameters
        ----------
        **params : dict
            Constructor or nested parameters. For named detectors, SIMCA
            replaces the ``estimators`` collection first, then individual
            detectors by name, then applies nested parameters. For example,
            ``set_params(A=OneClassPCA(), A__n_components=2)`` configures
            the replacement detector regardless of keyword order.

        Returns
        -------
        self : SIMCA
            Updated classifier. Call :meth:`fit` to train models with the
            new parameters.
        """
        # 1. Replace the entire collection
        if "estimators" in params:
            self.estimators = params.pop("estimators")

        # 2. Replace individual named estimators
        if self.estimators is not None:
            shallow = self.get_params(deep=False)
            deep = self.get_params(deep=True)

            replacements = {
                name: params.pop(name)
                for name in list(params)
                if "__" not in name and name in deep and name not in shallow
            }

            if replacements:
                self.estimators = [
                    (name, replacements.get(name, detector))
                    for name, detector in self.estimators
                ]

        # 3. Delegate remaining parameters to sklearn
        return super().set_params(**params)

    @staticmethod
    def _fit_class_model(estimator, X, mask):
        """Clone and fit an estimator to the samples selected by the mask."""
        return clone(estimator).fit(X[mask, :])

    def _validate_constructor_configuration(self) -> None:
        """Validate the right constructor configuration"""
        if (self.estimator is None) == (self.estimators is None):
            raise ValueError("Provide exactly of of 'estimator or 'estimators'.")

        if self.estimators is not None:
            if self.class_names is not None:
                raise ValueError("With 'estimators', omit 'class_names'.")
            if not self.estimators:
                raise ValueError("'estimators' must contain at least one pair.")

    def _resolve_estimators(
        self, n_classes: int
    ) -> tuple[NDArray, Sequence[BaseEstimator]]:
        classes = np.arange(n_classes)

        # Shared mode: self.estimator is provided
        if self.estimator is not None:
            estimators = [self.estimator for _ in classes]
            # Case 1: class names are not provided
            if self.class_names is None or len(self.class_names) == 0:
                class_names = [f"class_{i}" for i in classes]
            # Case 2: class names are provided
            else:
                class_names = self.class_names

        # Named mode: self.estimators is provided
        # Done to help the type checker
        if self.estimators is not None:
            for pair in self.estimators:
                _validate_estimators_tuple_pairs(pair)
            class_names, estimators = zip(*self.estimators)
            estimators = list(estimators)

        # Validate class_names
        constructor_params = self.get_params(deep=False)

        for name in class_names:
            _validate_class_name(name)
            if self.estimators is not None and name in constructor_params:
                raise ValueError(
                    f"Estimator name {name!r} conflicts with a SIMCA constructor "
                    "parameter. Use a different name."
                )

        class_names = np.array(class_names)

        # Validate estimators
        for estimator in estimators:
            _validate_detector_type(estimator)

        # Validate number of names
        if class_names.shape != classes.shape:
            raise ValueError("class_names must contain one name per target column.")

        # Validate uniqueness
        if len(set(class_names)) != n_classes:
            raise ValueError("class_names must be unique")

        return class_names, estimators

    def _evaluate_estimators_supplied_methods(self, supplied_method: str):
        if hasattr(self, "estimators_"):
            estimators = self.estimators_
        elif self.estimator is not None:
            estimators = [self.estimator]
        elif self.estimators is not None:
            _, estimators = zip(*self.estimators)
        else:
            return False

        return all(
            callable(getattr(estimator, supplied_method, None))
            for estimator in estimators
        )

"""Fitted estimators keep the state inference needs in public ``*_`` attributes.

scikit-learn's convention is that ``fit`` stores fitted state in public attributes
ending in ``_``. Tools that save a fitted estimator without pickle, such as
openmodels, save its params and those attributes, so state kept anywhere else
(a private ``self._rng``, a solver object) is lost. For every chemotools
estimator, openmodels' checks:

- ``check_inference_state_is_public``: rebuild the fitted estimator from its params
  and public ``*_`` attributes only, with no serialization involved, and compare
  every inference method;
- ``check_estimators_openmodels``: save and load it with openmodels (JSON), and
  compare every inference method;
- ``check_inference_methods_known``: every public method is either compared or
  declared not to be inference.

openmodels needs Python 3.11+, so these tests are skipped on Python 3.10.
"""

import inspect

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

om = pytest.importorskip("openmodels.utils.estimator_checks")

from chemotools.adaptation.functions import subtract_reference  # noqa: E402
from chemotools.classification import OneClassPCA  # noqa: E402
from chemotools.utils.discovery import all_estimators  # noqa: E402

# The data the checks fit on, to fit the models the outlier detectors and selectors
# take. They keep scikit-learn's default tags, so it's the same for all of them: PCA()
# stands in, as VIPSelector and SRSelector can't be built without a fitted model.
X_CHECK, Y_CHECK = om.make_check_data(PCA())


def _pca():
    return PCA(n_components=2).fit(X_CHECK)


def _pls():
    # scikit-learn's PLSRegression: chemotools' own (ikpls) can't be saved yet.
    return PLSRegression(n_components=2).fit(X_CHECK, Y_CHECK)


# Values for required params.
CONSTRUCTOR_ARGS = {
    "MetadataFunctionTransformer": lambda: {
        "func": subtract_reference,
        "metadata": ("reference",),
    },
    "XAxisInterpolator": lambda: {"common_x_axis": np.linspace(1100.0, 1900.0, 50)},
    # `model` must already be fitted; the checks keep it fitted when they clone.
    "DModX": lambda: {"model": _pls()},
    "HotellingT2": lambda: {"model": _pca()},
    "Leverage": lambda: {"model": _pca()},
    "QResiduals": lambda: {
        "model": make_pipeline(StandardScaler(), PCA(n_components=2)).fit(X_CHECK)
    },
    "SRSelector": lambda: {"model": _pls()},
    "StudentizedResiduals": lambda: {"model": _pls()},
    "VIPSelector": lambda: {"model": _pls()},
    # Its params all default to None, but fit needs one of estimator or estimators.
    "SIMCA": lambda: {"estimator": OneClassPCA(n_components=1)},
}

# Inference methods that need more than X, or that openmodels doesn't call itself.
EXTRA_CALLS = {
    "MetadataFunctionTransformer": {
        "transform": lambda e, X, y: e.transform(X, reference=X[:1]),
    },
    "XAxisInterpolator": {
        "transform": lambda e, X, y: e.transform(X, x_axis=_x_axis(X)),
        "inverse_transform": lambda e, X, y: e.inverse_transform(
            e.transform(X, x_axis=_x_axis(X))
        ),
    },
    "StudentizedResiduals": {
        "predict": lambda e, X, y: e.predict(X, y),
        "predict_residuals": lambda e, X, y: e.predict_residuals(X, y),
    },
    "OneClassPCA": {
        "compute_distances": lambda e, X, y: e.compute_distances(X),
    },
    "SIMCA": {
        "predict_labels": lambda e, X, y: e.predict_labels(X),
    },
}
METHOD_CALLS = {
    "predict_all_components": lambda e, X, y: e.predict_all_components(X),
    "predict_residuals": lambda e, X, y: e.predict_residuals(X),
}

_IKPLS = (
    "ikpls.sklearn.PLS keeps fitted state in inner_ (an ikpls.numpy.PLS object) and "
    "the private _y_1d; to be fixed in ikpls"
)
EXPECTED_FAILED_CHECKS = {
    "PLSRegression": {
        "check_inference_state_is_public": _IKPLS,
        "check_estimators_openmodels": _IKPLS,
    },
    "PLSDiscriminantAnalysis": {
        "check_inference_state_is_public": _IKPLS,
        "check_estimators_openmodels": _IKPLS,
    },
}


def _x_axis(X):
    return np.linspace(1000.0, 2000.0, X.shape[1])


def _required_params(cls):
    return [
        name
        for name, param in inspect.signature(cls.__init__).parameters.items()
        if name != "self"
        and param.default is inspect.Parameter.empty
        and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
    ]


def _estimators():
    # Leaves out estimators it can't build, so collection doesn't fail and
    # test_every_estimator_can_be_built reports them instead.
    return [
        cls(**CONSTRUCTOR_ARGS.get(name, dict)())
        for name, cls in all_estimators()
        if name in CONSTRUCTOR_ARGS or not _required_params(cls)
    ]


def _extra_calls(estimator):
    calls = {
        method: call
        for method, call in METHOD_CALLS.items()
        if callable(getattr(estimator, method, None))
    }
    return {**calls, **EXTRA_CALLS.get(type(estimator).__name__, {})}


def test_every_estimator_can_be_built():
    """A new estimator with required params must be added to CONSTRUCTOR_ARGS, or the
    checks below can't build it."""
    missing = {
        name: _required_params(cls)
        for name, cls in all_estimators()
        if _required_params(cls) and name not in CONSTRUCTOR_ARGS
    }
    assert not missing, f"add these to CONSTRUCTOR_ARGS: {missing}"


@om.parametrize_with_checks(
    _estimators(),
    expected_failed_checks=lambda e: EXPECTED_FAILED_CHECKS.get(type(e).__name__, {}),
    xfail_strict=False,
    # One round trip catches public state no serializer can save; the other formats
    # only change how openmodels encodes it, which openmodels' own tests cover.
    formats=["json"],
    extra_calls=_extra_calls,
    not_inference=[
        "fit_predict_residuals",
        # SIMCA: training and access to its class models.
        "add_model",
        "fit_predict_labels",
        "get_class_model",
    ],
)
def test_openmodels_checks(estimator, check):
    check(estimator)

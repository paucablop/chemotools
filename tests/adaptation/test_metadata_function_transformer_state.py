import pickle

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from chemotools.adaptation import MetadataFunctionTransformer
from chemotools.adaptation.functions import subtract_reference


@pytest.fixture
def data():
    X = np.random.RandomState(0).rand(6, 20) + 1
    return X, X[:1]


def _transformer(validate):
    return MetadataFunctionTransformer(
        func=subtract_reference, metadata=["reference"], validate=validate
    )


@pytest.mark.parametrize("validate", [True, False])
def test_fit_sets_public_fitted_state(validate, data):
    # Arrange
    X, reference = data

    # Act
    transformer = _transformer(validate).fit(X)

    # Assert
    assert transformer.metadata_ == ("reference",)
    assert "_is_fitted" not in vars(transformer)


@pytest.mark.parametrize("validate", [True, False])
def test_transform_before_fit_raises(validate, data):
    # Arrange
    X, reference = data

    # Act & Assert
    with pytest.raises(NotFittedError):
        _transformer(validate).transform(X, reference=reference)


@pytest.mark.parametrize("validate", [True, False])
def test_loads_pickles_with_the_private_fitted_flag(validate, data):
    # Arrange: the state a fitted transformer was pickled with when it set
    # `_is_fitted` instead of `metadata_`
    X, reference = data
    fitted = _transformer(validate).fit(X)
    state = dict(vars(pickle.loads(pickle.dumps(fitted))))
    del state["metadata_"]
    state["_is_fitted"] = True
    old = MetadataFunctionTransformer.__new__(MetadataFunctionTransformer)

    # Act
    old.__setstate__(state)

    # Assert
    assert "_is_fitted" not in vars(old)
    assert old.metadata_ == ("reference",)
    np.testing.assert_array_equal(
        old.transform(X, reference=reference), fitted.transform(X, reference=reference)
    )

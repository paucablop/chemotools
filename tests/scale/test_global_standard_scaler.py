import numpy as np
import pytest
from sklearn.utils.estimator_checks import check_estimator

from chemotools.scale import GlobalStandardScaler


def test_compliance_global_standard_scaler():
    check_estimator(GlobalStandardScaler())


@pytest.mark.parametrize("with_mean", [True, False])
@pytest.mark.parametrize("with_std", [True, False])
def test_global_standard_scaler(with_mean, with_std):
    X = np.array([[1.0, 3.0, 7.0], [1.0, 5.0, 9.0]])
    original = X.copy()
    scaler = GlobalStandardScaler(with_mean=with_mean, with_std=with_std)

    result = scaler.fit_transform(X)

    expected = (original - original.mean()) if with_mean else original
    if with_std:
        expected = expected / original.std()
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(scaler.inverse_transform(result), original)
    np.testing.assert_array_equal(X, original)


def test_transform_uses_training_statistics():
    scaler = GlobalStandardScaler().fit([[1, 5], [1, 5]])

    assert scaler.mean_ == 3
    assert scaler.var_ == 4
    assert scaler.scale_ == 2
    np.testing.assert_allclose(scaler.transform([[7, 9]]), [[2, 3]])


def test_constant_data():
    X = np.full((2, 3), 5.0)
    scaler = GlobalStandardScaler()

    np.testing.assert_array_equal(scaler.fit_transform(X), np.zeros_like(X))
    assert scaler.scale_ == 1


def test_small_intensities_in_place():
    X = np.array([[1e-10, 3e-10]])
    scaler = GlobalStandardScaler(copy=False)

    assert scaler.fit_transform(X) is X
    np.testing.assert_allclose(X, [[-1, 1]])

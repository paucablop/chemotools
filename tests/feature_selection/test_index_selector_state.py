import numpy as np

from chemotools.feature_selection import IndexSelector


def test_fit_keeps_no_private_state():
    # Arrange
    X = np.random.RandomState(0).rand(6, 20)

    # Act
    selector = IndexSelector(features=np.array([1, 4, 7])).fit(X)

    # Assert: transform only needs the params and public fitted attributes
    assert "_is_fitted" not in vars(selector)

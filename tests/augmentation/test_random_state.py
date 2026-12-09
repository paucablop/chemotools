import pickle

import numpy as np
import pytest
from sklearn.base import clone

from chemotools.augmentation import (
    AddNoise,
    BaselineShift,
    FractionalShift,
    GaussianBroadening,
    IndexShift,
    ScatterShift,
    SpectrumScale,
)

AUGMENTERS = [
    AddNoise(scale=0.05, random_state=1),
    BaselineShift(scale=0.5, random_state=1),
    FractionalShift(shift=3, random_state=1),
    GaussianBroadening(sigma=2, random_state=1),
    IndexShift(shift=3, random_state=1),
    ScatterShift(random_state=1),
    SpectrumScale(scale=0.2, random_state=1),
]


@pytest.fixture
def spectra():
    return np.random.RandomState(0).rand(10, 60) + 1


@pytest.mark.parametrize("augmenter", AUGMENTERS, ids=lambda e: type(e).__name__)
def test_random_generator_is_a_public_fitted_attribute(augmenter, spectra):
    # Arrange
    transformer = clone(augmenter)

    # Act
    transformer.fit(spectra)

    # Assert
    assert isinstance(transformer.rng_, np.random.RandomState)
    assert "_rng" not in vars(transformer)


@pytest.mark.parametrize("augmenter", AUGMENTERS, ids=lambda e: type(e).__name__)
def test_loads_pickles_with_the_private_random_generator(augmenter, spectra):
    # Arrange: the state a fitted augmenter was pickled with when it kept `_rng`
    fitted = clone(augmenter).fit(spectra)
    state = dict(vars(pickle.loads(pickle.dumps(fitted))))
    state["_rng"] = state.pop("rng_")
    old = type(augmenter).__new__(type(augmenter))

    # Act
    old.__setstate__(state)

    # Assert: same random stream as the original, over several calls
    assert "_rng" not in vars(old)
    for _ in range(3):
        np.testing.assert_array_equal(old.transform(spectra), fitted.transform(spectra))

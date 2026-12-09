import pickle

import numpy as np
import pytest
from sklearn.base import clone

from chemotools.smooth import ModifiedSincFilter, SavitzkyGolayFilter

FIR_FILTERS = [
    SavitzkyGolayFilter(window_length=7, polyorder=3),
    SavitzkyGolayFilter(window_length=7, polyorder=3, mode="mirror"),
    ModifiedSincFilter(window_length=7),
]


@pytest.fixture
def spectra():
    return np.random.RandomState(0).rand(10, 60) + np.linspace(0, 2, 60)


@pytest.mark.parametrize("fir_filter", FIR_FILTERS, ids=repr)
def test_fit_keeps_no_private_state(fir_filter, spectra):
    # Act
    transformer = clone(fir_filter).fit(spectra)

    # Assert: transform only needs the params and public fitted attributes
    assert "_half_" not in vars(transformer)


@pytest.mark.parametrize("fir_filter", FIR_FILTERS, ids=repr)
def test_loads_pickles_with_the_private_half_window(fir_filter, spectra):
    # Arrange: the state a fitted filter was pickled with when it stored `_half_`
    fitted = clone(fir_filter).fit(spectra)
    state = dict(vars(pickle.loads(pickle.dumps(fitted))))
    state["_half_"] = (fitted.window_length_ - 1) // 2
    old = type(fir_filter).__new__(type(fir_filter))

    # Act
    old.__setstate__(state)

    # Assert
    np.testing.assert_array_equal(old.transform(spectra), fitted.transform(spectra))

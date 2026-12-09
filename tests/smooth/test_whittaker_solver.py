import pickle

import numpy as np
import pytest
from sklearn.base import clone

from chemotools.baseline import AirPls, ArPls, AsLs
from chemotools.smooth import WhittakerSmooth
from chemotools.utils._whittaker_solvers import (
    BandedSolver,
    SparseSolver,
    whittaker_solver_factory,
)

WHITTAKER = [AirPls(), ArPls(), AsLs(), WhittakerSmooth()]
SOLVERS = {"banded": BandedSolver, "sparse": SparseSolver}


@pytest.fixture
def spectra():
    return np.random.RandomState(0).rand(10, 60) + np.linspace(0, 2, 60)


@pytest.mark.parametrize("solver_type", SOLVERS)
@pytest.mark.parametrize("estimator", WHITTAKER, ids=lambda e: type(e).__name__)
def test_solver_is_built_from_public_fitted_state(estimator, solver_type, spectra):
    # Arrange
    transformer = clone(estimator).set_params(solver_type=solver_type, lam=1e3)

    # Act
    transformer.fit(spectra)

    # Assert
    assert "solver_" not in vars(transformer)
    assert isinstance(transformer.solver_, SOLVERS[solver_type])
    assert transformer.solver_.lam == 1e3
    assert transformer.solver_.DtD is transformer.DtD_


@pytest.mark.parametrize("estimator", WHITTAKER, ids=lambda e: type(e).__name__)
def test_solver_is_not_available_before_fit(estimator):
    assert not hasattr(clone(estimator), "solver_")


@pytest.mark.parametrize("solver_type", SOLVERS)
@pytest.mark.parametrize("estimator", WHITTAKER, ids=lambda e: type(e).__name__)
def test_loads_pickles_with_a_stored_solver(estimator, solver_type, spectra):
    # Arrange: the state a fitted estimator was pickled with when it stored solver_
    fitted = clone(estimator).set_params(solver_type=solver_type).fit(spectra)
    state = dict(vars(pickle.loads(pickle.dumps(fitted))))
    state["solver_"] = whittaker_solver_factory(solver_type, fitted.lam, state["DtD_"])
    old = type(estimator).__new__(type(estimator))

    # Act
    old.__setstate__(state)

    # Assert
    assert "solver_" not in vars(old)
    np.testing.assert_array_equal(old.transform(spectra), fitted.transform(spectra))

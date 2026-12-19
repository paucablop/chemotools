"""Tests for the SIMCA classifier."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import average_precision_score, get_scorer, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.utils.estimator_checks import check_estimator, check_is_fitted

from chemotools.classification import SIMCA, OneClassPCA


def expected_failed_checks(estimator):
    return {
        "check_classifiers_train": (
            "Assumes 1D predictions; SIMCA returns a 2D membership matrix."
        ),
        "check_estimators_dtypes": (
            "The check supplies non-binary targets; SIMCA requires indicators."
        ),
        "check_classifier_data_not_an_array": (
            "The check supplies non-binary targets; SIMCA requires indicators."
        ),
        "check_classifiers_classes": (
            "The check assumes single-label targets and predictions."
        ),
        "check_fit2d_1feature": (
            "The check supplies non-binary targets; SIMCA requires indicators."
        ),
        "check_classifier_not_supporting_multiclass": (
            "Requires a binary-only error message; SIMCA instead requires "
            "a dense 2D multilabel indicator matrix."
        ),
    }


class TestSklearnCompatibility:
    @pytest.mark.parametrize(
        "estimator",
        [
            OneClassPCA(n_components=1),
            OneClassSVM(),
            SGDOneClassSVM(random_state=0),
            IsolationForest(random_state=0),
            LocalOutlierFactor(novelty=True),
            EllipticEnvelope(random_state=0),
        ],
    )
    def test_sklearn_compatibility(self, estimator):
        # Arrange
        estimator = SIMCA(estimator=estimator)

        # Act / Assert
        check_estimator(
            estimator,
            expected_failed_checks=expected_failed_checks(estimator),
        )

    def test_single_material_roc_auc_scorer_agrees_with_direct_auc(self):
        rng = np.random.default_rng(42)
        X_train = rng.normal(0, 1, (40, 4))
        y_train = np.ones((len(X_train), 1), dtype=int)

        X_members = rng.normal(0, 1, (20, 4))
        X_nonmembers = rng.normal(8, 1, (20, 4))
        X_test = np.vstack([X_members, X_nonmembers])
        y_test = np.repeat([1, 0], [len(X_members), len(X_nonmembers)])

        clf = SIMCA(OneClassPCA(n_components=1)).fit(X_train, y_train)

        direct_auc = roc_auc_score(y_test, clf.decision_function(X_test)[:, 0])
        scorer_auc = get_scorer("roc_auc")(clf, X_test, y_test)

        assert direct_auc > 0.9
        assert scorer_auc == pytest.approx(direct_auc)

    def test_single_class_average_precision_scorer_agrees_with_direct_metric(self):
        rng = np.random.default_rng(42)
        X_train = rng.normal(0, 1, (40, 4))
        y_train = np.ones((len(X_train), 1), dtype=int)

        X_members = rng.normal(0, 1, (20, 4))
        X_nonmembers = rng.normal(8, 1, (20, 4))
        X_test = np.vstack([X_members, X_nonmembers])
        y_test = np.repeat([1, 0], [len(X_members), len(X_nonmembers)])

        clf = SIMCA(OneClassPCA(n_components=1)).fit(X_train, y_train)

        direct_average_precision = average_precision_score(
            y_test, clf.decision_function(X_test)[:, 0]
        )
        scorer_average_precision = get_scorer("average_precision")(clf, X_test, y_test)

        assert direct_average_precision > 0.9
        assert scorer_average_precision == pytest.approx(direct_average_precision)

    def test_adding_second_material_preserves_first_model(self, class_data):
        X, y = class_data
        clf = SIMCA(OneClassPCA(n_components=1), class_names=["A"]).fit(X, y[:, :1])

        original_a = clf.get_class_model("A")
        predictions_before = clf.predict(X)
        decisions_before = clf.decision_function(X)

        clf.add_model(X[y[:, 1] == 1], class_name="B")

        predictions_after = clf.predict(X)
        decisions_after = clf.decision_function(X)

        assert clf.n_classes_ == len(clf.estimators_) == 2
        np.testing.assert_array_equal(clf.class_names_, ["A", "B"])
        np.testing.assert_array_equal(clf.classes_, [0, 1])
        assert clf.get_class_model("A") is original_a
        assert predictions_after.shape == decisions_after.shape == (len(X), 2)
        np.testing.assert_array_equal(predictions_after[:, :1], predictions_before)
        np.testing.assert_allclose(decisions_after[:, :1], decisions_before)


@pytest.fixture
def class_data():
    X = np.random.default_rng(0).normal(size=(91, 4))
    X[-1] = 1_000
    y = np.zeros((91, 2), dtype=int)
    y[:60, 0] = 1
    y[30:90, 1] = 1
    return X, y


class TestSIMCAFunctionality:
    @pytest.mark.parametrize("names", [None, [], ["A", "B"]])
    def test_class_wise_fitting(self, class_data, names):
        # Arrange
        X, y = class_data
        base = OneClassPCA(n_components=1)
        clf = SIMCA(base, class_names=names)
        references = [clone(base).fit(X[y[:, k] == 1]) for k in range(2)]

        # Act
        result = clf.fit(X, y)

        # Assert
        assert result is clf
        assert not hasattr(base, "pca_")
        assert clf.estimators_[0] is not clf.estimators_[1]
        assert all(model is not base for model in clf.estimators_)
        assert clf.n_classes_ == 2
        assert clf.n_features_in_ == X.shape[1]
        np.testing.assert_array_equal(clf.classes_, [0, 1])
        np.testing.assert_array_equal(clf.class_names_, names or ["class_0", "class_1"])
        np.testing.assert_array_equal(clf.class_count_, y.sum(axis=0))
        for model, reference in zip(clf.estimators_, references):
            np.testing.assert_allclose(model.mean_, reference.mean_)
            np.testing.assert_allclose(
                model.score_samples(X), reference.score_samples(X)
            )

    def test_predictions_and_scores(self, class_data):
        # Arrange
        X, y = class_data
        clf = SIMCA(OneClassPCA(n_components=1)).fit(X, y)
        probes = np.vstack([np.zeros(4), np.full(4, 1_000)])

        # Act
        predictions = clf.predict(probes)
        decisions = clf.decision_function(probes)
        scores = clf.score_samples(probes)

        # Assert
        assert predictions.shape == decisions.shape == scores.shape == (2, 2)
        assert np.issubdtype(predictions.dtype, np.integer)
        np.testing.assert_array_equal(predictions, [[1, 1], [0, 0]])
        for k, model in enumerate(clf.estimators_):
            np.testing.assert_array_equal(predictions[:, k], model.predict(probes) == 1)
            np.testing.assert_allclose(decisions[:, k], model.decision_function(probes))
            np.testing.assert_allclose(scores[:, k], model.score_samples(probes))
        for method in ("predict", "decision_function", "score_samples"):
            assert getattr(clf, method)(probes[:1]).shape == (1, 2)

    def test_label_helpers_and_lookup(self, class_data):
        # Arrange
        X, y = class_data
        clf = SIMCA(OneClassPCA(n_components=1), class_names=["A", "B"]).fit(X, y)
        fresh = clone(clf)
        probes = np.vstack([np.zeros(4), np.full(4, 1_000)])

        # Act
        labels = clf.predict_labels(probes)
        training_labels = fresh.fit_predict_labels(X, y)
        model = clf.get_class_model("B")

        # Assert
        assert labels == [("A", "B"), ()]
        assert model is clf.estimators_[1]
        assert training_labels == clf.predict_labels(X)
        assert training_labels == [
            tuple(clf.class_names_[row.astype(bool)]) for row in clf.predict(X)
        ]
        with pytest.raises(ValueError, match="not in model classes"):
            clf.get_class_model("missing")

    @pytest.mark.parametrize("representation", ["float32", "float64", "int64", "list"])
    def test_input_representations_and_single_class(self, class_data, representation):
        # Arrange
        X, _ = class_data
        dtype = "float64" if representation == "list" else representation
        X = (10 * X[:60]).astype(dtype)
        y = np.ones((len(X), 1), dtype=float)
        reference = SIMCA(OneClassPCA(n_components=1)).fit(X, y)
        clf = SIMCA(OneClassPCA(n_components=1))
        X_input = X.tolist() if representation == "list" else X
        y_input = y.tolist() if representation == "list" else y

        # Act
        clf.fit(X_input, y_input)
        predictions = clf.predict(X_input)

        # Assert
        assert predictions.shape == (len(X), 1)
        assert clf.n_classes_ == 1
        assert clf.get_class_model("class_0") is clf.estimators_[0]
        np.testing.assert_array_equal(predictions, reference.predict(X))
        np.testing.assert_allclose(
            clf.score_samples(X_input), reference.score_samples(X)
        )


class TestSIMCAValidation:
    @pytest.mark.parametrize(
        "case, message",
        [
            ("continuous", "Unknown label type|continuous"),
            ("continuous_multioutput", "Unknown label type|continuous"),
            ("labels", "indicator matrix"),
            ("nonbinary", "indicator matrix"),
            ("empty_class", "at least one training sample"),
            ("duplicate_names", "unique"),
            ("wrong_names", "one name per target column"),
            ("one_feature", r"1 feature\(s\)"),
            ("invalid_predict", "predict"),
        ],
    )
    def test_invalid_fit_inputs(self, class_data, case, message):
        # Arrange
        X, y = class_data
        clf = SIMCA(OneClassPCA(n_components=1))
        if case == "continuous":
            y = np.linspace(0.1, 0.9, len(X))
        elif case == "continuous_multioutput":
            y = y * 0.5
        elif case == "labels":
            y = np.arange(len(X)) % 3
        elif case == "nonbinary":
            y = y * 2
        elif case == "empty_class":
            y[:, 1] = 0
        elif case == "duplicate_names":
            clf.set_params(class_names=["A", "A"])
        elif case == "wrong_names":
            clf.set_params(class_names=["A"])
        elif case == "one_feature":
            X = X[:, :1]
        else:
            clf.estimator.predict = None

        # Act / Assert
        error = TypeError if case == "invalid_predict" else ValueError
        with pytest.raises(error, match=message):
            clf.fit(X, y)

    @pytest.mark.parametrize(
        "method", ["predict_labels", "get_class_model", "add_model"]
    )
    def test_unfitted_helpers(self, class_data, method):
        # Arrange
        X, _ = class_data
        clf = SIMCA(OneClassPCA(n_components=1))
        argument = 0 if method == "get_class_model" else X

        # Act / Assert
        with pytest.raises(NotFittedError):
            getattr(clf, method)(argument)


class TestSIMCAModelManagement:
    @pytest.mark.parametrize(
        ("name", "expected_name"),
        [(None, "class_2"), ("", "class_2"), ("C", "C"), ("42", "42")],
    )
    def test_add_class_and_refit(self, class_data, name, expected_name):
        # Arrange
        X, y = class_data
        clf = SIMCA(OneClassPCA(n_components=1)).fit(X, y)
        old_models = clf.estimators_.copy()
        old_decisions = clf.decision_function(X)
        X_new = X[:60] + 5
        reference = OneClassPCA(n_components=1).fit(X_new)

        # Act
        result = clf.add_model(X_new, class_name=name)

        # Assert
        assert result is clf
        assert all(clf.estimators_[k] is model for k, model in enumerate(old_models))
        assert clf.n_classes_ == 3
        assert clf.class_names_.tolist() == ["class_0", "class_1", expected_name]
        assert clf.get_class_model(expected_name) is clf.estimators_[-1]
        np.testing.assert_array_equal(clf.classes_, [0, 1, 2])
        assert clf.class_names is None
        np.testing.assert_array_equal(clf.class_count_, [60, 60, 60])
        np.testing.assert_allclose(clf.decision_function(X)[:, :2], old_decisions)
        np.testing.assert_allclose(
            clf.decision_function(X)[:, 2], reference.decision_function(X)
        )
        np.testing.assert_array_equal(clf.predict(X)[:, 2], reference.predict(X) == 1)
        np.testing.assert_allclose(
            clf.score_samples(X)[:, 2], reference.score_samples(X)
        )

        # Act
        clf.fit(X, y)

        # Assert
        assert clf.n_classes_ == len(clf.estimators_) == 2
        np.testing.assert_array_equal(clf.classes_, [0, 1])
        np.testing.assert_array_equal(clf.class_names_, ["class_0", "class_1"])
        np.testing.assert_array_equal(clf.class_count_, [60, 60])
        np.testing.assert_allclose(clf.decision_function(X), old_decisions)

    @pytest.mark.parametrize(
        ("case", "error", "message"),
        [
            ("duplicate", ValueError, "already exists"),
            ("default_collision", ValueError, "already exists"),
            ("features", ValueError, "features"),
            ("empty_string_collision", ValueError, "already exists"),
            ("list_name", TypeError, "Each class name must be a string."),
        ],
    )
    def test_failed_addition_preserves_state(self, class_data, case, error, message):
        # Arrange
        X, y = class_data
        clf = SIMCA(
            OneClassPCA(n_components=1), class_names=["class_0", "class_2"]
        ).fit(X, y)
        old_models = clf.estimators_.copy()
        old_decisions = clf.decision_function(X)
        X_new = X[:60, :3] if case == "features" else X[:60]
        name = {
            "duplicate": "class_2",
            "default_collision": None,
            "features": "C",
            "empty_string_collision": "",
            "list_name": ["A", "B"],
        }[case]

        # Act / Assert
        with pytest.raises(error, match=message):
            clf.add_model(X_new, class_name=name)

        assert clf.n_classes_ == len(clf.estimators_) == 2
        assert all(clf.estimators_[k] is model for k, model in enumerate(old_models))
        assert clf.n_features_in_ == X.shape[1]
        np.testing.assert_array_equal(clf.classes_, [0, 1])
        np.testing.assert_array_equal(clf.class_names_, ["class_0", "class_2"])
        np.testing.assert_array_equal(clf.class_count_, [60, 60])
        np.testing.assert_allclose(clf.decision_function(X), old_decisions)

    def test_failed_first_fit_leaves_classifier_unfitted(self, class_data):
        # Arrange
        X, y = class_data  # (91, 4), (91, 2)
        y[:, 1] = 0  # Class 2 has no representation

        # Act
        simca = SIMCA(OneClassPCA())

        # Assert
        with pytest.raises(
            ValueError, match="Every class must have at least one training sample"
        ):
            simca.fit(X, y)

        with pytest.raises(NotFittedError):
            check_is_fitted(simca)

    def test_failed_first_fit_leaves_no_feature_metadata(self, class_data):
        # Arrange
        pd = pytest.importorskip("pandas")
        X, y = class_data
        X_named = pd.DataFrame(X, columns=["a", "b", "c", "d"])
        y[:, 1] = 0

        # Act
        simca = SIMCA(OneClassPCA())

        # Assert
        with pytest.raises(
            ValueError, match="Every class must have at least one training sample"
        ):
            simca.fit(X_named, y)

        assert not hasattr(simca, "n_features_in_")
        assert not hasattr(simca, "feature_names_in_")

    def test_failed_refit_preserves_previous_fit(self, class_data):
        # Arrange
        # Data for the first fit
        pd = pytest.importorskip("pandas")
        X, y_a = class_data
        X_named_a = pd.DataFrame(X, columns=["a", "b", "c", "d"])

        # Data for the second fit
        X_names_b = pd.DataFrame(X, columns=["e", "f", "g", "h"])
        # Class B only gets one member
        y_b = y_a.copy()
        y_b[:, 1] = 0
        y_b[-1, 1] = 1

        simca = SIMCA(OneClassPCA(), n_jobs=1)

        # Act
        # First fit the model
        simca = simca.fit(X_named_a, y_a)
        predictions_a = simca.predict(X_named_a)
        models_a = tuple(simca.estimators_)
        counts_a = simca.class_count_.copy()

        # Second fit (refit) the model
        # Catch the exception, because y_b only has 1 memeber of Class B
        with pytest.raises(ValueError, match="minimum of 4 is required by OneClassPCA"):
            simca.fit(X_names_b, y_b)

        # Assert
        # The original fit must still be intact.
        np.testing.assert_array_equal(simca.feature_names_in_, X_named_a.columns)
        np.testing.assert_array_equal(simca.class_count_, counts_a)
        np.testing.assert_array_equal(simca.predict(X_named_a), predictions_a)
        assert len(simca.estimators_) == len(models_a)
        assert all(current is old for current, old in zip(simca.estimators_, models_a))

    def test_unvalid_model_raises_error(self, class_data):
        # Arrange
        X, y = class_data
        simca = SIMCA(estimator=KMeans())

        # Act & Assert
        with pytest.raises(TypeError, match="estimator must be an outlier detector"):
            simca.fit(X, y)

    def test_add_model_rejects_invalid_detector_after_set_params(self, class_data):
        # Arrange
        X, y = class_data
        simca = SIMCA(estimator=OneClassPCA())
        simca.fit(X, y)
        models_before = tuple(simca.estimators_)
        names_before = simca.class_names_.copy()
        predictions_before = simca.predict(X)

        # Act
        simca.set_params(estimator=KMeans())

        # Assert
        with pytest.raises(TypeError, match="estimator must be an outlier detector"):
            simca.add_model(X, "new")
        assert len(simca.estimators_) == len(models_before)
        assert all(
            current is old for current, old in zip(simca.estimators_, models_before)
        )
        np.testing.assert_array_equal(simca.class_names_, names_before)
        np.testing.assert_array_equal(simca.predict(X), predictions_before)

    def test_availability_of_decision_function(self, class_data):
        # Arrange
        X, y = class_data
        simca = SIMCA(
            estimators=[
                ("A", OneClassPCA(n_components=2)),
                ("B", OneClassPCA(n_components=3)),
            ]
        )
        one_class_pca_A = OneClassPCA(n_components=2)
        one_class_pca_B = OneClassPCA(n_components=3)

        # Assert before fit
        assert callable(getattr(simca, "decision_function"))

        # Act
        simca.fit(X, y)
        # Fit individual OneClassPCAs
        one_class_pca_A.fit(X[y[:, 0] == 1, :])
        one_class_pca_B.fit(X[y[:, 1] == 1, :])
        decision = simca.decision_function(X)

        # Assert
        assert decision.shape == (len(X), 2)
        np.testing.assert_allclose(decision[:, 0], one_class_pca_A.decision_function(X))
        np.testing.assert_allclose(decision[:, 1], one_class_pca_B.decision_function(X))

    def test_wrong_class_names_type_raise_error(self, class_data):
        # Arrange
        X, y = class_data
        simca = SIMCA(
            estimators=[
                ("A", OneClassPCA(n_components=2)),
                (42, OneClassPCA(n_components=3)),
            ]
        )

        # Act & Assert
        with pytest.raises(TypeError, match="Each class name must be a string."):
            simca.fit(X, y)

    def test_estimators_extra_input_raises_error(self, class_data):
        # Arrange
        X, y = class_data
        simca = SIMCA(
            estimators=[
                ("A", OneClassPCA(n_components=2), "Something"),
                ("B", OneClassPCA(n_components=3)),
            ]
        )

        # Act & Assert
        with pytest.raises(ValueError, match="Length should be two."):
            simca.fit(X, y)

    def test_estimaotr_named_parameters_discovery(self, class_data):
        # Arrange
        X, y = class_data
        simca = SIMCA(
            estimators=[
                (1),
                (2),
            ]
        )

        # Act
        simca.set_params(
            estimators=[
                ("A", OneClassPCA(n_components=1)),
                ("B", OneClassPCA(n_components=3)),
            ]
        )
        deep = simca.get_params(deep=True)

        # Assert
        assert deep["A__n_components"] == 1
        assert deep["B__n_components"] == 3

    def test_named_detector_parameters_are_discoverable_and_tunable(self):
        # Arrange
        detector_a = OneClassPCA(n_components=2)
        detector_b = OneClassPCA(n_components=3)
        simca = SIMCA(estimators=[("A", detector_a), ("B", detector_b)])

        # Act & Assert
        shallow = simca.get_params(deep=False)
        assert "estimators" in shallow
        assert "A" not in shallow
        assert "A__n_components" not in shallow

        # Act & Assert
        deep = simca.get_params(deep=True)
        assert deep["A"] is detector_a
        assert deep["A__n_components"] == 2
        assert deep["B__n_components"] == 3

        # Act & Assert
        simca.set_params(A__n_components=1)
        assert detector_a.n_components == 1
        assert detector_b.n_components == 3

    @pytest.mark.parametrize(
        "name", ["estimator", "estimators", "n_jobs", "class_names"]
    )
    def test_colliding_named_detectors_with_simca_constructor(self, class_data, name):
        # Arrange
        X, y = class_data
        simca = SIMCA(estimators=[("A", OneClassPCA()), (name, OneClassPCA())])

        shallow_level_discovery = simca.get_params(deep=False)
        deep_level_discovery = simca.get_params(deep=True)

        # Act & Assert
        assert deep_level_discovery[name] is shallow_level_discovery[name]

        with pytest.raises(ValueError, match="conflicts with"):
            simca.fit(X, y)

    def test_replace_named_estimator(self):
        # Arrange
        detector_a = OneClassPCA(n_components=1)
        detector_b = OneClassPCA(n_components=2)
        replacement = OneClassPCA(n_components=3)

        # Act
        simca = SIMCA(estimators=[("A", detector_a), ("B", detector_b)])
        simca.set_params(A=replacement)

        # Assert
        assert simca.get_params()["A"] is replacement
        assert simca.get_params()["B"] is detector_b
        assert simca.get_params()["A__n_components"] == 3

    def test_replace_and_tune_named_estimator(self):
        # Arrange
        detector_a = OneClassPCA(n_components=1)
        detector_b = OneClassPCA(n_components=2)
        replacement = OneClassPCA(n_components=3)
        simca = SIMCA(estimators=[("old", OneClassPCA())])

        # Act
        simca.set_params(
            A__n_components=2,
            A=replacement,
            estimators=[("A", detector_a), ("B", detector_b)],
        )

        # Assert
        params = simca.get_params()
        assert params["A"] is replacement
        assert params["A__n_components"] == 2
        assert params["B"] is detector_b
        assert detector_a.n_components == 1
        assert "old" not in params


class TestSIMCAIntegration:
    def test_parallel_equivalence(self, class_data):
        # Arrange
        X, y = class_data
        serial = SIMCA(OneClassPCA(n_components=1), n_jobs=1)
        parallel = SIMCA(OneClassPCA(n_components=1), n_jobs=2)

        # Act
        serial.fit(X, y)
        parallel.fit(X, y)

        # Assert
        np.testing.assert_array_equal(parallel.classes_, serial.classes_)
        np.testing.assert_array_equal(parallel.class_names_, serial.class_names_)
        np.testing.assert_array_equal(parallel.predict(X), serial.predict(X))
        np.testing.assert_allclose(
            parallel.decision_function(X), serial.decision_function(X)
        )
        np.testing.assert_allclose(parallel.score_samples(X), serial.score_samples(X))

    def test_pipeline_integration(self, class_data):
        # Arrange
        X, y = class_data
        pipeline = make_pipeline(StandardScaler(), SIMCA(OneClassPCA(n_components=1)))
        scaler = StandardScaler()
        manual = SIMCA(OneClassPCA(n_components=1))

        # Act
        pipeline.fit(X, y)
        X_scaled = scaler.fit_transform(X)
        manual.fit(X_scaled, y)

        # Assert
        np.testing.assert_array_equal(pipeline.predict(X), manual.predict(X_scaled))
        np.testing.assert_allclose(
            pipeline.decision_function(X), manual.decision_function(X_scaled)
        )

    def test_end_to_end_gridsearchcv(self, class_data):
        # Arrange
        X, y = class_data
        simca = SIMCA(
            estimators=[
                ("A", OneClassPCA(n_components=3)),
                ("B", OneClassPCA(n_components=1)),
            ]
        )

        grid = {"A__n_components": [1, 2]}
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        # Act
        gs = GridSearchCV(simca, param_grid=grid, cv=cv, error_score="raise")
        gs.fit(X, y)

        # Assert
        tried = {params["A__n_components"] for params in gs.cv_results_["params"]}
        assert tried == {1, 2}

        winner = gs.best_estimator_
        selected_rank = gs.best_params_["A__n_components"]
        assert winner.get_class_model("A").components_.shape[0] == selected_rank
        assert winner.get_class_model("B").components_.shape[0] == 1
        assert simca.get_params()["A__n_components"] == 3

    def test_gridsearchcv_detector_selection(self, class_data):
        # Arrange
        X, y = class_data
        original = SGDOneClassSVM(random_state=0)
        simca = SIMCA(
            estimators=[
                ("A", original),
                ("B", OneClassPCA(n_components=1)),
            ]
        )

        grid = {"A": [OneClassPCA(n_components=2), OneClassSVM()]}
        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        # Act
        gs = GridSearchCV(simca, param_grid=grid, cv=cv, error_score="raise")
        gs.fit(X, y)

        # Assert
        tried = {type(params["A"]) for params in gs.cv_results_["params"]}
        assert tried == {OneClassPCA, OneClassSVM}

        winner = gs.best_estimator_
        selected_detector = type(gs.best_params_["A"])
        assert isinstance(winner.get_class_model("A"), selected_detector)
        assert winner.get_class_model("B").components_.shape[0] == 1
        assert simca.get_params()["A"] is original

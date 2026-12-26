import numpy as np
import pytest
from scipy.signal import savgol_filter
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import check_estimator

from chemotools.smooth import SavitzkyGolayFilter


# Test compliance with scikit-learn
def test_compliance_savitzky_golay_filter():
    # Arrange
    transformer = SavitzkyGolayFilter()
    # Act & Assert
    check_estimator(transformer)


# Test functionality against scipy using all different modes
@pytest.mark.parametrize("mode", ["mirror", "constant", "nearest", "wrap", "interp"])
@pytest.mark.parametrize(
    "x_name, x",
    [
        ("sine_wave", np.sin(np.linspace(0, 2 * np.pi, 100), dtype=np.float64)),
        ("random_noise", np.random.random(50).astype(np.float64)),
        ("linear_ramp", np.linspace(0, 10, 75, dtype=np.float64)),
        ("exponential_decay", np.exp(-np.linspace(0, 5, 80)).astype(np.float64)),
        (
            "step_function",
            np.concatenate([np.ones(25), np.zeros(25), np.ones(25)]).astype(np.float64),
        ),
    ],
)
def test_functionality_savitzky_golay_filter(mode, x_name, x):
    # Arrange
    # x is now passed as a parameter

    # Act
    expected = savgol_filter(x, window_length=3, polyorder=1, mode=mode)
    smoothed = SavitzkyGolayFilter(
        window_length=3, polyorder=1, mode=mode
    ).fit_transform(x.reshape(1, -1))[0]

    # Assert
    assert np.allclose(smoothed, expected), "Expected smoothed output did not match"


@pytest.mark.parametrize("mode", ["mirror", "constant", "nearest", "wrap", "interp"])
@pytest.mark.parametrize("scale", [1.0, 1e160])
def test_auto_window_matches_gcv_reference(mode, scale):
    X = np.array(
        [
            [-2, -2, 4, 4, -2, -4, -1, -2, 4],
            [-2, -4, -3, 4, 1, -1, 0, -4, -2],
        ],
        dtype=np.float64,
    )
    windows = (5, 7, 9)
    polyorder = 2
    n_features = X.shape[1]
    impulses = np.eye(n_features)
    scores = []

    for window in windows:
        operator = savgol_filter(impulses, window, polyorder, axis=1, mode=mode)
        residuals = X - X @ operator
        mean_leverage = np.trace(operator) / n_features
        scores.append(np.mean(residuals**2) / (1 - mean_leverage) ** 2)

    expected_window = windows[int(np.argmin(scores))]
    assert expected_window == 5  # For mirror, the center coefficient alone picks 7.

    transformer = SavitzkyGolayFilter(
        window_length="auto",
        polyorder=polyorder,
        mode=mode,
        max_window_length=windows[-1],
    ).fit(scale * X)

    assert transformer.window_length_ == expected_window


@pytest.mark.parametrize("mode", ["mirror", "constant", "nearest", "wrap", "interp"])
@pytest.mark.parametrize("window_length", [5, 7, 9])
def test_smoothing_trace_matches_impulse_matrix(mode, window_length):
    impulses = np.eye(9)
    transformer = SavitzkyGolayFilter(window_length, 2, mode).fit(impulses)
    operator = savgol_filter(impulses, window_length, 2, axis=1, mode=mode)

    assert transformer._smoothing_trace(9) == pytest.approx(np.trace(operator))


def test_auto_window_reuses_fitted_window_on_new_spectra():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(4, 17))
    test = rng.normal(size=(2, 17))
    transformer = SavitzkyGolayFilter(window_length="auto", polyorder=2)
    transformer.fit(train)

    assert clone(transformer).window_length == "auto"
    fixed = SavitzkyGolayFilter(transformer.window_length_, polyorder=2).fit(train)
    expected = fixed.transform(test)
    restored = SavitzkyGolayFilter.__new__(SavitzkyGolayFilter)
    restored.__setstate__(transformer.__getstate__())
    pipeline = make_pipeline(clone(transformer)).fit(train)

    np.testing.assert_allclose(pipeline.transform(test), expected)
    np.testing.assert_allclose(restored.transform(test[:1]), expected[:1])


def test_auto_window_uses_shortest_tied_window_and_can_refit():
    transformer = SavitzkyGolayFilter(window_length="auto", max_window_length=10)
    X = np.zeros((2, 15))
    assert transformer.fit(X).window_length_ == 3

    transformer.set_params(polyorder=7)
    assert transformer.fit(X).window_length_ == 9


@pytest.mark.parametrize(
    ("kwargs", "n_features", "message"),
    [
        ({"axis": 0}, 9, "requires axis=1"),
        ({}, 2, "No eligible odd window length"),
        ({"polyorder": 2, "max_window_length": 4}, 9, "No eligible odd window length"),
        ({"window_size": 5}, 9, "Only one of"),
    ],
)
def test_auto_window_rejects_invalid_configuration(kwargs, n_features, message):
    transformer = SavitzkyGolayFilter(window_length="auto", **kwargs)

    with pytest.raises(ValueError, match=message):
        transformer.fit(np.zeros((1, n_features)))


def test_auto_window_rejects_identity_kernel(monkeypatch):
    def identity_kernel(transformer):
        kernel = np.zeros(transformer.window_length_)
        kernel[kernel.size // 2] = 1
        return kernel

    monkeypatch.setattr(SavitzkyGolayFilter, "_compute_kernel", identity_kernel)
    transformer = SavitzkyGolayFilter(window_length="auto")

    with pytest.raises(ValueError, match="Could not score any window"):
        transformer.fit(np.ones((1, 7)))


def test_auto_window_skips_kernel_normalization_failure(monkeypatch):
    compute_kernel = SavitzkyGolayFilter._compute_kernel

    def kernel_with_failure(transformer):
        if transformer.window_length_ == 3:
            return np.zeros(3)
        return compute_kernel(transformer)

    monkeypatch.setattr(SavitzkyGolayFilter, "_compute_kernel", kernel_with_failure)
    transformer = SavitzkyGolayFilter(window_length="auto").fit(np.zeros((1, 7)))

    assert transformer.window_length_ == 5


def test_auto_window_propagates_unexpected_kernel_error(monkeypatch):
    def broken_kernel(transformer):
        raise ValueError("unexpected kernel error")

    monkeypatch.setattr(SavitzkyGolayFilter, "_compute_kernel", broken_kernel)

    with pytest.raises(ValueError, match="unexpected kernel error"):
        SavitzkyGolayFilter(window_length="auto").fit(np.zeros((1, 7)))


def test_legacy_state_gets_default_window_cap():
    X = np.arange(9, dtype=np.float64).reshape(1, -1)
    transformer = SavitzkyGolayFilter().fit(X)
    state = transformer.__getstate__()
    del state["max_window_length"]

    restored = SavitzkyGolayFilter.__new__(SavitzkyGolayFilter)
    restored.__setstate__(state)

    assert restored.max_window_length == 51
    np.testing.assert_allclose(restored.transform(X), transformer.transform(X))


def test_savitzky_golay_filter_snapshot_default():
    # Snapshot of exact output for default settings (window=3, polyorder=1,
    # mode="nearest").
    # Arrange
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 50))
    sgf = SavitzkyGolayFilter()

    # Act
    result = sgf.fit_transform(X)

    # Assert
    expected = np.array(
        [
            [
                3.9785192965161573e-02,
                2.1134933608179118e-01,
                2.0440596810167330e-01,
                6.9884464811736949e-02,
                -2.3058067032862159e-02,
                3.7664190895950372e-01,
                8.7089202105628816e-01,
                5.1578192415079571e-01,
                -3.4069191457460102e-01,
                -8.6414372313013255e-01,
                -6.1578998474538715e-01,
                -9.6899308594298106e-01,
                -8.3416548640804566e-01,
                -1.2632444619414820e00,
                -7.3232332196302097e-01,
                -8.4081242827127567e-01,
                -5.3094216464330535e-01,
                -1.4964286761744386e-01,
                3.7928124981588535e-01,
                4.4186974762425879e-01,
                7.6014739234944317e-01,
                1.9091137803967934e-01,
                3.5092628905203072e-01,
                1.9659519275273826e-01,
                4.4966418316856771e-01,
                8.4661076686291595e-02,
                -5.2373744261711785e-01,
                -7.0765015042652246e-01,
                -3.8641869281856978e-01,
                -4.1571629524534193e-01,
                -3.3286621164679986e-01,
                -4.5933958944164222e-01,
                5.7481666633205641e-02,
                1.9875989909255698e-01,
                3.7029247207735672e-01,
                -2.7932259290692381e-02,
                -1.4268984469039583e-01,
                1.7774231674021790e-04,
                7.1593099386310699e-01,
                3.3944702772599000e-01,
                5.8276312928523444e-01,
                5.3357788880574897e-01,
                1.2137035330739316e00,
                7.9721415160401199e-01,
                2.4394807216443448e-01,
                4.6951783310994488e-01,
                1.0347853951501653e00,
                1.7399712899510162e00,
                1.6923323170168201e00,
                1.4772807997782884e00,
            ],
            [
                -1.6451927032141986e-01,
                -2.8513078491443294e-01,
                -1.8543261010863965e-01,
                -2.1211355393110062e-01,
                -7.8921489497070133e-02,
                -1.5445856958177209e-01,
                5.0700949298903564e-01,
                -1.9403849324030172e-02,
                -3.8325927161111856e-01,
                -7.6075192864648189e-01,
                -7.5597990898504019e-01,
                4.4376907404682912e-02,
                2.4551746971705996e-02,
                5.2414225938272807e-01,
                -1.4183788148529128e-01,
                5.5128998759613346e-01,
                8.8175377347001249e-01,
                1.1790621629029590e00,
                -8.3265423579965442e-02,
                -5.0604276118728297e-01,
                -4.8926490520340993e-01,
                5.7989224695953023e-01,
                3.5658024063703453e-01,
                7.3602196482096405e-01,
                -3.8775550464190373e-02,
                -5.3315876166729760e-02,
                -3.4896966790483025e-01,
                1.0752552670803822e-01,
                9.9549906186152981e-01,
                7.4665546332767752e-01,
                5.1923922865516470e-01,
                -2.7407946763752317e-01,
                -7.0063457101474358e-01,
                -9.1546326307953729e-01,
                -5.7947159774585721e-01,
                -2.2034287735190151e-02,
                8.3537870754071830e-01,
                3.7370628019799729e-01,
                7.4302016020828643e-01,
                2.1570465112502524e-01,
                9.9204267449319794e-01,
                2.8474490795110796e-01,
                1.3537971310657171e-01,
                -3.0616125598873506e-01,
                1.8191838802862140e-01,
                4.8074934438116129e-01,
                2.0231127915382677e-01,
                -5.8857965382822042e-01,
                -1.1094229177058113e00,
                -1.3814200479705085e00,
            ],
            [
                6.6502624434517887e-01,
                4.4270043017846000e-01,
                -8.2982139189306831e-02,
                -1.2187243274400625e-01,
                -4.9390555010710041e-01,
                -3.7347329571737958e-01,
                -4.5748139541124899e-01,
                -7.8073047169792187e-01,
                -4.1425124082272924e-01,
                -8.1513747080592980e-01,
                -2.8663847121794470e-02,
                -1.8268755505083750e-01,
                7.8564188766983553e-02,
                2.7352826851004836e-01,
                4.5972193617519613e-02,
                4.5226140270683846e-01,
                4.6290202012042403e-01,
                9.9693615785431655e-01,
                9.1156347745402044e-01,
                9.3206162170672202e-01,
                9.3217696113182991e-01,
                5.6908683767578228e-01,
                -1.6903385322275172e-01,
                -4.9540844676128709e-01,
                -7.7711119706781739e-01,
                -7.7576716957637781e-01,
                -6.4460120592637726e-01,
                -5.7761281058335623e-01,
                -4.4663370041537298e-01,
                -8.8045165741022402e-01,
                -6.0146281279137159e-01,
                -1.3863735039743544e-01,
                6.4984883288203088e-01,
                5.5573825013769462e-01,
                7.8346085348518735e-01,
                8.1006330582041708e-01,
                1.1980900740450124e00,
                6.2375518881746736e-02,
                4.5151496920462948e-03,
                -2.6566672627497023e-01,
                6.6402502676847042e-01,
                3.7820625961274967e-01,
                3.9258531028678906e-01,
                3.5779959941980022e-01,
                1.1441935732817379e-01,
                -6.4704479555407812e-01,
                -7.8982111160734614e-01,
                -9.3809395826803166e-01,
                5.5838945369928450e-02,
                4.5219832551836464e-01,
            ],
        ]
    )
    assert np.allclose(result, expected, atol=1e-12)


def test_savitzky_golay_filter_snapshot_interp():
    # Snapshot of exact output with mode="interp" (boundary extrapolation).
    # Arrange
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 50))
    sgf = SavitzkyGolayFilter(mode="interp")

    # Act
    result = sgf.fit_transform(X)

    # Assert
    expected = np.array(
        [
            [
                -4.5996878593152865e-02,
                2.1134933608179118e-01,
                2.0440596810167330e-01,
                6.9884464811736949e-02,
                -2.3058067032862159e-02,
                3.7664190895950372e-01,
                8.7089202105628816e-01,
                5.1578192415079571e-01,
                -3.4069191457460102e-01,
                -8.6414372313013255e-01,
                -6.1578998474538715e-01,
                -9.6899308594298106e-01,
                -8.3416548640804566e-01,
                -1.2632444619414820e00,
                -7.3232332196302097e-01,
                -8.4081242827127567e-01,
                -5.3094216464330535e-01,
                -1.4964286761744386e-01,
                3.7928124981588535e-01,
                4.4186974762425879e-01,
                7.6014739234944317e-01,
                1.9091137803967934e-01,
                3.5092628905203072e-01,
                1.9659519275273826e-01,
                4.4966418316856771e-01,
                8.4661076686291595e-02,
                -5.2373744261711785e-01,
                -7.0765015042652246e-01,
                -3.8641869281856978e-01,
                -4.1571629524534193e-01,
                -3.3286621164679986e-01,
                -4.5933958944164222e-01,
                5.7481666633205641e-02,
                1.9875989909255698e-01,
                3.7029247207735672e-01,
                -2.7932259290692381e-02,
                -1.4268984469039583e-01,
                1.7774231674021790e-04,
                7.1593099386310699e-01,
                3.3944702772599000e-01,
                5.8276312928523444e-01,
                5.3357788880574897e-01,
                1.2137035330739316e00,
                7.9721415160401199e-01,
                2.4394807216443448e-01,
                4.6951783310994488e-01,
                1.0347853951501653e00,
                1.7399712899510162e00,
                1.6923323170168201e00,
                1.3697550411590225e00,
            ],
            [
                -1.0421351302491294e-01,
                -2.8513078491443294e-01,
                -1.8543261010863965e-01,
                -2.1211355393110062e-01,
                -7.8921489497070133e-02,
                -1.5445856958177209e-01,
                5.0700949298903564e-01,
                -1.9403849324030172e-02,
                -3.8325927161111856e-01,
                -7.6075192864648189e-01,
                -7.5597990898504019e-01,
                4.4376907404682912e-02,
                2.4551746971705996e-02,
                5.2414225938272807e-01,
                -1.4183788148529128e-01,
                5.5128998759613346e-01,
                8.8175377347001249e-01,
                1.1790621629029590e00,
                -8.3265423579965442e-02,
                -5.0604276118728297e-01,
                -4.8926490520340993e-01,
                5.7989224695953023e-01,
                3.5658024063703453e-01,
                7.3602196482096405e-01,
                -3.8775550464190373e-02,
                -5.3315876166729760e-02,
                -3.4896966790483025e-01,
                1.0752552670803822e-01,
                9.9549906186152981e-01,
                7.4665546332767752e-01,
                5.1923922865516470e-01,
                -2.7407946763752317e-01,
                -7.0063457101474358e-01,
                -9.1546326307953729e-01,
                -5.7947159774585721e-01,
                -2.2034287735190151e-02,
                8.3537870754071830e-01,
                3.7370628019799729e-01,
                7.4302016020828643e-01,
                2.1570465112502524e-01,
                9.9204267449319794e-01,
                2.8474490795110796e-01,
                1.3537971310657171e-01,
                -3.0616125598873506e-01,
                1.8191838802862140e-01,
                4.8074934438116129e-01,
                2.0231127915382677e-01,
                -5.8857965382822042e-01,
                -1.1094229177058113e00,
                -1.5174186131028566e00,
            ],
            [
                7.7618915142853717e-01,
                4.4270043017846000e-01,
                -8.2982139189306831e-02,
                -1.2187243274400625e-01,
                -4.9390555010710041e-01,
                -3.7347329571737958e-01,
                -4.5748139541124899e-01,
                -7.8073047169792187e-01,
                -4.1425124082272924e-01,
                -8.1513747080592980e-01,
                -2.8663847121794470e-02,
                -1.8268755505083750e-01,
                7.8564188766983553e-02,
                2.7352826851004836e-01,
                4.5972193617519613e-02,
                4.5226140270683846e-01,
                4.6290202012042403e-01,
                9.9693615785431655e-01,
                9.1156347745402044e-01,
                9.3206162170672202e-01,
                9.3217696113182991e-01,
                5.6908683767578228e-01,
                -1.6903385322275172e-01,
                -4.9540844676128709e-01,
                -7.7711119706781739e-01,
                -7.7576716957637781e-01,
                -6.4460120592637726e-01,
                -5.7761281058335623e-01,
                -4.4663370041537298e-01,
                -8.8045165741022402e-01,
                -6.0146281279137159e-01,
                -1.3863735039743544e-01,
                6.4984883288203088e-01,
                5.5573825013769462e-01,
                7.8346085348518735e-01,
                8.1006330582041708e-01,
                1.1980900740450124e00,
                6.2375518881746736e-02,
                4.5151496920462948e-03,
                -2.6566672627497023e-01,
                6.6402502676847042e-01,
                3.7820625961274967e-01,
                3.9258531028678906e-01,
                3.5779959941980022e-01,
                1.1441935732817379e-01,
                -6.4704479555407812e-01,
                -7.8982111160734614e-01,
                -9.3809395826803166e-01,
                5.5838945369928450e-02,
                6.5037801559258301e-01,
            ],
        ]
    )
    assert np.allclose(result, expected, atol=1e-12)

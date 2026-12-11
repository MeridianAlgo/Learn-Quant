import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "Machine Learning - Neural Network"))
from neural_network import (
    MLP,
    accuracy,
    binary_cross_entropy,
    make_regime_dataset,
    numerical_gradient_check,
    sigmoid,
    standardize,
)


def _xor(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y


def test_sigmoid_values_and_stability():
    assert sigmoid(np.array([0.0]))[0] == pytest.approx(0.5)
    out = sigmoid(np.array([-1000.0, 1000.0]))
    assert np.all(np.isfinite(out))
    assert out[0] == pytest.approx(0.0) and out[1] == pytest.approx(1.0)


def test_cross_entropy_known_value_and_clipping():
    assert binary_cross_entropy([0.5, 0.5], [0, 1]) == pytest.approx(np.log(2))
    assert np.isfinite(binary_cross_entropy([0.0, 1.0], [1, 0]))
    assert binary_cross_entropy([1.0, 0.0], [1, 0]) == pytest.approx(0.0, abs=1e-9)


def test_constructor_validates():
    with pytest.raises(ValueError):
        MLP([3])
    with pytest.raises(ValueError):
        MLP([3, 2])
    with pytest.raises(ValueError):
        MLP([3, 1], activation="swish")


def test_shapes():
    net = MLP([4, 8, 3, 1], seed=0)
    assert [W.shape for W in net.weights] == [(4, 8), (8, 3), (3, 1)]
    p = net.predict_proba(np.zeros((5, 4)))
    assert p.shape == (5,)
    assert np.all((p > 0) & (p < 1))
    with pytest.raises(ValueError):
        net.forward(np.zeros((5, 3)))


def test_same_seed_same_network():
    a, b = MLP([3, 4, 1], seed=7), MLP([3, 4, 1], seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights))


@pytest.mark.parametrize("activation", ["tanh", "sigmoid"])
def test_gradient_check_passes(activation):
    X, y = make_regime_dataset(30, seed=2)
    net = MLP([4, 5, 3, 1], activation=activation, seed=1)
    assert numerical_gradient_check(net, X, y) < 1e-5


def test_gradient_check_with_l2():
    X, y = make_regime_dataset(25, seed=3)
    net = MLP([4, 4, 1], activation="tanh", l2=0.1, seed=0)
    assert numerical_gradient_check(net, X, y) < 1e-5


def test_no_hidden_layer_gradient_is_logistic_regression():
    X, y = make_regime_dataset(50, seed=4)
    net = MLP([4, 1], seed=0)
    gw, gb = net.gradients(X, y)
    p = net.predict_proba(X)
    assert np.allclose(gw[0].ravel(), X.T @ (p - y) / len(y))
    assert gb[0][0] == pytest.approx(np.mean(p - y))


def test_training_reduces_loss():
    X, y = _xor()
    net = MLP([2, 8, 1], activation="tanh", seed=0)
    start = net.loss(X, y)
    hist = net.fit(X, y, epochs=50, lr=0.1)
    assert hist[-1] < start
    assert len(hist) == 50


def test_hidden_layer_solves_xor_but_linear_cannot():
    X, y = _xor()
    linear = MLP([2, 1], seed=0)
    linear.fit(X, y, epochs=100, lr=0.1)
    deep = MLP([2, 16, 1], activation="tanh", seed=0)
    deep.fit(X, y, epochs=300, lr=0.1)
    assert accuracy(y, linear.predict(X)) < 0.75
    assert accuracy(y, deep.predict(X)) > 0.95


def test_regime_dataset_generalises_out_of_sample():
    X, y = make_regime_dataset(2000, seed=0)
    X_tr, X_te = standardize(X[:1400], X[1400:])
    net = MLP([4, 16, 16, 1], l2=1e-4, seed=0)
    net.fit(X_tr, y[:1400], epochs=60, lr=0.02)
    assert accuracy(y[1400:], net.predict(X_te)) > 0.8


def test_l2_shrinks_weights():
    X, y = _xor()
    free = MLP([2, 16, 1], activation="tanh", seed=0)
    tied = MLP([2, 16, 1], activation="tanh", l2=0.05, seed=0)
    free.fit(X, y, epochs=100, lr=0.1)
    tied.fit(X, y, epochs=100, lr=0.1)
    norm = lambda m: sum(np.sum(W**2) for W in m.weights)
    assert norm(tied) < norm(free)


def test_standardize_uses_train_statistics_only():
    train = np.array([[0.0, 1.0], [2.0, 1.0]])
    test = np.array([[4.0, 5.0]])
    tr, te = standardize(train, test)
    assert np.allclose(tr.mean(axis=0), 0.0)
    assert np.allclose(te, [[3.0, 4.0]])


def test_predict_threshold():
    net = MLP([2, 1], seed=0)
    X = np.random.default_rng(0).standard_normal((10, 2))
    p = net.predict_proba(X)
    assert np.array_equal(net.predict(X, 0.0), np.ones(10, dtype=int))
    assert np.array_equal(net.predict(X), (p >= 0.5).astype(int))

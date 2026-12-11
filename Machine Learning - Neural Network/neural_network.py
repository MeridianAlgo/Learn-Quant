"""
Neural Network from Scratch
---------------------------
A multilayer perceptron is a stack of linear maps with a non linear function
squeezed between each pair. Logistic regression is the special case with no
hidden layer, and it can only draw a straight line through the data. Add one
hidden layer and the model can bend that line into almost any shape.

This module builds a small fully connected network with NumPy alone:
forward pass, binary cross entropy loss, backpropagation, mini batch
gradient descent with momentum, and a numerical gradient check to prove the
calculus is right. The demo trains it on a market style problem that a
linear model cannot solve.
"""

from __future__ import annotations

import numpy as np


def sigmoid(z):
    # Split by sign so exp never overflows.
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0.0), lambda z, a: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z, a: 1.0 - a**2),
    "sigmoid": (sigmoid, lambda z, a: a * (1.0 - a)),
}


def binary_cross_entropy(p, y, eps: float = 1e-12) -> float:
    """Mean log loss, clipped so a confident wrong answer stays finite."""
    p = np.clip(np.asarray(p, dtype=float).ravel(), eps, 1 - eps)
    y = np.asarray(y, dtype=float).ravel()
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class MLP:
    """Fully connected network for binary classification.

    ``layer_sizes`` lists the width of every layer including input and
    output, for example ``[4, 16, 1]``. The output unit is always a sigmoid,
    the hidden units use ``activation``.
    """

    def __init__(self, layer_sizes, activation: str = "relu", l2: float = 0.0, seed: int = 0):
        if len(layer_sizes) < 2 or layer_sizes[-1] != 1:
            raise ValueError("need at least input and output layers, output width 1")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        rng = np.random.default_rng(seed)
        self.sizes = list(layer_sizes)
        self.activation = activation
        self.l2 = float(l2)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            # He initialisation for ReLU, Xavier for the saturating ones.
            scale = np.sqrt(2.0 / fan_in) if activation == "relu" else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self._velocity = None

    # -- forward -----------------------------------------------------------
    def forward(self, X):
        """Return the output probabilities and the cache backprop needs."""
        a = np.asarray(X, dtype=float)
        if a.ndim != 2 or a.shape[1] != self.sizes[0]:
            raise ValueError(f"X must have shape (n, {self.sizes[0]})")
        act, _ = ACTIVATIONS[self.activation]
        cache = [(None, a)]
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            a = sigmoid(z) if i == last else act(z)
            cache.append((z, a))
        return a.ravel(), cache

    def predict_proba(self, X) -> np.ndarray:
        return self.forward(X)[0]

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def loss(self, X, y) -> float:
        p, _ = self.forward(X)
        penalty = 0.5 * self.l2 * sum(np.sum(W**2) for W in self.weights)
        return binary_cross_entropy(p, y) + penalty

    # -- backward ----------------------------------------------------------
    def gradients(self, X, y):
        """Backpropagation.

        With a sigmoid output and cross entropy loss the error at the output
        is simply ``p - y``. Each layer then passes its error back through the
        transposed weights and multiplies by the local slope of the
        activation. That is the chain rule, applied one layer at a time.
        """
        p, cache = self.forward(X)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = len(y)
        _, deriv = ACTIVATIONS[self.activation]
        delta = (p.reshape(-1, 1) - y) / n
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)
        for i in range(len(self.weights) - 1, -1, -1):
            a_prev = cache[i][1]
            grads_w[i] = a_prev.T @ delta + self.l2 * self.weights[i]
            grads_b[i] = delta.sum(axis=0)
            if i > 0:
                z_prev, a_prev_act = cache[i]
                delta = (delta @ self.weights[i].T) * deriv(z_prev, a_prev_act)
        return grads_w, grads_b

    def step(self, grads_w, grads_b, lr: float, momentum: float = 0.9) -> None:
        """Gradient descent with classical momentum."""
        if self._velocity is None:
            self._velocity = [np.zeros_like(W) for W in self.weights] + [np.zeros_like(b) for b in self.biases]
        params = self.weights + self.biases
        grads = grads_w + grads_b
        for i, (param, g) in enumerate(zip(params, grads)):
            self._velocity[i] = momentum * self._velocity[i] - lr * g
            param += self._velocity[i]

    def fit(
        self, X, y, epochs: int = 200, lr: float = 0.05, batch_size: int = 32, momentum: float = 0.9, seed: int = 0
    ):
        """Mini batch training. Returns the full batch loss after each epoch."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(seed)
        history = []
        n = len(X)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                gw, gb = self.gradients(X[idx], y[idx])
                self.step(gw, gb, lr, momentum)
            history.append(self.loss(X, y))
        return history


def numerical_gradient_check(model: MLP, X, y, eps: float = 1e-6) -> float:
    """Largest relative error between backprop and finite differences.

    Nudge every weight up and down by ``eps``, measure the change in loss,
    and compare with the analytic gradient. Anything below about ``1e-6``
    means backprop is correct. Use a smooth activation (tanh) for this, ReLU
    has a kink at zero that finite differences can straddle.
    """
    gw, gb = model.gradients(X, y)
    worst = 0.0
    for params, grads in [(model.weights, gw), (model.biases, gb)]:
        for P, G in zip(params, grads):
            it = np.nditer(P, flags=["multi_index"])
            for _ in it:
                idx = it.multi_index
                orig = P[idx]
                P[idx] = orig + eps
                up = model.loss(X, y)
                P[idx] = orig - eps
                down = model.loss(X, y)
                P[idx] = orig
                num = (up - down) / (2 * eps)
                denom = max(abs(num) + abs(G[idx]), 1e-12)
                worst = max(worst, abs(num - G[idx]) / denom)
    return worst


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def standardize(train, test):
    """Scale with training statistics only, so the test set cannot leak in."""
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd[sd == 0] = 1.0
    return (train - mu) / sd, (test - mu) / sd


def make_regime_dataset(n: int = 2000, seed: int = 0):
    """Synthetic signal where the right trade depends on the regime.

    Feature 0 is a momentum score, feature 1 a volatility regime score, and
    two more columns are pure noise. In calm markets momentum continues, in
    volatile markets it reverses. The label is therefore the sign of the
    product of the two, an XOR shape no single straight line can separate.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4))
    signal = X[:, 0] * -np.sign(X[:, 1])
    y = (signal + 0.3 * rng.standard_normal(n) > 0).astype(int)
    return X, y


if __name__ == "__main__":
    X, y = make_regime_dataset()
    split = int(0.7 * len(X))  # chronological style split, no shuffling across it
    X_tr, X_te = standardize(X[:split], X[split:])
    y_tr, y_te = y[:split], y[split:]

    gc_model = MLP([4, 5, 1], activation="tanh", seed=1)
    err = numerical_gradient_check(gc_model, X_tr[:20], y_tr[:20])
    print(f"Gradient check, worst relative error: {err:.2e}")

    linear = MLP([4, 1], seed=0)
    linear.fit(X_tr, y_tr, epochs=100, lr=0.05)
    print(f"\nLogistic regression (no hidden layer) test accuracy: {accuracy(y_te, linear.predict(X_te)):.3f}")

    net = MLP([4, 16, 16, 1], activation="relu", l2=1e-4, seed=0)
    hist = net.fit(X_tr, y_tr, epochs=100, lr=0.02)
    print(f"Two hidden layers of 16 ReLU units,      test accuracy: {accuracy(y_te, net.predict(X_te)):.3f}")
    print(f"Training loss: epoch 1 {hist[0]:.3f}, epoch 100 {hist[-1]:.3f}")
    print("\nThe hidden layer learns the interaction between momentum and regime.")
    print("On real returns the edge would be far smaller and far easier to overfit.")

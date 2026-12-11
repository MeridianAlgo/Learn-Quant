# Machine Learning, Neural Network

A neural network is a stack of linear maps with a non linear function
between each pair. Logistic regression is the special case with no hidden
layer, and it can only separate classes with a straight line. Add one hidden
layer and the boundary can bend into almost any shape. This lesson builds a
small fully connected network with NumPy alone, proves its gradients are
right, and trains it on a market style problem that logistic regression
cannot solve.

## The pieces

* `MLP(layer_sizes, activation, l2, seed)` is the network. `[4, 16, 16, 1]`
  means four inputs, two hidden layers of sixteen units and one output.
* `forward(X)` runs the inputs through every layer and keeps what backprop
  needs.
* `loss(X, y)` is binary cross entropy plus an optional L2 penalty.
* `gradients(X, y)` is backpropagation.
* `step(...)` and `fit(...)` do mini batch gradient descent with momentum.
* `numerical_gradient_check(model, X, y)` compares backprop with finite
  differences.
* `make_regime_dataset()` builds the demo problem.

## Forward pass

Each layer computes `z = a_prev @ W + b` and then `a = f(z)`. Hidden layers
use ReLU, tanh or sigmoid for `f`. The output layer always uses a sigmoid,
so the network returns a probability.

## Backpropagation

With a sigmoid output and cross entropy loss, the error at the output layer
simplifies to `p - y`. From there each layer:

```
dW = a_prev.T @ delta            gradient for this layer's weights
db = sum(delta)                  gradient for its biases
delta = (delta @ W.T) * f'(z_prev)   error passed to the layer below
```

That is the chain rule applied one layer at a time, and it costs about the
same as a forward pass.

## Proving the calculus

Backprop bugs are silent: the network still trains, just badly. The
gradient check nudges every weight up and down by `1e-6`, measures the
change in loss, and compares it with the analytic gradient. A relative
error near `1e-7` means the derivatives are right. Use tanh for the check,
since ReLU's kink at zero confuses finite differences.

## The demo problem

Feature 0 is a momentum score, feature 1 a volatility regime, and two more
are noise. In calm markets momentum continues, in volatile markets it
reverses, so the label is the sign of their product. That is an XOR shape,
and no straight line can split it:

```
Logistic regression (no hidden layer) test accuracy: 0.470
Two hidden layers of 16 ReLU units,      test accuracy: 0.878
```

## Example

```python
from neural_network import MLP, make_regime_dataset, standardize, accuracy

X, y = make_regime_dataset()
X_tr, X_te = standardize(X[:1400], X[1400:])
net = MLP([4, 16, 16, 1], l2=1e-4)
net.fit(X_tr, y[:1400], epochs=100, lr=0.02)
print(accuracy(y[1400:], net.predict(X_te)))
```

## Things to watch

* Scale features with training set statistics only. `standardize` does
  this, and using the full sample would leak the future into the past.
* Initialisation matters. Weights here are He scaled for ReLU and Xavier
  scaled for tanh and sigmoid, which keeps activations from exploding or
  dying as they pass through the layers.
* Real return prediction has a signal to noise ratio far below this demo.
  A network with thousands of weights will find patterns in noise. Use
  purged, chronological validation and expect small edges.
* Nothing here is a substitute for PyTorch or JAX in practice. The point is
  to see every line of what those libraries do for you.

## Where to go next

* For the single layer version see
  [`Machine Learning - Logistic Regression`](../Machine%20Learning%20-%20Logistic%20Regression/).
* For the optimiser underneath see
  [`Machine Learning - Gradient Descent`](../Machine%20Learning%20-%20Gradient%20Descent/).
* For honest validation on time series see
  [`Machine Learning - Cross Validation`](../Machine%20Learning%20-%20Cross%20Validation/).
* For recurrent networks on sequences see
  [`Machine Learning Time Series`](../Machine%20Learning%20Time%20Series/).

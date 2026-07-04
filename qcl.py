"""
qcl.py — Quantum Circuit Learning: a single-qubit function-fitting regressor
=============================================================================

Quantum Circuit Learning (Mitarai et al., 2018) trains a parameterized circuit
to fit a continuous target function, i.e. regression rather than classification.

The model is a single qubit alternating TRAINABLE rotations with DATA-encoding
rotations RX(x). The prediction is an affine map of the Pauli-Z expectation:

        f(x) = scale * <Z(x)> + bias

The scale/bias are essential: <Z> is confined to [-1, 1], so to match a target
of arbitrary amplitude and offset the model must learn to rescale and shift its
quantum output.

The Fourier view (Schuld, Sweke & Meyer, 2021): with L data-encoding gates
RX(x), the function f(x) is a Fourier series containing frequencies {0,1,...,L}.
So the number of re-uploading layers L is a hard cap on the highest frequency
the model can represent — the central phenomenon this project measures.

The circuit is written with PennyLane parameter broadcasting: a whole batch of
inputs is evaluated in one QNode call.
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


def make_qcl(n_layers=3, diff_method="backprop"):
    """Return a batched QNode circuit(weights, X) -> <Z> per input, shape (N,).

    weights has shape (n_layers + 1, 3): a trainable Rot before each of the L
    data-encoding gates, plus one final Rot.
    """
    dev = qml.device("default.qubit", wires=1)

    def build(weights, X):
        ones = pnp.ones(X.shape[0])
        for l in range(n_layers):
            qml.Rot(weights[l, 0] * ones, weights[l, 1] * ones,
                    weights[l, 2] * ones, wires=0)
            qml.RX(X, wires=0)                       # data encoding (frequency generator)
        qml.Rot(weights[n_layers, 0] * ones, weights[n_layers, 1] * ones,
                weights[n_layers, 2] * ones, wires=0)

    @qml.qnode(dev, diff_method=diff_method)
    def circuit(weights, X):
        build(weights, X)
        return qml.expval(qml.PauliZ(0))

    return circuit


def init_params(n_layers, seed=0):
    rng = pnp.random.default_rng(seed)
    weights = pnp.array(0.3 * rng.standard_normal((n_layers + 1, 3)), requires_grad=True)
    scale = pnp.array(1.0, requires_grad=True)
    bias = pnp.array(0.0, requires_grad=True)
    return weights, scale, bias


def predict(circuit, weights, scale, bias, X):
    Xb = pnp.array(np.asarray(X), requires_grad=False)
    return scale * circuit(weights, Xb) + bias


def mse(circuit, weights, scale, bias, X, y):
    preds = predict(circuit, weights, scale, bias, X)
    return float(np.mean((np.asarray(preds) - np.asarray(y)) ** 2))


def train(circuit, weights, scale, bias, X, y, epochs=250, lr=0.05):
    """Full-batch Adam over (weights, scale, bias). Returns params + loss history."""
    opt = qml.AdamOptimizer(stepsize=lr)
    Xb = pnp.array(np.asarray(X), requires_grad=False)
    yb = pnp.array(np.asarray(y), requires_grad=False)

    def cost(w, s, b):
        preds = s * circuit(w, Xb) + b
        return pnp.mean((preds - yb) ** 2)

    history = []
    for _ in range(epochs):
        weights, scale, bias = opt.step(cost, weights, scale, bias)
        history.append(float(cost(weights, scale, bias)))
    return weights, scale, bias, history

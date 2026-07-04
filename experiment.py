"""
experiment.py — main experiment for Project 04 (Quantum Circuit Learning)
==========================================================================

Figures:
  fig1_circuit_diagram.png   — the single-qubit QCL regressor
  fig2_function_fits.png     — QCL fitting four different continuous functions
  fig3_depth_frequency.png   — a 2-frequency target fit at increasing depth L
  fig4_mse_vs_depth.png      — test MSE vs L (error drops then plateaus once L
                               covers the target's frequencies)

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml
from pennylane import numpy as pnp

from qcl import make_qcl, init_params, train, predict, mse

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
np.random.seed(SEED)

# Input domain and a dense grid for plotting / test error
X_grid = np.linspace(-np.pi, np.pi, 200)
X_train = np.linspace(-np.pi, np.pi, 40)
NOISE = 0.05

# Target functions (all comfortably inside a plottable range)
TARGETS = {
    "sin(x)":                 lambda x: np.sin(x),
    "cos(2x)":                lambda x: np.cos(2 * x),
    "damped: e^{-x^2/2} sin(3x)": lambda x: np.exp(-x ** 2 / 2) * np.sin(3 * x),
    "cubic: (x/pi)^3":        lambda x: (x / np.pi) ** 3,
}

# Multi-frequency target for the depth study (needs frequencies 1 and 3)
def multifreq(x):
    return 0.6 * np.sin(x) + 0.4 * np.sin(3 * x)


def fit_target(fn, n_layers, epochs=250, lr=0.05, seed=SEED):
    circuit = make_qcl(n_layers)
    w, s, b = init_params(n_layers, seed=seed)
    y_train = fn(X_train) + NOISE * np.random.default_rng(seed).standard_normal(len(X_train))
    w, s, b, hist = train(circuit, w, s, b, X_train, y_train, epochs=epochs, lr=lr)
    return circuit, (w, s, b), hist, y_train


def main():
    # -----------------------------------------------------------------------
    # Figure 1: circuit diagram
    # -----------------------------------------------------------------------
    c = make_qcl(3)
    w, s, b = init_params(3, seed=0)
    fig1, _ = qml.draw_mpl(c, decimals=2, style="pennylane")(w, pnp.array([0.6]))
    fig1.suptitle("Figure 1 — Single-qubit QCL regressor (3 encoding layers)\n"
                  "Rot(theta) = trainable,  RX(x) = data re-upload;  output = scale*<Z> + bias")
    fig1.savefig(os.path.join(HERE, "fig1_circuit_diagram.png"), dpi=120, bbox_inches="tight")

    # -----------------------------------------------------------------------
    # Figure 2: fit four different functions (fixed depth L=5)
    # -----------------------------------------------------------------------
    print("Fitting four target functions (L=5)...")
    fig2, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (name, fn) in zip(axes.ravel(), TARGETS.items()):
        circuit, (w, s, b), hist, y_tr = fit_target(fn, n_layers=5, epochs=300)
        y_pred = np.asarray(predict(circuit, w, s, b, X_grid))
        test_mse = mse(circuit, w, s, b, X_grid, fn(X_grid))
        ax.plot(X_grid, fn(X_grid), "k-", lw=2, label="target")
        ax.plot(X_grid, y_pred, color="#d62728", lw=2, ls="--", label="QCL fit")
        ax.scatter(X_train, y_tr, s=18, color="#1f77b4", alpha=0.6, label="train data")
        ax.set_title(f"{name}   (test MSE {test_mse:.1e})")
        ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        print(f"  {name:28s} test MSE {test_mse:.2e}")
    fig2.suptitle("Figure 2 — A quantum circuit fitting continuous functions (regression)")
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_function_fits.png"), dpi=120)

    # -----------------------------------------------------------------------
    # Figure 3: depth -> frequency (fit the 2-frequency target at each L)
    # -----------------------------------------------------------------------
    print("\nDepth-frequency study on 0.6 sin(x) + 0.4 sin(3x)...")
    show_L = [1, 2, 3, 5]
    fig3, axes = plt.subplots(1, len(show_L), figsize=(5 * len(show_L), 5))
    mse_by_L = {}
    for ax, L in zip(axes, show_L):
        circuit, (w, s, b), hist, y_tr = fit_target(multifreq, n_layers=L, epochs=400)
        y_pred = np.asarray(predict(circuit, w, s, b, X_grid))
        m = mse(circuit, w, s, b, X_grid, multifreq(X_grid))
        mse_by_L[L] = m
        ax.plot(X_grid, multifreq(X_grid), "k-", lw=2, label="target")
        ax.plot(X_grid, y_pred, color="#2ca02c", lw=2, ls="--", label="QCL fit")
        ax.scatter(X_train, y_tr, s=16, color="#1f77b4", alpha=0.5)
        ax.set_title(f"L = {L} encoding layers\ntest MSE {m:.1e}")
        ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        print(f"  L={L}  test MSE {m:.2e}")
    fig3.suptitle("Figure 3 — Depth caps frequency: the 3x component only appears once L >= 3")
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_depth_frequency.png"), dpi=120)

    # -----------------------------------------------------------------------
    # Figure 4: MSE vs depth (full sweep), averaged over seeds
    # -----------------------------------------------------------------------
    print("\nMSE vs depth sweep...")
    Ls = [1, 2, 3, 4, 5, 6]
    seeds = [0, 1, 2]
    means, stds = [], []
    for L in Ls:
        ms = []
        for sd in seeds:
            circuit, (w, s, b), hist, _ = fit_target(multifreq, n_layers=L, epochs=400, seed=sd)
            ms.append(mse(circuit, w, s, b, X_grid, multifreq(X_grid)))
        means.append(np.mean(ms)); stds.append(np.std(ms))
        print(f"  L={L}  MSE {np.mean(ms):.2e} +/- {np.std(ms):.1e}")

    means, stds = np.array(means), np.array(stds)
    fig4, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(Ls, means, yerr=stds, fmt="o-", color="#9467bd", lw=2, capsize=4)
    ax.axvline(3, color="gray", ls="--", alpha=0.7, label="target max frequency = 3")
    ax.set_yscale("log")
    ax.set_xlabel("number of encoding layers L")
    ax.set_ylabel("test MSE (log)")
    ax.set_title("Figure 4 — Error collapses once depth covers the target's frequencies\n"
                 "target = 0.6 sin(x) + 0.4 sin(3x)  (needs L >= 3)")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_mse_vs_depth.png"), dpi=120)

    # -----------------------------------------------------------------------
    # persist for README
    # -----------------------------------------------------------------------
    with open(os.path.join(HERE, "results_summary.txt"), "w") as f:
        f.write(f"depth_study_mse={{ {', '.join(f'{L}:{mse_by_L[L]:.2e}' for L in show_L)} }}\n")
        f.write(f"sweep_Ls={Ls}\n")
        f.write(f"sweep_mse_mean={[float(f'{m:.3e}') for m in means]}\n")
    print(f"\nSaved 4 figures + results_summary.txt to {HERE}")


if __name__ == "__main__":
    main()

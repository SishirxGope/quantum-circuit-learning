# Quantum Circuit Learning as Fourier Regression: How Depth Caps Frequency

## Abstract
This project implements **Quantum Circuit Learning** (Mitarai et al., 2018) for *regression* — training a single-qubit parameterized circuit to fit continuous target functions rather than to classify. The prediction is an affine map of a Pauli-$Z$ expectation, $f(x) = a\langle Z(x)\rangle + b$, where the trainable scale $a$ and bias $b$ let the circuit's bounded output $\langle Z\rangle\in[-1,1]$ match targets of arbitrary amplitude and offset. The model fits sine, cosine, damped-oscillation, and polynomial targets to test MSE $\sim 10^{-4}$. The central result concerns the **Fourier structure** of quantum models (Schuld, Sweke & Meyer, 2021): a circuit with $L$ data-encoding gates can only represent frequencies $\{0,1,\dots,L\}$. I verify this directly — fitting a target containing frequencies 1 and 3, the test error stays flat ($\mathrm{MSE}\approx 0.08$) for $L=1,2$ and then **collapses ~200× at exactly $L=3$**, the moment depth first reaches the target's top frequency.

---

## 1. Introduction
Quantum classifiers (Projects 01–03) output a discrete label. **Quantum Circuit Learning** instead treats the circuit as a differentiable *function approximator* $f(x)$ trained to match a continuous target — the quantum analogue of a regression network.

A single qubit alternates trainable rotations with data-encoding rotations $R_X(x)$, and the output reads a Pauli-$Z$ expectation:

$$f(x) = a\,\langle 0 | U^\dagger(x,\vec\theta)\, Z\, U(x,\vec\theta) | 0\rangle + b$$

The affine head $(a, b)$ is not cosmetic. Because $\langle Z\rangle$ is physically confined to $[-1, 1]$, a target such as $3\sin(x)+2$ is unreachable without a learned rescale and shift. Learning to *scale and bias the quantum output* is a required part of turning a quantum measurement into a real-valued regressor.

### The Fourier view
Encoding data with $L$ gates $R_X(x)$ makes $f(x)$ a **truncated Fourier series**:

$$f(x) = \sum_{n=-L}^{L} c_n\, e^{i n x}$$

The *accessible frequencies* are fixed by the encoding ($\{0,\dots,L\}$); training only sets the coefficients $c_n$. Depth $L$ is therefore a hard ceiling on the frequency content the model can express — a clean, testable prediction, and the focus of this study.

---

## 2. Methodology
- **Circuit:** 1 qubit; $L$ blocks of [trainable `Rot` → data gate $R_X(x)$], plus a final `Rot`. Weights shape $(L{+}1, 3)$, plus scalars $a, b$.
- **Data:** inputs $x\in[-\pi,\pi]$; 40 noisy training points ($\sigma=0.05$), evaluated against a dense 200-point grid.
- **Training:** full-batch Adam on the MSE, 250–400 epochs.
- **Implementation:** PennyLane parameter broadcasting evaluates the whole batch in one QNode call.

![Circuit Diagram](fig1_circuit_diagram.png)
*Figure 1: The single-qubit QCL regressor (3 encoding layers). Trainable `Rot` gates alternate with data re-uploads $R_X(x)$; the readout is $a\langle Z\rangle + b$.*

---

## 3. Results

### 3.1 Fitting Continuous Functions
With $L=5$, the model fits four qualitatively different targets:

*Table 1: Test MSE on a dense grid (L = 5).*
| Target | Test MSE |
| :--- | :---: |
| $\sin(x)$ | $1.6\times10^{-4}$ |
| $\cos(2x)$ | $6.3\times10^{-4}$ |
| $e^{-x^2/2}\sin(3x)$ (damped) | $5.1\times10^{-4}$ |
| $(x/\pi)^3$ (cubic) | $4.2\times10^{-2}$ |

![Function Fits](fig2_function_fits.png)
*Figure 2: The three band-limited/periodic targets are fit near-perfectly. The cubic (bottom-right) is fit worst and visibly **rings** near the domain edges — a Gibbs-type artifact, because a non-periodic monotonic ramp is not a short Fourier series. This is the Fourier nature of the model made visible.*

### 3.2 Depth Caps Frequency
Fitting $f(x) = 0.6\sin(x) + 0.4\sin(3x)$ (frequencies 1 and 3) at increasing depth:

*Table 2: Test MSE vs. encoding depth.*
| $L$ | 1 | 2 | **3** | 4 | 5 | 6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MSE | $8.0{\times}10^{-2}$ | $8.0{\times}10^{-2}$ | $\mathbf{3.6\times10^{-4}}$ | $4.8{\times}10^{-4}$ | $6.1{\times}10^{-4}$ | $5.9{\times}10^{-4}$ |

![Depth vs Frequency](fig3_depth_frequency.png)
*Figure 3: At $L=1,2$ the model can only produce low-frequency curves and completely misses the fast $\sin(3x)$ ripple. At $L=3$ the fit snaps onto the target — frequency 3 becomes representable exactly when depth reaches 3.*

![MSE vs Depth](fig4_mse_vs_depth.png)
*Figure 4: The same result quantitatively (log axis, 3-seed average). Error is flat until the dashed line at $L=3$ — the target's maximum frequency — then drops ~200× and plateaus. Extra depth beyond what the target needs neither helps nor hurts.*

---

## 4. Discussion
The depth–frequency law is the load-bearing result. A shallow quantum model does not fail to fit high-frequency structure because it is under-trained or under-parameterized — it fails because those frequencies are **mathematically absent from its accessible function space**. Adding trainable parameters *within* a fixed depth cannot conjure a frequency the encoding never generated; only adding data-encoding gates can. The $L=1,2$ runs have plenty of free parameters yet are pinned at $\mathrm{MSE}\approx0.08$, and the cliff at $L=3$ is not gradual — it is the frequency-3 basis function switching on.

This reframes "circuit depth" for quantum models. In a classical network, depth compounds nonlinearity diffusely; here, each data re-upload adds a *specific, countable* Fourier mode. It makes the expressivity of a quantum model unusually legible: to fit a target, count its frequencies and provide at least that many encoding layers.

The cubic (Figure 2) is the instructive failure. A monotonic ramp on $[-\pi,\pi]$ has significant energy at high frequencies (and is non-periodic), so any short Fourier series both under-resolves it and rings at the boundaries. QCL is excellent for periodic/band-limited signals and awkward for non-periodic ones — exactly what the Fourier picture predicts.

This connects the series: Project 03 used re-uploading to grow a *decision boundary's* complexity; here the identical mechanism grows a *function's* frequency content. Both are the same Fourier-expressivity coin.

---

## 5. How to Run
```bash
pip install pennylane scikit-learn matplotlib numpy
python experiment.py
```
Fits all targets and the depth sweep, writing four figures + `results_summary.txt` in a few minutes.

### File layout
| File | Contents |
| :--- | :--- |
| `qcl.py` | Batched single-qubit regressor, affine readout, MSE training |
| `experiment.py` | Function fits, depth–frequency study, MSE-vs-depth sweep, figures |

---

## References
* Mitarai, K., Negoro, M., Kitagawa, M., & Fujii, K. (2018). Quantum circuit learning. *Physical Review A*, 98(3), 032309.
* Schuld, M., Sweke, R., & Meyer, J. J. (2021). Effect of data encoding on the expressive power of variational quantum-machine-learning models. *Physical Review A*, 103(3), 032430.
* Gil Vidal, F. J., & Theis, D. O. (2020). Input redundancy for parameterized quantum circuits. *Frontiers in Physics*, 8, 297.

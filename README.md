# Amortized Bayesian Inversion of Multi-Contrast Neutron Reflectometry

Code for the paper **"Amortized Bayesian Inversion of Multi-Contrast Neutron
Reflectometry"** (DSAA 2026). A Fourier Neural Operator (FNO) encoder paired with
a conditional neural spline flow (NSF) recovers a full posterior over the sixteen
structural parameters of a five-layer cell-membrane model from simulated
three-contrast reflectivity curves, with calibrated, decomposable uncertainty.

Recovering a layered structure from a reflectivity curve is an ill-posed inverse
problem: the detector records intensity and discards phase, so distinct structures
can produce near-identical curves. Instead of fitting a single structure, this
model learns the **posterior distribution** over all sixteen parameters, exposing
multimodality and parameter-wise uncertainty, and checks each posterior sample
against a differentiable Abelès forward model.

## What the model does

- **Encoder:** an FNO reads the three stacked log-reflectivity curves in the
  frequency domain, where layer thickness, SLD, and roughness are most compactly
  represented.
- **Posterior:** a conditional neural spline flow (via [`zuko`](https://github.com/probabilists/zuko))
  maps the FNO summary **and** experiment-specific prior bounds to a posterior
  over the sixteen parameters (prior amortization, following PANPE).
- **Forward model:** a batched, differentiable GPU Abelès transfer-matrix
  simulator (with Névot–Croce roughness) generates training data on the fly and
  verifies inferred structures.
- **Uncertainty:** a deep ensemble decomposes predictive uncertainty into
  aleatoric and epistemic components, and posterior calibration is verified with
  expected-coverage and simulation-based calibration (SBC) analyses.

## Repository contents

| File | Description |
|------|-------------|
| `FNO_NSF_Model.ipynb` | End-to-end notebook: simulator, training data, FNO–NSF model, training, evaluation, PANPE-IS reweighting, calibration, and uncertainty decomposition. |

The notebook is organized into numbered sections:

1. **Imports**
2. **Hyperparameters and constants** — parameter bounds, contrasts, q-grid
3. **GPU Abelès transfer-matrix simulator** — the forward physics model
4. **Prior sampling and batch generation** — prior-amortized, on-the-fly data
5. **FNO–NSF architecture**
6. **Data sanity check**
7. **Training loop**
8. **Checkpoint save / load**
9. **Training curve**
10. **Evaluation** — R², RMSE, MAE (raw and range-normalized)
11. **SLD profile and reflectivity reconstruction**
12. **Likelihood + PANPE-IS importance reweighting**
13. **Posterior calibration** — expected coverage + SBC
14. **Per-parameter calibration and aleatoric/epistemic decomposition**

## Requirements

- Python 3.10+
- PyTorch (CUDA strongly recommended — training generates ~1M simulated structures)
- [`zuko`](https://github.com/probabilists/zuko) (normalizing flows)
- [`reflectorch`](https://github.com/schreiber-lab/reflectorch) (GPU Abelès simulator)
- [`refl1d`](https://github.com/reflectometry/refl1d) (SLD-profile visualization)
- `numpy`, `scipy`, `scikit-learn`, `matplotlib`

The notebook installs `zuko`, `reflectorch`, and `refl1d` in their first cells, so
it runs as-is in Google Colab or a fresh environment:

```bash
pip install torch zuko reflectorch refl1d numpy scikit-learn matplotlib
```

## Usage

Open `FNO_NSF_Model.ipynb` and run the cells top to bottom. Section 7 trains the
model (~20 epochs of on-the-fly simulated data); Sections 10–14 reproduce the
accuracy, reconstruction, calibration, and uncertainty results reported in the
paper. To reproduce the ensemble-based uncertainty decomposition, train `K=4`
models with different seeds as set up in the final section.

A fixed random seed is set for reproducibility; exact numbers may still vary
slightly across hardware and library versions.

## Results summary

On a held-out test set of 3,000 simulated structures, the model attains an
overall R² of 0.952, keeps forward-model residuals within the measurement-noise
band, and produces well-calibrated posteriors (expected calibration error 0.032,
near-uniform SBC ranks). Predictive uncertainty is dominated by physically
intrinsic (aleatoric) sources, with epistemic uncertainty contributing ~17%.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{YOURKEY2026reflectometry,
  title     = {Amortized Bayesian Inversion of Multi-Contrast Neutron Reflectometry},
  author    = {Author, A. and others},
  booktitle = {IEEE International Conference on Data Science and Advanced Analytics (DSAA)},
  year      = {2026}
}
```

## Acknowledgments

The GPU Abelès simulator builds on [`reflectorch`](https://github.com/schreiber-lab/reflectorch);
prior amortization follows PANPE (Starostin et al., 2025). Developed in connection
with the GANS reflectometer at the University of Missouri Research Reactor (MURR).

## License

Released under the MIT License — see `LICENSE`.

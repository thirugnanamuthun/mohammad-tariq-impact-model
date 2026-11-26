# The Mohammad Tariq Model

**Physics-Informed b-Plane Screening and Machine Learning Evaluation for Short-Term Asteroid Impact Probability**

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![NumPy](https://img.shields.io/badge/core-NumPy-013243)
![Status](https://img.shields.io/badge/status-research%20benchmark-orange)

An open, reproducible benchmark that estimates whether an approaching near-Earth object (NEO) will hit Earth or pass safely by. It combines an N-body Monte Carlo engine, State Transition Matrix (STM) b-plane analysis, a residual neural network, and a domain-shift test against real NASA/JPL data.

> **Not an operational planetary-defence tool.** This is a research and teaching benchmark. Its outputs must not be interpreted as a risk assessment of any real object.

---

## Origin

This research originated from a challenge posed by my school friend, **Mohammad Tariq**, who asked whether it was possible to build an accurate computational model to determine if an approaching near-Earth object would impact Earth or safely pass by. What began as a casual conversation evolved into a rigorous astrodynamics and machine learning benchmark. In recognition of the curiosity that sparked this investigation, the framework is named **The Mohammad Tariq Model**.

## Pipeline

```
Scenario generator ──► RK4 N-body Monte Carlo ──► labels (impact prob. y_p, miss distance y_d)
        │                                                   │
        ▼                                                   ▼
   STM (13 variational runs) ► b-plane geometry ► analytic P_lin ► 7 features ► Residual NN ► (p̂, d̂_min)

NASA/JPL CAD + Sentry ► real-feature builder ► domain-shift check (Spearman vs. Sentry)
```

| Stage | What it does |
|---|---|
| 1. Physics engine | Vectorised RK4 N-body (Sun + Earth + Jupiter), piecewise time grid, sub-step closest-approach detection |
| 2. Monte Carlo labels | Per scenario, `M` perturbed paths; impact if `d_min < 6471 km` (Earth radius + 100 km) |
| 3. STM + b-plane | Central finite-difference STM, covariance mapped to the b-plane (σ_major, σ_minor, μ) |
| 4. Analytic probability | Focused Gaussian impact probability, 400-node Gauss–Legendre quadrature |
| 5. Residual NN | 7–64–64–2 MLP (SiLU, pure NumPy, hand-derived backprop) learning a *correction* to the physics prior |
| 6. Evaluation | Baselines, 5-fold CV, bootstrap CIs, Brier / ECE / AUC |
| 7. Real data | NASA/JPL CAD + Sentry comparison |

## Key results

Synthetic benchmark: 2000 scenarios × 100 Monte Carlo paths, 5-fold out-of-fold evaluation.

| Method | Brier ↓ | p MAE | AUC (MC p ≥ 5 %) |
|---|---|---|---|
| Analytic b-plane | 0.0093 | 0.026 | 0.973 |
| Analytic + Platt | ≈ 0.0126 | – | 0.966 |
| Gradient boosting | ≈ 0.0069 | – | 0.980 |
| **Residual NN (ours)** | **0.0085** | 0.031 | 0.979 |

The 95 % bootstrap intervals overlap, so no method is statistically separated from the analytic physics baseline at this sample size. Exact values and the paired Brier difference are written to `paper_table.md` when you run the code.

Real NASA data (32,904 CAD approaches, 2,252 Sentry objects, ρ = 0.1): Spearman correlation with Sentry impact probability is **0.17** (analytic) and **0.20** (NN). The network is unreliable out of distribution, because real miss distances (mostly 10⁶–10⁷ km) lie far outside the training range (10³–10⁶ km).

A purely data-driven network trained on raw features failed (R² = 0.059 for miss distance, AUC 0.696). The documented failure analysis is in the paper.

### Figures

| Physics Monte Carlo | Cross-validated accuracy |
|---|---|
| ![physics](figures/tariq_physics_analysis.png) | ![cv](figures/tariq_model_comparison.png) |

| Fresh scenarios | Real NASA data check |
|---|---|
| ![demo](figures/tariq_demo_comparison.png) | ![real](figures/tariq_real_data_check.png) |

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy matplotlib scipy scikit-learn
```

| Package | Needed for |
|---|---|
| `numpy` | Required (physics engine and neural network) |
| `matplotlib` | Required for charts |
| `scipy` | Optional (faster normal CDF and Spearman) |
| `scikit-learn` | Optional (gradient-boosting baseline; skipped if missing) |

## Usage

```bash
# Full experiment reported in the paper (needs internet for the NASA step)
python tariq_model.py --scenarios 2000 --mc 100 --real

# Fast smoke test (300 scenarios, 60 paths, 150 epochs, 3 folds)
python tariq_model.py --quick

# Physics Monte Carlo charts only
python tariq_model.py --phys-only
```

> If you run the script **without any arguments** (or inside Colab/Jupyter), it uses the paper configuration `--scenarios 2000 --mc 100 --real`, which downloads data from NASA.

### Command-line options

| Option | Default | Description |
|---|---|---|
| `--scenarios` | 2000 | Number of synthetic encounter scenarios |
| `--mc` | 100 | Monte Carlo paths per scenario |
| `--epochs` | 300 | Maximum NN training epochs |
| `--folds` | 5 | Cross-validation folds |
| `--seed` | 0 | Random seed |
| `--workers` | CPU count | Parallel workers for data generation |
| `--out` | `tariq_report` | Output folder name |
| `--quick` | off | Small, fast configuration |
| `--force` | off | Ignore cached data sets and regenerate |
| `--phys-only` | off | Only generate the physics analysis chart |
| `--real` | off | Run the NASA/JPL CAD + Sentry check |
| `--real-date-min` / `--real-date-max` | 1990-01-01 / 2100-12-31 | CAD date range |
| `--real-dist-max` | 0.05 | CAD maximum distance (AU) |
| `--drive` | off | Mount Google Drive in Colab and store results there |

### Outputs

Written to `tariq_report/` (data caches go to `cache/`):

| File | Content |
|---|---|
| `tariq_physics_analysis.png` | Physics Monte Carlo analysis |
| `tariq_model_comparison.png` | 5-fold CV comparison, calibration, ROC, Brier CIs |
| `tariq_demo_comparison.png` | MC vs analytic vs NN on 8 fresh scenarios |
| `tariq_real_data_check.png` | NASA CAD + Sentry domain-shift check |
| `paper_table.md` / `paper_table.csv` | Full metrics table with bootstrap intervals |
| `results.json` | Metrics, timings, real-data statistics |
| `tariq_model_v2.npz` | Trained network weights |

Load the trained network:

```python
from tariq_model import NumpyMLP, make_features
net = NumpyMLP.load("tariq_report/tariq_model_v2.npz")
p, d_min_km = net.predict(X)   # X from make_features(G)
```

## Repository layout

```
.
├── tariq_model.py                              # complete implementation
├── README.md
├── figures/                                    # result charts used in this README
└── Mohammad_Tariq_Model_Research_Paper.pdf     # IEEE-style paper
```

## Limitations

- Earth and Jupiter move on prescribed circular orbits; the Moon, other planets, non-gravitational forces and relativity are neglected.
- The initial covariance is isotropic, whereas real covariances are strongly elongated.
- Labels are Monte Carlo estimates (`M = 100`, resolution 0.01) and carry sampling noise.
- Scenarios are generated backwards from a close encounter, so near misses and impacts are over-represented compared with the real sky.
- The linearised b-plane model overestimates probability when nonlinearity is strong.
- The real-data comparison uses CAD summary values and an assumed ellipse ratio ρ; Sentry itself uses full orbit-determination covariances, so the comparison is intrinsically unfair to this model.

## Citation

```bibtex
@misc{thirugnanamuthu2026tariq,
  author = {Thirugnanamuthu, N.},
  title  = {The Mohammad Tariq Model: Physics-Informed b-Plane Screening and
            Machine Learning Evaluation for Short-Term Asteroid Impact Probability},
  year   = {2026},
  note   = {Independent research. Code: https://github.com/<your-username>/<your-repo>}
}
```

## Author

**N. Thirugnanamuthu**: Mechanical Engineer, Independent Researcher and Data Scientist.

## Acknowledgments

Thanks to Mohammad Tariq, whose question started this investigation. Real-data validation uses the public NASA/JPL Solar System Dynamics APIs (Close-Approach Data and Sentry). Code development and drafting were carried out in iterative dialogue with an AI assistant (Claude, Anthropic); the author ran, tested, debugged and corrected the experiments.

## License

Add a `LICENSE` file of your choice (for example MIT) before publishing.

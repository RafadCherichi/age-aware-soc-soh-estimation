# Age-Aware Hybrid SOC–SOH Estimation

A hybrid physics-informed framework for real-time State of Charge (SOC) 
and State of Health (SOH) estimation of lithium-ion batteries.

## Overview

Accurate SOC estimation becomes challenging as lithium-ion batteries age due 
to capacity degradation, internal resistance growth, nonlinear dynamics, 
and model parameter drift.

This project combines:

- Gaussian Process Regression (GPR) for cycle-dependent capacity degradation
- A second-order Equivalent Circuit Model (ECM) for battery dynamics
- Information Fusion Optimization (INFO) for Particle Filter hyperparameter tuning
- Particle Filtering (PF) for nonlinear and probabilistic SOC estimation
- SOH-aware updates of battery parameters across ageing conditions

## Reading Order

New to this project? The `/docs` folder has a full documentation suite,
meant to be read in this order:

1. [Code Walkthrough](docs/code-walkthrough.md) — a cell-by-cell tour of what the notebook actually does, what depends on what, and the known execution-order quirks
2. [Battery Fundamentals](docs/battery-fundamentals.md) — SOC vs. SOH vs. OCV, and why ageing breaks naive SOC estimation
3. [Equivalent Circuit Model](docs/equivalent-circuit-model.md) — the 2nd-order RC model of battery dynamics (cells 4/10)
4. [Gaussian Process Regression](docs/gaussian-process-regression.md) — capacity-fade prediction with calibrated uncertainty (cells 5/7/9)
5. [INFO Optimizer](docs/info-optimizer.md) — the metaheuristic reused across ECM fitting and PF tuning (cell 3)
6. [Particle Filter](docs/particle-filter.md) — the probabilistic SOC estimator (cells 12/13)
7. [Age-Aware Fusion](docs/age-aware-fusion.md) — how GPR → ECM → PF chain into one adaptive system
8. [Results and Validation](docs/results-and-validation.md) — the corrected headline numbers and what they actually demonstrate
9. [Interview / Recall Prep](docs/interview-prep.md) — elevator pitches, likely questions with answers, and the verified numbers to have ready

Cards 2-8 follow the same structure: a plain-language explanation with a
real-world analogy, the mechanism as actually implemented in this notebook,
and a product/PM framing for why it matters. Card 1's cell numbers (and the
cell references above) use notebook position (1-17); see that doc for why
that differs from the notebook's own internal "Block N" labels.

## Methodology

The overall pipeline is:

GPR → SOH parameter estimation → 2nd-order ECM → INFO optimization → Particle Filter → SOC estimation

### 1. SOH Estimation

GPR models battery degradation from charge-discharge cycle features and 
predicts the cycle-dependent rated capacity.

### 2. Battery Modeling

A second-order ECM models the battery's electrical dynamics using SOC and 
two RC polarization states.

### 3. INFO Optimization

The INFO algorithm optimizes Particle Filter hyperparameters including 
particle initialization and process-noise parameters.

### 4. Particle Filter

The Particle Filter estimates SOC using the nonlinear ECM dynamics and 
measured battery voltage/current.

### 5. Age-Aware Adaptation

Cycle-dependent capacity and internal resistance information are incorporated 
into the ECM and Particle Filter to account for battery ageing.

## Dataset

Experiments use the NASA Prognostics Center of Excellence lithium-ion battery 
ageing dataset.

Cells B0005, B0006, and B0007 are evaluated across different stages of battery ageing.

## Results

INFO optimization significantly improved Particle Filter performance. Figures below
are the full-cycle "Final PF results" from the notebook's saved run on B0005, cycle 163
(Cells 10–14 form one consistent pipeline on this cycle — see
[docs/code-walkthrough.md](docs/code-walkthrough.md) for cell-by-cell detail):

| Metric | Baseline PF | INFO-Optimized PF |
|---|---:|---:|
| SOC RMSE | 0.1454 | 0.0496 |
| Voltage RMSE (V) | 0.3521 | 0.0418 |

SOC RMSE dropped ~66% and voltage RMSE dropped ~88% after INFO-tuning the particle
filter's initialization and process-noise hyperparameters.

The SOH-aware capacity update also prevented substantial SOC drift under ageing.

Using nominal capacity instead of the estimated aged capacity introduced a mean
SOC bias of ~9.3 percentage points (RMSE ~9.9 points) across the simulated charge
cycle (B0005, cycle 163). Because the aged capacity is smaller than nominal,
ignoring capacity fade causes the model to *underestimate* SOC relative to the
age-corrected estimate.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Gaussian Process Regression
- Particle Filters
- Equivalent Circuit Models
- INFO Optimization
- Matplotlib
- Jupyter / Google Colab

## Repository Structure

```text
age-aware-soc-soh-estimation/
│
├── age-aware-soc-soh-estimation.ipynb
├── README.md
└── docs/
    ├── code-walkthrough.md
    ├── battery-fundamentals.md
    ├── equivalent-circuit-model.md
    ├── gaussian-process-regression.md
    ├── info-optimizer.md
    ├── particle-filter.md
    ├── age-aware-fusion.md
    ├── results-and-validation.md
    └── interview-prep.md

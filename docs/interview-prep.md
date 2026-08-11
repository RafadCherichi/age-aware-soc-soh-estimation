# Interview / Recall Prep

## Explain this project in 60 seconds

"I built a battery state-estimation pipeline that stays accurate as a
lithium-ion cell ages — most SOC (state of charge) estimators quietly
break down over a battery's life because they assume a fixed capacity, but
a real cell's capacity shrinks and its internal resistance grows over
hundreds of cycles. I trained a Gaussian Process Regressor to predict a
cell's current capacity from features you can measure during a normal
charge cycle, fed that estimate into a 2nd-order equivalent circuit model
of the battery's electrical behavior, and used a particle filter — tuned
automatically by a metaheuristic optimizer called INFO — to fuse that
circuit model with real voltage/current measurements into a robust SOC
estimate. On NASA's public battery aging dataset, INFO-tuning the particle
filter cut SOC RMSE by about two-thirds versus a hand-tuned baseline, and
I showed that ignoring capacity fade introduces a real, quantifiable SOC
error — which is the whole point: SOC accuracy is only as good as your SOH
tracking."

## Explain this project in 5 minutes

Start from the problem: coulomb counting (integrating current over time)
is the simplest way to track SOC, but it divides by the battery's
capacity — and that capacity isn't constant, it fades with age. Use a
fixed nameplate capacity long enough and your SOC readout drifts away from
reality, silently, with no error message.

Walk through the pipeline in order:

1. **OCV–SOC curve** (empirically fit from actual charge/discharge data,
   not assumed): the notebook's baseline reference for "what voltage
   should this SOC produce."
2. **2nd-order equivalent circuit model (ECM)**: represents the battery as
   an ideal voltage source (OCV) plus one resistor and two RC pairs,
   capturing both a fast and a slow polarization (voltage-sag) effect.
   Its 5 parameters are fit by a global search (INFO) followed by local
   refinement (BFGS), against real measured voltage.
3. **GPR for capacity fade (SOH)**: rather than requiring a full reference
   discharge every time (slow, impractical), I engineered 14 features from
   normal charge/discharge behavior (CC/CV timing, voltage statistics,
   temperature, plus some novel shape statistics like kurtosis) and
   trained a Gaussian Process Regressor to predict capacity from them —
   with a calibrated confidence interval, not just a point estimate.
   Trained on two battery cells, tested on a third held-out one.
4. **Age-aware refitting**: the GPR's capacity estimate for a specific
   aged cycle gets fed back into the *same* ECM-fitting procedure from
   step 2, producing a second, independent "aged" circuit model — this is
   the literal mechanism that makes the pipeline age-aware, not just a
   label.
5. **Particle filter**: fuses the aged circuit model's predictions with
   real voltage measurements, probabilistically, to produce the final SOC
   estimate — more robust than trusting either coulomb counting or the
   circuit model alone, and able to handle the genuine nonlinearity in
   battery dynamics.
6. **INFO optimizer**: the same from-scratch metaheuristic search
   algorithm is reused in three different places — fitting the ECM
   (twice, fresh and aged) and tuning the particle filter's
   hyperparameters — rather than writing three separate optimizers.

Close with results and honesty about limitations: cut SOC RMSE from 0.145
to 0.050 (full pipeline vs. INFO-tuned PF), voltage RMSE from 0.352 V to
0.042 V, and demonstrated that skipping the age-aware capacity update
introduces a real ~9 percentage-point SOC bias. Also mention that this is
currently a research notebook, not a deployable system — no
`requirements.txt`, Colab/Drive-coupled, and I did an audit that caught
and fixed a numeric discrepancy between an early results table and what
the notebook actually reproduced.

## Likely interview questions, with prepared answers

**Why GPR over a simpler regression for capacity fade?**
A plain regression (linear, random forest, etc.) gives a point estimate
with no sense of its own reliability. GPR gives a prediction *and* a
calibrated uncertainty band, which widens automatically for inputs unlike
anything it was trained on. For a safety-adjacent estimate like battery
capacity, knowing when the model is extrapolating versus interpolating is
directly actionable — a downstream system can be conservative when
confidence is low. It's also a good fit for a modestly-sized, feature-
engineered dataset (hundreds of cycles, 14 features) where a GP's
inductive bias toward smooth functions is reasonable, rather than needing
the much larger datasets a neural approach would want.

**Why a 2nd-order ECM instead of 1st-order or higher?**
A 1st-order model (one RC pair) captures only one polarization timescale
and systematically misses the slower diffusion-driven voltage sag that
shows up a few seconds to tens of seconds after a current step — you'd see
that error show up as a poor fit specifically in the CC-phase transient
region. Going to 3rd-order or higher adds two more parameters per extra RC
pair for a much smaller accuracy gain relative to the added fitting
complexity (harder INFO search, more parameters to overfit noise), and
common practice in the battery-modeling literature treats 2nd-order as the
standard sweet spot for this kind of application. It's a real engineering
tradeoff, not an arbitrary choice.

**What does the Particle Filter give you that a Kalman Filter doesn't,
given the nonlinearity here?**
A standard (linear) Kalman filter assumes the state transition and
observation functions are linear and the noise is Gaussian. The
observation function here — OCV(SOC) minus two polarization voltages plus
an ohmic drop — is nonlinear because OCV(SOC) is a 5th-order polynomial,
not a straight line, and its slope changes a lot across the SOC range
(steep near empty/full, flat in the middle). An Extended Kalman Filter
(EKF) linearizes around the current estimate each step, which can work but
degrades when the true state is far from that linearization point or the
nonlinearity is sharp. A particle filter makes no linearity assumption at
all — it represents the belief distribution with a swarm of discrete
hypotheses and evaluates the *exact* nonlinear observation function for
each one, so it degrades gracefully rather than accumulating linearization
error. The cost is computational: it evaluates the full model N times per
step (300-500 times here) instead of once.

**What was INFO optimizing, concretely, in each of its two main uses?**
First use: fitting the ECM's 5 physical parameters
(`R0, R1, tau1, R2, tau2`) to minimize RMSE between simulated and measured
voltage over a cycle's constant-current phase — done once for a fresh
cycle, and again independently for an aged cycle. Second use: tuning the
particle filter's 4 hyperparameters (initial SOC mean/std, and two
process-noise standard deviations) to minimize SOC RMSE between the
filter's output and a coulomb-counted ground truth. Same search algorithm,
completely different objective function and parameter meaning each time —
that reuse is deliberate, not incidental.

**What would you do differently / what's the biggest weakness?**
Several concrete ones, not hand-wavy ones:
- *Reproducibility*: the notebook only runs inside Google Colab against a
  hardcoded Google Drive path, and there's no `requirements.txt` — anyone
  else (including a future me) can't just clone and run it.
- *A numeric discrepancy I found and had to fix*: an earlier version of
  the README claimed SOC RMSE improved from 0.0678 to 0.0113, but tracing
  that back to the actual saved cell output showed the "0.0113" was the
  optimizer's internal fitness score over just the CC phase, not the
  final full-cycle result — the real, defensible number is 0.145 → 0.050.
  I also caught a second issue in the same audit: a claimed "~12% SOC
  overestimation" finding had both the wrong magnitude (~9.3pp) and the
  wrong direction (it's actually an underestimate) once traced back to the
  underlying arithmetic. That's a good story for "how do you validate your
  own results," honestly told.
- *Duplicate, execution-order-fragile cells*: two pairs of cells
  (`extract_features_for_cycle` v1/v2, and the cycle-163/cycle-167 PF
  cells) silently overwrite shared global state depending on run order,
  with no explicit versioning or namespacing. In a production codebase
  this would be separate functions/modules, not overwritten globals.
- *Single-cycle validation*: the headline PF numbers come from one cycle
  of one battery. The per-cycle sweep (first-5 vs. last-5 charge cycles)
  is a step toward broader validation but reports much higher RMSE
  (~0.28-0.29) than the single-cycle result — worth investigating rather
  than picking the cycle that looks best.

## Numbers to have ready

| Metric | Value | Source |
|---|---:|---|
| SOC RMSE — baseline PF | 0.1454 | Cell 13 (fixed hyperparameters) |
| SOC RMSE — INFO-optimized PF | 0.0496 | Cell 12 ("Final PF results" line) |
| Voltage RMSE — baseline PF | 0.3521 V | Cell 13 |
| Voltage RMSE — INFO-optimized PF | 0.0418 V | Cell 12 |
| GPR SOH RMSE | 0.0482 Ah | Cell 9 |
| GPR SOH MAE | 0.0418 Ah | Cell 9 |
| GPR SOH R² | 0.909 | Cell 9 |
| GPR SOH MAPE | 2.56% | Cell 9 |
| GPR 95% CI coverage | 100% (of B0007 test points) | Cell 9 |
| SOC drift from ignoring aging — mean bias | ~9.3 percentage points (underestimate) | Cell 14 |
| SOC drift from ignoring aging — RMSE | ~9.9 percentage points | Cell 14 |
| Fresh-cell ECM fit RMSE | 0.0237 V | Cell 4 |
| Aged cell used for validation | B0005, cycle 163 | Cells 10-14 |
| Fresh-cell R0 vs. aged-cell R0 | ≈0.173 Ω → hit upper search bound (0.5 Ω) | Cells 4 & 10 — internal resistance growth with age |

*(All figures verified against the notebook's own saved cell outputs, not
re-derived from a fresh run — see `docs/results-and-validation.md` for the
full correction history and why two of these numbers differ from an
earlier draft of the README.)*

## PM-angle talking points

**Why age-aware SOC matters for a real product.** A BMS that reports SOC
against a fixed nameplate capacity gets progressively wrong as a pack
ages — not randomly wrong, systematically wrong, in a direction and
magnitude this project explicitly measured (~9 percentage points on one
cycle of a moderately aged cell, and that gap only grows with more cycles).
For a consumer device that's the gap between "battery says 20%, dies at
8%" — a trust-destroying failure mode. For an EV or grid storage system,
it's a safety-margin and warranty-liability problem: charge/discharge
limits calculated against a stale capacity assumption can push an aged
pack outside safe operating bounds it was never actually rated for at that
age.

**What shipping this would require beyond the notebook.** This is a
research prototype validated on two batteries at one fixed 24°C ambient
temperature, using an offline, notebook-timescale optimizer (single INFO
runs took 20-90 minutes here). Getting from here to a real BMS feature
means: (1) an on-device or edge-computable version of the estimator —
INFO's compute-hungry batch search is a calibration-time tool, not
something that runs on a battery-powered microcontroller in real time;
(2) validation across temperature, C-rate, and manufacturing-lot variance,
not just one dataset's aging pattern; (3) a decision for how often the
SOH/ECM re-identification actually needs to re-run in the field (weekly?
per-charge-cycle? triggered by drift detection?) and what compute budget
that consumes on real hardware; (4) safety review, since a wrong SOC
estimate on a live product has real consequences, not just an RMSE number
in a notebook. The honest framing for an interview: this project
demonstrates the *estimation approach* works and quantifies its benefit —
it's the research phase of a BMS feature, not the feature itself.

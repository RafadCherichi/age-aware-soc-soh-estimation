# The Particle Filter: Tracking SOC as a Crowd of Guesses

## Part 1 — Plain-language concept

Coulomb counting (adding up current over time) drifts, because every
measurement has a little bit of noise and error accumulates the longer you
integrate. Voltage measurements, via the OCV curve, give you an independent
way to check "where is SOC probably at, given what voltage I'm seeing
right now?" — but voltage alone is noisy and, in the flat middle of the OCV
curve, barely changes with SOC at all. A **particle filter (PF)** is a way
to combine both sources of evidence — the physics-based prediction (coulomb
counting via the circuit model) and the noisy sensor check (voltage) — into
one estimate that's more reliable than either alone, while also handling
the fact that battery dynamics are nonlinear (a simpler filter like a
Kalman filter assumes linear, Gaussian behavior; a PF doesn't need to).

The analogy: instead of tracking one single "best guess" of SOC, imagine
maintaining a crowd of hundreds of hypothetical guesses ("particles") all
at once, each starting at a slightly different plausible SOC. Every
timestep:
1. **Everyone moves** according to the same physics (the coulomb-counting
   update, plus a little random jitter to represent uncertainty in the
   model) — this is the *prediction* step.
2. **Everyone gets graded**: for each particle's hypothesized SOC, predict
   what voltage *should* be measured (via the circuit model), then compare
   to the voltage actually measured. Particles whose prediction was close
   to reality get a high "weight" (more credible); particles whose
   prediction was way off get a low weight — this is the *update* step.
3. **The crowd's answer** at any moment is the weighted average of all the
   particles' positions — not just one particle's guess, but a
   weight-of-evidence blend across the whole crowd.
4. **Resampling**: after enough rounds, most of the crowd's weight ends up
   concentrated on just a few particles (everyone else has been
   effectively "voted out"). When that happens, the filter throws away the
   low-weight particles and duplicates the high-weight ones (with fresh
   jitter), so the crowd keeps its numbers concentrated where the evidence
   actually is, instead of wasting effort tracking discredited guesses.

## Part 2 — How this notebook implements it

The core routine is `run_particle_filter()` (the INFO-tuned version, in the
cell titled "Block 10: Particle Filter + INFO optimization") and its
simpler sibling `run_particle_filter_fixed()` in the very next
(untitled) "Baseline Particle Filter" cell — same idea, fixed hyperparameters
instead of INFO-tuned ones, used as the comparison point.

**State**: each particle carries `[soc, u1, u2]` — SOC plus the two RC
polarization voltages from the 2nd-order ECM (see
`equivalent-circuit-model.md`). `particles` is an `(N, 3)` array; `N` is
the particle count (300 during INFO tuning, 500 for the final evaluation
run).

**Prediction step** — same physics as the ECM, applied per-particle with
added process noise:
```python
particles[:, 0] += (I_k * dt) / Qn + soc_noise           # coulomb counting + noise
particles[:, 1] = particles[:, 1]*exp1 + R1*one_minus_exp1*I_k + u_noise[:, 0]
particles[:, 2] = particles[:, 2]*exp2 + R2*one_minus_exp2*I_k + u_noise[:, 1]
```
`proc_soc_std` and `proc_u_std` control how much random jitter is injected
— these are two of the four hyperparameters INFO tunes (see
`info-optimizer.md`).

**Update step** — each particle's hypothesized voltage is computed via the
same OCV-based observation equation as the ECM, then weighted by a Gaussian
likelihood against the actual measured voltage:
```python
v_particles = ocv_vals - particles[:, 1] - particles[:, 2] + I_k * R0
resid = V_vec[k] - v_particles
ll = -0.5 * (resid / meas_noise_std) ** 2       # log-likelihood, for numerical stability
w = np.exp(ll - np.max(ll))                      # shift-then-exponentiate avoids underflow
weights = weights * w
weights /= np.sum(weights)
```

**Resampling** uses effective sample size (ESS) as the trigger — a standard
diagnostic for "how concentrated has the crowd's weight become":
```python
ess[k] = 1.0 / np.sum(weights**2)
if ess[k] < resample_thresh * N:      # resample_thresh = 0.5 by default
    positions = (rng.random() + np.arange(N)) / N     # systematic resampling
    ...
```
Systematic resampling (rather than naive random resampling) is used
because it has lower variance — it spreads the redraws evenly rather than
letting them cluster by chance.

**Why the PF beats naive coulomb counting alone**: coulomb counting has no
mechanism to correct itself — an initial SOC error or accumulated drift
just persists. The PF's voltage-based weighting step continuously pulls the
particle cloud back toward whatever SOC value is consistent with the
*measured* voltage, using the fitted OCV curve as the reference — so
errors don't compound unchecked the way they do in an open-loop coulomb
count.

## Part 3 — Takeaway + PM angle

The particle filter is what turns this project from "a battery model" into
"a state estimator that self-corrects using sensor feedback" — the
difference between predicting what *should* happen and continuously
checking that prediction against what a cheap, always-available sensor
(voltage) is actually reporting. For a real BMS this is the difference
between a range/charge estimate that silently drifts over a long drive or
long idle period, and one that keeps re-anchoring itself against reality
every sample.

The product-relevant cost is compute: unlike a single-point Kalman-style
estimate, a PF runs the full observation model N times per timestep (300-500
times in this notebook). On an embedded BMS controller with tight power and
silicon budgets, "how many particles, at what sample rate" is a real
tradeoff between estimation robustness and battery-life-of-the-controller-
itself — worth surfacing explicitly in any spec that proposes moving this
kind of estimator from a research notebook onto production hardware.

# The 2nd-Order Equivalent Circuit Model (ECM)

## Part 1 — Plain-language concept

A battery is really a chemistry experiment, but for engineering purposes
it's much easier to pretend it's a simple electrical circuit — a handful of
resistors and capacitors wired together that, if you pick their values
right, produce the same voltage behavior as the real cell. This is an
**Equivalent Circuit Model (ECM)**.

The analogy: imagine pushing water through a pipe (current), and you want
to predict the pressure drop (voltage) you'd measure. A single resistor
would capture the *instant* pressure drop from pipe friction. But real
batteries don't respond instantly — when you suddenly demand a burst of
current, the voltage sags gradually over the next several seconds before
settling, like a spring absorbing a shock and slowly releasing it. That
gradual sag-and-recover behavior is called **polarization**, and it doesn't
come from just one physical process — there are (at least) two different
timescales of it happening inside the cell (charge-transfer effects settle
faster; diffusion effects settle slower). Modeling it with **two** separate
resistor-capacitor (RC) "shock absorbers" in series — a **2nd-order**
model — captures both timescales. A "1st-order" model (one RC pair) misses
the slower one; higher orders add complexity for diminishing accuracy gains.

So the circuit is: an ideal voltage source (the OCV, which depends on SOC)
in series with one plain resistor (instantaneous ohmic drop) and two RC
pairs (the two polarization timescales).

## Part 2 — How this notebook implements it

The model has 5 unknown parameters: `R0` (ohmic resistance), `R1, C1` (fast
RC pair), `R2, C2` (slow RC pair) — reparameterized in the code as time
constants `tau1 = R1*C1`, `tau2 = R2*C2` since those are what actually
appear in the discrete-time update.

**Discrete-time simulation** (Block 4, `simulate_2nd_order_model()`, and
its near-identical twin in the AGED-refit cell, `simulate_aged()`): at each
timestep, the two polarization voltages `U1`, `U2` decay exponentially
toward a new steady value set by the current `i_sim[k]`:
```python
exp1, exp2 = np.exp(-dt / tau1), np.exp(-dt / tau2)
U1 = U1 * exp1 - R1 * (1 - exp1) * i_sim[k]
U2 = U2 * exp2 - R2 * (1 - exp2) * i_sim[k]
v_sim[k] = ocv_sim[k] - U1 - U2 + i_sim[k] * R0
```
This is the standard zero-order-hold discretization of an RC circuit's
differential equation — `exp(-dt/tau)` is exactly how much of the old
polarization "remembers" itself after one timestep `dt`.

**Fitting the parameters** (Block 4): the notebook doesn't guess `R0, R1,
tau1, R2, tau2` — it *fits* them by minimizing RMSE between simulated and
measured voltage over the constant-current (CC) portion of a charge cycle:
```python
def objective_function(params):
    v_sim = simulate_2nd_order_model(time_data, *params)
    return np.sqrt(np.mean((v_sim - voltage_data) ** 2))
```
This objective is handed to the INFO optimizer (see `info-optimizer.md`)
for a global search over `[R0, R1, tau1, R2, tau2]`, then polished with a
local BFGS refinement (`scipy.optimize.minimize`). The notebook's saved run
converged to RMSE ≈ 0.0237 V for the fresh-cell fit.

**Re-fitting for an aged cell** (the "Block 8" cell that does AGED
parameter identification — distinct from the earlier "Block 8" GPR
evaluation cell; the notebook reuses that label twice): once the GPR model
(see `gaussian-process-regression.md`) estimates the *aged* capacity for a
later cycle (cycle 163 of B0005, `aged_q ≈ 1.7624 Ah`), the same
INFO+BFGS fitting procedure is re-run on that cycle's CC-phase data,
producing a *second* set of `{R0, R1, C1, R2, C2}` — the "aged ECM." In the
saved run, `R0` for the aged cell hit its upper search bound (0.5 Ω) versus
≈0.173 Ω for the fresh cell — consistent with the well-known physical fact
that internal resistance grows as a cell ages.

## Part 3 — Takeaway + PM angle

The ECM is the notebook's physics backbone — everything downstream (the
particle filter's state-transition and observation model) is literally this
circuit's equations, just wrapped in a probabilistic estimator. Two product
implications:

1. **A single "battery model" isn't enough for a fleet.** This notebook
   explicitly fits two different parameter sets — fresh and aged — from the
   same cell at different points in its life. A BMS that ships with one
   fixed set of `R0/R1/R2` calibrated at the factory will silently degrade
   in accuracy as the pack ages, exactly the same failure mode as ignoring
   SOH in coulomb counting.
2. **Model order is a cost/accuracy tradeoff a PM should be able to name.**
   2nd-order (5 parameters) is already a deliberate choice — it's more
   compute per timestep than 1st-order, in exchange for capturing the
   slower diffusion-driven sag that a 1st-order model would misattribute as
   noise. Knowing *why* the model has the order it has is what lets a PM
   push back intelligently when an engineer proposes "let's just simplify
   the battery model" to hit a latency budget.

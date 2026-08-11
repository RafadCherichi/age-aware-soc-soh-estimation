# Battery Fundamentals: SOC, SOH, and OCV

## Part 1 — Plain-language concept

Think of a lithium-ion battery like a water tank with a gauge you can't see
directly.

- **SOC (State of Charge)** is "how full is the tank right now?" — expressed
  as a percentage (or a fraction, 0.0 to 1.0) of the battery's *current*
  capacity. It changes every second you charge or discharge.
- **SOH (State of Health)** is "how big is the tank, compared to when it was
  new?" A brand-new battery might hold 2.0 Ah (amp-hours) of charge. After
  hundreds of charge/discharge cycles, chemical wear shrinks that to maybe
  1.76 Ah. SOH captures that shrinkage — it changes slowly, over weeks or
  months, not seconds.
- **OCV (Open-Circuit Voltage)** is the voltage the battery settles to when
  you disconnect the load and let it rest. It turns out OCV has a fairly
  predictable relationship to SOC — a mostly-full battery rests at a higher
  voltage than a mostly-empty one. This OCV–SOC curve is the closest thing
  batteries have to a "fuel gauge dial you can read."

**Why aging breaks the naive approach:** The simplest way to track SOC is
*coulomb counting* — add up every bit of current flowing in and out over
time, divide by the tank size, and you know how full it is:

```
SOC(t) = SOC(0) + (∫ I dt) / Q_capacity
```

The catch: `Q_capacity` isn't a fixed number. If you keep using the
battery's original nameplate capacity (say 2.0 Ah) after the tank has
physically shrunk to 1.76 Ah, every SOC calculation is dividing by the wrong
number — and the error compounds over the entire charge/discharge cycle,
not just at the edges. The OCV curve itself also drifts slightly with age
(internal resistance grows, polarization behavior changes), so even
voltage-based corrections start to lie if they don't account for aging.

This is the entire premise of the project: **you can't estimate SOC
accurately without also tracking SOH**, because SOH is the denominator SOC
depends on.

## Part 2 — How this notebook implements it

- **SOC** is computed by coulomb counting throughout the notebook, e.g. in
  `compute_soc()` (cell 2 / "Block 2") and repeated inline in later blocks:
  ```python
  dAh = (I[i] + I[i-1]) / 2.0 * dt / 3600.0
  soc[i] = soc[i-1] + dAh / Q_rated
  ```
  Note that `Q_rated` is a parameter, not a constant — this is the hook the
  rest of the pipeline uses to make SOC "age-aware."

- **OCV–SOC curve**: Block 2 builds this empirically rather than assuming a
  textbook shape. It coulomb-counts a charge cycle and a discharge cycle
  (cycles 5 & 6 of battery B0005), aligns them on a common SOC grid via
  `np.interp`, averages the charge/discharge voltage at each SOC point (to
  cancel out hysteresis), and fits a 5th-order polynomial:
  ```python
  ocv_coeffs = np.polyfit(soc_common, v_ocv_avg, 5)
  ocv_poly_func = np.poly1d(ocv_coeffs)
  ```
  `ocv_poly_func` (later aliased `ocv_func`) is then reused everywhere
  downstream — the equivalent circuit model, the particle filter, all of it
  — as the notebook's "OCV(SOC) lookup."

- **SOH** is operationalized specifically as **capacity fade**, tracked as
  `Q_rated` (later `Q_aged`, `Q_rated_Ah`, `Q_aged_used` depending on the
  cell). The ground-truth SOH signal used to train the SOH model (Block 5/6)
  is computed by coulomb-counting a full discharge cycle:
  ```python
  q_ah -= dAh   # accumulated over the whole discharge
  features['capacity'] = float(abs(q_ah))
  ```
  This measured capacity — not a datasheet number — becomes the target the
  Gaussian Process Regressor (see `gaussian-process-regression.md`) learns
  to predict from early-cycle features, so SOH can be estimated *without*
  waiting for a full discharge every time.

## Part 3 — Takeaway + PM angle

For a real battery management system (BMS) in a product — an EV, a phone, a
grid storage unit — this distinction is not academic. A BMS that only does
naive coulomb counting with a fixed nameplate capacity will drift further
from the truth every month the battery ages, silently. That shows up to a
user as: a "20% remaining" reading that dies at 8%, or a range estimate that
is confidently wrong. It shows up to the business as warranty claims, safety
margins that were designed against a state that no longer holds, and
customer trust erosion around "battery health" claims.

The reframe this project is built around — **SOC estimation is only as good
as your SOH tracking** — is the same reframe a PM needs to make when scoping
a BMS feature: "improve SOC accuracy" is an underspecified ask unless it
also asks "estimated against what capacity, and how is that capacity kept
current as the pack ages?"

# Results and Validation

## Part 1 — Plain-language concept

A model's output is only as trustworthy as the process used to check it.
This card exists specifically because that check matters: an earlier
version of this project's README reported headline numbers that, on
closer inspection against the notebook's own saved cell outputs, weren't
reproducible as stated. This card documents the *corrected* numbers, what
they actually measure, and — just as important — what they don't yet
prove.

The general concept worth internalizing: "RMSE went down" is not by itself
a validated result. You have to know *which* RMSE (an optimizer's internal
fitness score during search, or the actual final error on the full
sequence?), *over what data* (one cycle? a representative sample? the
whole fleet?), and *compared to what baseline* (a naive fixed-hyperparameter
version of the same method, or something else entirely?). Getting any of
those three wrong can make a result look far stronger than it is.

## Part 2 — The corrected numbers, and what they're measuring

**SOC and voltage RMSE** (Particle Filter, with vs. without INFO
hyperparameter tuning) — from the notebook's saved run on battery B0005,
cycle 163 (Cells 10 through 14 form one consistent pipeline on this specific
cycle — see `docs/code-walkthrough.md` for cell-by-cell detail):

| Metric | Baseline PF (fixed hyperparameters) | INFO-Optimized PF |
|---|---:|---:|
| SOC RMSE | 0.1454 | 0.0496 |
| Voltage RMSE (V) | 0.3521 | 0.0418 |

These are the **"Final PF results"** line each PF cell prints after running
the filter over the *entire* simulated cycle — not the INFO optimizer's own
internal fitness value (0.011929 in the saved run), which only scores the
constant-current (CC) phase and was being used as an intermediate search
objective, not a final validation metric. Conflating the two overstated the
original claim (0.0678 → 0.0113) by counting the wrong number.

Even corrected, this is a real result: SOC RMSE dropped ~66% and voltage
RMSE dropped ~88% by letting INFO search over the particle filter's
initialization (`init_mean`, `init_std`) and process-noise
(`proc_soc_std`, `proc_u_std`) hyperparameters, versus the hand-picked
baseline values (`init_mean=0.2, init_std=0.05, proc_soc_std=0.001,
proc_u_std=0.0005`).

**GPR SOH prediction** (Cell 9, "Block 8" GPR evaluation cell, B0007 held out): RMSE =
0.0482 Ah, MAE = 0.0418 Ah, R² = 0.909, MAPE = 2.56%. This number was
already consistent between the README and the saved output and did not
need correction.

**The capacity-aware SOC drift finding** (Cell 14) — also corrected. The
original claim was "~12% SOC overestimation by end of the CC phase." The
cell's actual printed output is:
```
RMSE (SOC difference) = 0.09900
Mean SOC bias (SOH vs no SOH) = 0.09263
```
Two corrections were needed: the magnitude (≈9.3-9.9 percentage points,
not 12) and the **direction**. `mean_shift = soc_gt_soh - soc_gt_nominal`
is *positive*, meaning the SOH-aware estimate (using the smaller, aged
capacity, ≈1.76 Ah) is *higher* than the nominal-capacity estimate (2.0 Ah)
for the same accumulated charge on this charge cycle. Dividing the same
amount of coulombs by a smaller capacity necessarily gives a larger SOC —
so ignoring capacity fade here means the model *underestimates* SOC, the
opposite of the original "overestimation" framing. The corrected claim: a
mean bias of ~9.3 percentage points, direction confirmed by the sign of
`mean_shift` and consistent with the underlying arithmetic, not just the
printed number.

## Part 3 — Takeaway + PM angle

Two lessons worth carrying forward, one about the battery science and one
about how results get validated:

**On the science**: the corrected numbers still support the project's core
claim — INFO-tuned PF materially beats a fixed-hyperparameter baseline, and
ignoring capacity fade produces meaningfully wrong SOC estimates (~9
percentage points on this cycle, which for a consumer-facing SOC readout is
easily the difference between "10% remaining" and "19% remaining"). The
result didn't need to be inflated to be worth reporting — the honest number
is still a strong one, and it's now one that survives someone else opening
the notebook and checking.

**On validation, for a PM specifically**: this correction only happened
because the check was "trace the claimed number back to the exact line of
saved output it came from, and re-derive the sign/direction from the
underlying formula rather than trusting the plot's visual impression."
That's the same discipline a PM should expect from any "our model improved
X by Y%" claim that lands in a roadmap doc or a stakeholder update — ask
which specific number, from which specific evaluation, under which
specific comparison, before it gets repeated as a headline. It's cheap to
check at the source and expensive to walk back after it's been quoted
externally.

*(Reproducibility note: results above come from the notebook's own saved
execution state, not a fresh re-run — this environment has neither the
Google Colab runtime nor the NASA PCoE `.mat` dataset files the notebook
expects, so live re-execution wasn't possible. See the project README for
the corrected values as published.)*

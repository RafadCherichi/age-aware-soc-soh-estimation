# Gaussian Process Regression (GPR): A Curve Fit That Knows Its Own Confidence

## Part 1 — Plain-language concept

Suppose you're trying to predict a battery's remaining capacity from a
handful of measurements you can take *during* a normal charge cycle —
things like "how long did the constant-voltage phase last" or "how hot did
it get" — without needing to fully discharge the battery to measure
capacity directly (which is slow and impractical to do every cycle).

A normal regression model (like linear regression) gives you a single
number back: "I predict 1.83 Ah." It has no built-in way to say "...and I'm
pretty sure about this one" versus "...but I'm basically guessing" for a
different input.

**Gaussian Process Regression (GPR)** gives you both: a prediction *and* a
calibrated uncertainty band around it. The intuition — imagine you've seen
capacity measurements at cycle 50, cycle 100, and cycle 200. If someone
asks you to predict cycle 150 (right between two points you've seen), you
can be fairly confident. If they ask about cycle 500 (way past anything
you've observed), you should be much less confident — the GPR knows this
automatically, because it predicts *further from your training data* by
widening its uncertainty. It does this by treating "the true underlying
function" as a probability distribution over infinitely many possible
smooth curves, all consistent with the data seen so far, and using a
mathematical object called a **kernel** to define what "smooth" and
"similar" mean between any two points.

## Part 2 — How this notebook implements it

GPR is used for exactly one job: predicting `Q_rated` (rated capacity, the
SOH signal) from cycle features, in Block 6 ("GPR SOH Training") and
consumed in Block 7 ("GPR-Only SOH Prediction").

**Features (14 total, `gpr_feature_names` in Block 6/7)** are extracted per
charge+discharge cycle pair by `extract_features_for_cycle()` — things like
`time_cc_charge`, `time_cv_charge`, `mean_T_discharge`, `min_V_discharge`,
plus three "novel" statistical features the notebook adds on top of the
basic ones: `V_discharge_CV` (coefficient of variation of discharge
voltage), `V_discharge_Kurtosis` (`scipy.stats.kurtosis`), and
`V_charge_CV`. These are all things you can compute *without* a full
reference discharge — they're proxies the GPR learns to map onto the true
capacity.

**Target smoothing**: the raw ground-truth capacity signal (computed by
coulomb-counting each discharge, as in `battery-fundamentals.md`) is noisy
cycle-to-cycle. Block 6 applies a Savitzky-Golay filter *per battery*
before training, so the GPR learns the underlying fade trend rather than
chasing measurement noise:
```python
y_batt_smooth = savgol_filter(y_batt_noisy, window_length=11, polyorder=2)
```
Critically, evaluation is still done against the *original noisy* ground
truth (`y_q_test_gt`), not the smoothed target — so the reported metrics
reflect real-world prediction error, not an inflated number from testing
against a smoothed version of itself.

**Model and kernel**:
```python
kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) \
         + WhiteKernel(noise_level=0.01, noise_level_bounds=(1e-5, 1e1))
gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=9,
                                random_state=42, alpha=1e-3, normalize_y=True)
```
The RBF (radial basis function) term is the "smoothness" kernel — it says
nearby feature vectors should produce similar capacity predictions. The
`WhiteKernel` term explicitly models remaining measurement noise so the RBF
term doesn't have to. `n_restarts_optimizer=9` re-runs the kernel
hyperparameter search from 9 random starting points to avoid a bad local
optimum — this itself is a (much simpler, gradient-based) analog to what
the INFO optimizer does for the ECM and PF elsewhere in the pipeline.

**Train/test split** is done *by battery*, not by cycle: train on B0005 +
B0006, test on B0007 (all three at 24°C). This avoids the common mistake of
leaking information across the split by having adjacent cycles of the same
battery in both train and test.

**Saved results** (Cell 9, "Evaluation Metrics for GPR SOH Estimation"):
RMSE = 0.0482 Ah, MAE = 0.0418 Ah, R² = 0.909, MAPE = 2.56%, with 100% of
test points falling inside the GPR's own predicted 95% confidence interval
— i.e., on this test set, the model's uncertainty estimates were not
overconfident.

## Part 3 — Takeaway + PM angle

The uncertainty band is the product-relevant part, not a nice-to-have. A
BMS or fleet-analytics dashboard that reports "capacity: 1.83 Ah" invites a
false sense of precision. One that reports "capacity: 1.83 Ah ± 0.05 Ah,
widening as the pack moves outside historically observed conditions" gives
downstream systems (range estimators, warranty triggers, fast-charge
throttling logic) something they can actually act on differently in
high-confidence versus low-confidence regimes — e.g., be conservative with
charge-rate limits when the SOH estimate is uncertain, rather than trusting
a point estimate blindly.

The 100% CI coverage result is also a useful PM-facing sanity check to know
how to interpret: it's *good* (the model isn't overconfident on this test
battery), but with only 167 test points from a single held-out cell, it's
not strong evidence the uncertainty calibration holds up across a full
fleet's worth of usage patterns and temperatures — a caveat worth carrying
into any claim built on this result (see `results-and-validation.md`).

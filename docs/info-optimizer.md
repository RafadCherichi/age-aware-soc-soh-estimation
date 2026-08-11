# The INFO Optimizer: Search by Committee

## Part 1 — Plain-language concept

Several places in this project need to answer the same kind of question:
"what values of these 4-5 unknown numbers make my model match reality as
closely as possible?" — e.g., what resistor/capacitor values make the
circuit model match measured voltage, or what particle-filter noise
settings make the SOC estimate match ground truth. When you can't solve for
the answer with algebra (the relationship is too nonlinear, or the search
space too large and bumpy with many false "good enough" spots), you search
for it instead.

**INFO** (Information-Fusion Optimization, referenced in the README as
"Information Fusion Optimization") is a *metaheuristic* — a general-purpose
search strategy that doesn't need to know anything about the specific
problem, only "given a candidate answer, how good is it?" (that's the
**objective function**).

The analogy: imagine a committee of people scattered across a hilly
landscape (the "hills" being how good or bad each combination of parameter
values is — think of height as error, so you want the *lowest* point). Each
round:
- Everyone compares notes and identifies the **best**, **second-best**
  (better), and **worst** person's position.
- Most people nudge their own position partway toward a weighted blend of
  those three landmark positions — like the committee "fusing information"
  from whoever's doing well.
- Some people instead take a bigger, semi-random leap guided by the group's
  average position, to avoid the whole committee getting stuck exploring
  only one neighborhood (a local dip that isn't the true lowest point).
- If someone's new position isn't actually better than where they started,
  they stay put — no backward steps allowed.

Repeat this for many rounds, and the committee's best-known position
converges toward a low point in the landscape — hopefully the lowest one,
though (like any such search) it isn't provably guaranteed to be the
global optimum.

## Part 2 — How this notebook implements it

`INFO()` is defined once, in Block 3, as a general-purpose function:
```python
def INFO(pop_size, max_iter, lower_bounds, upper_bounds, dim, obj_func,
         seed=42, early_stop_rounds=50, verbose=True):
```
`pop_size` is the "committee size" (a population of candidate parameter
vectors), `dim` is how many unknown numbers are being searched for, and
`obj_func` is whatever error function the caller wants minimized. Each
iteration:
1. Ranks the population by fitness (`np.argsort(fitness)`) and picks out
   `vec_best`, `vec_better`, `vec_worst`.
2. Computes an **inverse-fitness-weighted mean** (`Mean_vec`) — this is the
   "information fusion": positions with lower error get more influence.
3. Applies a decaying step-size `alpha = 2 * exp(-4*(t/max_iter)**2)` so the
   search takes big exploratory steps early and shrinks toward fine-tuning
   as iterations progress.
4. For each individual: with 50% probability, moves toward the weighted
   blend of best/better/worst plus a difference-vector perturbation
   (`z1`, `z2`); otherwise jumps toward `Mean_vec` with a random scale.
   A second 50%-probability branch (`u[i]`) adds a further "vector
   fusion" step blending the best solution with a random population member.
5. Only accepts the new position if it actually improves that individual's
   fitness (greedy selection) — this is why the population never gets
   worse overall, only better or unchanged.
6. Tracks `no_improve` rounds and stops early (`early_stop_rounds`) if the
   best fitness hasn't improved in a while — visible in the saved outputs
   as lines like `Early stop at iter 90`.

**Where it's reused** (the same function, different `obj_func` each time —
this is the point of writing it once in Block 3):

| Caller | What it's searching for | Search dimensions |
|---|---|---|
| Cell 4, Block 4 (ECM fit) | `[R0, R1, tau1, R2, tau2]` minimizing voltage RMSE | 5 |
| Cell 10, Block 8 (AGED ECM refit) | Same 5 params, refit on an aged cycle | 5 |
| Cell 11, Block 9 (initial SOC search) | `[soc0]` minimizing CC-phase voltage RMSE | 1 |
| Cell 12, Block 10 (PF hyperparameters) | `[init_mean, init_std, proc_soc_std, proc_u_std]` minimizing SOC RMSE against coulomb-counted ground truth | 4 |
| Cell 15, per-cycle sweep | Same PF hyperparameters plus `meas_noise_std`, tuned separately for early-life vs. aged cycle groups | 5 |

(Cells 16/17 repeat the Cell 11/12 searches on a different cycle — see
`docs/code-walkthrough.md`.)

In Block 4 (Cell 4), INFO's global search is followed by a local `scipy.optimize`
`BFGS` polish — a common pattern: use the metaheuristic to avoid getting
stuck near a bad local minimum, then use a fast gradient-based method to
sharpen the answer once you're in the right neighborhood.

## Part 3 — Takeaway + PM angle

INFO is the connective tissue that makes "tune this model to this specific
battery/cycle" a repeatable, automatic procedure rather than a
manually-hand-tuned constant. That has direct product implications: a BMS
that ships with hand-tuned ECM/filter parameters baked in at manufacturing
time is implicitly assuming every unit and every point in its life behaves
like the bench sample it was tuned against. A BMS built around an
automatic re-identification step (like this notebook's aged-ECM refit) can
in principle re-tune itself against real fleet data as packs age or as
manufacturing variance shows up across units.

The tradeoff a PM needs to be able to name: metaheuristic search isn't
free. The notebook's own saved run times make this concrete — Cell 12's
(Block 10) PF hyperparameter search took ~25 minutes for one cycle, and
Cell 15's per-cycle sweep took closer to an hour for two groups of five
cycles. That
is very clearly an **offline calibration** step (done once per battery
model, or periodically in the lab / cloud), not something that could run
on-device in real time. Confusing "we can tune this automatically" with
"this can adapt in real time on the BMS chip" is a scoping mistake worth
catching early.

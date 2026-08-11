# Age-Aware Fusion: How the Pieces Chain Together

## Part 1 — Plain-language concept

Each piece covered so far — the OCV curve, the equivalent circuit model
(ECM), the GPR capacity predictor, the INFO optimizer, the particle filter
— solves one problem in isolation. None of them, alone, is "age-aware."
What makes this project age-aware is the specific **order** they're wired
together in, so that information about aging flows from where it's
measured to where it's needed:

```
GPR (learns capacity fade from cycle features)
   → estimated aged capacity Q_aged
      → re-identify ECM parameters using Q_aged (the circuit itself also
        ages — resistance grows, polarization behavior shifts)
         → re-tune the particle filter using the aged ECM
            → SOC estimate that reflects the battery's actual current state,
              not its as-new state
```

The analogy: think of a mechanic who, instead of servicing your car using
the factory spec sheet from when it was new, first measures how your
specific car has actually worn, then re-tunes the engine model to *that*
wear pattern, and only then diagnoses what's wrong with it right now. Doing
diagnostics against the original factory numbers on a car with 80,000 miles
on it would systematically mislead you — which is exactly the failure mode
this pipeline is built to avoid for a battery.

## Part 2 — How this notebook chains it

This is implemented as a literal cell-execution dependency chain — later
blocks read global variables set by earlier ones:

1. **Block 1**: load raw cycle data for B0005 (and B0006/B0007/B0018 for
   training data diversity).
2. **Block 2**: fit `ocv_poly_func`, the OCV(SOC) curve, from a fresh
   charge/discharge pair.
3. **Block 4**: INFO+BFGS fit the *fresh-cell* ECM parameters
   (`ecm_params`), used only as an initialization/reference point.
4. **Blocks 5-7**: extract per-cycle features, train the GPR on
   B0005+B0006 (smoothed capacity target), evaluate on B0007, then run the
   trained GPR forward through every cycle of B0005/B0006/B0007 to produce
   a per-cycle capacity trajectory (`results[b_id]['q_est']`) — this is the
   SOH curve.
5. **The AGED-refit cell (Cell 10 in the notebook's position-numbered
   sequence, labeled "Block 8"; distinct from the
   earlier "Block 8" cell that computes GPR evaluation metrics — the
   notebook reuses that label for two different cells)**: picks a specific
   later cycle (`AGED_CYCLE_INDEX = 163` for B0005), pulls the GPR's
   capacity estimate for that cycle (`aged_q ≈ 1.7624 Ah`, versus ≈2.0 Ah
   fresh), and **re-runs the exact same INFO+BFGS ECM fitting procedure
   from Block 4** — but now on the aged cycle's CC-phase data, using
   `aged_q` as the capacity in the SOC calculation that feeds the fit. The
   output, `model_params_aged`, is a *second, independent* ECM parameter
   set specific to this aged state of the battery.
6. **Block 9 / Block 10 (Cells 11 and 12)** (initial-SOC search, then the particle filter):
   both explicitly require `model_params_aged` — not the fresh `ecm_params`
   — as a precondition (`if 'model_params_aged' not in globals(): raise
   RuntimeError(...)`). Every downstream computation — the OCV lookups, the
   `R0/R1/R2` used in the state-transition and observation models, the
   capacity `Qn` used in coulomb counting — uses the *aged* values.
7. **Cell 14** (SOC comparison) makes the payoff of this chain directly
   visible by re-running coulomb counting on the same cycle with `Q_aged`
   versus a fixed nominal `Q_nominal = 2.0` — quantifying exactly how much
   the SOC estimate would have been wrong if the pipeline had stopped at
   step 3 and never adapted (see `results-and-validation.md` for the
   corrected numbers).

The important design point: **the SOH signal (from GPR) is not just
reported as a separate metric — it is fed as an input parameter into the
next model in the chain (the ECM refit), whose output is in turn fed as an
input into the model after that (the PF).** Aging information propagates
forward through the whole pipeline instead of living in a silo.

## Part 3 — Takeaway + PM angle

This chained structure is the actual "hybrid" in the project's name — not
just "we used several ML/estimation techniques," but "we made the output
of each technique become the calibration input for the next one, keyed off
of a common trajectory of battery aging." That's a meaningfully different
(and harder) system-design claim than running four algorithms independently
and reporting four separate numbers.

For a PM, this is the shape of the question to ask about *any* proposed
"age-aware" or "adaptive" feature: is the adaptation signal actually wired
into the components that need it, end-to-end, or does it stop at a
dashboard someone has to read and manually act on? A capacity-fade model
that outputs a number nobody downstream consumes isn't age-aware — it's
just another chart. This notebook's specific contribution is choosing to
make that wiring explicit and automatic (via the INFO-optimizer's ability
to cheaply re-fit downstream models whenever the upstream SOH estimate
changes), which is the difference between a monitoring feature and a
self-correcting system.

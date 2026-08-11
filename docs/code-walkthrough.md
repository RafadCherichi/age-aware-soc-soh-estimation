# Code Walkthrough: Cell-by-Cell

This is a companion to the concept cards (`docs/battery-fundamentals.md`
through `docs/results-and-validation.md`), which explain the *why*. This
doc explains the *what* and *in what order* — plain-language, cell by cell,
so you can navigate the notebook without re-deriving the logic every time.

**Numbering convention**: cells are numbered 1–17 by their position in the
notebook (Cell 1 = first cell, Cell 17 = last). This is *not* always the
same as the "BLOCK N" labels printed inside the cells' own comments/print
statements — those labels have gaps and, notably, **two different cells
both call themselves "Block 8"** (Cells 9 and 10 below). Where a cell has
an internal Block label, it's noted for cross-reference, but position
number is the reliable identifier used throughout this doc and in the
other concept cards.

**The big picture dependency chain**: most of the notebook is not
independent cells — it's a chain of globals set by one cell and read by
later ones. Running cells out of order, or skipping one, will typically
raise an explicit `RuntimeError` or `sys.exit(...)` (the notebook checks
`if 'x' not in locals()` defensively) rather than silently produce wrong
numbers — with one important exception (Cells 15/16/17, covered below)
where re-running a duplicate cell *silently* overwrites shared state
without erroring.

---

### Cell 1 — Setup, Data Loading & Cycle Selection ("Block 1")
**Purpose:** Entry point. Mounts Google Drive, loads `B0005.mat`, and picks
one charge cycle and one discharge cycle to work with for the early
(non-GPR) part of the notebook.

**Depends on:** Nothing (must run first). Requires an actual Google Colab
runtime (`google.colab.drive`) and the dataset file at a hardcoded Drive
path — cannot run standalone outside Colab without modification.

**Produces:** `extract_cycle()` (a helper that safely pulls
voltage/current/temperature/time out of the raw MATLAB struct format for
one cycle, with validation), `cycle_data_all` / `all_cycles` (every cycle
in the file), `charge_cycle` and `discharge_cycle` (cycles 5 & 6,
1-indexed, chosen as a representative early-life pair), `base_path`.

**What it does, plainly:** Battery test data from NASA comes packaged as a
nested MATLAB struct — this cell unpacks it into plain Python dicts and
sanity-checks each cycle (rejects cycles with too few samples or
non-increasing timestamps) before handing two specific cycles forward:
one charge, one discharge.

---

### Cell 2 — OCV–SOC Curve Estimation ("Block 2")
**Purpose:** Build the notebook's lookup table for "given this SOC, what
voltage should a resting battery show?"

**Depends on:** Cell 1 (`charge_cycle`, `discharge_cycle`).

**Produces:** `compute_soc()` (coulomb-counting helper), `ocv_poly_func`
(a 5th-order polynomial mapping SOC → voltage — the single most-reused
function in the whole notebook, later aliased `ocv_func`).

**What it does, plainly:** Coulomb-counts SOC for both the charge and
discharge cycle, averages their voltage at matching SOC values (canceling
out charge/discharge hysteresis), and fits a smooth curve through the
result. See `docs/battery-fundamentals.md` for why this matters.

---

### Cell 3 — INFO Algorithm Definition ("Block 3")
**Purpose:** Define the general-purpose optimizer used everywhere else in
the notebook.

**Depends on:** Nothing (self-contained function definition).

**Produces:** `INFO()` (the search algorithm) and `plot_info_history()`
(convergence plot helper).

**What it does, plainly:** Defines a from-scratch metaheuristic search
algorithm — see `docs/info-optimizer.md` for the mechanism. This cell by
itself does nothing visible; it only matters once a later cell calls
`INFO(...)` with a specific problem to solve.

**Must run before:** Cells 4, 10, 11, 15, 16, 17 (every cell that calls
`INFO()`).

---

### Cell 4 — ECM Parameter Identification, fresh cell ("Block 4")
**Purpose:** Fit the 2nd-order equivalent circuit model's 5 unknown
parameters to a fresh (early-life) charge cycle.

**Depends on:** Cell 1 (`charge_cycle`), Cell 2 (`charge_soc_curve`,
`ocv_poly_func`), Cell 3 (`INFO`).

**Produces:** `ecm_params` (dict: `R0, R1, C1, R2, C2, tau1, tau2`),
`simulate_2nd_order_model()`, trimmed CC-phase arrays
(`time_data`, `voltage_data`, `current_data`, `soc_data`).

**What it does, plainly:** Trims the charge cycle down to just its
constant-current phase (skips the first ~100s transient and the
constant-voltage tail), then searches for the 5 circuit parameter values
that make a simulated voltage curve match the real measured one — INFO
does a broad search first, then `scipy.optimize.minimize` (BFGS) polishes
the answer. Saved result: RMSE ≈ 0.0237 V.

---

### Cell 5 — Feature Extraction, v1 ("Block 5")
**Purpose:** A first pass at extracting per-cycle features and a basic SOH
(capacity fade) curve for the single already-loaded battery.

**Depends on:** Cell 1 (`all_cycles`, `extract_cycle`).

**Produces:** `extract_features_for_cycle()` **v1** (basic feature set —
timing, voltage/temperature stats, coulomb-counted capacity, R0 estimate —
no statistical shape features yet), plus `features`/`soh_results` and a
plot of SOH vs. cycle index for B0005.

**What it does, plainly:** Walks every discharge cycle of B0005, pulls out
a feature vector, and computes SOH as `capacity / initial_capacity`. This
is exploratory/diagnostic — nothing later in the notebook actually
consumes `features` or `soh_results` from this cell.

**⚠️ Known issue:** This cell's `extract_features_for_cycle` gets
**silently replaced** by Cell 7's richer version once Cell 7 runs (same
function name, redefined in the global namespace). Any code that runs
*between* Cell 5 and Cell 7 and calls this function gets the simpler v1;
anything after Cell 7 gets v2. If you only run Cell 5 without ever running
Cell 7, you get v1's behavior everywhere — this is real execution-order
sensitivity, not just a style inconsistency.

---

### Cell 6 — Ad-hoc debug cell (unlabeled)
**Purpose:** A leftover interactive debugging snippet — reloads
`B0005.mat` directly and prints the field names available in one cycle's
data struct.

**Depends on:** A hardcoded path (re-declares `mat_path` locally; does not
reuse `base_path`).

**Produces:** `mat`, `battery_struct`, `cycle0` — local debug variables not
read by any later cell.

**What it does, plainly:** Nothing that matters for the pipeline. It's not
part of the main flow — skipping it changes nothing downstream. It's kept
here only because it's part of the saved notebook state; it reflects the
kind of one-off "let me check what fields this struct has" cell that's
common during exploratory development and normally gets deleted before a
notebook is considered "finished."

---

### Cell 7 — GPR SOH Training, hybrid method ("Block 6")
**Purpose:** Train the Gaussian Process Regressor that predicts capacity
fade (SOH) from cycle features — the core ML model of the SOH half of the
pipeline.

**Depends on:** Cell 1 (`extract_cycle`/`base_path`, aliased here as
`load_cycle`/`base_folder_path`). Requires the actual `.mat` files for
B0005, B0006, B0007, **and B0018** to be present on disk (it re-loads all
four itself — B0018 is never loaded anywhere else in the notebook).

**Produces:** `extract_features_for_cycle()` **v2** (adds
`V_discharge_CV`, `V_discharge_Kurtosis`, `V_charge_CV` — the "novel"
statistical features), the trained `gpr` model and `scaler` (also pickled
to disk as `soh_gpr_q_rated.pkl` / `soh_scaler.pkl`), `gt_cycle_numbers`,
`gt_q_rated`, `gt_r0`, `ids_all`, `Q_RATED_NOMINAL`.

**What it does, plainly:** Builds a 14-feature vector per charge+discharge
cycle pair across all four batteries, smooths the noisy capacity target
with a Savitzky-Golay filter (per battery, so batteries aren't smoothed
into each other), trains on B0005+B0006 and evaluates on held-out B0007,
then reports GPR test performance. Saved result: RMSE 0.0482 Ah, MAE
0.0418 Ah — see `docs/gaussian-process-regression.md` for the full
mechanism.

**⚠️ Known issue:** This is the cell that overwrites Cell 5's
`extract_features_for_cycle` (see Cell 5's note above).

---

### Cell 8 — GPR-Only SOH Prediction ("Block 7")
**Purpose:** Run the *trained* GPR forward through every cycle of
B0005/B0006/B0007 to build a full per-cycle capacity (SOH) trajectory —
not just the train/test split, the whole cycle life.

**Depends on:** Cell 4 (`ecm_params`, for the initial Q/R0 values), Cell 7
(`extract_features_for_cycle` v2, `Q_RATED_NOMINAL`, ground-truth arrays,
the pickled GPR model/scaler), Cell 1 (`base_path`).

**Produces:** `results` — a dict keyed by battery ID, each containing
per-cycle lists of estimated capacity (`q_est`) and resistance (`r0_est`).
**This is the variable Cell 10 reads to look up the "aged capacity" for a
specific later cycle.**

**What it does, plainly:** For each discharge cycle in each battery's full
history, combines that cycle's features with the immediately preceding
charge cycle's features, feeds them through the trained GPR, and records
the predicted capacity — building a continuous SOH curve you can plot
against ground truth.

---

### Cell 9 — GPR Evaluation Metrics ("Block 8" — first of two)
**Purpose:** Compute and report formal evaluation metrics (RMSE, MAE, R²,
MAPE, 95% CI coverage) for the GPR's held-out B0007 predictions from
Cell 7.

**Depends on:** Cell 7 (`y_q_test_gt`, `y_q_pred_gpr`, `y_q_std_gpr` —
set inside Cell 7's own offline-evaluation block).

**Produces:** `results_dict` (also saved to `gpr_eval_results.npy`).
Nothing here is consumed by later cells.

**What it does, plainly:** A pure evaluation/reporting cell — computes the
headline GPR numbers (RMSE 0.0482 Ah, MAE 0.0418 Ah, R² 0.909, MAPE
2.56%, 100% CI coverage) and plots predicted-vs-true and residuals.

**⚠️ Known issue:** This cell is labeled "Block 8" in its own print
statement — but so is the *next* cell, which does something completely
different (ECM refitting, not GPR metrics). Don't navigate by label alone.

---

### Cell 10 — Error Metrics & AGED Parameter Identification ("Block 8" — second of two)
**Purpose:** The pivot point of the whole pipeline. Uses the GPR's
capacity estimate for a specific *aged* cycle to re-fit the ECM's
parameters for the battery's current (aged) state.

**Depends on:** Cell 8 (`results`), Cell 7 (`ids_all`, ground-truth
arrays), Cell 2 (`ocv_poly_func`), Cell 3 (`INFO`), Cell 1/7's
`load_cycle`/`base_folder_path` aliases.

**Produces:** `model_params_aged` — the aged-state ECM parameter dict
(`R0, R1, C1, R2, C2, tau1, tau2, Q_rated, ocv_func`). **Nearly every cell
after this one requires `model_params_aged` and will raise a
`RuntimeError` if it's missing.**

**What it does, plainly:** Two parts. First, a battery-by-battery
comparison of Cell 8's per-cycle GPR estimates against ground truth
(independent of, and broader than, Cell 9's single-test-set metrics).
Second — the important part — picks battery B0005, cycle 163, looks up
the GPR's capacity estimate for that specific cycle (≈1.7624 Ah, versus
≈2.0 Ah fresh), loads that cycle's raw data, and re-runs the *exact same*
INFO+BFGS fitting procedure from Cell 4, but now using the aged capacity —
producing an independent, aged-specific ECM parameter set. See
`docs/age-aware-fusion.md` for why this chaining matters.

**⚠️ Known issue:** Confusingly reuses the "Block 8" label from Cell 9
despite doing something unrelated.

---

### Cell 11 — SOC Estimation via INFO, cycle 163 ("Block 9")
**Purpose:** Find the best initial SOC value for a specific test cycle
using a simple (non-particle-filter) recursive simulator, and set up the
shared simulation grid that Cells 12–14 all reuse.

**Depends on:** Cell 10 (`model_params_aged`), Cell 2 (`ocv_func`), Cell 3
(`INFO`), Cell 1/7 aliases. `BATTERY_ID='B0005'`, `CYCLE_INDEX=163` —
**the same cycle used for the aged ECM refit in Cell 10**, so Cells 10–14
form one consistent, matched pipeline.

**Produces:** `t_sim`, `i_sim`, `v_real_sim`, `Q_aged`, `dt_sim`,
`optimal_initial_soc`, `soc_gt`, `soc_est` / `soc_est_s` — the shared
arrays Cells 12, 13, and 14 build on.

**What it does, plainly:** Runs a simple state-space simulation
(state/observation functions built directly from the aged ECM) and
searches, via INFO, for the single initial-SOC value that best matches
measured voltage during the CC phase. Saved result: SOC₀ ≈ 0.0204,
CC-phase voltage RMSE ≈ 0.0288 V.

---

### Cell 12 — Particle Filter + INFO optimization ("Block 10" / "Cell 10" in its own header)
**Purpose:** Run the full particle filter, with its hyperparameters tuned
by INFO — this produces the "INFO-Optimized PF" side of the headline
results.

**Depends on:** Cell 10 (`model_params_aged`), Cell 11 (`t_sim`, `i_sim`,
`v_real_sim`, `Q_aged`, `dt_sim`), Cell 2 (`ocv_func`), Cell 3 (`INFO`).

**Produces:** `run_particle_filter()` (reused by Cell 13), `soc_gt`
(recomputed here, full-cycle version), `soc_pf_best`, `v_pf_best`,
`rmse_soc_pf`, `rmse_volt_pf`.

**What it does, plainly:** Implements the full PF (see
`docs/particle-filter.md`), defines an objective (CC-phase SOC RMSE) for
INFO to minimize over 4 hyperparameters, then re-runs the tuned PF over
the *entire* cycle with more particles (500) for a final reported result.
Saved result: INFO's internal CC-phase objective ≈ 0.0119 — **not the same
number as** the full-cycle "Final PF results" line, SOC RMSE = 0.0496,
Voltage RMSE = 0.0418 V (the number that belongs in any headline claim —
see `docs/results-and-validation.md`).

---

### Cell 13 — Baseline Particle Filter (unlabeled)
**Purpose:** Run the PF with fixed, hand-picked hyperparameters (no INFO
tuning) as the baseline comparison point.

**Depends on:** Cell 11/12 (`i_sim`, `v_real_sim`, `dt_sim`, `Q_aged`,
`model_params_aged`, `soc_gt`, `soc_est_s`, `rmse_soc_pct`).

**Produces:** `soc_pf_fixed`, `v_pf_fixed`, `rmse_soc_fixed`,
`rmse_v_fixed` — the "Baseline PF" side of the headline results.

**What it does, plainly:** A second, simpler PF implementation
(`run_particle_filter_fixed`) using manually chosen values
(`init_mean=0.2, init_std=0.05, proc_soc_std=0.001, proc_u_std=0.0005`)
instead of INFO-tuned ones, then plots it against ground truth and the
INFO-tuned PF from Cell 12. Saved result: SOC RMSE 0.1454, Voltage RMSE
0.3521 V.

---

### Cell 14 — SOC Comparison: With vs. Without SOH ("Compare SOC Estimation" header)
**Purpose:** Directly quantify what happens to a coulomb-counted SOC
estimate if you ignore capacity fade — the source of the drift finding.

**Depends on:** Cell 10 (`model_params_aged`), Cell 11 (`i_sim`,
`dt_sim`).

**Produces:** `soc_gt_soh`, `soc_gt_nominal`, `soc_diff`, `rmse_diff`,
`mean_shift`.

**What it does, plainly:** Coulomb-counts the same cycle's SOC twice —
once dividing by the true aged capacity (~1.76 Ah), once dividing by a
fixed nominal capacity (2.0 Ah) — and compares. Saved (corrected) result:
RMSE of the difference = 0.0990, mean bias = +0.0926 — the SOH-aware
estimate reads *higher* than the nominal-capacity estimate, meaning
ignoring aging *underestimates* SOC on this cycle (see
`docs/results-and-validation.md` for the full correction — the original
README claim had both the magnitude and the direction wrong).

---

### Cell 15 — Per-cycle INFO+PF sweep, first-5 vs. last-5 charge cycles (unlabeled block header)
**Purpose:** A standalone experiment: does the PF need *different* tuning
for early-life cycles versus aged cycles?

**Depends on:** Cell 3 (`INFO`), Cell 1 (`extract_cycle`), Cell 2
(`ocv_func`), Cell 1/7 aliases, and preferably Cell 10
(`model_params_aged`) — falls back to Cell 4's `ecm_params` if that's
missing.

**Produces:** `rows_first`, `rows_last`, `df` (a summary table). Nothing
here feeds any later cell — this is the most self-contained analysis cell
in the notebook.

**What it does, plainly:** Reloads B0005 fresh, identifies all charge
cycles across its full 616-cycle life, takes the first 5 and the last 5,
and runs an *independent* INFO search (5 hyperparameters, including
measurement noise this time) separately for each group — then evaluates
and plots each of the 10 cycles individually. Saved result: mean RMSE
≈0.281 (first-5) vs. ≈0.292 (last-5). This is also the slowest cell in the
notebook — the two INFO searches took ~23 and ~53 minutes respectively in
the saved run.

---

### Cell 16 — Duplicate of Cell 11, cycle 167 ("Block 9" again)
**Purpose:** The same initial-SOC-search logic as Cell 11, re-pasted,
pointed at a different cycle (`CYCLE_INDEX=167` instead of 163).

**Depends on:** Same as Cell 11 (`model_params_aged`, `ocv_func`, `INFO`).

**Produces:** Overwrites `t_sim`, `i_sim`, `v_real_sim`, `Q_aged`,
`dt_sim`, `optimal_initial_soc`, `soc_gt`, `soc_est_s` — **the identical
variable names Cell 11 produces.**

**⚠️ Known issue:** Because the variable names collide with Cell 11's,
running this cell after Cell 11 **silently replaces** the shared "cycle
163" pipeline state with "cycle 167" state, with no error and no warning.
Any cell below it that reads these globals (i.e., if Cells 12/13 were
re-run afterward) would silently start operating on cycle 167 instead of
163. In the notebook's saved execution order, Cells 11→12→13 ran
back-to-back *before* Cell 16 ever executed, which is why the headline
numbers in `docs/results-and-validation.md` are safely anchored to cycle
163 — but this is fragile by construction, not by an explicit safeguard.
Saved result for this cell: SOC₀ ≈ 0.0223, CC-phase voltage RMSE ≈ 0.0257 V.

---

### Cell 17 — Duplicate of Cell 12, cycle 167 ("Block 10" / "Cell 10" again)
**Purpose:** The same PF+INFO logic as Cell 12, re-pasted verbatim
(byte-for-byte identical code).

**Depends on:** Whichever of Cell 11 or Cell 16 last set `t_sim`, `i_sim`,
`v_real_sim`, `Q_aged`, `dt_sim`, `model_params_aged`.

**Produces:** Overwrites `soc_gt`, `soc_pf_best`, `v_pf_best`,
`rmse_soc_pf`, `rmse_volt_pf`.

**What it does, plainly:** Identical code to Cell 12. In the saved
notebook, this cell ran positioned after Cell 16, so it inherited
cycle-167 state rather than cycle-163 state — which is *why* it reports
different numbers (optimizer objective ≈0.01298, full-cycle SOC RMSE
0.0651, Voltage RMSE 0.0336 V) despite running the exact same code as
Cell 12. This pair is the clearest illustration in the whole notebook of
why "which cell ran, in what order, against what globals" determines the
result — identical logic, different answer, purely from state.

---

## Known Issues, At a Glance

| Issue | Where |
|---|---|
| `extract_features_for_cycle` silently redefined (v1 → v2) | Cell 5 → Cell 7 |
| Two different cells both labeled "Block 8" | Cell 9 (GPR metrics) vs. Cell 10 (AGED ECM refit) |
| Near-duplicate cells at different cycles, sharing variable names | Cell 11 vs. Cell 16 (cycle 163 vs. 167); Cell 12 vs. Cell 17 (inherits whichever cycle ran last) |
| Colab/Drive coupling — can't run standalone | Cell 1, and every cell that re-loads `.mat` files from `base_path` |
| B0018 loaded only in one cell, nowhere else | Cell 7 |

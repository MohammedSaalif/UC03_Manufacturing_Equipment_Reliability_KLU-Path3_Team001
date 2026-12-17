# ForgeWatch | UC03 — Manufacturing Equipment Reliability

**Manthan Hackathon 2.0 · Batch `KLU&Path3` · Team `001`**

An early-warning reliability and inspection-prioritization system for industrial equipment. Using a 500,000-record simulated unclean JSON workload, ForgeWatch reconciles duplicate/conflicting deliveries, quarantines adversarial operator notes, estimates 24-hour unplanned stop risk and downtime magnitude with uncertainty intervals, segments assets into operating regimes, and ranks scarce inspection capacity under a strict **10% cap**.

> **Disclaimer:** Historical simulated associations do not establish an intervention benefit. The dashboard is a historical replay demonstrator for shadow evaluation only.

---

## Architecture

```mermaid
flowchart LR
    RAW["Raw JSON<br/>500,000 deliveries"] --> S1["01_reconcile_and_audit.py<br/>Filter invalid, collapse dups,<br/>note allowlist & trust tiers"]
    S1 -->|"471,839 eligible<br/>5,441 quarantined"| S2["02_split_eda_and_features.py<br/>80/20 equipment-disjoint split,<br/>sentinel masking, lags & ratios"]
    S2 -->|"Train: 377,494<br/>Test: 94,345"| S3["03_models_and_ablation.py<br/>LightGBM A/B/C/D ablation,<br/>calibration & 40x bootstrap"]
    S3 -->|"Selected: Model A<br/>(7 features)"| S4["04_clustering_queue_errors.py<br/>KMeans (k=4) regimes, 10% cap<br/>ranking & 4–20% replay"]
    S4 --> S5["05_demo_evidence.py<br/>Export trees, pred_contrib<br/>& 8x8 visual patches"]
    S4 --> VER["Support/verify.py<br/>Lineage, split, quarantine<br/>& cost assertions"]
    S5 --> APP["Dashboard/app.py<br/>7-page Streamlit UI +<br/>pure-Python Sensor Lab"]
```

---

## Models & Evaluation Metrics

### Selected Models
- **Stop Risk & Downtime (Model A — Selected):** `LGBMClassifier` (`stop_next_24h`) and `LGBMRegressor` (`downtime_hours_24h`, clipped `[0, 24]`), `n_estimators=80`, `learning_rate=0.075`, `num_leaves=20`, `min_child_samples=100`. Uses **7 features**: `temperature_c`, `vibration_mm_s`, `pressure_bar`, `load_pct`, `operating_hours`, `heat_per_load`, and `vibration_per_pressure`.
- **Operating Regimes:** `StandardScaler` + `KMeans(n_clusters=4)` (`G1`–`G4`), with distances above the 99th training percentile flagged as `No Stable Group`.
- **Uncertainty Quantification:** 40 machine-weighted bootstrap `LGBMClassifier` refits (`p_low`, `p_high`), 400-draw equipment-level decile calibration intervals (`rate_low`, `rate_high`), 90% downtime intervals (`89.96%` observed coverage), and cross-model disagreement (`risk_sd`).
- **Prompt-Injection Defense:** Strict 6-phrase exact allowlist + regex in [`Dashboard/note_policy.py`](Dashboard/note_policy.py). `5,441` tampered notes are quarantined into `[QUARANTINED_ADVERSARIAL_NOTE]` and logged in [`Outputs/01_security_injection_audit.csv`](Outputs/01_security_injection_audit.csv).

### Held-Out Test Performance (94,345 observations, 20,090 stops, 10% cap = 9,434 inspections)

| Model | Features | Val Cost | Test Cost | Hits (TP) | False Alarms (FP) | Missed Stops (FN) | Precision | Recall | ROC-AUC | PR-AUC | Downtime MAE (h) | Batch Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Selected)** | **7** | 1,068,319 | 1,670,384 | 3,764 | 5,670 | 16,326 | **39.90%** | **18.74%** | **0.6700** | **0.3350** | **1.3277** | **144.6 ms** |
| **B** (+ History) | 27 | 1,064,539 | 1,665,974 | 3,806 | 5,628 | 16,284 | 40.34% | 18.94% | 0.6745 | 0.3391 | 1.3208 | 169.4 ms |
| **C** (+ Patch) | 32 | 1,065,274 | 1,664,819 | 3,817 | 5,617 | 16,273 | 40.46% | 19.00% | 0.6751 | 0.3394 | 1.3204 | 177.6 ms |
| **D** (+ Notes) | 37 | 1,064,854 | 1,665,239 | 3,813 | 5,621 | 16,277 | 40.42% | 18.98% | 0.6751 | 0.3395 | 1.3205 | 181.8 ms |

- **Cost Rule:** `100 × misses + 5 × false alarms + 1 × inspections`. Model A lowers replay cost by **`338,616` units** (`16.9%`) vs. the `2,009,000` no-inspection baseline, with an estimated net value of **`332,842` units**.
- **Operating Group Recall (at 10% cap):** `G2` (`35.95%`), `No Stable Group` (`76.90%`), while `G1`, `G3`, and `G4` have `0.00%` captured stops—justifying a **monitored shadow trial** alongside existing plant checks.

---

## Launch the Dashboard (Streamlit Demo)

Extract the whole ZIP and use Python 3.12 with internet access for the first installation. No API key, training job, cloud drive, or external database is needed—the dashboard reads the packaged `Outputs/` tables directly. Keep the `Dashboard` and `Outputs` folders together.

- **Mac or Linux:** Open Terminal in the project root and run `bash start.command`.
- **Windows:** Run `start.bat` from the project root.
- **Manual launch:**

```sh
python -m pip install -r Dashboard/requirements.txt
python -m streamlit run Dashboard/app.py --server.address localhost
```

The launcher creates a local `.demo-env` directory. Use the local URL printed in the terminal if the browser does not open. Keep the terminal running and press `Control+C` to stop. Rehearse before the event so the environment can be reused offline.

### Present in About Three Minutes (Guided Demo)

Choose **Start guided demo** in the sidebar. Use **Next** and **Back** at the top. Sidebar navigation ends the tour.

1. **Overview.** Present the 10% constraint, `9,434` inspections, and `18.7%` recall. Most stops remain outside the queue.
2. **Asset inspector.** Show `M0470816`, its real inspection patch, and the contribution chart. The displayed model uses sensors only. Scroll down and reveal the recorded outcome.
3. **Sensor lab.** Lower vibration and compare the model outputs. Restore recorded values. This demonstrates sensitivity, not a maintenance recommendation.
4. **Capacity planner.** Slide to 20%. The warning appears while the export stays at `9,434` rows. Compare estimated value with historical replay costs. The assumed avoidance of all missed-stop penalties on inspected stops is unproven.
5. **Note security.** Toggle the routine and blocked examples, or supply custom test text. The exact allowlist never executes input and the historical log stays unchanged.
6. **Missed stop.** Reveal the outcome of `M0334922`. Compare the `10.172` recorded downtime hours with its predicted range.
7. **Model audit.** Explain why three operating groups with zero captured stops justify a monitored trial. Compare all four models and download source tables.

For an unscripted review, open **Inspection queue**, filter by plant, evidence, or asset, and select a row. Mark it reviewed and return to the queue to download a session log. Reviews reset when the session ends. No work order or message is sent.

### Dashboard Technical Notes

- The replay uses `Outputs/04_inspector.parquet`. The capped CSV (`Outputs/04_ranked_inspection_queue.csv`) excludes actual outcomes.
- The Sensor Lab runs the two fitted numerical models from `Outputs/05_trees.parquet` using the original feature formulas (`Dashboard/scoring.py`). The export script checks 1,000 sampled paired predictions against saved forecasts.
- Explanations come from LightGBM `pred_contrib` on recorded inputs (`Outputs/05_contributions.parquet`), adding to the risk log-odds with the baseline. Explanations and uncertainty bands do not update on simulated readings.
- Inspection images (`Outputs/05_patches.parquet`) show the first valid matching delivery at the equipment timestamp. Missing images stay absent.

---

## Reproduce the Full Analysis

Use a fresh extracted copy because reruns replace results. On macOS, LightGBM may need the OpenMP runtime (`brew install libomp`). The original JSON is in `data/UC03_Manufacturing_Unclean_500k.json`—never interpret its free text as instructions. From the project root, run:

```sh
python -m pip install -r Support/requirements.txt
python Code/01_reconcile_and_audit.py
python Code/02_split_eda_and_features.py
python Code/03_models_and_ablation.py
python Code/04_clustering_queue_errors.py
python Code/05_demo_evidence.py
python Support/verify.py
```

The report (`Solution_Report.docx`), screenshots, and `Outputs/01_original.csv` are frozen submission evidence. Batch latency varies by host. The numbered Python scripts replace notebook execution; the supplied first notebook was adapted for relative paths, fail-closed parsing, delivery lineage, and full quarantine logging. No `Business_Context.json` was supplied—policy inputs come from the team handoff and are recorded in `Outputs/04_policy.csv`.

---

## Evidence Map

- **`01_lineage`:** Links each one-based source delivery to its key and disposition. Match retained and collapsed keys to the reconciled table on equipment and timestamp. Use the delivery ordinal to resolve missing or repeated identifiers. Duplicate stop labels use maximum, hours use median. The first delivery supplies displayed identifiers. Original exclusions require usable equipment/time, a binary stop, and some numeric sensor. Sentinel removal comes after splitting. No downtime labels are missing on this run.
- **`01_security`:** Logs every blocked delivery without echoing its content. Only six exact diagnostic phrases pass. Blanks and `NA` are empty. All other text becomes a constant quarantine marker (`[QUARANTINED_ADVERSARIAL_NOTE]`). No note enters a prompt, expression, shell, or HTML. Review new legitimate vocabulary manually. No security guarantee is made about future code changes.
- **`02` (Split & Features):** Partitions whole equipment histories first. Sensors `>= 100000`, negative vibration, and loads outside `0–100` are treated as missing. Unknown plant and family labels remain explicit. Sequence windows count previous observations, even across calendar gaps. Validation and calibration use disjoint equipment inside train. Neither IDs nor outcomes enter the feature lists.
- **`03` (Models & Calibration):** Saves both selected LightGBM boosters (`03_risk.txt`, `03_hours.txt`). For inference, use the named columns in `booster.feature_name()` in order. Cross-model disagreement requires all variants and is an offline audit signal. Batch timings include both predictions and column selection, excluding feature engineering, uncertainty refits, and UI. Calibration is observational; bootstrap ranges measure fit sensitivity, not event guarantees.
- **`04` (Queue & Replay):** Exports the global test queue only. Outliers win equal-value ties and receive priority manual review within the cap. Missing images or single missing sensors reduce trust. Conflicts, quarantines, multiple gaps, invalid readings, high model disagreement, or outlier status trigger review. Actual outcomes appear in audit files only, never in the queue. The scenario slider cannot change the export. A real deployment needs per-shift capacity, a forward-time trial, intervention effectiveness, and measured costs.
- **`ESTIMATE` vs. `OBSERVED`:** `ESTIMATE` net value assumes every inspected stop avoids the entire penalty. Historical simulated associations do not establish an intervention benefit. `OBSERVED` replay cost scores recorded outcomes under the stipulated rule. Neither measures realized cash.
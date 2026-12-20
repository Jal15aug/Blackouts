# Technical Note — Problem Statement 5: Rooftop Solar Adoption Acceleration Platform

**Team:** The Blackouts (Adani University)  
**Members:** Dhruvil Vipul Patel (Team Leader), Jal Alpesh Patel (ML Engineer), Vraj DineshChandra Patel (Backend Developer), Mudra Mehul Patel (LLM Developer), Hetvi Alpesh Patel (Domain Researcher)  
**Event:** Odisha Energy Innovation Hackathon 2027 — Stage 2 Submission  

---

## 1. Objective & Scope

Our platform addresses Problem 5 by combining:
1. **ML Solar Generation Prediction** (`pred_solar_gen_kwh`): predicting billing-period solar generation (`tot_sol_gen_units_kwh`) per `(cons_code, pstng_date_new)` key without target leakage.
2. **Household Solar Advisor**: transparent bill-savings, sizing, payback, and verified **PM Surya Ghar: Muft Bijli Yojana** CFA subsidy calculations using verified **OERC 2025–2026 LT domestic 4-slab energy charges** (or custom flat rate).
3. **Anonymised DISCOM Analytics Dashboard**: monthly/seasonal generation trends, rollout monitoring, circle/division summaries, and actual-vs-predicted validation tracking.
4. **Grounded AI Solar Guidance Assistant**: explains only verified subsidy rules, actual ML metrics, and session advisor outputs; runs offline safely when no LLM API key is configured.

---

## 2. Dataset Audit (`rooftop_solar_monthly.parquet`)

- **Total:** 11,869 rows, 1,100 unique consumers (`Oct 2025 – Sep 2026`), 5 Odisha circles.
- **Official consumer split verified (zero overlap):**
  - `train/`: 8,308 raw rows (8,306 after dropping 2 exact duplicate rows), 770 consumers
  - `val/`: 1,800 rows, 166 consumers (holdout evaluation)
  - `test/`: 1,761 rows, 164 consumers, **1,732 distinct `(cons_code, pstng_date_new)` keys**, **2 empty `pstng_date_new` rows** (kept empty in predictions)
- **Key data findings:**
  - **Zero-inflated target:** 70.2% of `train/` and `val/` rows have `tot_sol_gen_units_kwh = 0.0` (most consumers had net meters installed around April–October 2026).
  - **Withheld columns strictly excluded:** `tot_sol_gen_units_kwh`, `tot_sol_gen_units_kvh`, and `gross_cons_units` (target-derived; matches `import - export + generation` within 0.51 kWh on ~68% of rows).
  - **`sol_inst_pack` quality:** `0.0` on 34.5% (train), 34.1% (val), and 40.4% (test) of rows even when generating; unit unconfirmed in `DATA_DICTIONARY.md`. Treated via a clean `is_zero` indicator rather than true zero capacity.
  - **Existing solar consumers only:** No non-adopters, roof area, weather/irradiance, or tariff-rupee fields exist in the dataset.

---

## 3. Feature Engineering & Leakage Prevention

All 51 features in `src/features.py` use **strictly test-available columns** computed independently within each split:
- **Current bill energy:** `tot_imp_units_kwh`, `tot_exp_units_kwh`, kVAh columns, `log1p` transforms, `exp_to_imp_ratio`, `net_imp_minus_exp`, `exp_gt_0`.
- **Connection & load:** `volt_lvl`, `bill_load`, `sanc_load`, `new_kva_kw_load_md`, load ratios, `exp_per_bill_load`, `exp_per_sanc_load`, `sol_inst_pack` (zero-flagged).
- **Dates & meter lifecycle:** cyclic month encoding, `days_since_net_meter`, `days_since_gen_meter`, `pstng_on_or_after_net_meter`, missing-date flags.
- **Route markers:** `mru_has_sol`, `portion_has_sol` (utility codes containing `SOL`, e.g., `LTSOL`).
- **Non-target consumer history:** each consumer's own pre-solar median/mean `tot_imp_units_kwh` (97.1% train, 98.8% val, 96.3% test coverage), max import/export, and physics proxy `cons_presolar_imp_median - (import - export)`.

No `val/` or `test/` statistics ever enter `train/`, and hyperparameter selection uses **5-fold `GroupKFold` grouped by `cons_code`** inside `train/` only.

---

## 4. Model Comparison & Results

Metric: **WAPE** (`sum(|y - y_hat|) / sum(|y|)`, lower is better) and **MAE** (kWh). WAPE is used instead of MAPE because 70.2% of target rows are zero.

| Model | CV WAPE % | CV MAE (kWh) | Val WAPE % | Val MAE (kWh) | Val R² |
|---|---:|---:|---:|---:|---:|
| Baseline: Train Mean | 144.17% | 96.75 | 144.13% | 94.47 | -0.000 |
| Baseline: Static `100 kWh/kWp/mo` *(post-meter active)* | 132.14%* | 88.67* | 79.81% | 52.32 | 0.112 |
| Baseline: Export Only (`tot_exp_units_kwh`) | 43.74% | 29.35 | 44.33% | 29.06 | 0.657 |
| **Random Forest** *(selected by lowest CV WAPE)* | **13.12%** | **8.80** | 18.59% | 12.19 | 0.845 |
| Gradient Boosting (`huber`) | 13.39% | 8.98 | 18.60% | 12.19 | 0.842 |
| Two-Stage Gradient Boosting (Classifier × `abs_error` Reg) | 13.34% | 8.95 | **17.29%** | **11.33** | **0.857** |

*\*Train-split evaluation of static rule (unconditional `100 × sol_inst_pack` scores 210.58% Val WAPE).*

**Key experimental findings:**
- Single-stage `GradientBoostingRegressor(loss="absolute_error")` collapsed to predicting `0.0` (100.00% CV WAPE) because 70.2% of target values are zero (initial median = 0). Separating `P(gen > 0)` from `E[gen | gen > 0]` in Two-Stage Gradient Boosting solved this cleanly (13.34% CV / 17.29% Val WAPE).
- **Official irreducible floor (Data Guide p. 14):** Some repeated `(cons_code, pstng_date_new)` keys have different hidden values, creating a **~0.07 (7%)** test WAPE floor even for a perfect model (empirically 5.86% on `train/`, 3.87% on `val/`).
- **Error analysis on `val/`:** On `gen=0 & exp=0` (1,238 rows), RF MAE is **0.16 kWh**. Most of the CV→Val gap (13.12% → 18.59%) comes from **3 outlier validation accounts** (two with 352–855 kWh generation and ≤0.05 kWh export, and one with 132–140 kWh export and 0 reported generation).

---

## 5. Submission Readiness & Reproducibility

- Export command (produces exact 1,732 distinct keys, 2 empty dates kept empty, `YYYY-MM-DD` format):
  ```powershell
  .venv\Scripts\python.exe scripts/export_submission.py --team-id <TEAMID>
  ```
- Output validated: `1,732` rows (from `1,761` raw test rows), `0` duplicate keys, `2` empty dates preserved, `0` NaNs, predictions in `[0.00, 652.49]` kWh.
- **Data compliance (Data Guide p. 16):** `.gitignore` excludes `statement_5/`, `data/`, `artifacts/`, `outputs/`, `models/*.joblib`, `*.parquet`, and `*.csv`. Only source code, documentation, and aggregate metrics JSON belong in the private GitHub repository.

---

## 6. Known Limitations & Honest Scope Notes

1. **No non-adopter propensity ranking:** Although proposed as a future DISCOM feature in Stage 1, the provided dataset contains **only existing solar consumers** — so we do not fabricate non-adopter propensity scores.
2. **ML vs Prospective Advisor separation:** The ML model estimates metered generation from existing billing/net-meter readings; the Household Advisor estimates prospective generation from user-editable assumptions (`120 kWh/kWp/mo` default) paired with verified **PM Surya Ghar CFA** (`1 kW = ₹30k`, `2 kW = ₹60k`, `3–10 kW = ₹78k` cap) and **OERC 2025–2026 LT domestic 4-slab charges** (`₹2.90 / ₹4.70 / ₹5.70 / ₹6.10`). No Odisha state top-up is assumed.
3. **Human-in-the-loop assistant:** The AI assistant is strictly advisory and grounded in session values and verified rules; it never makes automated decisions or contacts consumers.

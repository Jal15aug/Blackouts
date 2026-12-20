# Stage 2 Presentation Deck Outline (12 Slides)

**Team:** The Blackouts · Adani University  
**Problem 5:** Rooftop Solar Adoption Acceleration Platform  
**Format:** 10–14 slides required (Data Guide p. 12) · Target deadline: **22 Dec 2026, 23:59 IST**

*(Use only real numbers from `models/model_metrics.json` and `artifacts/stage1_inspection.json`. Keep raw `SOL...` IDs out of slides!)*

---

### Slide 1 — Title Slide
- **Title:** Rooftop Solar Adoption Acceleration Platform
- **Subtitle:** Problem 5 · Odisha Energy Innovation Hackathon 2027 (Stage 2 Build)
- **Team:** The Blackouts (Adani University) — Dhruvil Vipul Patel, Jal Alpesh Patel, Vraj DineshChandra Patel, Mudra Mehul Patel, Hetvi Alpesh Patel
- **One-liner:** Trustworthy ML generation forecasting, OERC slab-aware household savings, anonymised DISCOM analytics, and a grounded AI guidance assistant.

### Slide 2 — Problem & Why Static Calculators Fail
- Recap Stage 1 problem: gap between rooftop solar applications and actual installations in Odisha; households hesitate due to flat, overpromising calculators.
- **Data-backed proof:** On the official Odisha validation set (`val/`), a flat `100 kWh/kWp/mo` rule scores **79.81% WAPE** even after filtering to post-meter rows (**210.58%** unconditional!).
- Odisha LT domestic tariffs run in 4 progressive slabs (`₹2.90 → ₹4.70 → ₹5.70 → ₹6.10/kWh`).

### Slide 3 — Official Dataset Audit (`rooftop_solar_monthly`)
- 11,869 billing rows · 1,100 solar consumers · Oct 2025 – Sep 2026 · 5 circles (`train`: 770, `val`: 166, `test`: 164 consumers, **zero overlap**).
- Key discoveries visual:
  - **70.2% zero-generation rows** (mid-2026 net-meter rollout spike).
  - **`sol_inst_pack = 0`** in 34–40% of rows even while generating (unconfirmed unit).
  - **2 empty `pstng_date_new` rows** in `test/` preserved; **1,732 distinct keys** from 1,761 rows.
  - **Existing solar consumers only** (no non-adopters, roof area, or weather).

### Slide 4 — Solution Architecture (End-to-End Flow)
- Diagram: `Parquet Billing Data` → `Leakage-Free Features (51)` → `5-Fold GroupKFold CV` → `RF / GB / 2-Stage GB` → `Streamlit Platform (5 Modules)` → `Human-in-the-Loop Planner / Household`.
- Highlight strict separation: **ML Model Outputs** (metered generation) vs **Illustrative Advisor Estimates** (prospective sizing & verified OERC/PM Surya Ghar rules).

### Slide 5 — Leakage-Free Feature Engineering
- Forbidden columns strictly excluded: `tot_sol_gen_units_kwh`, `tot_sol_gen_units_kvh`, `gross_cons_units`.
- 5 feature groups: Current energy readings, Load ratios (`exp_per_sanc_load`, `exp_per_bill_load`), Meter lifecycle dates, `SOL` route markers (`LTSOL`), and **Same-Consumer Pre-Solar Import Baseline** (available for 96–99% of consumers using only test-available inputs!).

### Slide 6 — ML Experiments & Baseline Comparison
- Insert chart from **Model Performance page** (`WAPE (%) — Lower Is Better` with red `~7%` official floor line).
- Exact table:
  - Train Mean: `144.17% CV` / `144.13% Val`
  - Static `100/kWp` (post-meter): `79.81% Val` (`210.58%` raw)
  - Export Only: `43.74% CV` / `44.33% Val`
  - **Random Forest (selected by CV)**: **`13.12% CV`** / `18.59% Val` (MAE `8.80 / 12.19 kWh`, R² `0.845`)
  - Gradient Boosting (`huber`): `13.39% CV` / `18.60% Val`
  - Two-Stage GB (Classifier × `abs_error`): `13.34% CV` / **`17.29% Val`** (R² **`0.857`**)
- Highlight the textbook finding: single-stage `absolute_error` GB collapsed to `100% WAPE` under 70.2% zero-inflation — Two-Stage GB fixed it!

### Slide 7 — Error Analysis & Honesty Check
- Insert **Actual vs Predicted Scatter** & **Error Breakdown by Regime** screenshot.
- On `gen=0 & exp=0` (1,238 rows): RF MAE = **`0.16 kWh`**.
- Explain CV (13.12%) vs Val (18.59%) gap transparently: 3 outlier validation consumers (high generation with ~0 export, or export with 0 reported generation).
- Mention official **~0.07 (7%) WAPE floor** from repeated keys (Data Guide p. 14).

### Slide 8 — Live Demo: Household Solar Advisor
- Screenshot of **Household Solar Advisor** (`300 kWh/mo`, OERC 4-slab domestic tariff, `3 kW`).
- Show progressive slab bill before → after solar, monthly generation profile, 10-year cumulative payback, and verified **PM Surya Ghar CFA** (`1 kW = ₹30k`, `2 kW = ₹60k`, `3–10 kW = ₹78k` cap).
- Explicitly note editable assumptions & no fabricated state top-up.

### Slide 9 — Live Demo: DISCOM Analytics Dashboard
- Screenshot of **DISCOM Analytics** showing circle breakdown, mid-2026 solar meter rollout curve, and monthly aggregate actual vs predicted validation chart.
- Call out anonymisation (`Consumer-XXXX`) and honest existing-solar-only scope.

### Slide 10 — Live Demo: Grounded AI Solar Guidance Assistant
- Screenshot of **AI Solar Assistant** answering subsidy and payback questions using exact session numbers.
- Emphasize safety design:
  - Strict grounding in app outputs + verified rules
  - Safe offline deterministic fallback when no `OPENAI_API_KEY` is set
  - Advisory only — never submits applications or contacts consumers automatically

### Slide 11 — Engineering Quality, Privacy & Stage 2 Compliance
- Modular Python codebase (`src/`, `scripts/`, `tests/smoke_test.py` + `AppTest` 0 exceptions).
- Submission exporter (`scripts/export_submission.py`): verified **1,732 distinct keys**, **2 empty dates kept empty**, `YYYY-MM-DD`, zero NaNs.
- Data compliance (Data Guide p. 16): `.gitignore` blocks raw data, Parquet/CSV files, outputs, and trained `.joblib` models from Git; repo stays **private**.

### Slide 12 — Limitations, Pilot Roadmap & Impact
- Honest limitations: no non-adopters (future DISCOM targeting requires non-solar billing data), no roof geometry/irradiance, confirm `sol_inst_pack` units with utility.
- Roadmap: integrate feeder/non-adopter data (for real propensity ranking) + public weather/irradiance + pilot in one Odisha DISCOM circle with planner review.
- Keep Stage 1 impact/business-case assumptions clearly marked as **illustrative projections** (never mixed with ML results).

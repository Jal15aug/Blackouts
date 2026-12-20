# Odisha Rooftop Solar Adoption Acceleration Platform

**Odisha Energy Innovation Hackathon 2027 — Problem Statement 5**

A modular Python + Streamlit + Plotly + Scikit-learn platform combining:
1. **Leakage-Free ML Solar Generation Prediction** (`pred_solar_gen_kwh`)
2. **Household Solar Advisor** (transparent estimates + verified PM Surya Ghar CFA subsidy slabs)
3. **Anonymised DISCOM Analytics Dashboard** (real trends & holdout validation tracking)
4. **Grounded AI Solar Guidance Assistant** (optional env-var LLM + safe offline fallback)

---

## Quick Start

```powershell
# 1. Create & activate virtual environment (Python 3.12)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Stage 1) Inspect dataset
python scripts/inspect_data.py

# 4. (Stage 2) Train, tune, evaluate & save best ML model + test predictions
python -u scripts/train_model.py

# 5. (Optional) Enable LLM mode for the AI Assistant via environment variable
#    Without this, Safe Grounded Mode works offline automatically.
$env:OPENAI_API_KEY="your-key-here"

# 6. Run the web application
streamlit run app.py
```

---

## Project Structure

```text
app.py                          # Main Streamlit shell, styling & navigation
.streamlit/config.toml          # Solar-energy color theme
requirements.txt                # Pinned Python dependencies (sklearn <1.7 for Windows compatibility)
.gitignore                      # Excludes statement_5/, *.parquet, *.csv, .env, .venv/
scripts/
  inspect_data.py               # Stage 1 dataset inspection -> artifacts/stage1_inspection.json
  train_model.py                # Stage 2 training, 5-fold GroupKFold tuning & test scoring
src/
  features.py                   # 51 leakage-free features (excludes all withheld target columns)
  metrics.py                    # WAPE, MAE, RMSE, R², active-vs-zero breakdowns
  predict.py                    # Reusable load_model_bundle() & predict_generation()
  data_loader.py                # Cached Streamlit loaders with consumer anonymisation
  solar_advisor.py              # Transparent household calculator + verified PM Surya Ghar CFA
  ai_assistant.py               # Grounded guidance assistant (LLM optional, safe fallback)
  pages/
    landing.py                  # Dashboard Overview
    household_advisor.py        # Household Solar Advisor
    discom_analytics.py         # DISCOM Analytics Dashboard
    ai_assistant_page.py        # AI Solar Guidance Assistant
    model_performance.py        # Model Performance + live single/batch ML scorer
models/
  best_model.joblib             # Saved best pipeline bundle
  model_metrics.json            # Actual CV & validation metrics (no raw consumer rows)
tests/
  smoke_test.py                 # End-to-end automated verification
```

---

## ML Pipeline & Actual Results

Dataset (`statement_5/rooftop_solar_monthly.parquet`, kept local and out of Git):
- **Train**: 8,308 raw rows (8,306 after dropping 2 exact duplicates), 770 consumers
- **Val**: 1,800 rows, 166 consumers (holdout evaluation)
- **Test**: 1,761 rows, 164 consumers (**2 empty `pstng_date_new` rows preserved as empty**)
- **Zero consumer overlap** across splits; withheld columns (`tot_sol_gen_units_kwh`, `tot_sol_gen_units_kvh`, `gross_cons_units`) are strictly excluded.

Selected strictly by **lowest 5-fold `GroupKFold` (`cons_code`) CV WAPE on `train/`**:

| Model | CV WAPE % | CV MAE (kWh) | Val WAPE % | Val MAE (kWh) | Val R² |
|---|---:|---:|---:|---:|---:|
| Baseline: Train Mean | 144.17% | 96.75 | 144.13% | 94.47 | -0.000 |
| Baseline: Export Only | 43.74% | 29.35 | 44.33% | 29.06 | 0.657 |
| **Random Forest** *(selected)* | **13.12%** | **8.80** | 18.59% | 12.19 | 0.845 |
| Gradient Boosting (`huber`) | 13.39% | 8.98 | 18.60% | 12.19 | 0.842 |
| Two-Stage Gradient Boosting | 13.34% | 8.95 | 17.29% | 11.33 | 0.857 |

---

## Data Privacy & Honesty Notes
- **Do not commit `statement_5/`**, `*.parquet`, or `*.csv` files (enforced in `.gitignore`).
- **ML vs Estimates**: ML predicts billing-period generation from *existing* net-meter data. Prospective household economics are clearly marked **illustrative estimates** with user-editable assumptions.
- **Subsidy source**: Central Financial Assistance (CFA) slabs use verified **PM Surya Ghar: Muft Bijli Yojana** values (`1 kW = ₹30,000`, `2 kW = ₹60,000`, `3–10 kW = ₹78,000 cap`). No Odisha state top-up is assumed.
- **No non-adopter claims**: The dataset only includes existing solar consumers; DISCOM dashboards explicitly note this scope.
- **No secrets in code**: Optional `OPENAI_API_KEY` is read solely from the runtime environment.

---

## 3-Minute Hackathon Jury Demo Flow

1. **0:00–0:35 — Dashboard Overview**: Highlight problem, 1,100 consumers / 11,869 bills, **13.12% CV WAPE** (vs 43.74% export-only & 144.17% mean baseline), and test predictions check (`2` empty dates preserved).
2. **0:35–1:15 — Model Performance**: Show baseline comparison bar chart, top features (`tot_exp_units_kwh`, load ratios, pre-solar history), actual vs predicted scatter, and honest error breakdown (3 outlier validation accounts driving the CV–val gap). Briefly run one live single-bill prediction.
3. **1:15–1:55 — DISCOM Analytics**: Filter by circle, show monthly generation/export rollout spike in mid-2026 and monthly aggregate actual vs predicted curve. Note strict anonymisation and existing-solar-only scope.
4. **1:55–2:35 — Household Solar Advisor**: Set `300 kWh/mo`, `₹6/kWh`, `3 kW`, show monthly generation profile, 10-year payback curve, and verified ₹78,000 PM Surya Ghar CFA slab while pointing out editable assumptions.
5. **2:35–3:00 — AI Solar Assistant**: Click *"Explain my estimated monthly savings and payback period"* and *"What PM Surya Ghar subsidy am I eligible for?"* to demonstrate grounded, hallucination-free answers working even with zero API key.

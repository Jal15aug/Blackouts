# 3-Minute Demo Video Script — Team: The Blackouts

**Total target length:** 2:55 – 3:00  
**Preparation before recording:**
1. Double-click `run_app.bat` (or run `.venv\Scripts\streamlit.exe run app.py`).
2. Open `http://localhost:8501` in Chrome/Edge at 100% zoom, full-screen (`F11`).
3. Do a quick screen-record test (OBS / Windows Game Bar `Win+G` / Loom / Zoom).
4. Close personal tabs and keep terminal hidden.

---

### [0:00 – 0:30] Landing Overview — Problem & Headline Result
- **Screen:** `🏠 Dashboard Overview`
- **Say:**
  > "Hello jury! We are **The Blackouts** from Adani University, presenting **Problem 5: the Rooftop Solar Adoption Acceleration Platform**. In Odisha, households hesitate because flat solar calculators overpromise savings, and DISCOMs lack trustworthy analytics. Using all **11,869 billing records from 1,100 solar consumers**, our leakage-free ML model predicts billing-period solar generation at **13.12% cross-validation WAPE** and **18.59% holdout validation WAPE**, with our submission pipeline preserving the exact **1,732 distinct test keys** and **2 empty dates** required by the Data Guide."

### [0:30 – 1:15] Model Performance — Real Experiments & Honesty
- **Screen:** Click `📈 Model Performance`, scroll from KPIs → bar chart → scatter → live prediction form.
- **Say:**
  > "On the Model Performance page, we compare our models against **three real baselines**: the Train Mean (**144.1% WAPE**), the static **100 kWh/kWp/month** calculator (**79.81% Val WAPE** post-meter, **210.58%** raw), and an Export-Only baseline (**44.33% Val WAPE**). Our **Random Forest** selected strictly by 5-fold consumer-grouped CV achieves **13.12% CV WAPE** and **8.80 kWh MAE**, while **Two-Stage Gradient Boosting** reaches **17.29% Val WAPE** and **0.857 R²** by handling the 70% zero-inflation cleanly. Notice the red line at **7%**—the official irreducible floor from repeated keys. We also honestly show that 3 outlier validation accounts drive most of the CV-to-Val gap, and here is a live prediction running straight from our saved model."
- **Action:** Click **Predict Generation (ML Model)** once.

### [1:15 – 1:55] DISCOM Analytics — Anonymised Insights
- **Screen:** Click `📊 DISCOM Analytics`, hover over the monthly rollout chart, switch to **By Circle**, scroll to **Actual vs Predicted**.
- **Say:**
  > "For DISCOM planners, this dashboard is **strictly anonymised**—no raw consumer IDs or invented locations. You can filter across all 5 Odisha circles and clearly see the mid-2026 net-meter rollout spike: active solar bills jump from **3 in May 2026 to 750 in June 2026**. Below, the aggregate actual-versus-predicted curve tracks monthly validation closely. We also transparently flag that this dataset contains only *existing* solar consumers, so we never claim non-adopter propensity scores we cannot support."

### [1:55 – 2:30] Household Solar Advisor — Verified OERC Slabs & Subsidies
- **Screen:** Click `☀️ Household Solar Advisor`. Keep `300 kWh/mo`, `OERC 4-Slab Domestic`, `3 kW`. Click **10-Year Payback** and **Subsidy & Assumptions** tabs.
- **Say:**
  > "For households, we clearly badge prospective outputs as **illustrative estimates—separate from our ML model**. Using verified **OERC 2025–2026 4-slab domestic energy charges**—₹2.90 to ₹6.10 per unit—and verified **PM Surya Ghar central subsidies** capped at **₹78,000 for 3 kW**, a household using 300 kWh/month sees its estimated energy bill drop sharply, alongside an editable 10-year payback view. Every assumption is visible and editable, and no unverified state top-up is assumed."

### [2:30 – 3:00] AI Solar Assistant & Close
- **Screen:** Click `🤖 AI Solar Assistant`. Click *"Explain my estimated monthly savings and payback period."* and *"What PM Surya Ghar subsidy am I eligible for?"*.
- **Say:**
  > "Finally, our **read-only AI Guidance Assistant** explains savings, payback, sizing, and subsidies grounded strictly in the session's calculated outputs and verified rules—never hallucinating numbers and running offline in Safe Grounded Mode even without an API key. Thank you—we're The Blackouts, ready for your questions!"

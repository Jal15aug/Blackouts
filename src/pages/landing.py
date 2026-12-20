"""Landing Dashboard page — clean jury-ready overview."""

from __future__ import annotations

import streamlit as st

from src.data_loader import load_model_metrics, load_test_summary


def render() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">ODISHA ENERGY INNOVATION HACKATHON 2027 · PROBLEM 5</div>
            <h1>Rooftop Solar Adoption Acceleration Platform</h1>
            <p class="hero-sub">
                Combining leakage-free ML solar generation forecasting, transparent household economics,
                anonymised DISCOM analytics, and a grounded guidance assistant.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        metrics = load_model_metrics()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    ds = metrics["data_summary"]
    sel = metrics["selected_model"]
    best = next(m for m in metrics["models"] if m["name"] == sel)
    cv_m = best["cv_metrics"]
    val_m = best["val_metrics"]
    total_consumers = ds["train_consumers"] + ds["val_consumers"] + ds["test_consumers"]
    total_rows = ds["train_rows_raw"] + ds["val_rows"] + ds["test_rows"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Solar Consumers", f"{total_consumers:,}", "train + val + test")
    with c2:
        st.metric("Total Billing Records", f"{total_rows:,}", "Oct 2025 – Sep 2026")
    with c3:
        st.metric("Best Model (CV WAPE)", f"{cv_m['wape_pct']:.2f}%", f"{sel}")
    with c4:
        st.metric("Holdout Val WAPE", f"{val_m['wape_pct']:.2f}%", f"MAE {val_m['mae']:.2f} kWh · R² {val_m['r2']:.3f}")

    st.markdown("### Platform Modules")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(
            """
            <div class="module-card">
                <div class="module-tag tag-estimate">ESTIMATES + VERIFIED SUBSIDY</div>
                <h3>Household Solar Advisor</h3>
                <p>Enter monthly consumption, tariff, and capacity to view estimated generation,
                monthly/yearly savings, payback, and verified PM Surya Ghar central subsidy slabs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="module-card">
                <div class="module-tag tag-ml">ANONYMISED UTILITY DATA</div>
                <h3>DISCOM Analytics</h3>
                <p>Explore monthly and seasonal solar trends across 5 Odisha circles, active vs pre-solar
                adoption rollout, and actual vs predicted validation accuracy.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_c:
        st.markdown(
            """
            <div class="module-card">
                <div class="module-tag tag-ai">GROUNDED GUIDANCE</div>
                <h3>AI Solar Assistant</h3>
                <p>Ask questions about ML metrics, savings, payback, sizing, and subsidies. Uses only
                calculated app results and verified rules—never invents numbers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Data Integrity & Transparency Summary")
    t1, t2 = st.columns([3, 2])
    with t1:
        st.info(
            "**Strict separation of ML vs Estimates**\n"
            "- **ML Model (`pred_solar_gen_kwh`)**: Trained on `train/` (770 consumers), tuned via 5-fold "
            "`GroupKFold` by `cons_code`, evaluated on holdout `val/` (166 consumers). Uses only "
            "test-available billing features; `tot_sol_gen_units_kwh`, `tot_sol_gen_units_kvh`, and "
            "`gross_cons_units` are strictly withheld.\n"
            "- **Household Advisor**: Prospective generation and savings are clearly labeled **illustrative "
            "estimates** because the dataset contains no roof geometry, irradiance, tariff rupees, or non-adopters."
        )
    with t2:
        ts = load_test_summary()
        if ts:
            st.success(
                f"**Submission-Ready Predictions (`outputs/TEAMID_S5_predictions.csv`)**\n"
                f"- Raw test rows scored: **{ts['rows']:,}** (`{ds['test_consumers']}` consumers)\n"
                f"- Distinct keys exported: **{ds.get('test_distinct_keys', 1732):,}** (one row per key)\n"
                f"- Empty `pstng_date_new` kept empty: **{ts['empty_dates']}**\n"
                f"- Predicted range: **{ts['min_pred']:.2f} – {ts['max_pred']:.2f} kWh**"
            )
        else:
            st.warning("Test predictions file not found. Run `scripts/train_model.py`.")

    st.caption(
        "Use the sidebar to switch between modules. Dataset files stay local and are excluded from Git via `.gitignore`."
    )

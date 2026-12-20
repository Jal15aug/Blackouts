"""Household Solar Advisor page — transparent estimates + verified CFA subsidy."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.solar_advisor import AdvisorInputs, calculate_solar_estimate

ODISHA_CIRCLES = [
    "Bhubaneswar (Circle I)",
    "Bhubaneswar (Circle II)",
    "Cuttack",
    "Paradeep",
    "Dhenkanal",
    "Other Odisha Location",
]


def render() -> None:
    st.markdown(
        '<div class="page-header"><h2>Household Solar Advisor</h2>'
        '<p>Transparent savings, sizing, payback, and verified PM Surya Ghar central subsidy estimates. '
        '<span class="inline-badge-est">ILLUSTRATIVE ESTIMATE — NOT AN ML PREDICTION</span></p></div>',
        unsafe_allow_html=True,
    )

    st.info(
        "**Honesty notice:** Our hackathon ML model predicts generation from *existing* solar meter "
        "readings (`tot_exp_units_kwh`, `tot_imp_units_kwh`, etc.). For prospective households without "
        "solar meters, this advisor uses **user-editable engineering & cost assumptions** plus "
        "**verified PM Surya Ghar central subsidy slabs**."
    )

    col_in, col_out = st.columns([1.05, 1.95], gap="large")

    with col_in:
        st.markdown("### Your Household Inputs")
        monthly_kwh = st.number_input(
            "Monthly Electricity Consumption (kWh)",
            min_value=0.0,
            max_value=5000.0,
            value=300.0,
            step=25.0,
        )
        category = st.selectbox("Consumer Category", ["Residential", "Commercial / Other"])
        if category == "Residential":
            tariff_choice = st.radio(
                "Tariff Mode",
                ["OERC 4-Slab Domestic (₹2.90–₹6.10)", "Custom Flat Rate"],
                horizontal=False,
            )
            use_oerc = tariff_choice.startswith("OERC")
        else:
            use_oerc = False

        if use_oerc:
            tariff = 0.0
            st.caption("Slabs: 0–50 @ ₹2.90 · 51–200 @ ₹4.70 · 201–400 @ ₹5.70 · 401+ @ ₹6.10/kWh (energy charge only).")
        else:
            tariff = st.number_input(
                "Electricity Tariff (₹ / kWh)",
                min_value=0.0,
                max_value=20.0,
                value=6.0,
                step=0.25,
                help="Enter your effective unit rate from your DISCOM bill.",
            )
        location = st.selectbox("Location / Circle", ODISHA_CIRCLES)
        capacity_kw = st.slider(
            "Proposed Solar System Capacity (kW)",
            min_value=0.5,
            max_value=10.0,
            value=3.0,
            step=0.5,
        )

        with st.expander("Editable Assumptions (Engineering & Cost)"):
            specific_yield = st.number_input(
                "Estimated Specific Yield (kWh / kWp / month)",
                min_value=60.0,
                max_value=180.0,
                value=120.0,
                step=5.0,
                help="Typical illustrative rule-of-thumb; not derived from site irradiance data.",
            )
            cost_per_kw = st.number_input(
                "Installed System Cost (₹ / kW)",
                min_value=25_000.0,
                max_value=120_000.0,
                value=60_000.0,
                step=2_500.0,
                help="Verify actual turnkey quotes with empanelled vendors.",
            )
            export_rate = st.number_input(
                "Excess Export Rate (₹ / kWh, 0 = match retail tariff)",
                min_value=0.0,
                max_value=15.0,
                value=0.0,
                step=0.25,
            )

    inputs = AdvisorInputs(
        monthly_consumption_kwh=monthly_kwh,
        tariff_inr_per_kwh=tariff,
        location_circle=location,
        capacity_kw=capacity_kw,
        consumer_category=category,
        specific_yield_kwh_per_kw_month=specific_yield,
        system_cost_inr_per_kw=cost_per_kw,
        export_tariff_inr_per_kwh=export_rate,
        tariff_mode="oerc_slabs" if use_oerc else "flat",
    )
    res = calculate_solar_estimate(inputs)
    # Persist latest calculation for AI Assistant grounding
    st.session_state["advisor_result"] = res

    with col_out:
        if not res["ok"]:
            st.warning(
                "Cannot calculate estimates yet. Please provide positive values for: "
                + ", ".join(res["missing_inputs"])
            )
            return

        out = res["outputs"]
        st.markdown("### Estimated Solar Outcomes *(Illustrative)*")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Est. Generation",
            f"{out['est_monthly_gen_kwh']:.0f} kWh/mo",
            f"{out['est_yearly_gen_kwh']:,.0f} kWh/yr",
        )
        k2.metric(
            "Est. Savings",
            f"₹{out['est_monthly_savings_inr']:,.0f}/mo",
            f"₹{out['est_yearly_savings_inr']:,.0f}/yr",
        )
        st.caption(
            f"Energy bill estimate: **₹{out['bill_before_inr']:,.0f}/mo** before solar → "
            f"**₹{out['bill_after_inr']:,.0f}/mo** after solar *(excl. fixed charges/duty)* · "
            f"{res['inputs']['tariff_label']}"
        )
        k3.metric(
            "Central CFA Subsidy",
            f"₹{out['central_subsidy_inr']:,.0f}",
            f"Net cost ₹{out['net_system_cost_inr']:,.0f}",
        )
        pb_label = f"{out['payback_years']} yrs" if out["payback_years"] is not None else "N/A"
        k4.metric(
            "Simple Payback",
            pb_label,
            f"~{out['bill_coverage_pct']:.0f}% usage offset",
        )

        # Guidance callout on sizing
        rec = out["recommended_capacity_kw"]
        if abs(capacity_kw - rec) >= 1.0:
            st.caption(
                f"💡 Rule-of-thumb sizing for **{monthly_kwh:.0f} kWh/mo** at {specific_yield:.0f} kWh/kWp/mo "
                f"is **~{rec:.1f} kW** (currently viewing **{capacity_kw:.1f} kW**)."
            )

        tab_gen, tab_pay, tab_sub = st.tabs(["Monthly Generation Profile", "10-Year Payback", "Subsidy & Assumptions"])
        with tab_gen:
            mp_df = pd.DataFrame(res["monthly_profile"])
            fig_mp = go.Figure()
            fig_mp.add_bar(
                x=mp_df["month"],
                y=mp_df["est_generation_kwh"],
                name="Est. Solar Generation (kWh)",
                marker_color="#D97706",
            )
            fig_mp.add_scatter(
                x=mp_df["month"],
                y=mp_df["consumption_kwh"],
                mode="lines+markers",
                name="Monthly Consumption (kWh)",
                line=dict(color="#0F172A", width=2.5, dash="dash"),
            )
            fig_mp.update_layout(
                height=330,
                margin=dict(t=35, b=20, l=20, r=20),
                title="Illustrative Monthly Solar Generation vs Consumption",
                yaxis_title="kWh",
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_mp, width="stretch")

        with tab_pay:
            cf_df = pd.DataFrame(res["cashflow_10y"])
            fig_cf = px.line(
                cf_df,
                x="year",
                y=["cumulative_savings_inr", "net_cost_inr"],
                labels={
                    "value": "₹ (INR)",
                    "year": "Years After Installation",
                    "variable": "",
                },
                color_discrete_map={
                    "cumulative_savings_inr": "#0D9488",
                    "net_cost_inr": "#DC2626",
                },
                title="Cumulative Savings vs Net System Cost (Illustrative, 10 Years)",
            )
            fig_cf.for_each_trace(
                lambda t: t.update(
                    name="Cumulative Savings" if t.name == "cumulative_savings_inr" else "Net Cost (after CFA)"
                )
            )
            fig_cf.update_layout(height=330, margin=dict(t=35, b=20, l=20, r=20), legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig_cf, width="stretch")

        with tab_sub:
            sub = res["subsidy_info"]
            st.markdown(f"**{sub['scheme']}** *(Verified Central Financial Assistance)*")
            st.dataframe(
                pd.DataFrame(sub["slabs"]).rename(
                    columns={"capacity": "Residential Capacity", "cfa_inr": "Central Subsidy (₹)"}
                ),
                width="stretch",
                hide_index=True,
            )
            st.warning(sub["state_topup_note"])
            st.markdown("**Active Assumptions**")
            for item in res["assumptions"]:
                st.markdown(f"- {item}")
            st.caption(f"Source: {sub['source']}")

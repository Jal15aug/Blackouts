"""DISCOM Analytics Dashboard — strictly anonymised utility insights."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_combined_dataset, load_model_metrics, load_val_predictions


def render() -> None:
    st.markdown(
        '<div class="page-header"><h2>DISCOM Analytics Dashboard</h2>'
        '<p>Anonymised insights for utility planners across labeled splits (<code>train/</code> + <code>val/</code>). '
        'Raw consumer identifiers are masked; no locations are fabricated.</p></div>',
        unsafe_allow_html=True,
    )

    df = load_combined_dataset()
    if df is None:
        st.error("Dataset files not found in `statement_5/`. Please verify dataset path.")
        return

    st.info(
        "**Data scope note:** This dataset contains **only existing rooftop-solar consumers** "
        "(mostly `DOM_OTH`, 1Ph). It does **not** include non-adopters, roof area, or GPS locations—"
        "summaries reflect active solar accounts only."
    )

    # Sidebar / inline filters
    circles = sorted(df["circle"].unique())
    f1, f2, f3 = st.columns([2, 1.5, 1.5])
    with f1:
        sel_circles = st.multiselect("Filter by Circle", circles, default=circles)
    with f2:
        active_only = st.checkbox("Active Solar Bills Only (`gen > 0`)", value=False)
    with f3:
        split_filter = st.selectbox("Split", ["train + val", "train", "val"])

    filtered = df[df["circle"].isin(sel_circles)].copy()
    if split_filter != "train + val":
        filtered = filtered[filtered["split"] == split_filter]
    if active_only:
        filtered = filtered[filtered["tot_sol_gen_units_kwh"] > 0]

    if filtered.empty:
        st.warning("No records match the current filters.")
        return

    n_consumers = int(filtered["anon_id"].nunique())
    n_records = int(len(filtered))
    total_gen = float(filtered["tot_sol_gen_units_kwh"].sum())
    total_exp = float(filtered["tot_exp_units_kwh"].sum())
    active_rows = int((filtered["tot_sol_gen_units_kwh"] > 0).sum())
    active_share = (active_rows / n_records * 100.0) if n_records else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Unique Solar Consumers", f"{n_consumers:,}", f"{n_records:,} billing rows")
    k2.metric("Total Solar Generation", f"{total_gen:,.0f} kWh", "reported in selection")
    k3.metric("Total Grid Export", f"{total_exp:,.0f} kWh", "net-meter export")
    k4.metric("Active Gen Bills", f"{active_rows:,}", f"{active_share:.1f}% of rows")

    # Monthly trend (exclude NaT month)
    dated = filtered[filtered["pstng_date_new"].notna()].copy()
    monthly = (
        dated.groupby("pstng_month", as_index=False)
        .agg(
            total_gen_kwh=("tot_sol_gen_units_kwh", "sum"),
            total_exp_kwh=("tot_exp_units_kwh", "sum"),
            total_imp_kwh=("tot_imp_units_kwh", "sum"),
            active_bills=("tot_sol_gen_units_kwh", lambda s: int((s > 0).sum())),
            total_bills=("tot_sol_gen_units_kwh", "count"),
        )
        .sort_values("pstng_month")
    )
    monthly["mean_active_gen_kwh"] = (
        monthly["total_gen_kwh"] / monthly["active_bills"].replace(0, pd.NA)
    ).fillna(0.0)

    c_l, c_r = st.columns(2)
    with c_l:
        fig_m = go.Figure()
        fig_m.add_bar(
            x=monthly["pstng_month"],
            y=monthly["total_gen_kwh"],
            name="Total Generation (kWh)",
            marker_color="#D97706",
        )
        fig_m.add_bar(
            x=monthly["pstng_month"],
            y=monthly["total_exp_kwh"],
            name="Total Export (kWh)",
            marker_color="#0D9488",
        )
        fig_m.update_layout(
            barmode="group",
            height=360,
            margin=dict(t=45, b=20, l=20, r=20),
            title="Monthly Generation vs Grid Export",
            xaxis_title="Billing Month",
            yaxis_title="kWh",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_m, width="stretch")

    with c_r:
        fig_roll = go.Figure()
        fig_roll.add_scatter(
            x=monthly["pstng_month"],
            y=monthly["active_bills"],
            mode="lines+markers",
            name="Active Solar Bills (gen > 0)",
            line=dict(color="#D97706", width=2.5),
        )
        fig_roll.add_scatter(
            x=monthly["pstng_month"],
            y=monthly["total_bills"],
            mode="lines+markers",
            name="Total Billing Rows",
            line=dict(color="#0F172A", width=2, dash="dot"),
        )
        fig_roll.update_layout(
            height=360,
            margin=dict(t=45, b=20, l=20, r=20),
            title="Solar Generation Rollout by Billing Month",
            xaxis_title="Billing Month",
            yaxis_title="Number of Bills",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_roll, width="stretch")

    # Circle & Division summaries
    st.markdown("### Circle & Division Summaries *(Anonymised)*")
    t_circle, t_div, t_cat = st.tabs(["By Circle", "Top Divisions", "Tariff & Phase Mix"])

    with t_circle:
        cir = (
            filtered.groupby("circle", as_index=False)
            .agg(
                consumers=("anon_id", "nunique"),
                bills=("anon_id", "count"),
                active_bills=("tot_sol_gen_units_kwh", lambda s: int((s > 0).sum())),
                total_gen_kwh=("tot_sol_gen_units_kwh", "sum"),
                total_exp_kwh=("tot_exp_units_kwh", "sum"),
            )
            .sort_values("total_gen_kwh", ascending=False)
        )
        cir["avg_gen_per_active_bill"] = (
            cir["total_gen_kwh"] / cir["active_bills"].replace(0, pd.NA)
        ).fillna(0.0).round(1)
        cir["total_gen_kwh"] = cir["total_gen_kwh"].round(1)
        cir["total_exp_kwh"] = cir["total_exp_kwh"].round(1)

        col_c1, col_c2 = st.columns([1.2, 1.3])
        with col_c1:
            fig_c = px.bar(
                cir,
                x="total_gen_kwh",
                y="circle",
                orientation="h",
                color="consumers",
                color_continuous_scale="YlOrBr",
                title="Total Solar Generation by Circle (kWh)",
            )
            fig_c.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20), yaxis_title="")
            st.plotly_chart(fig_c, width="stretch")
        with col_c2:
            st.dataframe(
                cir.rename(columns={
                    "circle": "Circle",
                    "consumers": "Consumers",
                    "bills": "Bills",
                    "active_bills": "Active Bills",
                    "total_gen_kwh": "Total Gen (kWh)",
                    "total_exp_kwh": "Total Export (kWh)",
                    "avg_gen_per_active_bill": "Avg Active Gen (kWh)",
                }),
                width="stretch",
                hide_index=True,
            )

    with t_div:
        div_df = (
            filtered.groupby(["circle", "division"], as_index=False)
            .agg(
                consumers=("anon_id", "nunique"),
                active_bills=("tot_sol_gen_units_kwh", lambda s: int((s > 0).sum())),
                total_gen_kwh=("tot_sol_gen_units_kwh", "sum"),
                total_exp_kwh=("tot_exp_units_kwh", "sum"),
            )
            .sort_values("total_gen_kwh", ascending=False)
            .head(15)
        )
        div_df["total_gen_kwh"] = div_df["total_gen_kwh"].round(1)
        div_df["total_exp_kwh"] = div_df["total_exp_kwh"].round(1)
        st.dataframe(div_df, width="stretch", hide_index=True)

    with t_cat:
        cm1, cm2 = st.columns(2)
        with cm1:
            cat = filtered.groupby("ucrate_cat", as_index=False).agg(consumers=("anon_id", "nunique"))
            fig_cat = px.pie(cat, values="consumers", names="ucrate_cat", title="Consumers by Tariff Category", hole=0.45)
            fig_cat.update_layout(height=300, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_cat, width="stretch")
        with cm2:
            ph = filtered.groupby("phase_supply_type", as_index=False).agg(consumers=("anon_id", "nunique"))
            fig_ph = px.pie(ph, values="consumers", names="phase_supply_type", title="Consumers by Phase Supply", hole=0.45)
            fig_ph.update_layout(height=300, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_ph, width="stretch")

    # Validation actual vs predicted summary inside DISCOM view
    vp = load_val_predictions()
    metrics = load_model_metrics()
    if vp is not None:
        st.markdown("### Holdout Validation Tracking: Monthly Actual vs Predicted (`val/`)")
        vp_f = vp[(vp["circle"].isin(sel_circles)) & (vp["pstng_date_new"].notna())]
        if not vp_f.empty:
            vm = (
                vp_f.groupby("pstng_month", as_index=False)
                .agg(
                    actual_kwh=("tot_sol_gen_units_kwh", "sum"),
                    predicted_kwh=("pred_solar_gen_kwh", "sum"),
                )
                .sort_values("pstng_month")
            )
            fig_vp = go.Figure()
            fig_vp.add_scatter(
                x=vm["pstng_month"], y=vm["actual_kwh"], mode="lines+markers",
                name="Actual Total Generation (kWh)", line=dict(color="#0F172A", width=2.5),
            )
            fig_vp.add_scatter(
                x=vm["pstng_month"], y=vm["predicted_kwh"], mode="lines+markers",
                name=f"Predicted ({metrics['selected_model']})", line=dict(color="#D97706", width=2.5, dash="dash"),
            )
            fig_vp.update_layout(
                height=340,
                margin=dict(t=40, b=20, l=20, r=20),
                title="Monthly Aggregate Actual vs Predicted Generation on Validation Set",
                xaxis_title="Billing Month",
                yaxis_title="kWh",
                legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_vp, width="stretch")

        sel = metrics["selected_model"]
        best = next(m for m in metrics["models"] if m["name"] == sel)
        st.caption(
            f"Overall holdout validation metrics (`{sel}`, all circles): "
            f"WAPE = **{best['val_metrics']['wape_pct']:.2f}%**, "
            f"MAE = **{best['val_metrics']['mae']:.2f} kWh**, "
            f"R² = **{best['val_metrics']['r2']:.3f}**."
        )

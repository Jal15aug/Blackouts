"""Leakage-free feature engineering for rooftop solar monthly generation.

Strictly uses only columns present in test/rooftop_solar_monthly.parquet.
Never reads target columns (tot_sol_gen_units_kwh, tot_sol_gen_units_kvh,
gross_cons_units). Preserves input row order and keeps missing pstng_date_new
untouched in source data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Columns that MUST NEVER be used as model features
FORBIDDEN_COLS = (
    "tot_sol_gen_units_kwh",
    "tot_sol_gen_units_kvh",
    "gross_cons_units",
)

NUMERIC_FEATURES = [
    # Energy readings (current bill period)
    "tot_imp_units_kwh",
    "tot_imp_units_kvh",
    "tot_exp_units_kwh",
    "tot_exp_units_kvh",
    "exp_gt_0",
    "log_exp_kwh",
    "log_imp_kwh",
    "exp_to_imp_ratio",
    "net_imp_minus_exp",
    "has_imp_kvh",
    "has_exp_kvh",
    # Connection & load
    "volt_lvl",
    "new_kva_kw_load_md",
    "bill_load",
    "sanc_load",
    "load_ratio_bill_sanc",
    "sol_inst_pack_clean",
    "sol_inst_pack_is_zero",
    "exp_per_bill_load",
    "exp_per_sanc_load",
    "exp_per_sol_pack",
    # Dates & meter lifecycle (safe calendar / relative timing)
    "pstng_date_missing",
    "pstng_month",
    "pstng_day",
    "pstng_month_sin",
    "pstng_month_cos",
    "pstng_dayofyear",
    "days_since_net_meter",
    "days_since_gen_meter",
    "pstng_on_or_after_net_meter",
    "pstng_on_or_after_gen_meter",
    "gen_meter_missing",
    "net_meter_missing",
    # Route/portion markers
    "mru_has_sol",
    "portion_has_sol",
    # Same-consumer non-target history (uses only test-available readings)
    "cons_presolar_imp_median",
    "cons_presolar_imp_mean",
    "cons_presolar_count",
    "cons_imp_max",
    "cons_exp_max",
    "cons_exp_nonzero_count",
    "cons_sol_bill_count",
    "imp_drop_from_presolar",
    "net_cons_proxy_diff",
    "imp_vs_cons_max",
    "exp_vs_cons_max",
    "is_solar_active_signal",
]

CATEGORICAL_FEATURES = [
    "circle",
    "division",
    "ucrate_cat",
    "phase_supply_type",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-free feature matrix from a split or consumer batch DataFrame.

    All consumer-level aggregations use ONLY non-target columns present in
    test/ (tot_imp_units_kwh, tot_exp_units_kwh, dates, mru, portion), computed
    strictly within the provided DataFrame so no information crosses between
    train/val/test splits.
    """
    out = pd.DataFrame(index=df.index)

    # Energy readings
    imp = pd.to_numeric(df["tot_imp_units_kwh"], errors="coerce").fillna(0.0)
    imp_kvh = pd.to_numeric(df["tot_imp_units_kvh"], errors="coerce").fillna(0.0)
    exp = pd.to_numeric(df["tot_exp_units_kwh"], errors="coerce").fillna(0.0)
    exp_kvh = pd.to_numeric(df["tot_exp_units_kvh"], errors="coerce").fillna(0.0)

    out["tot_imp_units_kwh"] = imp
    out["tot_imp_units_kvh"] = imp_kvh
    out["tot_exp_units_kwh"] = exp
    out["tot_exp_units_kvh"] = exp_kvh
    out["exp_gt_0"] = (exp > 0).astype(float)
    out["log_exp_kwh"] = np.log1p(np.clip(exp, 0.0, None))
    out["log_imp_kwh"] = np.log1p(np.clip(imp, 0.0, None))
    out["exp_to_imp_ratio"] = np.where(imp > 0, exp / imp, 0.0)
    out["net_imp_minus_exp"] = imp - exp
    out["has_imp_kvh"] = (imp_kvh > 0).astype(float)
    out["has_exp_kvh"] = (exp_kvh > 0).astype(float)

    # Connection & load
    volt = pd.to_numeric(df["volt_lvl"], errors="coerce")
    new_md = pd.to_numeric(df["new_kva_kw_load_md"], errors="coerce")
    bill_load = pd.to_numeric(df["bill_load"], errors="coerce")
    sanc_load = pd.to_numeric(df["sanc_load"], errors="coerce")
    sol_pack = pd.to_numeric(df["sol_inst_pack"], errors="coerce").fillna(0.0)

    out["volt_lvl"] = volt
    out["new_kva_kw_load_md"] = new_md
    out["bill_load"] = bill_load
    out["sanc_load"] = sanc_load
    out["load_ratio_bill_sanc"] = np.where(sanc_load > 0, bill_load / sanc_load, np.nan)
    out["sol_inst_pack_is_zero"] = (sol_pack <= 0).astype(float)
    out["sol_inst_pack_clean"] = np.where(sol_pack > 0, sol_pack, np.nan)
    out["exp_per_bill_load"] = np.where(bill_load > 0, exp / bill_load, np.nan)
    out["exp_per_sanc_load"] = np.where(sanc_load > 0, exp / sanc_load, np.nan)
    out["exp_per_sol_pack"] = np.where(sol_pack > 0, exp / sol_pack, np.nan)

    # Dates & meter lifecycle
    pstng_dt = pd.to_datetime(df["pstng_date_new"], errors="coerce")
    net_dt = pd.to_datetime(df["net_sol_met_date"], errors="coerce")
    gen_dt = pd.to_datetime(df["gen_sol_met_date"], errors="coerce")

    out["pstng_date_missing"] = pstng_dt.isna().astype(float)
    out["net_meter_missing"] = net_dt.isna().astype(float)
    out["gen_meter_missing"] = gen_dt.isna().astype(float)

    month = pstng_dt.dt.month
    out["pstng_month"] = month.astype(float)
    out["pstng_day"] = pstng_dt.dt.day.astype(float)
    out["pstng_dayofyear"] = pstng_dt.dt.dayofyear.astype(float)
    out["pstng_month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["pstng_month_cos"] = np.cos(2 * np.pi * month / 12.0)

    days_net = (pstng_dt - net_dt).dt.days.astype(float)
    days_gen = (pstng_dt - gen_dt).dt.days.astype(float)
    out["days_since_net_meter"] = days_net
    out["days_since_gen_meter"] = days_gen
    out["pstng_on_or_after_net_meter"] = (days_net >= 0).astype(float)
    out["pstng_on_or_after_gen_meter"] = (days_gen >= 0).astype(float)

    # Route / portion markers
    mru_str = df["mru"].fillna("").astype(str)
    portion_str = df["portion"].fillna("").astype(str)
    mru_sol = mru_str.str.contains("SOL", case=False).astype(float)
    portion_sol = portion_str.str.contains("SOL", case=False).astype(float)
    out["mru_has_sol"] = mru_sol
    out["portion_has_sol"] = portion_sol

    # Combined active solar signal (zero targets used)
    out["is_solar_active_signal"] = (
        (exp > 0) | (mru_sol > 0) | (portion_sol > 0)
    ).astype(float)

    # Same-consumer non-target history (strictly from input df, zero target leakage)
    if "cons_code" in df.columns:
        cons = df["cons_code"].astype(str)
        helper = pd.DataFrame({
            "cons": cons,
            "imp": imp,
            "exp": exp,
            "is_presolar": (days_net < 0) & (exp <= 0) & (mru_sol <= 0),
            "is_sol_bill": (exp > 0) | (mru_sol > 0),
        }, index=df.index)

        presolar_stats = (
            helper.loc[helper["is_presolar"]]
            .groupby("cons")["imp"]
            .agg(cons_presolar_imp_median="median", cons_presolar_imp_mean="mean", cons_presolar_count="count")
        )
        all_stats = (
            helper.groupby("cons")
            .agg(
                cons_imp_max=("imp", "max"),
                cons_exp_max=("exp", "max"),
                cons_exp_nonzero_count=("exp", lambda s: int((s > 0).sum())),
                cons_sol_bill_count=("is_sol_bill", "sum"),
            )
        )

        out["cons_presolar_imp_median"] = cons.map(presolar_stats["cons_presolar_imp_median"]).astype(float)
        out["cons_presolar_imp_mean"] = cons.map(presolar_stats["cons_presolar_imp_mean"]).astype(float)
        out["cons_presolar_count"] = cons.map(presolar_stats["cons_presolar_count"]).fillna(0.0).astype(float)
        out["cons_imp_max"] = cons.map(all_stats["cons_imp_max"]).astype(float)
        out["cons_exp_max"] = cons.map(all_stats["cons_exp_max"]).astype(float)
        out["cons_exp_nonzero_count"] = cons.map(all_stats["cons_exp_nonzero_count"]).astype(float)
        out["cons_sol_bill_count"] = cons.map(all_stats["cons_sol_bill_count"]).astype(float)
    else:
        for col in [
            "cons_presolar_imp_median",
            "cons_presolar_imp_mean",
            "cons_imp_max",
            "cons_exp_max",
        ]:
            out[col] = np.nan
        out["cons_presolar_count"] = 0.0
        out["cons_exp_nonzero_count"] = (exp > 0).astype(float)
        out["cons_sol_bill_count"] = out["is_solar_active_signal"]

    # Physics-informed proxy: expected self-consumption = pre-solar import - (current import - export)
    presolar_med = out["cons_presolar_imp_median"]
    out["imp_drop_from_presolar"] = presolar_med - imp
    out["net_cons_proxy_diff"] = presolar_med - (imp - exp)
    out["imp_vs_cons_max"] = np.where(out["cons_imp_max"] > 0, imp / out["cons_imp_max"], np.nan)
    out["exp_vs_cons_max"] = np.where(out["cons_exp_max"] > 0, exp / out["cons_exp_max"], np.nan)

    # Categoricals
    for c in CATEGORICAL_FEATURES:
        if c in df.columns:
            out[c] = df[c].fillna("MISSING").astype(str).str.strip()
        else:
            out[c] = "MISSING"

    # Guardrail: confirm no forbidden target columns exist in output
    leaked = set(out.columns) & set(FORBIDDEN_COLS)
    if leaked:
        raise ValueError(f"Forbidden target columns leaked into features: {leaked}")

    return out[ALL_FEATURES]

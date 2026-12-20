"""Cached data and model loaders for the Streamlit platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "statement_5"
MODEL_DIR = ROOT / "models"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"


@st.cache_data(show_spinner=False)
def load_model_metrics() -> dict[str, Any]:
    path = MODEL_DIR / "model_metrics.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Model metrics not found at {path}. Run `scripts/train_model.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_val_predictions() -> pd.DataFrame | None:
    path = ARTIFACT_DIR / "val_predictions.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df["pstng_date_new"] = pd.to_datetime(df["pstng_date_new"], errors="coerce")
    df["pstng_month"] = df["pstng_date_new"].dt.to_period("M").astype(str)
    df["circle"] = df["circle"].fillna("Unknown").astype(str).str.strip()
    df["division"] = df["division"].fillna("Unknown").astype(str).str.strip()
    return df


@st.cache_data(show_spinner=False)
def load_combined_dataset() -> pd.DataFrame | None:
    """Load anonymised train + val labeled splits for DISCOM aggregate analytics.

    Never exposes raw test targets (which are withheld by organisers).
    """
    train_p = DATA_DIR / "train" / "rooftop_solar_monthly.parquet"
    val_p = DATA_DIR / "val" / "rooftop_solar_monthly.parquet"
    if not (train_p.exists() and val_p.exists()):
        return None

    tr = pd.read_parquet(train_p).assign(split="train")
    va = pd.read_parquet(val_p).assign(split="val")
    df = pd.concat([tr, va], ignore_index=True)
    df["pstng_date_new"] = pd.to_datetime(df["pstng_date_new"], errors="coerce")
    df["net_sol_met_date"] = pd.to_datetime(df["net_sol_met_date"], errors="coerce")
    df["pstng_month"] = df["pstng_date_new"].dt.to_period("M").astype(str)
    df["circle"] = df["circle"].fillna("Unknown").astype(str).str.strip()
    df["division"] = df["division"].fillna("Unknown").astype(str).str.strip()
    df["ucrate_cat"] = df["ucrate_cat"].fillna("Unknown").astype(str).str.strip()
    df["phase_supply_type"] = df["phase_supply_type"].fillna("Unknown").astype(str).str.strip()

    # Anonymised integer index per consumer (never display raw SOL codes in UI tables)
    codes = pd.Index(df["cons_code"].astype(str).unique())
    anon_map = {code: f"Consumer-{i+1:04d}" for i, code in enumerate(codes)}
    df["anon_id"] = df["cons_code"].astype(str).map(anon_map)
    return df


@st.cache_data(show_spinner=False)
def load_test_summary() -> dict[str, Any] | None:
    path = OUTPUT_DIR / "test_predictions.parquet"
    if not path.exists():
        return None
    tp = pd.read_parquet(path)
    return {
        "rows": int(len(tp)),
        "empty_dates": int(tp["pstng_date_new"].isna().sum()),
        "min_pred": float(tp["pred_solar_gen_kwh"].min()),
        "mean_pred": float(tp["pred_solar_gen_kwh"].mean()),
        "max_pred": float(tp["pred_solar_gen_kwh"].max()),
        "total_pred_kwh": float(tp["pred_solar_gen_kwh"].sum()),
    }

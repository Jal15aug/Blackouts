"""Reusable inference helpers for rooftop solar generation prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import build_features

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"


def load_model_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the saved model bundle (pipeline + metadata)."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run scripts/train_model.py first."
        )
    return joblib.load(path)


def _predict_raw(model_obj: Any, X: pd.DataFrame) -> np.ndarray:
    """Predict from either a standard sklearn estimator/pipeline or a two-stage dict."""
    if isinstance(model_obj, dict) and model_obj.get("type") == "two_stage":
        clf = model_obj["classifier"]
        reg = model_obj["regressor"]
        p_pos = clf.predict_proba(X)[:, 1]
        y_pos = np.clip(reg.predict(X), 0.0, None)
        return p_pos * y_pos
    return np.asarray(model_obj.predict(X), dtype=float)


def predict_generation(
    df: pd.DataFrame,
    model_bundle: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Predict billing-period solar generation (kWh) for new records.

    Returns a copy of key columns (`cons_code`, `pstng_date_new` — preserving
    empty/NaT dates untouched) plus `pred_solar_gen_kwh` clipped >= 0.
    """
    if model_bundle is None:
        model_bundle = load_model_bundle(model_path)

    X = build_features(df)
    preds = _predict_raw(model_bundle["model"], X)
    preds = np.clip(np.round(preds, 4), 0.0, None)

    result = pd.DataFrame(index=df.index)
    if "cons_code" in df.columns:
        result["cons_code"] = df["cons_code"]
    if "pstng_date_new" in df.columns:
        # Preserve NaT exactly as provided
        result["pstng_date_new"] = df["pstng_date_new"]
    result["pred_solar_gen_kwh"] = preds
    return result


def predict_submission_keys(
    df: pd.DataFrame,
    model_bundle: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    agg: str = "mean",
) -> pd.DataFrame:
    """Predict and aggregate to ONE row per distinct (cons_code, pstng_date_new) key.

    Matches Data Guide p. 12 & p. 14 submission rules:
    - Exact columns: cons_code, pstng_date_new, pred_solar_gen_kwh
    - Exactly one row per distinct key (1,732 keys on official test set)
    - Keeps empty pstng_date_new (NaT) rows untouched as empty strings in CSV
    - Formats non-empty dates as YYYY-MM-DD (local IST, no timezone)
    """
    row_preds = predict_generation(df, model_bundle=model_bundle, model_path=model_path)
    if agg not in {"mean", "median", "max"}:
        raise ValueError(f"Unsupported aggregation: {agg}")

    grouped = (
        row_preds.groupby(["cons_code", "pstng_date_new"], dropna=False, as_index=False, sort=False)[
            "pred_solar_gen_kwh"
        ]
        .agg(agg)
    )
    grouped["pred_solar_gen_kwh"] = np.clip(np.round(grouped["pred_solar_gen_kwh"], 4), 0.0, None)

    # Ensure clean YYYY-MM-DD formatting while keeping NaT empty
    dt = pd.to_datetime(grouped["pstng_date_new"], errors="coerce")
    grouped["pstng_date_new"] = dt.dt.strftime("%Y-%m-%d").where(dt.notna(), "")
    return grouped[["cons_code", "pstng_date_new", "pred_solar_gen_kwh"]]


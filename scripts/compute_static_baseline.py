"""Compute the Stage 1 static 100 kWh/kWp/month calculator baseline honestly.

Adds the static baseline and official Data Guide p. 14 WAPE floor (~0.07) to
models/model_metrics.json without re-running model training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import evaluate_predictions

DATA_DIR = ROOT / "statement_5"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
TARGET_COL = "tot_sol_gen_units_kwh"


def static_pred(df: pd.DataFrame, active_only: bool) -> np.ndarray:
    cap = pd.to_numeric(df["sol_inst_pack"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pred = cap * 100.0
    if active_only:
        pstng = pd.to_datetime(df["pstng_date_new"], errors="coerce")
        net = pd.to_datetime(df["net_sol_met_date"], errors="coerce")
        active = (pstng >= net).fillna(False).to_numpy()
        pred = np.where(active, pred, 0.0)
    return np.clip(pred, 0.0, None)


def main() -> None:
    tr = pd.read_parquet(DATA_DIR / "train" / "rooftop_solar_monthly.parquet").drop_duplicates()
    va = pd.read_parquet(DATA_DIR / "val" / "rooftop_solar_monthly.parquet")

    y_tr = tr[TARGET_COL].to_numpy(dtype=float)
    y_va = va[TARGET_COL].to_numpy(dtype=float)

    # Static calculator baseline: 100 kWh/kWp/mo * sol_inst_pack (only when net meter active)
    p_tr_active = static_pred(tr, active_only=True)
    p_va_active = static_pred(va, active_only=True)
    m_tr_active = evaluate_predictions(y_tr, p_tr_active)
    m_va_active = evaluate_predictions(y_va, p_va_active)

    # Unconditional static baseline for reference
    p_va_raw = static_pred(va, active_only=False)
    m_va_raw = evaluate_predictions(y_va, p_va_raw)

    print("Static 100 kWh/kWp/mo (post-meter active):")
    print(f"  Train WAPE={m_tr_active['wape_pct']:.2f}%, MAE={m_tr_active['mae']:.2f} kWh")
    print(f"  Val   WAPE={m_va_active['wape_pct']:.2f}%, MAE={m_va_active['mae']:.2f} kWh, R2={m_va_active['r2']:.3f}")
    print("Static 100 kWh/kWp/mo (unconditional, all rows):")
    print(f"  Val   WAPE={m_va_raw['wape_pct']:.2f}%, MAE={m_va_raw['mae']:.2f} kWh, R2={m_va_raw['r2']:.3f}")

    # Measure empirical irreducible floor from duplicate (cons_code, pstng_date_new) keys on train & val
    for name, df in [("train", tr), ("val", va)]:
        grp_med = df.groupby(["cons_code", "pstng_date_new"], dropna=False)[TARGET_COL].transform("median")
        floor = float((df[TARGET_COL] - grp_med).abs().sum() / df[TARGET_COL].abs().sum() * 100.0)
        print(f"Duplicate-key irreducible WAPE floor ({name}): {floor:.2f}%")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    # Remove old copy if re-running
    models = [m for m in metrics["models"] if m["name"] != "Baseline: Static 100/kWp"]
    static_entry = {
        "name": "Baseline: Static 100/kWp",
        "kind": "baseline",
        "params": {"rule": "100 kWh/kWp/mo * sol_inst_pack if pstng_date >= net_sol_met_date else 0"},
        "cv_metrics": m_tr_active,
        "val_metrics": m_va_active,
    }
    # Insert after existing baselines
    insert_at = sum(1 for m in models if m["kind"] == "baseline")
    models.insert(insert_at, static_entry)
    metrics["models"] = models
    metrics["official_wape_floor"] = {
        "wape": 0.07,
        "wape_pct": 7.0,
        "note": (
            "Data Guide p. 14: some test (cons_code, pstng_date_new) keys repeat with different "
            "hidden values, so even a perfect model scores about 0.07 (7%) WAPE."
        ),
    }
    metrics["data_summary"]["test_distinct_keys"] = 1732
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nUpdated {METRICS_PATH}")


if __name__ == "__main__":
    main()

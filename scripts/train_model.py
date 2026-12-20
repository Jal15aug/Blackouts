"""Stage 2: Train, tune, compare, and save rooftop solar generation ML models.

Strictly follows the official consumer-aware split:
- train/: 770 consumers (used for training + 5-fold GroupKFold tuning)
- val/  : 166 consumers (holdout validation evaluation)
- test/ : 164 consumers (inference only; keeps the 2 empty pstng_date_new empty)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features
from src.metrics import evaluate_predictions, wape
from src.predict import predict_generation

DATA_DIR = ROOT / "statement_5"
MODEL_DIR = ROOT / "models"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
TARGET_COL = "tot_sol_gen_units_kwh"
RANDOM_STATE = 42


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    cat_ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(cat_ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    return list(NUMERIC_FEATURES) + cat_names


def cv_score_estimator(builder, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> dict:
    """Consumer-aware GroupKFold CV inside train/ only."""
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        model = builder()
        if isinstance(model, dict) and model.get("type") == "two_stage":
            clf, reg = model["classifier"], model["regressor"]
            y_bin = (y[tr_idx] > 0).astype(int)
            clf.fit(X.iloc[tr_idx], y_bin)
            pos_idx = tr_idx[y[tr_idx] > 0]
            reg.fit(X.iloc[pos_idx], y[pos_idx])
            p_pos = clf.predict_proba(X.iloc[va_idx])[:, 1]
            y_pos = np.clip(reg.predict(X.iloc[va_idx]), 0.0, None)
            oof[va_idx] = p_pos * y_pos
        else:
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = np.clip(model.predict(X.iloc[va_idx]), 0.0, None)
    return evaluate_predictions(y, oof)


def fit_estimator(builder, X: pd.DataFrame, y: np.ndarray):
    model = builder()
    if isinstance(model, dict) and model.get("type") == "two_stage":
        clf, reg = model["classifier"], model["regressor"]
        clf.fit(X, (y > 0).astype(int))
        pos = y > 0
        reg.fit(X.loc[pos], y[pos])
        return model
    model.fit(X, y)
    return model


def predict_fitted(model, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model, dict) and model.get("type") == "two_stage":
        p_pos = model["classifier"].predict_proba(X)[:, 1]
        y_pos = np.clip(model["regressor"].predict(X), 0.0, None)
        return np.clip(p_pos * y_pos, 0.0, None)
    return np.clip(np.asarray(model.predict(X), dtype=float), 0.0, None)


def extract_top_importances(model, top_n: int = 20) -> list[dict]:
    if isinstance(model, dict) and model.get("type") == "two_stage":
        pipe = model["regressor"]
    else:
        pipe = model
    pre = pipe.named_steps["pre"]
    est = pipe.named_steps["model"]
    if not hasattr(est, "feature_importances_"):
        return []
    names = get_feature_names(pre)
    imps = est.feature_importances_
    order = np.argsort(imps)[::-1][:top_n]
    return [
        {"feature": str(names[i]), "importance": round(float(imps[i]), 5)}
        for i in order
    ]


def main() -> None:
    print("=" * 72)
    print("STAGE 2: ML TRAINING, TUNING & EVALUATION")
    print("=" * 72)

    train_raw = pd.read_parquet(DATA_DIR / "train" / "rooftop_solar_monthly.parquet")
    val_raw = pd.read_parquet(DATA_DIR / "val" / "rooftop_solar_monthly.parquet")
    test_raw = pd.read_parquet(DATA_DIR / "test" / "rooftop_solar_monthly.parquet")

    # Drop exact duplicate rows from TRAIN only (never touch val or test)
    before = len(train_raw)
    train_clean = train_raw.drop_duplicates().reset_index(drop=True)
    dropped_dups = before - len(train_clean)
    print(f"Dropped {dropped_dups} exact duplicate rows from train ({before:,} -> {len(train_clean):,}).")
    print(f"Kept val untouched ({len(val_raw):,} rows) and test untouched ({len(test_raw):,} rows).")

    # Build leakage-free features strictly within each split
    X_train = build_features(train_clean)
    y_train = train_clean[TARGET_COL].to_numpy(dtype=float)
    groups_train = train_clean["cons_code"].astype(str).to_numpy()

    X_val = build_features(val_raw)
    y_val = val_raw[TARGET_COL].to_numpy(dtype=float)

    print(f"Feature matrix shape: X_train={X_train.shape}, X_val={X_val.shape}")

    results: list[dict] = []

    # --- 1. Baselines ---
    train_mean = float(y_train.mean())
    base_mean_val = np.full(len(y_val), train_mean)
    m_base_mean = evaluate_predictions(y_val, base_mean_val)
    results.append({
        "name": "Baseline: Train Mean",
        "kind": "baseline",
        "params": {"constant_value": round(train_mean, 4)},
        "cv_metrics": evaluate_predictions(y_train, np.full(len(y_train), train_mean)),
        "val_metrics": m_base_mean,
    })

    base_exp_val = np.clip(val_raw["tot_exp_units_kwh"].to_numpy(dtype=float), 0.0, None)
    base_exp_tr = np.clip(train_clean["tot_exp_units_kwh"].to_numpy(dtype=float), 0.0, None)
    m_base_exp = evaluate_predictions(y_val, base_exp_val)
    results.append({
        "name": "Baseline: Export Only",
        "kind": "baseline",
        "params": {"rule": "pred = tot_exp_units_kwh"},
        "cv_metrics": evaluate_predictions(y_train, base_exp_tr),
        "val_metrics": m_base_exp,
    })

    # --- 2. Tune Random Forest (consumer-grouped 5-fold CV on train/) ---
    print("\nTuning Random Forest via 5-fold GroupKFold (cons_code)...", flush=True)
    rf_grid = [
        {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 2, "max_features": 0.6},
        {"n_estimators": 250, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.5},
    ]
    best_rf_cfg, best_rf_cv = None, None
    for cfg in rf_grid:
        def build_rf(c=cfg):
            return Pipeline([
                ("pre", make_preprocessor()),
                ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **c)),
            ])
        cv_m = cv_score_estimator(build_rf, X_train, y_train, groups_train)
        print(f"  RF {cfg} -> CV WAPE={cv_m['wape_pct']:.2f}%, MAE={cv_m['mae']:.2f} kWh")
        if best_rf_cv is None or cv_m["wape"] < best_rf_cv["wape"]:
            best_rf_cfg, best_rf_cv = cfg, cv_m

    rf_model = fit_estimator(
        lambda: Pipeline([
            ("pre", make_preprocessor()),
            ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **best_rf_cfg)),
        ]),
        X_train,
        y_train,
    )
    rf_val_pred = predict_fitted(rf_model, X_val)
    rf_val_m = evaluate_predictions(y_val, rf_val_pred)
    results.append({
        "name": "Random Forest",
        "kind": "model",
        "params": best_rf_cfg,
        "cv_metrics": best_rf_cv,
        "val_metrics": rf_val_m,
    })

    # --- 3. Tune Gradient Boosting (consumer-grouped 5-fold CV on train/) ---
    print("\nTuning Gradient Boosting via 5-fold GroupKFold (cons_code)...")
    gb_grid = [
        {"n_estimators": 200, "learning_rate": 0.06, "max_depth": 4, "min_samples_leaf": 5, "subsample": 0.85, "loss": "squared_error"},
        {"n_estimators": 200, "learning_rate": 0.06, "max_depth": 4, "min_samples_leaf": 6, "subsample": 0.85, "loss": "absolute_error"},
        {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 5, "subsample": 0.85, "loss": "huber"},
    ]
    best_gb_cfg, best_gb_cv = None, None
    for cfg in gb_grid:
        def build_gb(c=cfg):
            return Pipeline([
                ("pre", make_preprocessor()),
                ("model", GradientBoostingRegressor(random_state=RANDOM_STATE, **c)),
            ])
        cv_m = cv_score_estimator(build_gb, X_train, y_train, groups_train)
        print(f"  GB {cfg} -> CV WAPE={cv_m['wape_pct']:.2f}%, MAE={cv_m['mae']:.2f} kWh")
        if best_gb_cv is None or cv_m["wape"] < best_gb_cv["wape"]:
            best_gb_cfg, best_gb_cv = cfg, cv_m

    gb_model = fit_estimator(
        lambda: Pipeline([
            ("pre", make_preprocessor()),
            ("model", GradientBoostingRegressor(random_state=RANDOM_STATE, **best_gb_cfg)),
        ]),
        X_train,
        y_train,
    )
    gb_val_pred = predict_fitted(gb_model, X_val)
    gb_val_m = evaluate_predictions(y_val, gb_val_pred)
    results.append({
        "name": "Gradient Boosting",
        "kind": "model",
        "params": best_gb_cfg,
        "cv_metrics": best_gb_cv,
        "val_metrics": gb_val_m,
    })

    # --- 4. Two-Stage Gradient Boosting (zero-inflation aware) ---
    print("\nTuning Two-Stage Gradient Boosting (Classifier x Regressor) via 5-fold GroupKFold...")
    ts_grid = [
        {
            "clf": {"n_estimators": 150, "learning_rate": 0.06, "max_depth": 3, "min_samples_leaf": 5, "subsample": 0.85},
            "reg": {"n_estimators": 220, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 5, "subsample": 0.85, "loss": "absolute_error"},
        },
        {
            "clf": {"n_estimators": 150, "learning_rate": 0.06, "max_depth": 3, "min_samples_leaf": 5, "subsample": 0.85},
            "reg": {"n_estimators": 220, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 6, "subsample": 0.85, "loss": "squared_error"},
        },
    ]
    best_ts_cfg, best_ts_cv = None, None
    for cfg in ts_grid:
        def build_ts(c=cfg):
            return {
                "type": "two_stage",
                "classifier": Pipeline([
                    ("pre", make_preprocessor()),
                    ("model", GradientBoostingClassifier(random_state=RANDOM_STATE, **c["clf"])),
                ]),
                "regressor": Pipeline([
                    ("pre", make_preprocessor()),
                    ("model", GradientBoostingRegressor(random_state=RANDOM_STATE, **c["reg"])),
                ]),
            }
        cv_m = cv_score_estimator(build_ts, X_train, y_train, groups_train)
        print(f"  2S-GB reg={cfg['reg']['loss']} -> CV WAPE={cv_m['wape_pct']:.2f}%, MAE={cv_m['mae']:.2f} kWh")
        if best_ts_cv is None or cv_m["wape"] < best_ts_cv["wape"]:
            best_ts_cfg, best_ts_cv = cfg, cv_m

    ts_model = fit_estimator(
        lambda: {
            "type": "two_stage",
            "classifier": Pipeline([
                ("pre", make_preprocessor()),
                ("model", GradientBoostingClassifier(random_state=RANDOM_STATE, **best_ts_cfg["clf"])),
            ]),
            "regressor": Pipeline([
                ("pre", make_preprocessor()),
                ("model", GradientBoostingRegressor(random_state=RANDOM_STATE, **best_ts_cfg["reg"])),
            ]),
        },
        X_train,
        y_train,
    )
    ts_val_pred = predict_fitted(ts_model, X_val)
    ts_val_m = evaluate_predictions(y_val, ts_val_pred)
    results.append({
        "name": "Two-Stage Gradient Boosting",
        "kind": "model",
        "params": best_ts_cfg,
        "cv_metrics": best_ts_cv,
        "val_metrics": ts_val_m,
    })

    # --- Summary & Best Model Selection (selected strictly by CV WAPE) ---
    model_map = {
        "Random Forest": (rf_model, rf_val_pred),
        "Gradient Boosting": (gb_model, gb_val_pred),
        "Two-Stage Gradient Boosting": (ts_model, ts_val_pred),
    }

    candidates = [r for r in results if r["kind"] == "model"]
    best_entry = min(candidates, key=lambda r: (r["cv_metrics"]["wape"], r["cv_metrics"]["mae"]))
    best_name = best_entry["name"]
    best_model, best_val_pred = model_map[best_name]

    print("\n" + "=" * 72)
    print("MODEL COMPARISON (5-fold GroupKFold CV on train/ | Holdout val/)")
    print("=" * 72)
    header = f"{'Model':30s} {'CV WAPE%':>9s} {'CV MAE':>8s} {'Val WAPE%':>10s} {'Val MAE':>8s} {'Val R2':>8s}"
    print(header)
    print("-" * len(header))
    for r in results:
        c = r["cv_metrics"]
        v = r["val_metrics"]
        star = "  <-- BEST (CV)" if r["name"] == best_name else ""
        print(
            f"{r['name']:30s} {c['wape_pct']:8.2f}% {c['mae']:8.2f} "
            f"{v['wape_pct']:9.2f}% {v['mae']:8.2f} {v['r2']:8.3f}{star}"
        )

    top_importances = extract_top_importances(best_model, top_n=20)
    print(f"\nTop 10 features ({best_name}):")
    for item in top_importances[:10]:
        print(f"  {item['feature']:32s}: {item['importance']:.4f}")

    # Save best model bundle
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model_name": best_name,
        "model": best_model,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_col": TARGET_COL,
        "prediction_col": "pred_solar_gen_kwh",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(train_clean)),
        "train_consumers": int(train_clean["cons_code"].nunique()),
        "val_rows": int(len(val_raw)),
        "val_consumers": int(val_raw["cons_code"].nunique()),
        "dropped_exact_dups_train": int(dropped_dups),
        "best_params": best_entry["params"],
        "cv_metrics": best_entry["cv_metrics"],
        "val_metrics": best_entry["val_metrics"],
        "top_features": top_importances,
    }
    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(bundle, model_path)

    # Save metrics JSON (safe to commit — no raw consumer records!)
    metrics_payload = {
        "selected_model": best_name,
        "selection_criterion": "lowest 5-fold GroupKFold (cons_code) CV WAPE on train/",
        "trained_at_utc": bundle["trained_at_utc"],
        "data_summary": {
            "train_rows_raw": int(before),
            "train_rows_used": int(len(train_clean)),
            "train_exact_dups_dropped": int(dropped_dups),
            "train_consumers": int(train_clean["cons_code"].nunique()),
            "val_rows": int(len(val_raw)),
            "val_consumers": int(val_raw["cons_code"].nunique()),
            "test_rows": int(len(test_raw)),
            "test_consumers": int(test_raw["cons_code"].nunique()),
            "test_missing_pstng_dates": int(test_raw["pstng_date_new"].isna().sum()),
        },
        "models": results,
        "top_features": top_importances,
        "model_file": str(model_path.relative_to(ROOT)),
    }
    metrics_path = MODEL_DIR / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Save anonymised validation predictions for dashboard plots (gitignored!)
    val_out = val_raw[[
        "cons_code", "circle", "division", "ucrate_cat",
        "phase_supply_type", "volt_lvl", "pstng_date_new",
        "net_sol_met_date", "sol_inst_pack", "tot_imp_units_kwh",
        "tot_exp_units_kwh", TARGET_COL,
    ]].copy()
    val_out["pred_solar_gen_kwh"] = np.round(best_val_pred, 4)
    val_out["pred_rf_kwh"] = np.round(rf_val_pred, 4)
    val_out["pred_gb_kwh"] = np.round(gb_val_pred, 4)
    val_out["pred_2sgb_kwh"] = np.round(ts_val_pred, 4)
    val_out["abs_error_kwh"] = np.abs(val_out[TARGET_COL] - val_out["pred_solar_gen_kwh"])
    val_out.to_parquet(ARTIFACT_DIR / "val_predictions.parquet", index=False)

    # Generate reusable test predictions (keeping the 2 empty pstng_date_new empty!)
    test_preds = predict_generation(test_raw, model_bundle=bundle)
    assert len(test_preds) == len(test_raw), "Test prediction row count mismatch!"
    assert int(test_preds["pstng_date_new"].isna().sum()) == int(test_raw["pstng_date_new"].isna().sum()), (
        "Empty pstng_date_new count changed in test predictions!"
    )
    assert not test_preds["pred_solar_gen_kwh"].isna().any(), "NaN predictions in test output!"
    assert (test_preds["pred_solar_gen_kwh"] >= 0).all(), "Negative predictions in test output!"

    test_preds.to_parquet(OUTPUT_DIR / "test_predictions.parquet", index=False)
    test_preds.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    print("\nSaved artifacts:")
    print(f"  - {model_path}")
    print(f"  - {metrics_path}")
    print(f"  - {ARTIFACT_DIR / 'val_predictions.parquet'}")
    print(f"  - {OUTPUT_DIR / 'test_predictions.parquet'}")
    print(f"  - {OUTPUT_DIR / 'test_predictions.csv'}")
    print(
        f"\nTest prediction checks PASSED: rows={len(test_preds):,}, "
        f"empty pstng_date_new={int(test_preds['pstng_date_new'].isna().sum())}, "
        f"pred min={test_preds['pred_solar_gen_kwh'].min():.2f}, "
        f"mean={test_preds['pred_solar_gen_kwh'].mean():.2f}, "
        f"max={test_preds['pred_solar_gen_kwh'].max():.2f} kWh"
    )


if __name__ == "__main__":
    main()

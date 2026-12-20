"""Stage 1: Thorough inspection of Statement 5 rooftop_solar_monthly Parquet files.

Read-only inspection: does not modify any source dataset files and does not
fabricate missing values or predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "statement_5"
OUT_JSON = ROOT / "artifacts" / "stage1_inspection.json"

SPLITS = ("train", "val", "test")
TARGET_COLS = ("tot_sol_gen_units_kwh", "tot_sol_gen_units_kvh", "gross_cons_units")


def load_split(split: str) -> pd.DataFrame:
    path = DATA_DIR / split / "rooftop_solar_monthly.parquet"
    return pd.read_parquet(path)


def main() -> None:
    dfs = {split: load_split(split) for split in SPLITS}
    report: dict = {"splits": {}, "overlaps": {}, "checks": {}}

    print("=" * 72)
    print("STAGE 1 DATASET INSPECTION — STATEMENT 5 (rooftop_solar_monthly)")
    print("=" * 72)

    for split, df in dfs.items():
        print(f"\n--- {split.upper()} ---")
        print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"Unique consumers (cons_code): {df['cons_code'].nunique():,}")
        print(f"Exact duplicate rows: {int(df.duplicated().sum()):,}")
        dup_key = int(df.duplicated(subset=["cons_code", "pstng_date_new"]).sum())
        print(f"Duplicate (cons_code, pstng_date_new) pairs: {dup_key:,}")

        nulls = df.isna().sum()
        null_pct = (nulls / len(df) * 100).round(2)
        null_table = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "null_count": nulls,
            "null_pct": null_pct,
            "nunique": df.nunique(dropna=True),
        })
        print("\nColumns, dtypes, nulls, and unique counts:")
        print(null_table.to_string())

        # Date ranges
        date_cols = [c for c in ["pstng_date_new", "net_sol_met_date", "gen_sol_met_date"] if c in df.columns]
        date_info = {}
        print("\nDate ranges:")
        for c in date_cols:
            s = pd.to_datetime(df[c], errors="coerce")
            dmin = str(s.min()) if s.notna().any() else None
            dmax = str(s.max()) if s.notna().any() else None
            nmiss = int(s.isna().sum())
            date_info[c] = {"min": dmin, "max": dmax, "nulls": nmiss}
            print(f"  {c}: {dmin}  to  {dmax}  (nulls={nmiss})")

        # Posting date months
        pstng_dt = pd.to_datetime(df["pstng_date_new"], errors="coerce")
        months = pstng_dt.dt.to_period("M").astype(str).value_counts().sort_index()
        print("\nRows per billing month (pstng_date_new):")
        for m, cnt in months.items():
            print(f"  {m}: {int(cnt):,}")

        split_info = {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "null_counts": {c: int(v) for c, v in nulls.items()},
            "null_pct": {c: float(v) for c, v in null_pct.items()},
            "nunique": {c: int(df[c].nunique(dropna=True)) for c in df.columns},
            "unique_consumers": int(df["cons_code"].nunique()),
            "exact_duplicates": int(df.duplicated().sum()),
            "dup_cons_date": dup_key,
            "date_ranges": date_info,
            "monthly_counts": {str(k): int(v) for k, v in months.items()},
        }

        if "tot_sol_gen_units_kwh" in df.columns:
            y = df["tot_sol_gen_units_kwh"]
            pos = y[y > 0]
            neg = int((y < 0).sum())
            zero = int((y == 0).sum())
            desc = y.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(2).to_dict()
            print("\nTarget summary (tot_sol_gen_units_kwh):")
            print(f"  count={int(y.count()):,}, zero={zero:,} ({zero/len(y)*100:.1f}%), "
                  f"positive={len(pos):,} ({len(pos)/len(y)*100:.1f}%), negative={neg:,}")
            print(f"  min={y.min():.2f}, median={y.median():.2f}, mean={y.mean():.2f}, "
                  f"p95={y.quantile(0.95):.2f}, p99={y.quantile(0.99):.2f}, max={y.max():.2f}")
            print(f"  kVAh non-zero rows (tot_sol_gen_units_kvh > 0): {int((df['tot_sol_gen_units_kvh'] > 0).sum()):,}")
            split_info["target_summary"] = {
                "zero_rows": zero,
                "positive_rows": int(len(pos)),
                "negative_rows": neg,
                "stats": {k: float(v) for k, v in desc.items()},
                "positive_median": float(pos.median()) if len(pos) else None,
                "positive_mean": float(pos.mean()) if len(pos) else None,
            }

            # Check gross_cons_units formula
            calc_gross = df["tot_imp_units_kwh"] - df["tot_exp_units_kwh"] + df["tot_sol_gen_units_kwh"]
            diff = (df["gross_cons_units"] - calc_gross).abs()
            exact_pct = float((diff <= 0.51).mean() * 100)
            print(f"  gross_cons_units == round(imp - exp + gen) within 0.51 kWh: {exact_pct:.2f}%")
            split_info["gross_identity_within_0_51_pct"] = round(exact_pct, 2)

            # Relationship between target and export
            exp_gt0 = df["tot_exp_units_kwh"] > 0
            gen_gt0 = df["tot_sol_gen_units_kwh"] > 0
            both = int((exp_gt0 & gen_gt0).sum())
            gen_only = int((~exp_gt0 & gen_gt0).sum())
            exp_only = int((exp_gt0 & ~gen_gt0).sum())
            neither = int((~exp_gt0 & ~gen_gt0).sum())
            print(f"  Export vs Generation > 0: both={both:,}, gen_only={gen_only:,}, "
                  f"exp_only={exp_only:,}, neither={neither:,}")
            split_info["exp_vs_gen_crosstab"] = {
                "both_gt0": both,
                "gen_only_gt0": gen_only,
                "exp_only_gt0": exp_only,
                "neither_gt0": neither,
            }

            # Relationship between posting date and net_sol_met_date
            net_dt = pd.to_datetime(df["net_sol_met_date"], errors="coerce")
            after_net = pstng_dt >= net_dt
            before_net = pstng_dt < net_dt
            print(f"  pstng_date >= net_sol_met_date: {int(after_net.sum()):,} rows "
                  f"(gen>0: {int((after_net & gen_gt0).sum()):,}, gen==0: {int((after_net & (y == 0)).sum()):,})")
            print(f"  pstng_date <  net_sol_met_date: {int(before_net.sum()):,} rows "
                  f"(gen>0: {int((before_net & gen_gt0).sum()):,}, gen==0: {int((before_net & (y == 0)).sum()):,})")

        # sol_inst_pack check
        sol_zero = int((df["sol_inst_pack"] == 0).sum())
        sol_pos = int((df["sol_inst_pack"] > 0).sum())
        sol_null = int(df["sol_inst_pack"].isna().sum())
        print(f"  sol_inst_pack: ==0: {sol_zero:,} ({sol_zero/len(df)*100:.1f}%), >0: {sol_pos:,}, null: {sol_null:,}")
        split_info["sol_inst_pack_check"] = {"zero": sol_zero, "positive": sol_pos, "null": sol_null}

        # Check LTSOL / SOL markers in mru / portion
        mru_sol = int(df["mru"].fillna("").str.contains("SOL", case=False).sum())
        por_sol = int(df["portion"].fillna("").str.contains("SOL", case=False).sum())
        print(f"  mru contains 'SOL': {mru_sol:,} | portion contains 'SOL': {por_sol:,}")

        report["splits"][split] = split_info

    # Cross-split consumer overlap check
    print("\n--- CROSS-SPLIT & SCHEMA CHECKS ---")
    train_c = set(dfs["train"]["cons_code"])
    val_c = set(dfs["val"]["cons_code"])
    test_c = set(dfs["test"]["cons_code"])
    overlaps = {
        "train_val": len(train_c & val_c),
        "train_test": len(train_c & test_c),
        "val_test": len(val_c & test_c),
    }
    print(f"Consumer overlap: train∩val={overlaps['train_val']}, "
          f"train∩test={overlaps['train_test']}, val∩test={overlaps['val_test']}")
    print(f"Total unique consumers across all splits: {len(train_c | val_c | test_c):,}")
    print(f"Total rows across all splits: {sum(len(d) for d in dfs.values()):,}")

    withheld = sorted(set(dfs["train"].columns) - set(dfs["test"].columns))
    extra_test = sorted(set(dfs["test"].columns) - set(dfs["train"].columns))
    print(f"Columns withheld in test: {withheld}")
    print(f"Extra columns in test: {extra_test}")

    # Missing pstng_date_new breakdown
    missing_dates = {s: int(dfs[s]["pstng_date_new"].isna().sum()) for s in SPLITS}
    print(f"Missing pstng_date_new by split: {missing_dates}")

    # Categorical distributions on train
    print("\n--- KEY CATEGORICAL VALUES (TRAIN) ---")
    for col in ["circle", "ucrate_cat", "phase_supply_type", "volt_lvl"]:
        print(f"\n{col}:")
        vc = dfs["train"][col].value_counts(dropna=False)
        for k, v in vc.items():
            print(f"  {k}: {int(v):,}")

    report["overlaps"] = overlaps
    report["checks"] = {
        "total_consumers": len(train_c | val_c | test_c),
        "total_rows": sum(len(d) for d in dfs.values()),
        "withheld_in_test": withheld,
        "extra_in_test": extra_test,
        "missing_pstng_date_by_split": missing_dates,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved inspection summary to {OUT_JSON}")


if __name__ == "__main__":
    main()

"""Export official Problem 5 submission CSV with exact distinct keys.

Usage:
    .venv\\Scripts\\python.exe scripts/export_submission.py --team-id TEAM01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import load_model_bundle, predict_submission_keys

TEST_PATH = ROOT / "statement_5" / "test" / "rooftop_solar_monthly.parquet"
OUT_DIR = ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export <TeamID>_S5_predictions.csv")
    parser.add_argument("--team-id", default="TEAMID", help="Your hackathon team ID (e.g. TEAM01)")
    args = parser.parse_args()

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test dataset not found at {TEST_PATH}")

    test_df = pd.read_parquet(TEST_PATH)
    expected_keys = int(test_df[["cons_code", "pstng_date_new"]].drop_duplicates().shape[0])
    expected_empty_dates = int(
        test_df[["cons_code", "pstng_date_new"]].drop_duplicates()["pstng_date_new"].isna().sum()
    )

    bundle = load_model_bundle()
    sub = predict_submission_keys(test_df, model_bundle=bundle, agg="mean")

    # Strict Data Guide p. 12 & p. 14 validations
    assert list(sub.columns) == ["cons_code", "pstng_date_new", "pred_solar_gen_kwh"], "Bad columns!"
    assert len(sub) == expected_keys, f"Expected {expected_keys} unique keys, got {len(sub)}"
    assert int(sub.duplicated(subset=["cons_code", "pstng_date_new"]).sum()) == 0, "Duplicate keys found!"
    assert int((sub["pstng_date_new"] == "").sum()) == expected_empty_dates, "Empty date count mismatch!"
    assert not sub["pred_solar_gen_kwh"].isna().any(), "NaN predictions found!"
    assert (sub["pred_solar_gen_kwh"] >= 0).all(), "Negative predictions found!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.team_id}_S5_predictions.csv"
    sub.to_csv(out_path, index=False, encoding="utf-8")

    print("=" * 68)
    print("SUBMISSION EXPORT PASSED (Data Guide p. 12 & p. 14)")
    print("=" * 68)
    print(f"Model used           : {bundle['model_name']}")
    print(f"Output file          : {out_path}")
    print(f"Raw test rows        : {len(test_df):,}")
    print(f"Distinct keys output : {len(sub):,} (expected {expected_keys:,})")
    print(f"Empty dates kept     : {int((sub['pstng_date_new'] == '').sum())} (expected {expected_empty_dates})")
    print(
        f"Prediction stats     : min={sub['pred_solar_gen_kwh'].min():.2f}, "
        f"mean={sub['pred_solar_gen_kwh'].mean():.2f}, "
        f"max={sub['pred_solar_gen_kwh'].max():.2f} kWh"
    )
    print("\nEmpty-date rows in output:")
    print(sub[sub["pstng_date_new"] == ""].to_string(index=False))


if __name__ == "__main__":
    main()

"""Automated end-to-end smoke tests for the Rooftop Solar Platform."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ai_assistant import answer_question
from src.features import FORBIDDEN_COLS, build_features
from src.predict import load_model_bundle, predict_generation, predict_submission_keys
from src.solar_advisor import (
    AdvisorInputs,
    calculate_oerc_domestic_bill,
    calculate_pm_surya_ghar_cfa,
    calculate_solar_estimate,
)


def test_subsidy_rules() -> None:
    assert calculate_pm_surya_ghar_cfa(1.0) == 30_000.0
    assert calculate_pm_surya_ghar_cfa(2.0) == 60_000.0
    assert calculate_pm_surya_ghar_cfa(3.0) == 78_000.0
    assert calculate_pm_surya_ghar_cfa(5.0) == 78_000.0  # capped at 3 kW
    assert calculate_pm_surya_ghar_cfa(3.0, "Commercial / Other") == 0.0
    print("[PASS] PM Surya Ghar CFA subsidy rules")


def test_oerc_slabs() -> None:
    assert calculate_oerc_domestic_bill(0.0) == 0.0
    assert calculate_oerc_domestic_bill(50.0) == 145.0        # 50 * 2.90
    assert calculate_oerc_domestic_bill(200.0) == 850.0       # 145 + 150 * 4.70
    assert calculate_oerc_domestic_bill(400.0) == 1990.0      # 850 + 200 * 5.70
    assert calculate_oerc_domestic_bill(450.0) == 2295.0      # 1990 + 50 * 6.10
    oerc_res = calculate_solar_estimate(
        AdvisorInputs(300.0, 0.0, "Cuttack", 2.0, "Residential", 120.0, 60_000.0, tariff_mode="oerc_slabs")
    )
    assert oerc_res["ok"] is True
    assert oerc_res["outputs"]["bill_before_inr"] == 1420.0   # 850 + 100 * 5.70
    assert oerc_res["outputs"]["bill_after_inr"] == 192.0     # 60 kWh = 145 + 10 * 4.70
    assert oerc_res["outputs"]["est_monthly_savings_inr"] == 1228.0
    print("[PASS] OERC 4-slab progressive domestic tariff calculation")


def test_advisor_calculations() -> None:
    bad = calculate_solar_estimate(
        AdvisorInputs(0.0, 6.0, "Cuttack", 3.0, tariff_mode="flat")
    )
    assert bad["ok"] is False and len(bad["missing_inputs"]) == 1

    good = calculate_solar_estimate(
        AdvisorInputs(300.0, 6.0, "Cuttack", 3.0, "Residential", 120.0, 60_000.0, tariff_mode="flat")
    )
    assert good["ok"] is True
    out = good["outputs"]
    assert out["est_monthly_gen_kwh"] == 360.0
    assert out["gross_system_cost_inr"] == 180_000.0
    assert out["central_subsidy_inr"] == 78_000.0
    assert out["net_system_cost_inr"] == 102_000.0
    assert out["payback_years"] is not None and out["payback_years"] > 0
    print("[PASS] Household Solar Advisor calculations & missing-input guard")
    return good


def test_ai_assistant(advisor_res: dict) -> None:
    ans_sub, mode = answer_question("What PM Surya Ghar subsidy do I get?", advisor_res, None)
    assert "78,000" in ans_sub and "Safe Grounded" in mode

    ans_no_adv, _ = answer_question("Explain my payback period", None, None)
    assert "Household Solar Advisor" in ans_no_adv

    ans_pb, _ = answer_question("Explain my payback period", advisor_res, None)
    assert "102,000" in ans_pb
    print("[PASS] AI Solar Guidance Assistant grounding & fallback")


def test_model_and_features() -> None:
    test_path = ROOT / "statement_5" / "test" / "rooftop_solar_monthly.parquet"
    df_test = pd.read_parquet(test_path)
    X = build_features(df_test)
    assert not (set(X.columns) & set(FORBIDDEN_COLS)), "Target leakage detected!"

    bundle = load_model_bundle()
    preds = predict_generation(df_test, model_bundle=bundle)
    assert len(preds) == len(df_test) == 1761
    assert int(preds["pstng_date_new"].isna().sum()) == 2
    assert not preds["pred_solar_gen_kwh"].isna().any()
    assert (preds["pred_solar_gen_kwh"] >= 0).all()

    sub = predict_submission_keys(df_test, model_bundle=bundle)
    assert len(sub) == 1732, f"Expected 1732 distinct keys, got {len(sub)}"
    assert int(sub.duplicated(subset=["cons_code", "pstng_date_new"]).sum()) == 0
    assert int((sub["pstng_date_new"] == "").sum()) == 2
    assert list(sub.columns) == ["cons_code", "pstng_date_new", "pred_solar_gen_kwh"]
    print(f"[PASS] Model inference ({bundle['model_name']}), 1,761 rows -> 1,732 distinct keys, 2 empty dates preserved")


def test_page_imports() -> None:
    for mod_name in [
        "src.data_loader",
        "src.pages.landing",
        "src.pages.household_advisor",
        "src.pages.discom_analytics",
        "src.pages.ai_assistant_page",
        "src.pages.model_performance",
    ]:
        importlib.import_module(mod_name)
    print("[PASS] All Streamlit page modules import cleanly")


if __name__ == "__main__":
    test_subsidy_rules()
    test_oerc_slabs()
    adv = test_advisor_calculations()
    test_ai_assistant(adv)
    test_model_and_features()
    test_page_imports()
    print("\nALL SMOKE TESTS PASSED!")

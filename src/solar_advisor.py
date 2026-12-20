"""Household Solar Advisor calculator using verified PM Surya Ghar CFA slabs.

Strictly separates verified subsidy rules from editable engineering/financial
assumptions. Does NOT claim to be an ML prediction (the hackathon ML model
requires existing net-meter import/export readings).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Verified Central Financial Assistance (CFA) under PM Surya Ghar: Muft Bijli Yojana
# Source: PIB / myScheme.gov.in (residential rooftop solar)
#   - Up to 2 kW: Rs 30,000 per kW
#   - Additional capacity from 2 kW to 3 kW: Rs 18,000 per kW
#   - Above 3 kW: capped at Rs 78,000 (maximum for 3 kW residential)
VERIFIED_SUBSIDY_SOURCE = (
    "PM Surya Ghar: Muft Bijli Yojana (Central Financial Assistance via MNRE / PIB / myScheme.gov.in)"
)

# Typical monthly seasonal profile weights for Odisha (illustrative relative shape)
# Derived from user's editable annual yield; NOT a substitute for site irradiance data.
SEASONAL_MULTIPLIERS = {
    "Jan": 0.96,
    "Feb": 1.06,
    "Mar": 1.18,
    "Apr": 1.22,
    "May": 1.18,
    "Jun": 0.90,
    "Jul": 0.74,
    "Aug": 0.76,
    "Sep": 0.86,
    "Oct": 1.02,
    "Nov": 1.08,
    "Dec": 1.04,
}


# Verified OERC (Odisha) LT Domestic Energy Charges (2025-2026 Retail Supply Tariff, e.g. TPCODL)
#   0-50 units: Rs 2.90/kWh | 51-200: Rs 4.70/kWh | 201-400: Rs 5.70/kWh | 401+: Rs 6.10/kWh
# Source: OERC Retail Supply Tariff Orders (energy charge only; excludes fixed charges/rebates/duty)
OERC_DOMESTIC_SLABS: list[tuple[float, float]] = [
    (50.0, 2.90),
    (150.0, 4.70),   # 51 to 200 units
    (200.0, 5.70),   # 201 to 400 units
    (float("inf"), 6.10),  # 401+ units
]


def calculate_oerc_domestic_bill(units_kwh: float) -> float:
    """Compute progressive LT domestic energy charge (INR) using verified OERC slabs."""
    remaining = max(0.0, float(units_kwh))
    bill = 0.0
    for width, rate in OERC_DOMESTIC_SLABS:
        chunk = min(remaining, width)
        bill += chunk * rate
        remaining -= chunk
        if remaining <= 0:
            break
    return round(bill, 2)


def calculate_pm_surya_ghar_cfa(capacity_kw: float, consumer_category: str = "Residential") -> float:
    """Calculate verified Central Financial Assistance (INR) for residential systems."""
    if consumer_category != "Residential" or capacity_kw <= 0:
        return 0.0
    if capacity_kw <= 2.0:
        return round(capacity_kw * 30_000.0, 0)
    if capacity_kw <= 3.0:
        return round(60_000.0 + (capacity_kw - 2.0) * 18_000.0, 0)
    return 78_000.0


def recommend_system_size_kw(monthly_consumption_kwh: float, specific_yield_kwh_per_kw_month: float) -> float:
    """Simple transparent sizing rule capped to realistic residential range."""
    if monthly_consumption_kwh <= 0 or specific_yield_kwh_per_kw_month <= 0:
        return 0.0
    raw_kw = monthly_consumption_kwh / specific_yield_kwh_per_kw_month
    # Round up to nearest 0.5 kW for standard panel array sizing
    rounded = max(1.0, round(raw_kw * 2) / 2)
    return float(min(rounded, 10.0))


@dataclass
class AdvisorInputs:
    monthly_consumption_kwh: float
    tariff_inr_per_kwh: float
    location_circle: str
    capacity_kw: float
    consumer_category: str = "Residential"
    specific_yield_kwh_per_kw_month: float = 120.0
    system_cost_inr_per_kw: float = 60_000.0
    export_tariff_inr_per_kwh: float = 0.0  # 0 = full net-metering offset assumption
    tariff_mode: str = "oerc_slabs"  # "oerc_slabs" or "flat"


def calculate_solar_estimate(inputs: AdvisorInputs) -> dict[str, Any]:
    """Return transparent, clearly labeled solar generation and financial estimates.

    Returns `None` for derived outputs when required positive inputs are missing.
    """
    missing: list[str] = []
    if inputs.monthly_consumption_kwh <= 0:
        missing.append("monthly electricity consumption (> 0 kWh)")
    if inputs.tariff_mode == "flat" and inputs.tariff_inr_per_kwh <= 0:
        missing.append("electricity tariff (> 0 ₹/kWh)")
    if inputs.capacity_kw <= 0:
        missing.append("proposed solar capacity (> 0 kW)")
    if inputs.specific_yield_kwh_per_kw_month <= 0:
        missing.append("estimated specific yield (> 0 kWh/kWp/month)")
    if inputs.system_cost_inr_per_kw <= 0:
        missing.append("installed system cost (> 0 ₹/kW)")

    if missing:
        return {"ok": False, "missing_inputs": missing}

    est_monthly_gen = inputs.capacity_kw * inputs.specific_yield_kwh_per_kw_month
    est_yearly_gen = est_monthly_gen * 12.0

    # Offset calculation: self-consumed / net-metered energy up to household consumption
    offset_kwh = min(est_monthly_gen, inputs.monthly_consumption_kwh)
    excess_kwh = max(0.0, est_monthly_gen - inputs.monthly_consumption_kwh)

    use_oerc = inputs.tariff_mode == "oerc_slabs" and inputs.consumer_category == "Residential"
    if use_oerc:
        bill_before = calculate_oerc_domestic_bill(inputs.monthly_consumption_kwh)
        net_grid_units = max(0.0, inputs.monthly_consumption_kwh - est_monthly_gen)
        bill_after = calculate_oerc_domestic_bill(net_grid_units)
        effective_tariff = bill_before / inputs.monthly_consumption_kwh
        export_rate = inputs.export_tariff_inr_per_kwh if inputs.export_tariff_inr_per_kwh > 0 else 0.0
        est_monthly_savings = (bill_before - bill_after) + excess_kwh * export_rate
        tariff_label = f"OERC 4-slab progressive (eff. ₹{effective_tariff:.2f}/kWh before solar)"
    else:
        effective_tariff = inputs.tariff_inr_per_kwh
        bill_before = inputs.monthly_consumption_kwh * effective_tariff
        bill_after = max(0.0, inputs.monthly_consumption_kwh - est_monthly_gen) * effective_tariff
        export_rate = (
            inputs.export_tariff_inr_per_kwh
            if inputs.export_tariff_inr_per_kwh > 0
            else effective_tariff
        )
        est_monthly_savings = offset_kwh * effective_tariff + excess_kwh * export_rate
        tariff_label = f"Custom flat rate (₹{effective_tariff:.2f}/kWh)"

    est_yearly_savings = est_monthly_savings * 12.0

    gross_cost = inputs.capacity_kw * inputs.system_cost_inr_per_kw
    cfa_subsidy = calculate_pm_surya_ghar_cfa(inputs.capacity_kw, inputs.consumer_category)
    net_cost = max(0.0, gross_cost - cfa_subsidy)

    payback_years = (net_cost / est_yearly_savings) if est_yearly_savings > 0 else None
    bill_coverage_pct = min(100.0, (est_monthly_gen / inputs.monthly_consumption_kwh) * 100.0)
    recommended_kw = recommend_system_size_kw(
        inputs.monthly_consumption_kwh, inputs.specific_yield_kwh_per_kw_month
    )

    # Monthly profile scaled to match est_yearly_gen exactly
    raw_sum = sum(SEASONAL_MULTIPLIERS.values())
    monthly_profile = [
        {
            "month": m,
            "est_generation_kwh": round(est_yearly_gen * (w / raw_sum), 1),
            "consumption_kwh": round(inputs.monthly_consumption_kwh, 1),
        }
        for m, w in SEASONAL_MULTIPLIERS.items()
    ]

    # Cumulative 10-year illustrative cashflow (no tariff escalation or panel degradation assumed)
    cashflow_10y = [
        {
            "year": yr,
            "cumulative_savings_inr": round(est_yearly_savings * yr, 0),
            "net_cost_inr": round(net_cost, 0),
            "net_position_inr": round(est_yearly_savings * yr - net_cost, 0),
        }
        for yr in range(0, 11)
    ]

    return {
        "ok": True,
        "inputs": {
            "monthly_consumption_kwh": inputs.monthly_consumption_kwh,
            "tariff_inr_per_kwh": round(effective_tariff, 2),
            "tariff_mode": "oerc_slabs" if use_oerc else "flat",
            "tariff_label": tariff_label,
            "location_circle": inputs.location_circle,
            "capacity_kw": inputs.capacity_kw,
            "consumer_category": inputs.consumer_category,
            "specific_yield_kwh_per_kw_month": inputs.specific_yield_kwh_per_kw_month,
            "system_cost_inr_per_kw": inputs.system_cost_inr_per_kw,
            "export_tariff_inr_per_kwh": export_rate,
        },
        "outputs": {
            "est_monthly_gen_kwh": round(est_monthly_gen, 1),
            "est_yearly_gen_kwh": round(est_yearly_gen, 0),
            "bill_before_inr": round(bill_before, 0),
            "bill_after_inr": round(bill_after, 0),
            "offset_kwh_per_month": round(offset_kwh, 1),
            "excess_kwh_per_month": round(excess_kwh, 1),
            "bill_coverage_pct": round(bill_coverage_pct, 1),
            "recommended_capacity_kw": recommended_kw,
            "est_monthly_savings_inr": round(est_monthly_savings, 0),
            "est_yearly_savings_inr": round(est_yearly_savings, 0),
            "gross_system_cost_inr": round(gross_cost, 0),
            "central_subsidy_inr": round(cfa_subsidy, 0),
            "net_system_cost_inr": round(net_cost, 0),
            "payback_years": round(payback_years, 2) if payback_years is not None else None,
        },
        "monthly_profile": monthly_profile,
        "cashflow_10y": cashflow_10y,
        "subsidy_info": {
            "scheme": "PM Surya Ghar: Muft Bijli Yojana",
            "source": VERIFIED_SUBSIDY_SOURCE,
            "eligible": inputs.consumer_category == "Residential",
            "slabs": [
                {"capacity": "1 kW", "cfa_inr": 30_000},
                {"capacity": "2 kW", "cfa_inr": 60_000},
                {"capacity": "3 kW to 10 kW (capped at 3 kW)", "cfa_inr": 78_000},
            ],
            "state_topup_note": (
                "No Odisha state-level top-up amount is assumed here. "
                "Verify any active state scheme notifications on the PM Surya Ghar portal or OREDA."
            ),
        },
        "assumptions": [
            f"Specific yield of {inputs.specific_yield_kwh_per_kw_month:.0f} kWh/kWp/month is a user-editable engineering estimate (not an ML prediction).",
            f"Installed cost of ₹{inputs.system_cost_inr_per_kw:,.0f}/kW is a user-editable assumption; obtain actual quotes from empanelled vendors.",
            "Simple payback excludes loan interest, maintenance, panel degradation, and future tariff changes.",
            "Excess export rate defaults to your entered retail tariff unless overridden above.",
            "OERC LT domestic energy charges (0–50 @ ₹2.90, 51–200 @ ₹4.70, 201–400 @ ₹5.70, 401+ @ ₹6.10) exclude fixed charges, electricity duty, and timely-payment rebates.",
            "Odisha dataset contains only existing solar consumers without roof area, irradiance, or tariff rates.",
        ],
    }

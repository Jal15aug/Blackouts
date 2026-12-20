"""Grounded AI Solar Guidance Assistant.

Uses ONLY:
1. Actual calculated outputs from the Household Solar Advisor (when available).
2. Actual ML model metrics from models/model_metrics.json.
3. Verified PM Surya Ghar: Muft Bijli Yojana central subsidy rules.

If `OPENAI_API_KEY` is configured in the environment, optionally uses the
Chat Completions API with strict grounding instructions. Otherwise falls back
to deterministic, safe predefined explanations so the app always works cleanly.
Never stores API keys in source code. Never takes autonomous actions.
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests


def has_llm_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def _build_grounding_context(
    advisor_result: dict[str, Any] | None,
    model_metrics: dict[str, Any] | None,
) -> str:
    parts: list[str] = [
        "Verified Central Subsidy (PM Surya Ghar: Muft Bijli Yojana, residential only):",
        "- 1 kW: Rs 30,000 CFA",
        "- 2 kW: Rs 60,000 CFA",
        "- 3 kW to 10 kW: Rs 78,000 CFA (capped at 3 kW)",
        "- No Odisha state top-up amount is verified/assumed; check OREDA / PM Surya Ghar portal.",
        "- Requires valid residential DISCOM connection (TPCODL/TPNODL/TPSODL/TPWODL), ALMM/DCR equipment, empanelled vendor, shadow-free roof.",
    ]

    if model_metrics:
        sel = model_metrics.get("selected_model", "Unknown")
        matched = next(
            (m for m in model_metrics.get("models", []) if m["name"] == sel),
            None,
        )
        if matched:
            cv = matched["cv_metrics"]
            va = matched["val_metrics"]
            parts.append(
                f"Actual ML Model ({sel}): 5-fold GroupKFold CV WAPE={cv['wape_pct']:.2f}%, "
                f"CV MAE={cv['mae']:.2f} kWh | Holdout val WAPE={va['wape_pct']:.2f}%, "
                f"Val MAE={va['mae']:.2f} kWh, Val R2={va['r2']:.3f}."
            )
            parts.append(
                "ML Scope: predicts billing-period generation from utility meter readings "
                "(export, import, load, meter dates); NOT prospective roof-sizing without meters."
            )

    if advisor_result and advisor_result.get("ok"):
        inp = advisor_result["inputs"]
        out = advisor_result["outputs"]
        payback = f"{out['payback_years']} years" if out["payback_years"] is not None else "N/A"
        parts.append(
            "Current Household Advisor Calculation (estimates from user inputs & assumptions):\n"
            f"- Circle: {inp['location_circle']} | Category: {inp['consumer_category']}\n"
            f"- Consumption: {inp['monthly_consumption_kwh']:.0f} kWh/mo | Tariff: Rs {inp['tariff_inr_per_kwh']:.2f}/kWh\n"
            f"- Proposed capacity: {inp['capacity_kw']:.1f} kW (Rule-of-thumb size: {out['recommended_capacity_kw']:.1f} kW)\n"
            f"- Est. generation: {out['est_monthly_gen_kwh']:.1f} kWh/mo ({out['est_yearly_gen_kwh']:.0f} kWh/yr)\n"
            f"- Est. savings: Rs {out['est_monthly_savings_inr']:,.0f}/mo (Rs {out['est_yearly_savings_inr']:,.0f}/yr)\n"
            f"- Gross cost: Rs {out['gross_system_cost_inr']:,.0f} | Central CFA subsidy: Rs {out['central_subsidy_inr']:,.0f} | Net cost: Rs {out['net_system_cost_inr']:,.0f}\n"
            f"- Simple payback: {payback} | Bill offset coverage: {out['bill_coverage_pct']:.1f}%"
        )

    return "\n".join(parts)


def _fallback_answer(
    question: str,
    advisor_result: dict[str, Any] | None,
    model_metrics: dict[str, Any] | None,
) -> str:
    q = question.lower().strip()
    has_adv = bool(advisor_result and advisor_result.get("ok"))

    # --- Subsidy queries ---
    if any(k in q for k in ["subsidy", "cfa", "surya ghar", "grant", "scheme", "eligibility", "oreda"]):
        lines = [
            "### Verified Central Subsidy (PM Surya Ghar: Muft Bijli Yojana)",
            "- **1 kW residential**: ₹30,000",
            "- **2 kW residential**: ₹60,000",
            "- **3 kW to 10 kW residential**: **₹78,000** (maximum cap at 3 kW)",
            "- **Key eligibility**: residential DISCOM connection (TPCODL/TPNODL/TPSODL/TPWODL), shadow-free roof, ALMM/DCR compliant modules & inverter, installed via an empanelled vendor on the national portal.",
            "- **State top-up note**: This app does **not** assume an Odisha state top-up amount—please verify active state notifications on the PM Surya Ghar portal or with OREDA.",
        ]
        if has_adv:
            out = advisor_result["outputs"]
            inp = advisor_result["inputs"]
            lines.append(
                f"\nBased on your current advisor input (**{inp['capacity_kw']:.1f} kW**, {inp['consumer_category']}), "
                f"the estimated central subsidy is **₹{out['central_subsidy_inr']:,.0f}**, reducing gross cost from "
                f"₹{out['gross_system_cost_inr']:,.0f} to **₹{out['net_system_cost_inr']:,.0f}** *(gross cost is an assumption)*."
            )
        return "\n".join(lines)

    # --- Payback / savings queries ---
    if any(k in q for k in ["payback", "saving", "roi", "cost", "money", "bill", "earn", "worth"]):
        if not has_adv:
            return (
                "Please enter your **monthly consumption, electricity tariff, and proposed solar capacity** "
                "on the **Household Solar Advisor** page first. I only explain savings and payback from your "
                "actual entered values—never invented numbers."
            )
        inp = advisor_result["inputs"]
        out = advisor_result["outputs"]
        pb = f"**{out['payback_years']} years**" if out["payback_years"] is not None else "unavailable"
        return (
            "### Your Estimated Savings & Payback *(Illustrative Estimate)*\n"
            f"- **Estimated monthly savings**: **₹{out['est_monthly_savings_inr']:,.0f}/month** "
            f"(**₹{out['est_yearly_savings_inr']:,.0f}/year**)\n"
            f"- **Bill coverage**: ~**{out['bill_coverage_pct']:.1f}%** of your {inp['monthly_consumption_kwh']:.0f} kWh/month usage\n"
            f"- **Gross cost → Net cost after CFA**: ₹{out['gross_system_cost_inr']:,.0f} → **₹{out['net_system_cost_inr']:,.0f}**\n"
            f"- **Simple payback**: {pb}\n\n"
            "*Assumptions*: uses your entered tariff (₹"
            f"{inp['tariff_inr_per_kwh']:.2f}/kWh), specific yield ({inp['specific_yield_kwh_per_kw_month']:.0f} kWh/kWp/mo), "
            f"and system cost (₹{inp['system_cost_inr_per_kw']:,.0f}/kW). Simple payback excludes financing interest, "
            "maintenance, panel degradation, and future tariff changes."
        )

    # --- Sizing queries ---
    if any(k in q for k in ["size", "sizing", "kw", "capacity", "how big", "recommend"]):
        if not has_adv:
            return (
                "To suggest a starting system size, go to the **Household Solar Advisor** page and enter your "
                "monthly electricity consumption (kWh). As a simple rule of thumb: "
                "`recommended kW ≈ monthly consumption ÷ specific yield (kWh/kWp/month)`."
            )
        inp = advisor_result["inputs"]
        out = advisor_result["outputs"]
        return (
            "### Solar System Sizing Guidance *(Rule-of-Thumb Estimate)*\n"
            f"- Your monthly usage: **{inp['monthly_consumption_kwh']:.0f} kWh/month**\n"
            f"- Assumed yield: **{inp['specific_yield_kwh_per_kw_month']:.0f} kWh/kWp/month**\n"
            f"- Rule-of-thumb suggested size: **{out['recommended_capacity_kw']:.1f} kW** "
            f"(you currently selected **{inp['capacity_kw']:.1f} kW**, covering ~**{out['bill_coverage_pct']:.1f}%** of usage).\n"
            "- For PM Surya Ghar residential subsidy, central CFA caps at **3 kW (₹78,000)**—sizing above 3 kW still helps high-consumption homes offset bills, though no extra central subsidy applies.\n"
            "- Final sizing should be confirmed with an empanelled vendor after checking shadow-free roof area and sanctioned load."
        )

    # --- ML prediction / model queries ---
    if any(k in q for k in ["model", "predict", "ml", "wape", "mae", "accuracy", "random forest", "gradient", "generation"]):
        lines = []
        if model_metrics:
            sel = model_metrics.get("selected_model", "Unknown")
            matched = next(
                (m for m in model_metrics.get("models", []) if m["name"] == sel),
                None,
            )
            if matched:
                cv = matched["cv_metrics"]
                va = matched["val_metrics"]
                lines.extend([
                    f"### ML Solar Generation Model (`{sel}`)",
                    f"- **5-fold consumer-grouped CV (train)**: WAPE **{cv['wape_pct']:.2f}%**, MAE **{cv['mae']:.2f} kWh**",
                    f"- **Holdout validation (`val/`)**: WAPE **{va['wape_pct']:.2f}%**, MAE **{va['mae']:.2f} kWh**, R² **{va['r2']:.3f}**",
                    "- **How it works**: uses only test-available billing fields (grid export, grid import, sanctioned/billed load, meter dates, `SOL` route markers, and pre-solar consumer import baseline). Withheld columns (`tot_sol_gen_units_kwh`, `tot_sol_gen_units_kvh`, `gross_cons_units`) are strictly excluded.",
                    "- **Why predictions vary from a household calculator**: the ML model predicts *actual metered billing-period generation* for existing solar accounts, while the Household Advisor estimates *prospective* generation using an editable yield assumption (no roof/irradiance data exists in the dataset).",
                ])
        if has_adv:
            out = advisor_result["outputs"]
            lines.append(
                f"\nYour current **Household Advisor** estimate (not an ML output) is "
                f"**{out['est_monthly_gen_kwh']:.1f} kWh/month** ({out['est_yearly_gen_kwh']:.0f} kWh/year)."
            )
        return "\n".join(lines) if lines else "Model metrics file is not available yet. Run `scripts/train_model.py` first."

    # --- General help ---
    return (
        "I'm a **guidance assistant** (read-only; I don't make decisions or contact consumers). "
        "Ask me about:\n"
        "- **Solar generation predictions** & ML model performance (WAPE, MAE, features)\n"
        "- **Estimated monthly/yearly savings** & **payback period** (from your Household Advisor inputs)\n"
        "- **PM Surya Ghar central subsidy** slabs & eligibility\n"
        "- **Solar system sizing** trade-offs\n\n"
        "*Tip*: Adjust inputs on the **Household Solar Advisor** page first so my explanations use your exact numbers."
    )


def answer_question(
    question: str,
    advisor_result: dict[str, Any] | None = None,
    model_metrics: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return (answer_markdown, mode_label)."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return (
            _fallback_answer(question, advisor_result, model_metrics),
            "Safe Grounded Mode (no LLM API key configured)",
        )

    context = _build_grounding_context(advisor_result, model_metrics)
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    system_prompt = (
        "You are a concise, helpful guidance assistant for the Odisha Rooftop Solar Adoption Platform. "
        "STRICT RULES:\n"
        "1. Only quote numbers, metrics, and subsidy rules present in the CONTEXT below.\n"
        "2. Never invent tariffs, Odisha state top-ups, roof sizes, savings, or predictions.\n"
        "3. Clearly distinguish ML predictions (meter-reading based) from illustrative Household Advisor estimates.\n"
        "4. You are advisory only — never claim to submit applications or contact consumers.\n\n"
        f"CONTEXT:\n{context}"
    )

    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps({
                "model": model_name,
                "temperature": 0.2,
                "max_tokens": 450,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
            }),
            timeout=25,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        return text, f"LLM Mode ({model_name}, grounded)"
    except Exception as exc:
        fallback = _fallback_answer(question, advisor_result, model_metrics)
        return (
            f"{fallback}\n\n*(Note: LLM API call failed — fell back safely: `{type(exc).__name__}`)*",
            "Safe Grounded Fallback Mode",
        )

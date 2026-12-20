"""Odisha Rooftop Solar Adoption Acceleration Platform — Streamlit entrypoint."""

from __future__ import annotations

import streamlit as st

from src.pages import (
    ai_assistant_page,
    discom_analytics,
    household_advisor,
    landing,
    model_performance,
)

st.set_page_config(
    page_title="Odisha Rooftop Solar Platform",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #78350F 100%);
        color: #FFFFFF;
        padding: 2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.2);
        color: #FCD34D;
        border: 1px solid rgba(252, 211, 77, 0.4);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 0.28rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.8rem;
    }
    .hero-card h1 {
        color: #FFFFFF !important;
        font-size: 2.05rem;
        margin: 0 0 0.5rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        color: #E2E8F0;
        font-size: 1.02rem;
        margin: 0;
        max-width: 780px;
    }
    .module-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #D97706;
        border-radius: 12px;
        padding: 1.15rem 1.2rem;
        height: 100%;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .module-card h3 {
        margin: 0.5rem 0 0.4rem 0;
        font-size: 1.12rem;
        color: #0F172A;
    }
    .module-card p {
        font-size: 0.9rem;
        color: #475569;
        margin: 0;
    }
    .module-tag {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 0.18rem 0.5rem;
        border-radius: 6px;
    }
    .tag-estimate { background: #FEF3C7; color: #92400E; }
    .tag-ml { background: #CCFBF1; color: #115E59; }
    .tag-ai { background: #E0E7FF; color: #3730A3; }
    .inline-badge-est {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        vertical-align: middle;
        margin-left: 0.35rem;
    }
    .page-header {
        margin-bottom: 1rem;
        padding-bottom: 0.55rem;
        border-bottom: 2px solid #E2E8F0;
    }
    .page-header h2 {
        margin: 0 0 0.2rem 0;
        color: #0F172A;
    }
    .page-header p {
        margin: 0;
        color: #475569;
        font-size: 0.95rem;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGES = {
    "🏠 Dashboard Overview": landing.render,
    "☀️ Household Solar Advisor": household_advisor.render,
    "📊 DISCOM Analytics": discom_analytics.render,
    "🤖 AI Solar Assistant": ai_assistant_page.render,
    "📈 Model Performance": model_performance.render,
}

with st.sidebar:
    st.markdown("## ☀️ Odisha Solar Platform")
    st.caption("Problem 5 · Hackathon 2027")
    selection = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Data & Model Policy**")
    st.caption(
        "- Masked utility dataset kept local\n"
        "- ML results from actual experiments\n"
        "- Estimates labeled separately from ML\n"
        "- No API keys stored in code"
    )

PAGES[selection]()

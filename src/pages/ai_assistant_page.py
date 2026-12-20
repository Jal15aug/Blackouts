"""AI Solar Guidance Assistant page."""

from __future__ import annotations

import streamlit as st

from src.ai_assistant import answer_question, has_llm_key
from src.data_loader import load_model_metrics

QUICK_PROMPTS = [
    "Explain my estimated monthly savings and payback period.",
    "What PM Surya Ghar subsidy am I eligible for?",
    "How should I choose my solar system size?",
    "How accurate is the ML solar generation model?",
]


def render() -> None:
    st.markdown(
        '<div class="page-header"><h2>AI Solar Guidance Assistant</h2>'
        '<p>Advisory Q&A grounded strictly in your Household Advisor results, actual ML metrics, '
        'and verified PM Surya Ghar central subsidy rules.</p></div>',
        unsafe_allow_html=True,
    )

    try:
        metrics = load_model_metrics()
    except FileNotFoundError:
        metrics = None

    advisor_result = st.session_state.get("advisor_result")

    mode_col, ctx_col = st.columns([1.2, 1.8])
    with mode_col:
        if has_llm_key():
            st.success("Mode: **LLM API Connected** (via `OPENAI_API_KEY` env var, grounded)")
        else:
            st.info("Mode: **Safe Grounded Mode** (no API key set — works offline with verified explanations)")
    with ctx_col:
        if advisor_result and advisor_result.get("ok"):
            inp = advisor_result["inputs"]
            st.success(
                f"Using your Household Advisor inputs: **{inp['monthly_consumption_kwh']:.0f} kWh/mo**, "
                f"**₹{inp['tariff_inr_per_kwh']:.2f}/kWh**, **{inp['capacity_kw']:.1f} kW** ({inp['consumer_category']})."
            )
        else:
            st.warning(
                "No Household Advisor calculation in session yet. Visit **Household Solar Advisor** "
                "first if you want personalized savings/payback explanations."
            )

    st.caption(
        "This is a read-only guidance assistant—not an autonomous agent. "
        "It does not submit applications, invent tariffs/subsidies, or contact consumers."
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I can explain **ML solar generation predictions**, **savings & payback**, "
                    "**PM Surya Ghar subsidy slabs**, and **system sizing** using only verified rules "
                    "and the values calculated in this app. Try a quick prompt below or ask your own question."
                ),
                "mode": "Ready",
            }
        ]

    # Quick prompt buttons
    q_cols = st.columns(2)
    clicked_prompt = None
    for idx, prompt in enumerate(QUICK_PROMPTS):
        with q_cols[idx % 2]:
            if st.button(prompt, key=f"quick_prompt_{idx}", width="stretch"):
                clicked_prompt = prompt

    # Render history
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("mode"):
                st.caption(msg["mode"])

    user_input = st.chat_input("Ask about solar generation, savings, subsidy, sizing, or payback...")
    active_question = clicked_prompt or user_input

    if active_question:
        st.session_state["chat_history"].append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        reply, mode_label = answer_question(
            active_question,
            advisor_result=advisor_result,
            model_metrics=metrics,
        )
        st.session_state["chat_history"].append({
            "role": "assistant",
            "content": reply,
            "mode": mode_label,
        })
        with st.chat_message("assistant"):
            st.markdown(reply)
            st.caption(mode_label)
        st.rerun()

    if len(st.session_state["chat_history"]) > 1:
        if st.button("Clear conversation"):
            st.session_state.pop("chat_history", None)
            st.rerun()

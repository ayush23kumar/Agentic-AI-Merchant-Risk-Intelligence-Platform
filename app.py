from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from risk_engine import analyze_merchants

st.set_page_config(
    page_title="Merchant Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Agentic AI Merchant Risk Intelligence")
st.caption(
    "A transparent, multi-stage AI-agent-style workflow for exploring merchant transaction risk."
)

SAMPLE = pd.DataFrame(
    [
        ["M-1001", 1200, "Grocery", "India", 3, 0.004, 0],
        ["M-1002", 2450, "Fashion", "India", 5, 0.008, 0],
        ["M-1003", 890, "Food", "India", 2, 0.002, 0],
        ["M-1004", 7200, "Electronics", "India", 8, 0.012, 0],
        ["M-1005", 1500, "Grocery", "India", 4, 0.006, 0],
        ["M-1006", 980, "Food", "India", 2, 0.003, 0],
        ["M-1007", 3400, "Fashion", "India", 6, 0.009, 0],
        ["M-1008", 2100, "Home", "India", 3, 0.005, 0],
        ["M-1009", 125000, "Electronics", "Unknown", 42, 0.092, 1],
        ["M-1010", 98000, "Digital Goods", "Unknown", 31, 0.071, 1],
        ["M-1011", 1850, "Grocery", "India", 4, 0.007, 0],
        ["M-1012", 5600, "Travel", "India", 7, 0.018, 1],
        ["M-1013", 760, "Food", "India", 2, 0.001, 0],
        ["M-1014", 67000, "Electronics", "Unknown", 28, 0.061, 1],
        ["M-1015", 2900, "Fashion", "India", 5, 0.011, 0],
        ["M-1016", 1350, "Grocery", "India", 3, 0.004, 0],
        ["M-1017", 4200, "Home", "India", 9, 0.014, 0],
        ["M-1018", 1100, "Food", "India", 2, 0.003, 0],
        ["M-1019", 88000, "Digital Goods", "Unknown", 36, 0.084, 1],
        ["M-1020", 2300, "Fashion", "India", 4, 0.006, 0],
    ],
    columns=[
        "merchant_id", "amount", "category", "country",
        "transactions_last_hour", "chargeback_rate", "is_new_device",
    ],
)

with st.sidebar:
    st.header("Data input")
    st.write("Use the built-in fictional dataset or upload your own CSV.")
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    st.divider()
    st.caption("Required CSV columns: merchant_id, amount")
    st.caption(
        "Optional: category, country, transactions_last_hour, "
        "chargeback_rate (0–1), is_new_device (0/1)."
    )
    st.warning(
        "Educational demo only. Do not upload real customer, card, "
        "account, or confidential banking data."
    )

try:
    if uploaded is not None:
        source_df = pd.read_csv(uploaded)
        st.info(f"Analysing uploaded file: {uploaded.name}")
    else:
        source_df = SAMPLE.copy()
        st.info("Showing built-in fictional sample data. Upload a CSV to analyse your own test dataset.")

    results, summary = analyze_merchants(source_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions analysed", summary["transactions"])
    c2.metric("High risk", summary["high_risk"])
    c3.metric("Medium risk", summary["medium_risk"])
    c4.metric("Average risk score", f'{summary["avg_risk"]}/100')

    st.subheader("Agent workflow")
    cols = st.columns(4)
    for col, agent in zip(cols, summary["agents"]):
        with col:
            st.success(f'✓ {agent["name"]}')
            st.caption(agent["detail"])

    left, right = st.columns(2)
    with left:
        st.subheader("Risk distribution")
        distribution = (
            results["risk_level"].value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
            .rename_axis("Risk level")
            .reset_index(name="Merchants")
        )
        fig = px.bar(
            distribution, x="Risk level", y="Merchants",
            color="Risk level", text="Merchants",
            category_orders={"Risk level": ["Low", "Medium", "High"]},
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Risk score by merchant")
        score_fig = px.scatter(
            results, x="amount", y="risk_score",
            color="risk_level", hover_name="merchant_id",
            hover_data=["category", "risk_reasons"],
            labels={"amount": "Transaction amount", "risk_score": "Risk score"},
        )
        st.plotly_chart(score_fig, use_container_width=True)

    st.subheader("Merchant risk register")
    view = results[
        ["merchant_id", "category", "amount", "risk_score",
         "risk_level", "risk_reasons", "recommended_action"]
    ].sort_values("risk_score", ascending=False)
    st.dataframe(view, use_container_width=True, hide_index=True)

    st.subheader("Investigate a merchant")
    selected = st.selectbox("Choose merchant", results["merchant_id"].tolist())
    record = results.loc[results["merchant_id"] == selected].iloc[0]
    st.metric("Risk score", f'{record["risk_score"]}/100', record["risk_level"])
    st.write("**Signals:**", record["risk_reasons"])
    st.write("**Suggested next step:**", record["recommended_action"])

    st.download_button(
        "Download risk report (CSV)",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="merchant_risk_report.csv",
        mime="text/csv",
    )

    with st.expander("View input data"):
        st.dataframe(source_df, use_container_width=True, hide_index=True)

except Exception as exc:
    st.error(f"Could not analyse this file: {exc}")

st.divider()
st.caption(
    "Prototype for learning and demonstration. Risk scores are heuristic outputs, "
    "not validated credit, fraud, compliance, or banking decisions. Always require "
    "human review and independent validation before any real-world use."
)

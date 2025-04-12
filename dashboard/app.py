"""
SME Credit Risk Engine — Streamlit Dashboard
4 tabs: EDA | Predict | Model Performance | RAG Chatbot
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SME Credit Risk Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent
_MODEL_FILE = _ROOT / "models" / "xgboost_credit_risk.pkl"
_FEATURES_FILE = _ROOT / "models" / "feature_names.json"
_REPORT_FILE = _ROOT / "models" / "model_report.json"
_RAW_DATA = _ROOT / "data" / "raw" / "sme_loan_applications.csv"

# ── Encoding maps ─────────────────────────────────────────────────────────────
_COUNTRY_ENCODE = {"ID": 0, "KE": 1, "NG": 2, "PH": 3, "TH": 4, "VN": 5}
_SECTOR_ENCODE = {
    "agriculture": 0, "construction": 1, "food_beverage": 2,
    "healthcare": 3, "manufacturing": 4, "retail": 5,
    "services": 6, "transport": 7,
}
_EDU_ENCODE = {
    "bachelor": 0, "master": 1, "phd": 2,
    "primary": 3, "secondary": 4, "vocational": 5,
}
_EDUCATION_ORDINAL = {
    "primary": 1, "secondary": 2, "vocational": 3,
    "bachelor": 4, "master": 5, "phd": 6,
}
_SECTOR_RISK = {
    "agriculture": 0.70, "construction": 0.60, "transport": 0.55,
    "manufacturing": 0.50, "food_beverage": 0.45, "retail": 0.40,
    "healthcare": 0.30, "services": 0.35,
}


# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading data…")
def load_data() -> pd.DataFrame:
    if not _RAW_DATA.exists():
        return pd.DataFrame()
    return pd.read_csv(_RAW_DATA)


@st.cache_resource(show_spinner="Loading model…")
def load_model() -> tuple[Any, list[str]]:
    if not _MODEL_FILE.exists() or not _FEATURES_FILE.exists():
        return None, []
    with open(_MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    with open(_FEATURES_FILE) as f:
        feature_names = json.load(f)
    return model, feature_names


@st.cache_data(show_spinner="Loading report…")
def load_report() -> dict:
    if not _REPORT_FILE.exists():
        return {}
    with open(_REPORT_FILE) as f:
        return json.load(f)


# ── Feature builder ───────────────────────────────────────────────────────────

def build_feature_row(inputs: dict) -> dict:
    rev = inputs["monthly_revenue_usd"]
    exp = inputs["monthly_expenses_usd"]
    loan = inputs["loan_amount_requested_usd"]
    term = inputs["loan_term_months"]
    has_online = (inputs.get("google_review_score", 0) > 0) or inputs.get("social_media_presence", False)

    return {
        "country_code": float(_COUNTRY_ENCODE.get(inputs["country_code"], 0)),
        "sector": float(_SECTOR_ENCODE.get(inputs["sector"], 0)),
        "years_in_operation": float(inputs["years_in_operation"]),
        "num_employees": float(inputs["num_employees"]),
        "monthly_revenue_usd": float(rev),
        "monthly_expenses_usd": float(exp),
        "has_existing_loan": float(inputs["has_existing_loan"]),
        "num_previous_loans": float(inputs["num_previous_loans"]),
        "previous_loan_default": float(inputs["previous_loan_default"]),
        "has_bank_account": float(inputs["has_bank_account"]),
        "has_business_registration": float(inputs["has_business_registration"]),
        "social_media_presence": float(inputs.get("social_media_presence", False)),
        "owner_age": float(inputs["owner_age"]),
        "owner_education": float(_EDU_ENCODE.get(inputs["owner_education"], 0)),
        "loan_amount_requested_usd": float(loan),
        "loan_term_months": float(term),
        "application_year": float(inputs["application_year"]),
        "application_month": float(inputs["application_month"]),
        "monthly_net_income": float(rev - exp),
        "expense_ratio": float(exp / (rev + 1e-9)),
        "revenue_per_employee": float(rev / (inputs["num_employees"] + 1e-9)),
        "loan_to_monthly_revenue": float(loan / (rev + 1e-9)),
        "debt_to_income_ratio": float(loan / (rev * term + 1e-9)),
        "has_online_presence": float(has_online),
        "education_score": float(_EDUCATION_ORDINAL.get(inputs["owner_education"], 1)),
        "sector_risk_score": float(_SECTOR_RISK.get(inputs["sector"], 0.5)),
        "business_maturity": float(np.log1p(inputs["years_in_operation"])),
        "credit_history_score": float(
            min(inputs["num_previous_loans"] / 5.0, 1.0) * 0.4
            + float(inputs["previous_loan_default"]) * 0.6
        ),
        "macro_gdp_growth_pct": 0.0,
        "macro_inflation_pct": 0.0,
        "macro_unemployment_pct": 0.0,
        "macro_ease_of_business": 0.0,
        "macro_domestic_credit_pct_gdp": 0.0,
        "macro_gdp_per_capita": 0.0,
    }


def tier_and_decision(prob: float) -> tuple[str, str]:
    if prob < 0.10:
        return "very_low", "approve"
    elif prob < 0.20:
        return "low", "approve"
    elif prob < 0.35:
        return "medium", "review"
    elif prob < 0.50:
        return "high", "decline"
    else:
        return "very_high", "decline"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    st.title("SME Credit Risk Engine")
    st.caption("Alternative credit scoring for SME loan applications in emerging markets")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["EDA", "Predict", "Model Performance", "RAG Chatbot"]
    )

    # ── TAB 1: EDA ────────────────────────────────────────────────────────────
    with tab1:
        st.header("Exploratory Data Analysis")
        df = load_data()
        if df.empty:
            st.warning(f"Raw data not found at {_RAW_DATA}. Please run the data ingestion pipeline.")
            st.stop()

        # KPI metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Applications", f"{len(df):,}")
        col2.metric("Default Rate", f"{df['default_12m'].mean():.1%}")
        col3.metric("Median Revenue (USD)", f"${df['monthly_revenue_usd'].median():,.0f}")
        col4.metric("Countries", str(df["country_code"].nunique()))

        st.divider()

        # Default rate by country
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Default Rate by Country")
            country_dr = (
                df.groupby("country_code")["default_12m"]
                .mean()
                .reset_index()
                .rename(columns={"default_12m": "default_rate"})
                .sort_values("default_rate", ascending=False)
            )
            fig = px.bar(
                country_dr, x="country_code", y="default_rate",
                color="default_rate", color_continuous_scale="Reds",
                labels={"country_code": "Country", "default_rate": "Default Rate"},
                text_auto=".1%",
            )
            fig.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.subheader("Default Rate by Sector")
            sector_dr = (
                df.groupby("sector")["default_12m"]
                .mean()
                .reset_index()
                .rename(columns={"default_12m": "default_rate"})
                .sort_values("default_rate", ascending=False)
            )
            fig = px.bar(
                sector_dr, x="sector", y="default_rate",
                color="default_rate", color_continuous_scale="Oranges",
                labels={"sector": "Sector", "default_rate": "Default Rate"},
                text_auto=".1%",
            )
            fig.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        # Revenue and loan distributions - fixed log_x rendering issue in plotly 6.x
        col_c, col_d = st.columns(2)
        with col_c:
            st.subheader("Monthly Revenue by Default Status")
            df_rev = df[["monthly_revenue_usd", "default_12m"]].copy()
            df_rev["log_revenue"] = np.log10(df_rev["monthly_revenue_usd"].clip(lower=1))
            df_rev["Status"] = df_rev["default_12m"].map({0: "No Default", 1: "Default"}).astype(str)
            fig = go.Figure()
            for label, color in [("No Default", "#2196F3"), ("Default", "#F44336")]:
                vals = df_rev.loc[df_rev["Status"] == label, "log_revenue"]
                fig.add_trace(go.Histogram(
                    x=vals, name=label, opacity=0.7,
                    marker_color=color, nbinsx=40,
                ))
            fig.update_layout(
                barmode="overlay",
                xaxis_title="Monthly Revenue (USD, log₁₀ scale)",
                yaxis_title="Count",
                legend_title_text="Status",
                xaxis=dict(
                    tickvals=[2, 3, 4, 5, 6],
                    ticktext=["$100", "$1K", "$10K", "$100K", "$1M"],
                ),
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_d:
            st.subheader("Loan Amount by Default Status")
            df_loan = df[["loan_amount_requested_usd", "default_12m"]].copy()
            df_loan["log_loan"] = np.log10(df_loan["loan_amount_requested_usd"].clip(lower=1))
            df_loan["Status"] = df_loan["default_12m"].map({0: "No Default", 1: "Default"}).astype(str)
            fig = go.Figure()
            for label, color in [("No Default", "#2196F3"), ("Default", "#F44336")]:
                vals = df_loan.loc[df_loan["Status"] == label, "log_loan"]
                fig.add_trace(go.Histogram(
                    x=vals, name=label, opacity=0.7,
                    marker_color=color, nbinsx=40,
                ))
            fig.update_layout(
                barmode="overlay",
                xaxis_title="Loan Amount (USD, log₁₀ scale)",
                yaxis_title="Count",
                legend_title_text="Status",
                xaxis=dict(
                    tickvals=[3, 4, 5],
                    ticktext=["$1K", "$10K", "$100K"],
                ),
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Scatter and box
        col_e, col_f = st.columns(2)
        with col_e:
            st.subheader("Loan Amount vs Monthly Revenue")
            sample = df.sample(min(2000, len(df)), random_state=42).copy()
            sample["Default"] = sample["default_12m"].map({0: "No Default", 1: "Default"})
            fig = px.scatter(
                sample,
                x="monthly_revenue_usd",
                y="loan_amount_requested_usd",
                color="Default",
                log_x=True, log_y=True,
                opacity=0.5,
                color_discrete_map={"No Default": "#2196F3", "Default": "#F44336"},
                category_orders={"Default": ["No Default", "Default"]},
                labels={
                    "monthly_revenue_usd": "Monthly Revenue (USD)",
                    "loan_amount_requested_usd": "Loan Amount (USD)",
                },
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_f:
            st.subheader("Years in Operation by Default Status")
            df_box = df.copy()
            df_box["Default"] = df_box["default_12m"].map({0: "No Default", 1: "Default"})
            fig = px.box(
                df_box, x="Default", y="years_in_operation",
                color="Default",
                color_discrete_map={"No Default": "#2196F3", "Default": "#F44336"},
                category_orders={"Default": ["No Default", "Default"]},
                labels={"Default": "Status", "years_in_operation": "Years in Operation"},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Raw data expander
        with st.expander("View Raw Data"):
            st.dataframe(df, use_container_width=True, height=400)

    # ── TAB 2: PREDICT ────────────────────────────────────────────────────────
    with tab2:
        st.header("Loan Application Scoring")

        model, feature_names = load_model()
        if model is None:
            st.warning(f"Model not found at {_MODEL_FILE}. Please run the training pipeline first.")
            st.stop()

        with st.form("prediction_form"):
            st.subheader("Business Profile")
            bp_col1, bp_col2, bp_col3 = st.columns(3)
            with bp_col1:
                country_code = st.selectbox("Country", options=list(_COUNTRY_ENCODE.keys()), index=3)
                sector = st.selectbox("Sector", options=list(_SECTOR_ENCODE.keys()), index=5)
            with bp_col2:
                years_in_operation = st.number_input("Years in Operation", min_value=0, max_value=100, value=5)
                num_employees = st.number_input("Number of Employees", min_value=1, max_value=10000, value=10)
            with bp_col3:
                monthly_revenue_usd = st.number_input("Monthly Revenue (USD)", min_value=100.0, value=15000.0, step=500.0)
                monthly_expenses_usd = st.number_input("Monthly Expenses (USD)", min_value=100.0, value=10000.0, step=500.0)

            st.subheader("Credit History")
            ch_col1, ch_col2, ch_col3 = st.columns(3)
            with ch_col1:
                has_existing_loan = st.checkbox("Has Existing Loan", value=False)
            with ch_col2:
                num_previous_loans = st.number_input("Number of Previous Loans", min_value=0, max_value=20, value=1)
            with ch_col3:
                previous_loan_default = st.checkbox("Previous Loan Default", value=False)

            st.subheader("Formal Indicators")
            fi_col1, fi_col2 = st.columns(2)
            with fi_col1:
                has_bank_account = st.checkbox("Has Bank Account", value=True)
            with fi_col2:
                has_business_registration = st.checkbox("Has Business Registration", value=True)

            st.subheader("Online Presence")
            op_col1, op_col2 = st.columns(2)
            with op_col1:
                google_review_score = st.slider(
                    "Google Review Score (0 = none)", min_value=0.0, max_value=5.0, value=0.0, step=0.1
                )
            with op_col2:
                social_media_presence = st.checkbox("Social Media Presence", value=False)

            st.subheader("Owner Profile")
            ow_col1, ow_col2 = st.columns(2)
            with ow_col1:
                owner_age = st.number_input("Owner Age", min_value=18, max_value=100, value=35)
            with ow_col2:
                owner_education = st.selectbox("Owner Education", options=list(_EDU_ENCODE.keys()), index=0)

            st.subheader("Loan Request")
            lr_col1, lr_col2, lr_col3, lr_col4 = st.columns(4)
            with lr_col1:
                loan_amount_requested_usd = st.number_input("Loan Amount (USD)", min_value=100.0, value=50000.0, step=1000.0)
            with lr_col2:
                loan_term_months = st.number_input("Loan Term (months)", min_value=1, max_value=120, value=24)
            with lr_col3:
                application_year = st.number_input("Application Year", min_value=2000, max_value=2100, value=2024)
            with lr_col4:
                application_month = st.number_input("Application Month", min_value=1, max_value=12, value=6)

            submitted = st.form_submit_button("Score Application", use_container_width=True, type="primary")

        if submitted:
            inputs = {
                "country_code": country_code,
                "sector": sector,
                "years_in_operation": years_in_operation,
                "num_employees": num_employees,
                "monthly_revenue_usd": monthly_revenue_usd,
                "monthly_expenses_usd": monthly_expenses_usd,
                "has_existing_loan": has_existing_loan,
                "num_previous_loans": num_previous_loans,
                "previous_loan_default": previous_loan_default,
                "has_bank_account": has_bank_account,
                "has_business_registration": has_business_registration,
                "google_review_score": google_review_score,
                "social_media_presence": social_media_presence,
                "owner_age": owner_age,
                "owner_education": owner_education,
                "loan_amount_requested_usd": loan_amount_requested_usd,
                "loan_term_months": loan_term_months,
                "application_year": application_year,
                "application_month": application_month,
            }

            feature_row = build_feature_row(inputs)
            values = [feature_row.get(f, 0.0) for f in feature_names]
            X = pd.DataFrame([values], columns=feature_names)

            prob = float(model.predict_proba(X)[0, 1])
            tier, decision = tier_and_decision(prob)

            st.divider()
            st.subheader("Scoring Result")

            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                # Gauge chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prob * 100,
                    title={"text": "Probability of Default (%)", "font": {"size": 18}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1},
                        "bar": {"color": "darkred" if prob > 0.35 else ("orange" if prob > 0.20 else "green")},
                        "steps": [
                            {"range": [0, 10], "color": "#c8e6c9"},
                            {"range": [10, 20], "color": "#a5d6a7"},
                            {"range": [20, 35], "color": "#fff9c4"},
                            {"range": [35, 50], "color": "#ffccbc"},
                            {"range": [50, 100], "color": "#ffcdd2"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 4},
                            "thickness": 0.75,
                            "value": prob * 100,
                        },
                    },
                    number={"suffix": "%", "font": {"size": 28}},
                ))
                fig_gauge.update_layout(height=300, margin=dict(t=40, b=10, l=20, r=20))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with res_col2:
                tier_labels = {
                    "very_low": "Very Low",
                    "low": "Low",
                    "medium": "Medium",
                    "high": "High",
                    "very_high": "Very High",
                }
                decision_labels = {
                    "approve": "APPROVE",
                    "review": "REVIEW",
                    "decline": "DECLINE",
                }

                st.markdown(f"### Decision: **{decision_labels.get(decision, decision.upper())}**")
                st.markdown(f"### Risk Tier: **{tier_labels.get(tier, tier)}**")
                st.markdown(f"### PD Score: **{prob:.1%}**")

                if decision in ("approve", "review"):
                    max_loan = (1 - prob) * monthly_revenue_usd * loan_term_months * 0.5
                    st.markdown(f"### Recommended Max Loan: **${max_loan:,.0f}**")
                else:
                    st.markdown("### Recommended Max Loan: **N/A (Declined)**")

            # SHAP explanation
            st.subheader("Top 5 Risk Factors (SHAP)")
            try:
                import shap
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X)[0]
                shap_df = (
                    pd.DataFrame({"feature": feature_names, "shap_value": shap_vals})
                    .assign(abs_shap=lambda d: d["shap_value"].abs())
                    .sort_values("abs_shap", ascending=False)
                    .head(5)
                )
                colors = ["#F44336" if v > 0 else "#2196F3" for v in shap_df["shap_value"]]
                fig_shap = go.Figure(go.Bar(
                    x=shap_df["shap_value"],
                    y=shap_df["feature"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{v:+.4f}" for v in shap_df["shap_value"]],
                    textposition="outside",
                ))
                fig_shap.update_layout(
                    title="SHAP Values (red = increases risk, blue = decreases risk)",
                    xaxis_title="SHAP Value",
                    yaxis_title="Feature",
                    height=350,
                    margin=dict(l=180, r=60, t=50, b=40),
                )
                st.plotly_chart(fig_shap, use_container_width=True)
            except Exception as e:
                st.warning(f"SHAP explanation unavailable: {e}")

    # ── TAB 3: MODEL PERFORMANCE ──────────────────────────────────────────────
    with tab3:
        st.header("Model Performance")
        report = load_report()
        if not report:
            st.warning(f"Model report not found at {_REPORT_FILE}.")
            st.stop()

        best = report.get("best_model", "xgboost")
        st.success(f"Best Model: **{best.upper()}** (selected by ROC-AUC)")

        # Metrics comparison table
        st.subheader("Model Comparison")
        models_data = report.get("models", {})
        metric_keys = ["roc_auc", "pr_auc", "ks_statistic", "gini", "brier_score", "f1_score",
                       "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean"]
        rows = []
        for model_name, metrics in models_data.items():
            row = {"Model": model_name}
            for k in metric_keys:
                row[k.replace("_", " ").title()] = metrics.get(k, "N/A")
            rows.append(row)
        if rows:
            metrics_df = pd.DataFrame(rows).set_index("Model")
            st.dataframe(metrics_df.style.highlight_max(axis=0, color="#c8e6c9"), use_container_width=True)

        st.divider()

        # Display saved plots in 2-column layout
        plot_pairs = [
            ("models/roc_curves.png", "ROC Curves", "models/pr_curves.png", "Precision-Recall Curves"),
            ("models/shap_importance_bar.png", "SHAP Feature Importance (Bar)", "models/shap_beeswarm.png", "SHAP Beeswarm Plot"),
            ("models/calibration_curve.png", "Calibration Curve", "models/feature_importance.png", "Feature Importance (Gain)"),
        ]

        for left_path, left_cap, right_path, right_cap in plot_pairs:
            col_l, col_r = st.columns(2)
            left_full = _ROOT / left_path
            right_full = _ROOT / right_path
            with col_l:
                st.subheader(left_cap)
                if left_full.exists():
                    st.image(str(left_full), caption=left_cap, use_container_width=True)
                else:
                    st.info(f"Plot not found: {left_path}")
            with col_r:
                st.subheader(right_cap)
                if right_full.exists():
                    st.image(str(right_full), caption=right_cap, use_container_width=True)
                else:
                    st.info(f"Plot not found: {right_path}")
            st.divider()

    # ── TAB 4: RAG CHATBOT ────────────────────────────────────────────────────
    with tab4:
        st.header("Credit Risk Analyst Chatbot")
        st.caption("Ask questions about credit policy, risk factors, model explainability, and sector profiles.")

        # Check for sentence-transformers
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            st.warning(
                "sentence-transformers is not installed. "
                "Install it with: `pip install sentence-transformers faiss-cpu`"
            )
            st.stop()

        # Initialize session state
        if "messages" not in st.session_state:
            st.session_state["messages"] = []
        if "chatbot" not in st.session_state:
            st.session_state["chatbot"] = None
        if "chatbot_ready" not in st.session_state:
            st.session_state["chatbot_ready"] = False

        # Build index on first use
        if not st.session_state["chatbot_ready"]:
            with st.spinner("Building knowledge base index (first run only)…"):
                try:
                    import sys
                    sys.path.insert(0, str(_ROOT))
                    from src.rag.chatbot import CreditRiskChatbot
                    bot = CreditRiskChatbot(
                        kb_dir=str(_ROOT / "data" / "external" / "kb"),
                        index_path=str(_ROOT / "data" / "external" / "faiss_index"),
                    )
                    bot.build_index()
                    st.session_state["chatbot"] = bot
                    st.session_state["chatbot_ready"] = True
                except Exception as e:
                    st.error(f"Failed to build chatbot index: {e}")
                    st.stop()

        # Example questions
        st.subheader("Example Questions")
        example_questions = [
            "What is the debt-to-income ratio threshold?",
            "How does a prior loan default affect the score?",
            "Which sectors have the highest default risk?",
            "How should I interpret a SHAP value of +0.42?",
            "What macroeconomic factors are considered?",
            "What is the recommended maximum loan formula?",
        ]
        eq_cols = st.columns(3)
        for i, q in enumerate(example_questions):
            if eq_cols[i % 3].button(q, key=f"eq_{i}", use_container_width=True):
                st.session_state["messages"].append({"role": "user", "content": q})
                bot = st.session_state["chatbot"]
                try:
                    answer = bot.ask(q, k=4)
                except Exception as e:
                    answer = f"Error: {e}"
                st.session_state["messages"].append({"role": "assistant", "content": answer})

        st.divider()

        # Chat history
        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        if prompt := st.chat_input("Ask a credit risk question…"):
            st.session_state["messages"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            bot = st.session_state["chatbot"]
            with st.chat_message("assistant"):
                with st.spinner("Searching knowledge base…"):
                    try:
                        answer = bot.ask(prompt, k=4)
                    except Exception as e:
                        answer = f"Error retrieving answer: {e}"
                st.markdown(answer)
            st.session_state["messages"].append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()


from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data import generate_customers
from src.modeling import evaluate_models

st.set_page_config(page_title="Churn Intelligence", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {background: #111827; border: 1px solid #263244; padding: 16px; border-radius: 12px;}
    div[data-testid="stMetricValue"] {color: #67e8f9;}
</style>
""", unsafe_allow_html=True)

st.title("📊 Churn Intelligence")
st.caption("Customer retention analytics • Interactive portfolio project • Synthetic demonstration data")

with st.sidebar:
    st.header("Dashboard controls")
    sample_size = st.slider("Synthetic customer records", min_value=1000, max_value=10000, value=5000, step=500)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    st.divider()
    st.caption("All records are synthetically generated. This dashboard does not contain real customer information.")
    st.markdown("[Source code on GitHub](https://github.com/kulkarnielder-ux/customer-churn-analytics-dashboard)")

@st.cache_data(show_spinner=False)
def load_data(n: int, random_seed: int) -> pd.DataFrame:
    return generate_customers(n_samples=n, random_state=random_seed)

@st.cache_data(show_spinner="Training and evaluating models…")
def get_model_results(data: pd.DataFrame):
    return evaluate_models(data)

data = load_data(sample_size, int(seed))

st.markdown("### Business overview")
total_customers = len(data)
churned = int(data["churn"].sum())
churn_rate = data["churn"].mean()
monthly_revenue = data["monthly_charges"].sum()
revenue_at_risk = data.loc[data["churn"] == 1, "monthly_charges"].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{total_customers:,}")
c2.metric("Churn rate", f"{churn_rate:.1%}")
c3.metric("Churned customers", f"{churned:,}")
c4.metric("Monthly revenue at risk", f"₹{revenue_at_risk:,.0f}", help="Sum of monthly charges for customers labelled as churned in this synthetic dataset.")

st.caption(f"Total simulated monthly charges: ₹{monthly_revenue:,.0f} • Revenue-at-risk is an illustrative proxy, not realized loss.")

st.divider()
st.markdown("### Explore customer segments")
f1, f2, f3 = st.columns(3)
contract_options = ["All"] + sorted(data["contract_type"].unique().tolist())
payment_options = ["All"] + sorted(data["payment_method"].unique().tolist())
internet_options = ["All"] + sorted(data["internet_service"].unique().tolist())
contract = f1.selectbox("Contract type", contract_options)
payment = f2.selectbox("Payment method", payment_options)
internet = f3.selectbox("Internet service", internet_options)

filtered = data.copy()
if contract != "All":
    filtered = filtered[filtered["contract_type"] == contract]
if payment != "All":
    filtered = filtered[filtered["payment_method"] == payment]
if internet != "All":
    filtered = filtered[filtered["internet_service"] == internet]

st.divider()
st.markdown("### Executive insights")
st.caption("A decision-focused summary of the currently selected synthetic customer segment.")

if filtered.empty:
    st.info("Executive insights will appear when at least one customer matches the selected filters.")
else:
    selected_customers = len(filtered)
    selected_churned = int(filtered["churn"].sum())
    selected_churn_rate = float(filtered["churn"].mean())
    selected_revenue_at_risk = float(
        filtered.loc[filtered["churn"] == 1, "monthly_charges"].sum()
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Selected customers", f"{selected_customers:,}")
    e2.metric("Segment churn rate", f"{selected_churn_rate:.1%}")
    e3.metric("Churned in segment", f"{selected_churned:,}")
    e4.metric("Monthly charges at risk", f"₹{selected_revenue_at_risk:,.0f}",
              help="Sum of monthly charges for churn-labelled customers in this filtered synthetic segment.")

    risk_segments = (filtered.groupby("contract_type", as_index=False)
                     .agg(customers=("churn", "size"), churn_rate=("churn", "mean"))
                     .sort_values(["churn_rate", "customers"], ascending=[False, False]))
    highest_risk = risk_segments.iloc[0]
    st.markdown(
        f"**Highest-risk contract group:** {highest_risk['contract_type']} — "
        f"{highest_risk['churn_rate']:.1%} churn "
        f"({int(highest_risk['customers']):,} customers in this group)."
    )
    if highest_risk["churn_rate"] >= selected_churn_rate:
        st.write(
            "**Suggested focus:** Review the experience of this contract group first. "
            "Compare onboarding, service issues, and tenure patterns before testing retention actions."
        )
    else:
        st.write(
            "**Suggested focus:** Review the filtered segment as a whole; no contract group "
            "stands out above its overall churn rate in this sample."
        )
    st.caption("These are descriptive summaries of generated data, not forecasts or evidence of real customer behaviour.")

if filtered.empty:
    st.warning("No customers match these filters. Select a broader segment.")
else:
    left, right = st.columns(2)
    churn_by_contract = (filtered.groupby("contract_type", as_index=False)["churn"].mean()
                         .sort_values("churn", ascending=False))
    fig_contract = px.bar(churn_by_contract, x="contract_type", y="churn",
                          labels={"contract_type":"Contract", "churn":"Churn rate"},
                          title="Churn rate by contract", text=churn_by_contract["churn"].map(lambda x:f"{x:.1%}"))
    fig_contract.update_yaxes(tickformat=".0%")
    fig_contract.update_layout(showlegend=False)
    left.plotly_chart(fig_contract, use_container_width=True)

    tenure = filtered.assign(tenure_band=pd.cut(filtered["tenure_months"], bins=[0,12,24,36,48,60,72],
                                                labels=["0–12","13–24","25–36","37–48","49–60","61–72"]))
    churn_by_tenure = tenure.groupby("tenure_band", observed=False, as_index=False)["churn"].mean()
    fig_tenure = px.line(churn_by_tenure, x="tenure_band", y="churn", markers=True,
                         labels={"tenure_band":"Tenure (months)", "churn":"Churn rate"},
                         title="Churn rate by customer tenure")
    fig_tenure.update_yaxes(tickformat=".0%")
    right.plotly_chart(fig_tenure, use_container_width=True)

    left, right = st.columns(2)
    payment_mix = filtered.groupby("payment_method", as_index=False).size()
    left.plotly_chart(px.pie(payment_mix, names="payment_method", values="size", hole=.55,
                             title="Payment method mix"), use_container_width=True)
    charge_fig = px.box(filtered, x="churn", y="monthly_charges", color="churn",
                        labels={"churn":"Churn label", "monthly_charges":"Monthly charges (₹)"},
                        title="Monthly charges by churn status")
    right.plotly_chart(charge_fig, use_container_width=True)

st.divider()
st.markdown("### Machine-learning model comparison")
st.caption("Models are evaluated on a stratified holdout split. Cross-validation is performed on the training partition. All results describe generated data only.")
if st.button("Run model evaluation", type="primary"):
    with st.spinner("Fitting models…"):
        metrics, curves, matrices, importances = get_model_results(data)
    st.session_state["model_metrics"] = metrics
    st.session_state["model_curves"] = curves
    st.session_state["model_matrices"] = matrices
    st.session_state["model_importances"] = importances

if "model_metrics" in st.session_state:
    metrics = st.session_state["model_metrics"]
    st.dataframe(metrics.style.format({
        "Accuracy":"{:.3f}", "Precision":"{:.3f}", "Recall":"{:.3f}",
        "F1":"{:.3f}", "Test ROC-AUC":"{:.3f}", "CV ROC-AUC mean":"{:.3f}", "CV ROC-AUC std":"{:.3f}"
    }), use_container_width=True, hide_index=True)
    curves = st.session_state["model_curves"]
    roc_frame = pd.concat(curves, ignore_index=True)
    roc_fig = px.line(roc_frame, x="false_positive_rate", y="true_positive_rate", color="model",
                      title="ROC curves", labels={"false_positive_rate":"False positive rate",
                      "true_positive_rate":"True positive rate"})
    roc_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash":"dash", "color":"gray"})
    st.plotly_chart(roc_fig, use_container_width=True)
    selected_model = st.selectbox("Confusion matrix model", metrics["Model"].tolist())
    matrix = st.session_state["model_matrices"][selected_model]
    matrix_frame = pd.DataFrame(matrix, index=["Actual retained", "Actual churned"],
                                columns=["Predicted retained", "Predicted churned"])
    st.dataframe(matrix_frame, use_container_width=True)

    st.markdown("#### Feature importance")
    st.caption(
        "Permutation importance measures how much holdout ROC-AUC falls when an input feature is shuffled. "
        "Larger positive values indicate greater model reliance; values near zero indicate little measured impact."
    )
    importance_model = st.selectbox(
        "Feature importance model",
        list(st.session_state["model_importances"].keys())
    )
    importance_frame = st.session_state["model_importances"][importance_model].head(10).sort_values(
        "Importance", ascending=True
    )
    importance_fig = px.bar(
        importance_frame, x="Importance", y="Feature", orientation="h",
        error_x="Importance std", title=f"Top feature importance — {importance_model}",
        labels={"Importance": "Mean decrease in holdout ROC-AUC", "Feature": "Input feature"}
    )
    importance_fig.update_layout(showlegend=False)
    st.plotly_chart(importance_fig, use_container_width=True)
    st.caption(
        "Importance is model-specific and describes this synthetic dataset and holdout sample. "
        "It does not establish causation or prove that changing a feature will reduce churn."
    )

st.divider()
st.markdown("### Retention insights")
st.caption("Insights below reflect the customer segment selected in the filters above.")

if filtered.empty:
    st.info("No retention insights are available because no customers match the selected filters.")
else:
    segment = (filtered.groupby("contract_type", as_index=False)
               .agg(customers=("churn", "size"),
                    churn_rate=("churn", "mean"),
                    average_monthly_charge=("monthly_charges", "mean"))
               .sort_values("churn_rate", ascending=False))

    highest = segment.iloc[0]
    st.info(
        f"**Highest-churn contract segment in the selected data:** {highest['contract_type']} "
        f"({highest['churn_rate']:.1%} churn across {int(highest['customers']):,} simulated customers). "
        "A practical next step would be to investigate contract flexibility, service experience, "
        "and customer tenure before designing retention offers."
    )
    st.dataframe(
        segment.style.format({
            "churn_rate": "{:.1%}",
            "average_monthly_charge": "₹{:,.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )

csv = filtered.to_csv(index=False).encode("utf-8")
st.download_button("Download filtered synthetic data (CSV)", data=csv,
                   file_name="filtered_synthetic_churn_data.csv", mime="text/csv")

st.caption("Portfolio demonstration only. Synthetic correlations are designed for learning and are not evidence of real customer behaviour.")

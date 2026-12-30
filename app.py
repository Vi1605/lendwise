"""LendWise Credit Risk Dashboard."""

import streamlit as st

st.set_page_config(
    page_title="LendWise | Credit Risk Dashboard",
    page_icon="💳",
    layout="wide"
)

st.title("💳 LendWise")
st.subheader("Credit Default Risk Analytics Dashboard")

st.markdown(
    """
    An end-to-end machine learning project that predicts
    repayment difficulties using historical loan application data.

    Explore model performance, business insights, feature importance
    and fairness analysis.
    """
)

st.divider()

st.header("📊 Project Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Loan Applications", "307,511")

with col2:
    st.metric("Default Difficulty Rate", "8.1%")

with col3:
    st.metric("Final ROC AUC", "0.759")

with col4:
    st.metric("Final PR AUC", "0.243")

st.divider()

st.header("🎯 Project Objectives")

st.write("""
1. Predict the probability of repayment difficulties.
2. Compare logistic regression and gradient boosting models.
3. Evaluate hypothetical loan approval strategies.
4. Understand which features influence predictions.
5. Investigate differences in model outcomes across groups.
""")

st.divider()

st.header("🛠 Technologies Used")

st.write(
    "Python | pandas | scikit-learn | matplotlib | "
    "pytest | Streamlit | GitHub"
)

st.info(
    "This dashboard is a portfolio demonstration using historical data. "
    "It is not intended for real lending decisions."
)


st.header("📈 Model Performance Comparison")

import pandas as pd

model_results = pd.DataFrame({
    "Model": ["Logistic Regression", "Gradient Boosting"],
    "ROC AUC": [0.745, 0.755],
    "PR AUC": [0.227, 0.242]
})

st.write("Validation performance of the two machine learning models:")

st.dataframe(model_results, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("ROC AUC Comparison")
    st.bar_chart(model_results.set_index("Model")[["ROC AUC"]])

with col2:
    st.subheader("PR AUC Comparison")
    st.bar_chart(model_results.set_index("Model")[["PR AUC"]])

st.success(
    "Gradient Boosting performed slightly better than Logistic Regression "
    "on both validation metrics."
)

st.divider()

st.header("🔍 Feature Importance")

st.write(
    "Permutation importance identifies which features contribute "
    "most to the model's predictive performance."
)

st.image(
    "reports/feature_importance.png",
    caption="Top 15 features ranked by permutation importance",
    use_container_width=True
)

st.info(
    "External credit-related scores were the strongest predictors. "
    "Feature importance measures predictive usefulness, not causation."
)

st.divider()

st.header("💰 Business Analysis")

st.write(
    "This section explores hypothetical loan approval strategies "
    "using different predicted-risk cut-offs."
)

cutoff_data = pd.DataFrame({
    "Risk Cut-off": ["5%", "8%", "10%", "12%", "15%", "20%", "25%", "30%", "100%"],
    "Approval Rate": [48, 67, 75, 80, 86, 92, 95, 97, 100],
    "Profit Change (%)": [-22.6, -2.1, 3.8, 6.6, 8.7, 9.5, 7.5, 5.3, 0.0]
})
cutoff_data["Cut-off Number"] = [5, 8, 10, 12, 15, 20, 25, 30, 100]
st.dataframe(cutoff_data, use_container_width=True, hide_index=True)

st.subheader("Approval Rate by Risk Cut-off")

st.line_chart(
    cutoff_data.set_index("Cut-off Number")[["Approval Rate"]]
)

st.subheader("Estimated Profit Change by Risk Cut-off")

st.bar_chart(
    cutoff_data.set_index("Cut-off Number")[["Profit Change (%)"]]
)

st.success(
    "Under the illustrative assumptions of a 10% margin and 50% loss, "
    "the 20% risk cut-off produced the highest estimated profit "
    "among the tested cut-offs."
)

st.warning(
    "These profit figures are based on illustrative assumptions "
    "and historical validation data, not real lending outcomes."
)

# Fairness Analysis

st.divider()

st.header("⚖️ Fairness Analysis")

st.write(
    "This section compares hypothetical model outcomes across "
    "gender groups using a 20% predicted-risk cut-off."
)

fairness_data = pd.DataFrame({
    "Group": ["F", "M"],
    "Applicants": [40677, 20823],
    "Approval Rate (%)": [93.4, 88.7],
    "Difficulty Rate (%)": [7.0, 10.1],
    "False Negative Rate (%)": [74.0, 65.7]
})

st.dataframe(
    fairness_data,
    use_container_width=True,
    hide_index=True
)

st.subheader("Approval Rate by Group")

st.bar_chart(
    fairness_data.set_index("Group")[["Approval Rate (%)"]]
)

st.subheader("False Negative Rate by Group")

st.bar_chart(
    fairness_data.set_index("Group")[["False Negative Rate (%)"]]
)

st.info(
    "Approval rates differ by 4.7 percentage points between "
    "the two groups. False negative rates also differ."
)

st.warning(
    "These differences do not establish discrimination or fairness. "
    "The analysis is exploratory and based on historical data. "
    "The XNA group contained only two applicants and is not "
    "included in the main comparison."
)
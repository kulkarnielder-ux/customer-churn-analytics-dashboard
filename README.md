# Churn Intelligence — Customer Analytics Dashboard

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://kulkarnielder-ux-customer-churn-analytics-dashboard-app-b2i4oh.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

An interactive customer analytics application that turns a telecom-style churn dataset into an explorable business dashboard. It combines customer segmentation, visual analysis, and machine-learning model comparison in one Streamlit app.

**[Launch the live dashboard](https://kulkarnielder-ux-customer-churn-analytics-dashboard-app-b2i4oh.streamlit.app/)**

**Built with:** Python · Streamlit · Pandas · Plotly · scikit-learn

> **Data transparency:** The app generates synthetic telecom-style customer records in code. It does not use real customer data. All visual patterns, model scores, and revenue-at-risk estimates are illustrative demonstrations—not measured business outcomes.

## Business problem

Customer churn can affect recurring revenue and customer lifetime value. This project demonstrates how an analyst can explore churn patterns, compare customer segments, and evaluate baseline classification models before deciding where deeper investigation may be useful.

## What the dashboard includes

- **Executive overview:** customer count, simulated churn rate, churned customers, and illustrative monthly charges associated with churned records.
- **Customer segmentation:** interactive filters for contract type, payment method, and internet service.
- **Exploratory analysis:** churn patterns by contract and tenure, payment-method mix, and monthly-charge distribution.
- **Model comparison:** Logistic Regression, Random Forest, and Gradient Boosting.
- **Evaluation:** holdout accuracy, precision, recall, F1, ROC-AUC, five-fold cross-validation ROC-AUC, ROC curves, and confusion matrices.
- **Data export:** download the currently filtered synthetic records as CSV.

## Analytical workflow

1. Generate a reproducible synthetic telecom-style dataset.
2. Inspect customer segments and churn patterns using interactive visualizations.
3. Split the records into stratified training and holdout partitions.
4. Fit preprocessing and classification models in scikit-learn pipelines to reduce data leakage.
5. Compare model performance using multiple classification metrics and cross-validation.
6. Present the results in a dashboard designed around business questions.

## Key analytical questions explored

- How does simulated churn vary across contract types and customer tenure?
- How do payment method and internet-service segments compare?
- Which customer attributes are associated with higher simulated churn in this generated dataset?
- How do different baseline classifiers compare across recall, precision, F1, and ROC-AUC?
- What follow-up retention questions could an analyst investigate with real, validated customer data?

The dashboard is intended to help explore these questions—not to claim causal drivers or prescribe retention actions. Since the dataset is synthetic, there are no defensible real-world business findings to report.

## Dashboard preview

Open the [live dashboard](https://kulkarnielder-ux-customer-churn-analytics-dashboard-app-b2i4oh.streamlit.app/) to interact with the application.

Screenshots will be added here from the deployed app so the repository preview reflects the actual user interface.

## Run locally

```bash
git clone https://github.com/kulkarnielder-ux/customer-churn-analytics-dashboard.git
cd customer-churn-analytics-dashboard

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Project structure

```text
.
├── app.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── modeling.py
├── tests/
│   └── test_dashboard.py
├── .github/workflows/python-checks.yml
├── requirements.txt
└── README.md
```

## Tests and quality checks

```bash
pytest -q
```

GitHub Actions runs the test suite on pushes and pull requests to `main`.

## Deployment

The application is deployed on Streamlit Community Cloud:

**Live app:** https://kulkarnielder-ux-customer-churn-analytics-dashboard-app-b2i4oh.streamlit.app/

## Limitations and responsible interpretation

- The dataset is generated from deliberately simulated relationships; it is not a representative telecom sample.
- A high metric on synthetic data does not establish performance on real customers.
- Revenue at risk is an illustrative sum of monthly charges for synthetic records labelled as churned, not a forecast of realized revenue loss.
- Retention recommendations are hypotheses for investigation, not causal conclusions.
- Do not use the generated model for real customer decisions without suitable real data, validation, fairness review, monitoring, and business approval.

## Author

**Omkar Kulkarni** · [GitHub profile](https://github.com/kulkarnielder-ux)

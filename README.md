# Churn Intelligence — Customer Analytics Dashboard

An interactive Streamlit portfolio project for exploring customer churn patterns, comparing classification models, and translating simulated patterns into cautious retention questions.

**Built with:** Python · Streamlit · Pandas · Plotly · scikit-learn

> **Data transparency:** This dashboard generates synthetic telecom-style customer records in code. It does not use real customer data. Charts, model scores, and revenue-at-risk estimates are demonstrations only and should not be represented as measured business outcomes.

## Dashboard features

- Business overview: customer count, simulated churn rate, churned customers, and illustrative monthly charges associated with churned records.
- Interactive segment filters for contract type, payment method, and internet service.
- Churn analysis by contract and tenure, payment-method mix, and monthly-charge distribution.
- Logistic Regression, Random Forest, and Gradient Boosting comparison.
- Holdout metrics, five-fold cross-validation ROC-AUC, ROC curves, and confusion matrices.
- CSV export of the currently filtered synthetic records.

## Preview

Run the app locally to explore the dashboard. Add genuine screenshots from your own run to this section once captured.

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

## Methodology

1. Generate a deterministic synthetic dataset using a configurable random seed.
2. Explore customer segments with interactive Plotly charts.
3. Split data into stratified training and holdout partitions.
4. Fit preprocessing and models within scikit-learn pipelines to avoid preprocessing leakage.
5. Compare precision, recall, F1, accuracy, test ROC-AUC, and training-partition cross-validation ROC-AUC.

## Tests

```bash
pytest -q
```

GitHub Actions runs the test suite on pushes and pull requests to `main`.

## Deployment

For Streamlit Community Cloud:
1. Push this repository to GitHub.
2. Sign in at https://share.streamlit.io/.
3. Create an app from this repository.
4. Select branch `main` and entry point `app.py`.
5. Deploy and add the public app URL here.

## Interpretation and limitations

- The dataset is generated from deliberately simulated relationships; it is not a representative telecom sample.
- A high metric on synthetic data does not establish performance on real customers.
- Revenue at risk is an illustrative sum of monthly charges for synthetic records labelled as churned, not a forecast of realized revenue loss.
- Retention recommendations are hypotheses for investigation, not causal conclusions.
- Do not use the generated model for real customer decisions without suitable real data, validation, fairness review, monitoring, and business approval.

## Author

**Omkar Kulkarni** · [GitHub profile](https://github.com/kulkarnielder-ux)

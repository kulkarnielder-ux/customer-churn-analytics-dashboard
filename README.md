# Churn Intelligence — Customer Analytics Dashboard

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://kulkarnielder-ux-customer-churn-analytics-dashboard-app-b2i4oh.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Built with Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

An interactive customer-retention analytics dashboard built with **Python, Streamlit, Plotly, Pandas, and scikit-learn**. The application explores customer churn patterns, compares customer segments, and evaluates classification models through an interactive interface.

**Live application:**  
https://kulkarnielder-ux-customer-churn-analytics-dashboard-app-b2i4oh.streamlit.app/

**Source code:**  
https://github.com/kulkarnielder-ux/customer-churn-analytics-dashboard

---

## Project objective

Customer churn is an important business problem because losing customers can affect recurring revenue and customer lifetime value. This project demonstrates an analytical workflow for exploring churn patterns, identifying segments for further investigation, and comparing baseline machine-learning classifiers.

The dashboard is designed as a portfolio demonstration of data analysis, visualization, and model evaluation skills.

## Dashboard features

- **Business overview:** total customers, churn rate, churned customer count, and an illustrative monthly revenue-at-risk metric.
- **Interactive customer segmentation:** filter records by contract type, payment method, and internet service.
- **Exploratory data analysis:** visualize churn by contract type and tenure, payment-method mix, and monthly charges by churn label.
- **Retention summary:** compare simulated churn rates across contract types.
- **Machine-learning comparison:** evaluate Logistic Regression, Random Forest, and Gradient Boosting.
- **Model evaluation:** accuracy, precision, recall, F1-score, test ROC-AUC, five-fold cross-validation ROC-AUC, ROC curves, and confusion matrices.
- **CSV export:** download the currently filtered synthetic customer records.

## Sample analysis: reproducible synthetic dataset

The figures below are reproduced from the repository's data-generation logic using **3,500 records and random seed 47**, matching the settings visible in the shared dashboard screenshot.

| Metric | Value |
|---|---:|
| Customers | 3,500 |
| Churned customers | 1,389 |
| Churn rate | 39.7% |
| Total simulated monthly charges | ₹247,787.00 |
| Illustrative monthly charges associated with churn-labelled records | ₹101,951.60 |

### Churn by contract type

| Contract type | Customers | Simulated churn rate |
|---|---:|---:|
| Month-to-month | 1,921 | 54.3% |
| One year | 908 | 28.2% |
| Two year | 671 | 13.3% |

**Interpretation:** In this generated sample, month-to-month customers have a higher churn rate than customers on one-year and two-year contracts. This makes contract type a useful segment to investigate in a real-world retention analysis.

### Churn by customer tenure

| Tenure band | Simulated churn rate |
|---|---:|
| 0–12 months | 45.6% |
| 13–24 months | 42.4% |
| 25–36 months | 43.1% |
| 37–48 months | 36.1% |
| 49–60 months | 36.3% |
| 61–72 months | 34.9% |

**Interpretation:** The generated sample generally shows lower churn among longer-tenure customers, although the relationship is not perfectly linear across every tenure band.

### Business questions explored

- Which contract segment has the highest simulated churn rate?
- How does churn vary across customer-tenure bands?
- How do payment-method mix and monthly charges differ across churn groups?
- How do baseline classification models compare across multiple evaluation metrics?
- Which customer segments would merit further investigation if validated real-world data were available?

## Machine-learning workflow

1. Generate a reproducible synthetic telecom-style customer dataset.
2. Separate input features from the churn target.
3. Create a stratified training and holdout split.
4. Apply numerical imputation and scaling, alongside categorical imputation and one-hot encoding, within a scikit-learn preprocessing pipeline.
5. Train three classification models:
   - Logistic Regression
   - Random Forest
   - Gradient Boosting
6. Evaluate holdout predictions using accuracy, precision, recall, F1-score, and ROC-AUC.
7. Use five-fold stratified cross-validation on the training partition to estimate ROC-AUC stability.
8. Display ROC curves and confusion matrices in the dashboard.

Preprocessing is kept inside the model pipeline so that transformations are fitted on training data rather than on the full dataset before splitting.

## Technology stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Machine learning | scikit-learn |
| Testing | pytest |
| CI | GitHub Actions |
| Deployment | Streamlit Community Cloud |

## Run locally

```bash
git clone https://github.com/kulkarnielder-ux/customer-churn-analytics-dashboard.git
cd customer-churn-analytics-dashboard

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and launch the dashboard:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The local dashboard will normally be available at `http://localhost:8501`.

Run tests:

```bash
pytest -q
```

## Repository structure

```text
customer-churn-analytics-dashboard/
├── app.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── modeling.py
├── tests/
│   └── test_dashboard.py
├── .github/
│   └── workflows/
│       └── python-checks.yml
├── requirements.txt
└── README.md
```

## Limitations and responsible interpretation

- **All customer records are synthetic.** The project does not use real telecom customer records or personal information.
- The churn labels are generated using predefined relationships in code. The observed patterns are therefore expected properties of the simulation, not independent discoveries about a real customer population.
- The reported model metrics describe performance on generated data only. They do not establish how the models would perform on real customer data.
- The monthly revenue-at-risk figure is the sum of monthly charges for records labelled as churned. It is an illustrative proxy, not realized revenue loss, a forecast, or a causal estimate.
- Segment-level patterns should be treated as demonstration insights, not evidence that contract type or tenure causes churn.
- Real deployment would require representative data, validation, privacy and fairness review, monitoring, and business approval.

## Future improvements

- Add a filter-aware executive insight panel.
- Add feature-importance or explainability views for model interpretation.
- Add threshold tuning and precision-recall analysis.
- Add model comparison visualizations that make trade-offs between recall and precision easier to interpret.
- Validate the workflow on a suitable, properly licensed real-world dataset before making business claims.

## Author

**Omkar Kulkarni**  
GitHub: https://github.com/kulkarnielder-ux

---

*Built as a data analytics and machine-learning portfolio project.*

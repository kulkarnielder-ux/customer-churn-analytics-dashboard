import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import generate_customers
from src.modeling import evaluate_models


def test_generator_is_reproducible():
    first = generate_customers(300, random_state=7)
    second = generate_customers(300, random_state=7)
    assert first.equals(second)
    assert len(first) == 300
    assert set(first["churn"].unique()).issubset({0, 1})


def test_model_evaluation_returns_expected_models():
    data = generate_customers(500, random_state=12)
    metrics, curves, matrices, importances = evaluate_models(data)
    assert set(metrics["Model"]) == {"Logistic Regression", "Random Forest", "Gradient Boosting"}
    assert len(curves) == 3
    assert len(matrices) == 3
    assert len(importances) == 3
    for importance in importances.values():
        assert {"Feature", "Importance", "Importance std"}.issubset(importance.columns)
        assert set(importance["Feature"]).issubset(set(data.columns))
    assert metrics["Test ROC-AUC"].between(0, 1).all()

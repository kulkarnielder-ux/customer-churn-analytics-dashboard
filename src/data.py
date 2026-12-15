from __future__ import annotations

import numpy as np
import pandas as pd


def generate_customers(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """Generate deterministic synthetic telecom-style customer records."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")
    rng = np.random.default_rng(random_state)
    data = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n_samples)],
        "tenure_months": rng.integers(1, 73, n_samples),
        "monthly_charges": rng.uniform(20, 120, n_samples).round(2),
        "num_services": rng.integers(1, 8, n_samples),
        "contract_type": rng.choice(["Month-to-month", "One year", "Two year"], n_samples, p=[.55,.25,.20]),
        "payment_method": rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n_samples),
        "tech_support": rng.choice(["Yes", "No"], n_samples, p=[.4,.6]),
        "online_security": rng.choice(["Yes", "No"], n_samples, p=[.35,.65]),
        "paperless_billing": rng.choice(["Yes", "No"], n_samples, p=[.6,.4]),
        "internet_service": rng.choice(["DSL", "Fiber optic", "No"], n_samples, p=[.34,.44,.22]),
    })
    score = (
        .30 + .25 * (data["contract_type"] == "Month-to-month")
        - .15 * (data["contract_type"] == "Two year")
        + .15 * (data["internet_service"] == "Fiber optic")
        - .10 * (data["tech_support"] == "Yes")
        - .10 * (data["online_security"] == "Yes")
        + .08 * (data["monthly_charges"] > 80)
        - .08 * (data["tenure_months"] > 36)
        + .05 * (data["payment_method"] == "Electronic check")
        + rng.normal(0, .05, n_samples)
    ).clip(.02, .95)
    data["churn"] = (rng.random(n_samples) < score).astype(int)
    return data

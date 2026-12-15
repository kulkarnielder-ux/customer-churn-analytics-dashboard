from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure_months", "monthly_charges", "num_services"]
CATEGORICAL = ["contract_type", "payment_method", "tech_support", "online_security",
               "paperless_billing", "internet_service"]


def evaluate_models(data: pd.DataFrame):
    """Return metrics, ROC coordinates, confusion matrices, and permutation importance."""
    X = data[NUMERIC + CATEGORICAL]
    y = data["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y
    )
    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=8, min_samples_leaf=6,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=130, learning_rate=.08,
                                                        max_depth=3, random_state=42),
    }
    rows, curves, matrices, importances = [], [], {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, estimator in estimators.items():
        pipeline = Pipeline([("preprocess", preprocess), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1]
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predicted),
            "Precision": precision_score(y_test, predicted, zero_division=0),
            "Recall": recall_score(y_test, predicted, zero_division=0),
            "F1": f1_score(y_test, predicted, zero_division=0),
            "Test ROC-AUC": roc_auc_score(y_test, probability),
            "CV ROC-AUC mean": cv_scores.mean(),
            "CV ROC-AUC std": cv_scores.std(),
        })
        fpr, tpr, _ = roc_curve(y_test, probability)
        curves.append(pd.DataFrame({"model": name, "false_positive_rate": fpr,
                                    "true_positive_rate": tpr}))
        matrices[name] = confusion_matrix(y_test, predicted, labels=[0, 1]).tolist()

        # Permutation importance measures the drop in holdout ROC-AUC when
        # one original input feature is shuffled. It works consistently
        # across all three pipeline/model types.
        permutation = permutation_importance(
            pipeline, X_test, y_test, scoring="roc_auc",
            n_repeats=5, random_state=42, n_jobs=-1
        )
        importances[name] = (
            pd.DataFrame({
                "Feature": X_test.columns,
                "Importance": permutation.importances_mean,
                "Importance std": permutation.importances_std,
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

    return (pd.DataFrame(rows).sort_values("Test ROC-AUC", ascending=False),
            curves, matrices, importances)

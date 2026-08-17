"""Train, compare, and save heart-disease classification models."""

import json
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import MODEL_DIR, RESULTS_DIR, RANDOM_STATE
from .preprocess import build_preprocessor, load_data


def build_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, random_state=RANDOM_STATE
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def train_and_evaluate():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    rows = []
    fitted = {}
    for name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probability) if probability is not None else None,
        })
        fitted[name] = pipeline

    results = pd.DataFrame(rows).sort_values("f1", ascending=False)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    best_name = results.iloc[0]["model"]
    best_pipeline = fitted[best_name]
    joblib.dump(best_pipeline, MODEL_DIR / "heart_disease_model.joblib")
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps({"selected_model": best_name, "random_state": RANDOM_STATE}, indent=2),
        encoding="utf-8",
    )

    print(results.to_string(index=False))
    print(f"\nSelected model: {best_name}")


if __name__ == "__main__":
    train_and_evaluate()

"""Command-line prediction utility."""

import argparse
import joblib
import pandas as pd

from .config import FEATURE_COLUMNS, MODEL_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Predict heart disease risk from patient features.")
    for feature in FEATURE_COLUMNS:
        parser.add_argument(f"--{feature}", type=float, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = MODEL_DIR / "heart_disease_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Train a model first with `python -m src.train_models`.")

    values = {feature: getattr(args, feature) for feature in FEATURE_COLUMNS}
    sample = pd.DataFrame([values])
    model = joblib.load(model_path)
    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0, 1])

    label = "Higher predicted risk" if prediction == 1 else "Lower predicted risk"
    print(f"Prediction: {label}")
    print(f"Model probability for class 1: {probability:.2%}")
    print("Educational use only — this is not a medical diagnosis.")


if __name__ == "__main__":
    main()

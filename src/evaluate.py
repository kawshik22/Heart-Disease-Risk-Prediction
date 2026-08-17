"""Generate evaluation plots for a trained model."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

from .config import MODEL_DIR, RESULTS_DIR, RANDOM_STATE
from .preprocess import load_data


def evaluate_saved_model():
    model_path = MODEL_DIR / "heart_disease_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Train the models first with `python -m src.train_models`.")

    X, y = load_data()
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    model = joblib.load(model_path)
    predictions = model.predict(X_test)

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(RESULTS_DIR / "classification_report.csv")

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Heart Disease Prediction - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    print(classification_report(y_test, predictions, zero_division=0))


if __name__ == "__main__":
    evaluate_saved_model()

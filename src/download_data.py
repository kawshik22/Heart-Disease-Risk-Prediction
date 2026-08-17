"""Download and normalize the UCI Heart Disease dataset."""

from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

from .config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN


def download_dataset(output_path: Path = DATA_PATH) -> Path:
    dataset = fetch_ucirepo(id=45)
    features = dataset.data.features.copy()
    target = dataset.data.targets.copy()

    # UCI exposes the Cleveland target as 0..4. For binary classification,
    # collapse any disease presence (1..4) to class 1.
    target_series = target.iloc[:, 0]
    frame = features[FEATURE_COLUMNS].copy()
    frame[TARGET_COLUMN] = pd.to_numeric(target_series, errors="coerce")
    frame[TARGET_COLUMN] = (frame[TARGET_COLUMN] > 0).astype(int)

    # The original collection can contain missing values. Keep the raw values
    # here; preprocessing handles imputation during model training.
    frame.to_csv(output_path, index=False)
    print(f"Saved {len(frame)} rows to {output_path}")
    return output_path


if __name__ == "__main__":
    download_dataset()

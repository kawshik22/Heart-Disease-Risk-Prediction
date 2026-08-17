import pandas as pd
from src.preprocess import build_preprocessor
from src.config import FEATURE_COLUMNS


def test_preprocessor_handles_missing_values():
    row = {feature: 1 for feature in FEATURE_COLUMNS}
    row["age"] = None
    frame = pd.DataFrame([row, {feature: 2 for feature in FEATURE_COLUMNS}])
    transformed = build_preprocessor().fit_transform(frame)
    assert transformed.shape == (2, len(FEATURE_COLUMNS))

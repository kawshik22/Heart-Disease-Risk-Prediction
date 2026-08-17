# Heart Disease Risk Prediction

A machine-learning project for binary heart-disease risk classification using clinical features from the Cleveland Heart Disease dataset.

## Project Overview

This project builds a reproducible workflow for:

1. Loading the heart-disease dataset from the UCI Machine Learning Repository.
2. Cleaning and validating the tabular data.
3. Splitting the data into training and test sets.
4. Training multiple classification models.
5. Comparing model performance with accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
6. Saving the selected model and preprocessing pipeline for later prediction.

> **Important:** This is an educational machine-learning project. Predictions are not medical diagnoses and should not be used for clinical decisions.

## Dataset

The project uses the **UCI Heart Disease** dataset (Cleveland subset), which contains 303 instances and 13 commonly used predictive features plus the target. The UCI repository identifies the task as classification and documents missing values in the original collection.

Dataset source: UCI Machine Learning Repository, Heart Disease, DOI: 10.24432/C52P4X.

The dataset is retrieved by `src/download_data.py` using the `ucimlrepo` package, so the repository does not redistribute a third-party dataset file.

## Features

| Feature | Description |
|---|---|
| age | Age in years |
| sex | Biological sex encoded as 0/1 |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar indicator |
| restecg | Resting ECG result |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression |
| slope | Peak exercise ST-segment slope |
| ca | Number of major vessels |
| thal | Thalassemia result |

## Models

The training pipeline compares:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Gradient Boosting

The best model is selected using test-set F1 score and saved with its preprocessing pipeline.

## Project Structure

```text
heart-disease-risk-prediction/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis_template.ipynb
├── results/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── download_data.py
│   ├── preprocess.py
│   ├── train_models.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   └── test_preprocess.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

```bash
python -m src.download_data
```

### 4. Train and compare models

```bash
python -m src.train_models
```

This creates model artifacts and evaluation results in `models/` and `results/`.

### 5. Make a sample prediction

```bash
python -m src.predict --age 54 --sex 1 --cp 2 --trestbps 130 --chol 246 --fbs 0 --restecg 1 --thalach 150 --exang 0 --oldpeak 1.0 --slope 2 --ca 0 --thal 2
```

## Reproducibility

For Windows users, `scripts\run_pipeline.bat` runs the complete download, training, and evaluation workflow in sequence.


A fixed random seed is used for train/test splitting and model configuration. Results may still vary slightly across library versions or environments.

## License and Attribution

The original source project supplied for this rebuild contained third-party promotional material and attribution. Those materials are intentionally not included here. This repository uses a new implementation and documentation structure.

The dataset is obtained from the UCI Machine Learning Repository and is licensed under CC BY 4.0. Please retain appropriate dataset attribution when using or redistributing the dataset.

## Author

Kawshik Karmoker

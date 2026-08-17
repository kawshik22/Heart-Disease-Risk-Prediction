# Sample Prediction

The prediction command accepts the same 13 features used by the training workflow.

Example:

```bash
python -m src.predict --age 54 --sex 1 --cp 2 --trestbps 130 --chol 246 --fbs 0 --restecg 1 --thalach 150 --exang 0 --oldpeak 1.0 --slope 2 --ca 0 --thal 2
```

The output is a model classification. It is not a clinical diagnosis.

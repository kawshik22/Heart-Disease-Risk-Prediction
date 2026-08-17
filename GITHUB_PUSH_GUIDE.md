# GitHub Push Guide

Open Command Prompt in this project folder.

```bat
git init
git branch -M main
git add .
git commit -m "Initial project setup"
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the HTTPS URL of your empty GitHub repository.

## Before pushing

Run:

```bat
python -m src.download_data
python -m src.train_models
python -m src.evaluate
pytest -q
```

The generated dataset, model binary, and result images are ignored by Git through `.gitignore`.

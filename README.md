# Otto Group Product Classification

This project trains a weighted ensemble for the Kaggle Otto Group Product Classification Challenge.
The competition metric is multi-class log loss.

Competition overview:
https://www.kaggle.com/competitions/otto-group-product-classification-challenge/overview

## Data

CSV data files are not committed to this repository. Download the data from the Kaggle competition page:

https://www.kaggle.com/competitions/otto-group-product-classification-challenge/data

Place these files in the project root before running the script:

- `train.csv`
- `test.csv`
- `sampleSubmission.csv`

Generated CSV outputs such as `submission.csv`, `ensemble_weights.csv`, and `weighted_model_compare.csv` are also kept local and ignored by git.

## Environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python.exe .\机器学习期末.py
```

The main script trains XGBoost, LightGBM, and a 100-bagging neural network. It optimizes ensemble weights on a validation split using multi-class log loss, then writes the final Kaggle submission to `submission.csv`.

The latest validation result from this setup was:

- XGBoost log loss: `0.462651`
- LightGBM log loss: `0.479502`
- 100-bagging neural network log loss: `0.469917`
- Weighted ensemble log loss: `0.448914`

Latest optimized weights:

- XGBoost: `0.299900`
- LightGBM: `0.293278`
- 100-bagging neural network: `0.406823`

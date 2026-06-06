from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 2025
N_MLP_BAGS = 100
DATA_DIR = Path(__file__).resolve().parent
CACHE_DIR = DATA_DIR / "cache_nn100"
CACHE_DIR.mkdir(exist_ok=True)

CLASS_NAMES = [f"Class_{i}" for i in range(1, 10)]

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sampleSubmission.csv"

XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}

LGBM_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
}

MLP_PARAMS = {
    "hidden_layer_sizes": (64,),
    "alpha": 0.0001,
    "learning_rate_init": 0.001,
}


def normalize_prob(prob):
    prob = np.clip(np.asarray(prob), 1e-15, 1 - 1e-15)
    return prob / prob.sum(axis=1, keepdims=True)


def safe_logloss(y_true, prob):
    return log_loss(y_true, normalize_prob(prob), labels=CLASS_NAMES)


def evaluate_prob(y_true, prob):
    pred = np.array(CLASS_NAMES)[np.argmax(prob, axis=1)]
    return accuracy_score(y_true, pred), safe_logloss(y_true, prob)


def ordered_prob(model, data):
    prob = model.predict_proba(data)
    prob_df = pd.DataFrame(prob, columns=model.classes_)
    return prob_df.reindex(columns=CLASS_NAMES, fill_value=0).values


def xgb_prob(x_train, y_train, x_pred):
    class_to_int = {label: idx for idx, label in enumerate(CLASS_NAMES)}
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=9,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **XGB_PARAMS,
    )
    model.fit(x_train, y_train.map(class_to_int).to_numpy())
    return model.predict_proba(x_pred)


def lgbm_prob(x_train, y_train, x_pred):
    model = LGBMClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        **LGBM_PARAMS,
    )
    model.fit(x_train, y_train)
    return ordered_prob(model, x_pred)


def make_mlp(seed):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                MLPClassifier(
                    random_state=seed,
                    max_iter=200,
                    **MLP_PARAMS,
                ),
            ),
        ]
    )


def cached_mlp_bagging_prob(x_train, y_train, x_pred, prefix):
    probs = []
    for i in range(N_MLP_BAGS):
        seed = RANDOM_STATE + i
        path = CACHE_DIR / f"{prefix}_bag_{i + 1:03d}.npy"

        if path.exists():
            print(f"Loading cached {prefix} MLP bag {i + 1}/{N_MLP_BAGS}", flush=True)
            prob = np.load(path)
        else:
            print(f"Training {prefix} MLP bag {i + 1}/{N_MLP_BAGS}, seed={seed}", flush=True)
            model = make_mlp(seed)
            model.fit(x_train, y_train)
            prob = ordered_prob(model, x_pred)
            np.save(path, prob)

        probs.append(prob)

    return normalize_prob(np.mean(probs, axis=0))


def optimize_weights(prob_matrices, y_true):
    initial = np.repeat(1 / len(prob_matrices), len(prob_matrices))

    def objective(weights):
        blended = np.zeros_like(prob_matrices[0])
        for weight, prob in zip(weights, prob_matrices):
            blended += weight * prob
        return safe_logloss(y_true, blended)

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * len(prob_matrices),
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1},
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    weights = result.x if result.success else initial
    weights = np.clip(weights, 0, 1)
    return weights / weights.sum()


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample_submission = pd.read_csv(SAMPLE_SUBMISSION_PATH)

    feature_cols = [col for col in train.columns if col.startswith("feat_")]
    x = train[feature_cols]
    y = train["target"]
    x_test = test[feature_cols]

    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Training validation XGBoost ...", flush=True)
    xgb_valid_prob = xgb_prob(x_train, y_train, x_valid)
    xgb_acc, xgb_loss = evaluate_prob(y_valid, xgb_valid_prob)

    print("Training validation LightGBM ...", flush=True)
    lgbm_valid_prob = lgbm_prob(x_train, y_train, x_valid)
    lgbm_acc, lgbm_loss = evaluate_prob(y_valid, lgbm_valid_prob)

    print("Training validation 100-bagging MLP ...", flush=True)
    mlp_valid_prob = cached_mlp_bagging_prob(x_train, y_train, x_valid, "valid")
    mlp_acc, mlp_loss = evaluate_prob(y_valid, mlp_valid_prob)

    prob_matrices = [xgb_valid_prob, lgbm_valid_prob, mlp_valid_prob]
    families = ["XGBoost", "LightGBM", "NeuralNetwork"]
    model_names = [
        "XGBoost-Tuned + Original",
        "LightGBM-tuned + Original",
        "MLPClassifier-100bagging + Original",
    ]

    weights = optimize_weights(prob_matrices, y_valid)
    blended = np.zeros_like(prob_matrices[0])
    for weight, prob in zip(weights, prob_matrices):
        blended += weight * prob
    ensemble_acc, ensemble_loss = evaluate_prob(y_valid, blended)

    model_rows = [
        {"Family": "XGBoost", "Model": model_names[0], "Accuracy": xgb_acc, "LogLoss": xgb_loss},
        {"Family": "LightGBM", "Model": model_names[1], "Accuracy": lgbm_acc, "LogLoss": lgbm_loss},
        {"Family": "NeuralNetwork", "Model": model_names[2], "Accuracy": mlp_acc, "LogLoss": mlp_loss},
    ]

    weight_df = pd.DataFrame({"Family": families, "Model": model_names, "Weight": weights})
    result_df = pd.DataFrame(
        [{"Model": "XGB_LGBM_NN100_WeightedEnsemble", "Accuracy": ensemble_acc, "LogLoss": ensemble_loss}]
    )

    pd.DataFrame(model_rows).to_csv(DATA_DIR / "weighted_model_compare.csv", index=False, encoding="utf-8-sig")
    weight_df.to_csv(DATA_DIR / "ensemble_weights.csv", index=False, encoding="utf-8-sig")
    result_df.to_csv(DATA_DIR / "weighted_ensemble_result.csv", index=False, encoding="utf-8-sig")

    print("\nModel comparison:", flush=True)
    print(pd.DataFrame(model_rows).to_string(index=False), flush=True)
    print("\nEnsemble weights:", flush=True)
    print(weight_df.to_string(index=False), flush=True)
    print("\nEnsemble result:", flush=True)
    print(result_df.to_string(index=False), flush=True)

    print("\nRefitting final XGBoost ...", flush=True)
    xgb_test_prob = xgb_prob(x, y, x_test)
    print("Refitting final LightGBM ...", flush=True)
    lgbm_test_prob = lgbm_prob(x, y, x_test)
    print("Refitting final 100-bagging MLP ...", flush=True)
    mlp_test_prob = cached_mlp_bagging_prob(x, y, x_test, "test")

    test_probs = [xgb_test_prob, lgbm_test_prob, mlp_test_prob]
    final_prob = np.zeros((len(x_test), len(CLASS_NAMES)))
    for weight, prob in zip(weights, test_probs):
        final_prob += weight * prob
    final_prob = normalize_prob(final_prob)

    submission = pd.DataFrame({"id": test["id"]})
    submission = pd.concat([submission, pd.DataFrame(final_prob, columns=CLASS_NAMES)], axis=1)
    submission = submission[sample_submission.columns]
    submission.to_csv(DATA_DIR / "submission.csv", index=False)

    print("\nSaved submission.csv", flush=True)
    print(submission.head().to_string(index=False), flush=True)
    print("Probability row sums:", flush=True)
    print(submission[CLASS_NAMES].sum(axis=1).head().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

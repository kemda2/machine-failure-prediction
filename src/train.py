from pathlib import Path

import joblib
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from ucimlrepo import fetch_ucirepo

SEED = 42
N_SPLITS = 5
MODEL_PATH = Path("models/model.joblib")
TARGET = "Machine failure"
TYPE_MAP = {"L": 0, "M": 1, "H": 2}
FEATURES = [
    "type",
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
]


def prepare_features(raw):
    """Clean column names, encode product type and keep only allowed features."""
    X = raw.rename(columns=lambda c: c.lower().replace(" ", "_"))
    X["type"] = X["type"].map(TYPE_MAP)
    return X[FEATURES]


def load_data():
    data = fetch_ucirepo(id=601).data
    return prepare_features(data.features), data.targets[TARGET]


def build_model():
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        random_state=SEED,
        verbose=-1,
    )


def evaluate(X, y):
    """Return per-fold ROC-AUC and PR-AUC scores."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    scoring = {"ROC-AUC": "roc_auc", "PR-AUC": "average_precision"}
    result = cross_validate(build_model(), X, y, cv=cv, scoring=scoring)
    return {name: result[f"test_{name}"] for name in scoring}


def main():
    X, y = load_data()
    for name, scores in evaluate(X, y).items():
        folds = " ".join(f"{s:.4f}" for s in scores)
        print(f"{name:8s}: {scores.mean():.4f} +/- {scores.std():.4f}  [{folds}]")

    model = build_model().fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
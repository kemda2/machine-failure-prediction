from pathlib import Path

import joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

SEED = 42
MODEL_PATH = Path("models/model.joblib")


def load_data():
    data = fetch_ucirepo(id=601).data
    X = data.features.copy()
    X.columns = [c.lower().replace(" ", "_") for c in X.columns]
    X["type"] = X["type"].map({"L": 0, "M": 1, "H": 2})
    y = data.targets["Machine failure"]
    return X, y


def main():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    model = LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=15,
        random_state=SEED, verbose=-1,
    )
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    print(f"ROC-AUC: {roc_auc_score(y_te, p):.4f}")
    print(f"PR-AUC : {average_precision_score(y_te, p):.4f}")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    main()
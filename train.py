"""Train the placement model.

Run:  python train.py
Writes model/final_model.pkl (model + metadata) and model/metrics.json.

What changed from the old notebook:
- the scaler is part of the saved Pipeline (before, it was fit on all data
  before the split and never saved, so the app sent unscaled numbers)
- the model sees named columns in a fixed order (model_utils.FEATURES)
- the model is chosen on a held-out test set, not on recall alone
- the gradient-boosting option is monotonic: more CGPA, projects, etc.
  can never lower the predicted chance
"""
import json
import pickle

import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_utils import FEATURES, MODEL_PATH, TARGET, load_data

SEED = 7

df = load_data().drop_duplicates(subset=FEATURES + [TARGET])
X, y = df[FEATURES].astype(float), df[TARGET]
x_tr, x_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

candidates = {
    "logistic_regression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ]),
    "monotonic_gradient_boosting": Pipeline([
        ("clf", HistGradientBoostingClassifier(
            monotonic_cst=[1] * len(FEATURES),
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            early_stopping=True, random_state=SEED)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
results = {}
for name, pipe in candidates.items():
    cv_auc = cross_val_score(pipe, x_tr, y_tr, cv=cv, scoring="roc_auc")
    pipe.fit(x_tr, y_tr)
    p = pipe.predict_proba(x_te)[:, 1]
    results[name] = {
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, p)), 4),
        "test_accuracy": round(float(accuracy_score(y_te, p > 0.5)), 4),
        "test_f1": round(float(f1_score(y_te, p > 0.5)), 4),
    }
    print(name, results[name])

best = max(results, key=lambda n: results[n]["test_roc_auc"])
print("chosen:", best)

model = candidates[best].fit(X, y)  # refit on all rows for the app
bundle = {
    "model": model,
    "name": best,
    "features": FEATURES,
    "ranges": {f: (float(X[f].min()), float(X[f].max())) for f in FEATURES},
    "metrics": results,
    "sklearn_version": sklearn.__version__,
}
with open(MODEL_PATH, "wb") as f:
    pickle.dump(bundle, f)
with open("model/metrics.json", "w") as f:
    json.dump({"chosen": best, "results": results, "rows_used": len(df)}, f, indent=2)

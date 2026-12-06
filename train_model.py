"""Train the support-level model used by AdaptiveReader.

IMPORTANT (honesty note): the training data is SYNTHETIC. Labels come from a documented design policy
plus noise, so the accuracy below shows the model can learn the policy, not that it is valid for real users.
Validating it needs real participants (see README, Limitations).
"""
import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from adapt import FEATURES

SEED = 42
rng = np.random.default_rng(SEED)


def make_data(n=3000):
    wpm = np.clip(rng.normal(220, 60, n), 80, 400)          # reading speed (words per minute)
    comfort = rng.integers(1, 6, n)                          # 1 = hard to read ... 5 = very easy
    zoom = np.clip(rng.poisson(1.2, n), 0, 8)                # how often the user asked for bigger text
    minutes = rng.uniform(0, 60, n)                          # time already spent in the session
    need = (
        0.9 * (220 - wpm) / 60        # slower than typical -> more support
        + 0.8 * (3 - comfort)         # low comfort -> more support
        + 0.5 * zoom                  # repeated zooming -> more support
        + 0.02 * (minutes - 20)       # fatigue grows after ~20 minutes
        + rng.normal(0, 0.4, n)       # noise, so labels are not a perfect function
    )
    level = np.where(need < 0.6, 0, np.where(need < 2.0, 1, 2))
    df = pd.DataFrame({"wpm": wpm, "comfort": comfort, "zoom_requests": zoom, "minutes_active": minutes, "level": level})
    return df


def main():
    os.makedirs("model", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    df = make_data()
    df.to_csv("data/synthetic_training_data.csv", index=False)
    X, y = df[FEATURES].values, df["level"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)

    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=SEED).fit(Xtr, ytr)
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    results = {
        "class_balance": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "decision_tree_test_accuracy": round(accuracy_score(yte, tree.predict(Xte)), 3),
        "decision_tree_cv5": round(float(cross_val_score(DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=SEED), X, y, cv=5).mean()), 3),
        "logistic_regression_test_accuracy": round(accuracy_score(yte, logreg.predict(Xte)), 3),
        "decision_tree_feature_importance": {f: round(float(v), 3) for f, v in zip(FEATURES, tree.feature_importances_)},
        "logistic_cv5": round(float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, cv=5).mean()), 3),
    }
    print(json.dumps(results, indent=2))
    with open("docs/model_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    with open("docs/tree_rules.txt", "w") as fh:
        fh.write(export_text(tree, feature_names=FEATURES))

    ConfusionMatrixDisplay.from_estimator(logreg, Xte, yte, display_labels=["Standard", "Supported", "High"], cmap="Blues")
    plt.title("Deployed model (logistic regression) on held-out synthetic data")
    plt.tight_layout()
    plt.savefig("docs/confusion_matrix.png", dpi=150)

    # The shallow tree (kept for comparison in docs/tree_rules.txt) never used "minutes_active", so it could not
    # model fatigue. Logistic regression scored higher AND stays explainable via per-feature contributions.
    joblib.dump(logreg, "model/support_level_model.joblib")
    print("Saved model/support_level_model.joblib")


if __name__ == "__main__":
    main()

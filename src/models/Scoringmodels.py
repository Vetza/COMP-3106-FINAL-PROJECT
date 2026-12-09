"""Trains the two scoring models and saves them.

Both models take the 25 features of a group and output the probability that it is correct:
    - make_logistic: logistic regression with L2 regularization. The features are scaled
      first so they are on the same range.
    - make_boosted: gradient-boosted trees, which can learn combinations of features.
      This model did better and is the one used by default.

The default settings were chosen in tune_models.py.
main trains both models on the examples from training_data.py and saves them in results/.
load_model loads a saved model by name.

Run from the project folder (about 10 seconds):
    py -m src.models.Scoringmodels
"""

import os
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.models.training_data import load_examples

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")


# L2-regularized logistic regression. Scaling puts all features on the same range
def make_logistic(C=0.01):
    # L2 is the default penalty, and a smaller C means stronger regularization
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


# Gradient-boosted trees, which do not need scaling
def make_boosted(max_depth=2, learning_rate=0.05, n_trees=200):
    return HistGradientBoostingClassifier(max_depth=max_depth, learning_rate=learning_rate,
                                          max_iter=n_trees, early_stopping=False, random_state=0)


def save_model(model, name):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, name + ".joblib"))


# name is "logistic" or "boosted"
def load_model(name):
    return joblib.load(os.path.join(MODEL_DIR, name + ".joblib"))


def main():
    X, y, _, _ = load_examples()
    for name, model in (("logistic", make_logistic()), ("boosted", make_boosted())):
        model.fit(X, y)
        save_model(model, name)
        print(f"Trained and saved {name} on {len(y)} examples")


if __name__ == "__main__":
    main()

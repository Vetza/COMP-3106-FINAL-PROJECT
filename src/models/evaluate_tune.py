"""Tests the trained models on the tune puzzles and calibrates their probabilities.

How it works:
    1. Computes the features of all 1,820 groups on every tune board.
    2. Splits the tune puzzles by date:
           older half: used to calibrate the probabilities
           newer half: used to report the results
    3. Calibration (Platt scaling): the models are trained on examples where 14% of groups
       are correct, but on a real board only 4 of 1,820 are. Calibration rescales the
       probabilities to match reality without changing which groups rank highest.
       The calibrated models are saved as logistic_calibrated and boosted_calibrated.
    4. Compares meaning only, logistic regression and boosted trees on the newer half:
       AUC, how often the top group is correct or one away, and whether a correct group
       is in the top 10.

Results are saved to results/tune_results.csv.

Run from the project folder (about 8 minutes the first time):
    py -m src.models.evaluate_tune
"""

import csv
import os
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from src.data.prepare_data import load_split
from src.models.Scoringmodels import MODEL_DIR, load_model, save_model
from src.models.features import FEATURE_NAMES
from src.models.tune_models import label_boards, load_boards

TUNE_BOARDS_PATH = os.path.join(MODEL_DIR, "tune_boards.npy")
RESULTS_PATH = os.path.join(MODEL_DIR, "tune_results.csv")


# Results for one scorer on the report boards. scores has one row of 1,820 scores per board
def evaluate(scores, shared):
    labels = (shared == 4).astype(int)
    hard = shared >= 3  # true groups and hard negatives only
    top = scores.argmax(axis=1)
    top_shared = shared[np.arange(len(scores)), top]
    # Rank of the best true group on each board (1 = scored highest)
    ranks = (-scores).argsort(axis=1).argsort(axis=1) + 1
    best_rank = np.where(labels == 1, ranks, 10**6).min(axis=1)
    return {
        "auc": roc_auc_score(labels.ravel(), scores.ravel()),
        "hard_auc": roc_auc_score(labels[hard], scores[hard]),
        "top_correct": np.mean(top_shared == 4),
        "top_one_away": np.mean(top_shared == 3),
        "true_in_top10": np.mean(best_rank <= 10),
        "median_best_rank": np.median(best_rank),
    }


# How close the probabilities are to the real chance of being correct
def probability_quality(probabilities, shared):
    labels = (shared == 4).ravel()
    p = np.clip(probabilities.ravel(), 1e-12, 1 - 1e-12)
    return {"mean_probability": p.mean(), "brier": brier_score_loss(labels, p),
            "log_loss": log_loss(labels, p)}


def main():
    puzzles = load_split("tune")  # already sorted by date
    boards = load_boards(puzzles, TUNE_BOARDS_PATH)
    shared = label_boards(puzzles)
    n_features = boards.shape[2]

    half = len(puzzles) // 2
    calib_X = boards[:half].reshape(-1, n_features)
    calib_y = (shared[:half] == 4).ravel().astype(int)
    report_boards, report_shared = boards[half:], shared[half:]
    print(f"Calibration: {half} puzzles, report: {len(puzzles) - half} puzzles "
          f"({puzzles[half]['date']} to {puzzles[-1]['date']})")
    print(f"Real share of correct groups: {np.mean(report_shared == 4):.4f}")

    def predict(model):
        p = model.predict_proba(report_boards.reshape(-1, n_features))[:, 1]
        return p.reshape(len(report_boards), -1)

    # Baseline: rank groups by average meaning similarity only (no learning)
    meaning = report_boards[:, :, FEATURE_NAMES.index("emb_mean_sim")]
    rows = [{"scorer": "meaning only", **evaluate(meaning, report_shared)}]

    for name in ("logistic", "boosted"):
        model = load_model(name)
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
        calibrated.fit(calib_X, calib_y)
        save_model(calibrated, name + "_calibrated")

        raw, cal = predict(model), predict(calibrated)
        rows.append({"scorer": name, **evaluate(raw, report_shared),
                     **probability_quality(raw, report_shared)})
        rows.append({"scorer": name + " calibrated", **evaluate(cal, report_shared),
                     **probability_quality(cal, report_shared)})

    for row in rows:
        print(", ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                        for k, v in row.items()))

    fields = list(rows[1].keys())
    with open(RESULTS_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", os.path.normpath(RESULTS_PATH))


if __name__ == "__main__":
    main()

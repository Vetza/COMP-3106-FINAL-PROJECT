"""Chooses the model settings, using only the train puzzles.

How it works:
    1. load_boards computes the features of all 1,820 groups on every train board and saves
       them to results/train_boards.npy, since this takes a long time.
    2. For each combination of model settings and number of random/hard examples, it uses
       5-fold cross-validation: train on 4/5 of the puzzles, test on the other 1/5,
       and repeat 5 times. Each puzzle stays in one fold.
    3. Each setting is scored by AUC (the chance that a correct group scores higher than a
       wrong one), along with how often the top-scored group is correct.
    4. choose picks the simplest setting that is close to the best (within one standard error).

All results are saved to results/tuning.csv.

Run from the project folder (this took several hours):
    py -m src.models.tune_models
"""

import csv
import os
from itertools import combinations
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from src.data.prepare_data import load_split
from src.models.Scoringmodels import MODEL_DIR, make_boosted, make_logistic
from src.models.features import get_features
from src.models.load_tools import load_embeddings, load_nltk_data
from src.models.training_data import make_examples

BOARDS_PATH = os.path.join(MODEL_DIR, "train_boards.npy")
TUNING_PATH = os.path.join(MODEL_DIR, "tuning.csv")
N_GROUPS = 1820

# (random, hard) negatives per puzzle, settings listed from simplest to most complex
RATIOS = [(12, 12), (6, 18), (18, 6), (24, 24), (48, 48)]
LOGISTIC = [{"C": C} for C in (0.001, 0.01, 0.1, 1.0, 10.0)]
BOOSTED = [{"max_depth": depth, "n_trees": trees, "learning_rate": 0.05}
           for depth in (2, 3, 4) for trees in (100, 200, 400)]


# Features for all 1,820 groups of each puzzle, saved because they take minutes to compute
def load_boards(puzzles, path=BOARDS_PATH):
    if not os.path.exists(path):
        load_nltk_data()
        embeddings = load_embeddings()
        boards = [[get_features(words, embeddings) for words in combinations(p["words"], 4)]
                  for p in puzzles]
        os.makedirs(MODEL_DIR, exist_ok=True)
        np.save(path, np.array(boards))
    return np.load(path)


# For each puzzle: which groups are true, and how many words each shares with a true group
def label_boards(puzzles):
    shared = np.zeros((len(puzzles), N_GROUPS), dtype=int)
    for i, p in enumerate(puzzles):
        true_groups = [set(g["members"]) for g in p["groups"]]
        for j, words in enumerate(combinations(p["words"], 4)):
            shared[i, j] = max(len(set(words) & group) for group in true_groups)
    return shared


# Positions of the training examples on each board, for one negative ratio
def example_positions(puzzles, n_random, n_hard):
    positions = []
    for p in puzzles:
        index = {frozenset(w): j for j, w in enumerate(combinations(p["words"], 4))}
        positions.append([index[frozenset(w)] for w, _ in make_examples(p, n_random, n_hard)])
    return positions


# Average results of one setting over the 5 folds
def cross_validate(make_model, boards, shared, positions):
    labels = (shared == 4).astype(int)
    ids = np.arange(len(boards))
    aucs, hard_aucs, top1 = [], [], []
    for train, valid in GroupKFold(5).split(ids, groups=ids):
        X = np.vstack([boards[i][positions[i]] for i in train])
        y = np.concatenate([labels[i][positions[i]] for i in train])
        model = make_model().fit(X, y)
        scores = model.predict_proba(boards[valid].reshape(-1, boards.shape[2]))[:, 1]
        scores = scores.reshape(len(valid), N_GROUPS)

        aucs.append(roc_auc_score(labels[valid].ravel(), scores.ravel()))
        hard = shared[valid] >= 3  # true groups and hard negatives only
        hard_aucs.append(roc_auc_score(labels[valid][hard], scores[hard]))
        best = scores.argmax(axis=1)
        top1.append(labels[valid][np.arange(len(valid)), best].mean())
    return {"auc": np.mean(aucs), "se": np.std(aucs, ddof=1) / np.sqrt(len(aucs)),
            "hard_auc": np.mean(hard_aucs), "top1": np.mean(top1)}


# The simplest setting within one standard error of the best AUC
def choose(results):
    best = max(results, key=lambda r: r["auc"])
    return next(r for r in results if r["auc"] >= best["auc"] - best["se"])


def main():
    puzzles = load_split("train")
    boards = load_boards(puzzles)
    shared = label_boards(puzzles)
    positions = {ratio: example_positions(puzzles, *ratio) for ratio in RATIOS}

    results = []
    for name, make_model, settings in (("logistic", make_logistic, LOGISTIC),
                                       ("boosted", make_boosted, BOOSTED)):
        model_results = []
        # Settings are on the outside so the list goes from simplest to most complex
        for setting in settings:
            for ratio in RATIOS:
                row = {"model": name, "setting": str(setting), "random": ratio[0], "hard": ratio[1]}
                row.update(cross_validate(lambda: make_model(**setting), boards, shared,
                                          positions[ratio]))
                model_results.append(row)
        print("Best  ", max(model_results, key=lambda r: r["auc"]))
        print("Chosen", choose(model_results))
        results += model_results

    with open(TUNING_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()

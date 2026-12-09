"""Builds the examples that the scoring model learns from.

How it works:
    For each puzzle in the train set, make_examples picks:
        4 true groups      (label 1): the correct answers
        18 random groups   (label 0): at most 2 words from any one correct group
        6 hard groups      (label 0): exactly 3 words from a correct group ("one away")
    Hard groups teach the model to reject red herrings. Each puzzle uses a fixed random
    seed, so the same examples are picked every time.

    build_dataset turns all the examples into features (X), labels (y), puzzle ids and
    types. main saves them to results/train_examples.npz, and load_examples reads them back.

Run from the project folder (about 4 minutes):
    py -m src.models.training_data
"""

import os
import random
from itertools import combinations
import numpy as np
from src.data.prepare_data import load_split
from src.models.features import FEATURE_NAMES, get_features
from src.models.load_tools import load_embeddings, load_nltk_data

EXAMPLES_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "results", "train_examples.npz")

N_RANDOM = 18  # random negatives per puzzle (chosen in tune_models.py)
N_HARD = 6     # hard negatives per puzzle
SEED = 0


# Returns a list of (words, kind) for one puzzle. kind is "true", "random" or "hard"
def make_examples(puzzle, n_random=N_RANDOM, n_hard=N_HARD, seed=SEED):
    true_groups = [set(g["members"]) for g in puzzle["groups"]]

    # Sort every wrong group by how many words it shares with a true group
    random_groups, hard_groups = [], []
    for words in combinations(puzzle["words"], 4):
        most_shared = max(len(set(words) & group) for group in true_groups)
        if most_shared == 3:
            hard_groups.append(words)
        elif most_shared < 3:
            random_groups.append(words)

    # Each puzzle gets its own seed so its examples are always the same
    rng = random.Random(seed * 100000 + puzzle["id"])
    examples = [(tuple(g["members"]), "true") for g in puzzle["groups"]]
    examples += [(words, "random") for words in rng.sample(random_groups, n_random)]
    examples += [(words, "hard") for words in rng.sample(hard_groups, n_hard)]
    return examples


# Turn the examples of many puzzles into features (X), labels (y), puzzle ids and kinds
def build_dataset(puzzles, embeddings, n_random=N_RANDOM, n_hard=N_HARD, seed=SEED):
    X, y, puzzle_ids, kinds = [], [], [], []
    for puzzle in puzzles:
        for words, kind in make_examples(puzzle, n_random, n_hard, seed):
            X.append(get_features(words, embeddings))
            y.append(int(kind == "true"))
            puzzle_ids.append(puzzle["id"])
            kinds.append(kind)
    return np.array(X), np.array(y), np.array(puzzle_ids), np.array(kinds)


# Load the saved training examples
def load_examples(path=EXAMPLES_PATH):
    with np.load(path) as data:
        if list(data["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Features have changed, run py -m src.models.training_data again")
        return data["X"], data["y"], data["puzzle_ids"], data["kinds"]


def main():
    load_nltk_data()
    embeddings = load_embeddings()
    X, y, puzzle_ids, kinds = build_dataset(load_split("train"), embeddings)

    os.makedirs(os.path.dirname(EXAMPLES_PATH), exist_ok=True)
    np.savez_compressed(EXAMPLES_PATH, X=X, y=y, puzzle_ids=puzzle_ids, kinds=kinds,
                        feature_names=FEATURE_NAMES)
    for kind in ("true", "random", "hard"):
        print(f"{kind}: {(kinds == kind).sum()} examples")
    print("Saved to", os.path.normpath(EXAMPLES_PATH))


if __name__ == "__main__":
    main()

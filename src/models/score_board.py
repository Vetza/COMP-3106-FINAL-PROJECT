"""Scores every possible group on a board, for the grouping search.

How it works:
    - load_scorer loads a trained model (the calibrated boosted trees by default) and the
      GloVe word vectors. This is slow, so do it once per run.
    - score_board finds every group of 4 among the words on the board, computes their
      features and returns a dictionary of {group of 4 words: probability it is correct}.
      It works on the full board (1,820 groups) or on the words left after some groups are
      solved (495, 70 or 1 groups). A full board takes about 2 seconds.

Example:
    from src.models.score_board import load_scorer, score_board

    model, embeddings = load_scorer()
    scores = score_board(words, model, embeddings)
    scores[frozenset(["SNOW", "HAIL", "RAIN", "SLEET"])]   # probability the group is correct

The models must be built first:
    py -m src.models.training_data
    py -m src.models.Scoringmodels
    py -m src.models.evaluate_tune
"""

from itertools import combinations
from src.models.Scoringmodels import load_model
from src.models.features import get_features
from src.models.load_tools import load_embeddings, load_nltk_data


# name is "boosted_calibrated" (best on tune), "logistic_calibrated", "boosted" or "logistic"
def load_scorer(name="boosted_calibrated"):
    try:
        model = load_model(name)
    except FileNotFoundError:
        raise SystemExit("No trained model found. Run these first:\n"
                         "  py -m src.models.training_data\n"
                         "  py -m src.models.Scoringmodels\n"
                         "  py -m src.models.evaluate_tune")
    load_nltk_data()
    return model, load_embeddings()


# words is the 16 words on the board, or fewer once some groups are solved
def score_board(words, model, embeddings):
    groups = list(combinations(sorted(words), 4))
    features = [get_features(group, embeddings) for group in groups]
    # Column 1 is the probability that the group is correct
    probabilities = model.predict_proba(features)[:, 1]
    return {frozenset(group): float(p) for group, p in zip(groups, probabilities)}

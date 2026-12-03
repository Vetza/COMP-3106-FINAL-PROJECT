# Scores every possible group on a board, for the grouping search.
#
#   model, embeddings = load_scorer()                        # slow, so only do this once
#   scores = score_board(words, model, embeddings)
#   scores[frozenset(["SNOW", "HAIL", "RAIN", "SLEET"])]   # probability the group is correct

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

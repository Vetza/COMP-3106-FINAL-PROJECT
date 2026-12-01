# For our vectors, we can just use GloVe, which is basically someone's pretrained lookup table
# of vector embeddings, like a dictionary!

from itertools import combinations
from src.relationships.meaning import compute_meaning_features

def make_meaning_solver(model):
    def meaning_solver(game):
        scores = {}
        while not game.is_over():
            board = game.return_current_board()
            best, best_score = None, -1
            # Find all of the possible combinations of 4 words to check which groups gives the highest score
            for combo in combinations(board, 4):
                # frozen set is an immutable set, also hashable, allowing it to be a dict key
                key = frozenset(combo)
                if key in game.past_guesses:
                    continue
                if key not in scores:
                    scores[key] = compute_meaning_features(combo, model)["emb_mean_sim"]
                if scores[key] > best_score:
                    best, best_score = combo, scores[key]
            game.guess(list(best))
        return game.is_won()
    return meaning_solver
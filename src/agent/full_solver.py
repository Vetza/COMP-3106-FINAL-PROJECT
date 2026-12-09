"""The full solver: trained scoring model + search over whole-board splits + game feedback.

How it works:
    1. Scores every group on the board once with the trained scoring model.
    2. Uses feedback to drop impossible groups: after "Incorrect", any group sharing 3 or
       more words with that guess; after "One Away!", the next split must contain a group
       sharing exactly 3 words with that guess.
    3. Uses the grouping search to find the best way to split the remaining words into
       groups of 4, and guesses the most confident group of that split.
"""

import math
from src.models.score_board import score_board
from src.search.groupingsearch import find_best_split


class FullSolver:
    def __init__(self, model, embeddings):
        self.model = model
        self.embeddings = embeddings

    def solve(self, game):
        # A group's score only depends on its 4 words, so the board is scored once
        scores = score_board(game.return_current_board(), self.model, self.embeddings)
        history = []
        while not game.is_over():
            guess = self.choose_guess(set(game.return_current_board()), scores, history)
            if guess is None:
                break
            history.append((guess, game.guess(list(guess))))
        return game.is_won()

    def choose_guess(self, board, scores, history):
        guessed = [guess for guess, _ in history]
        options = {g: p for g, p in scores.items()
                   if g <= board and g not in guessed and is_consistent(g, history)}
        if not options:
            return None
        split = best_split(board, options, last_one_away(board, history))
        if split is None:
            return max(options, key=options.get)
        return split[0]


# A group is impossible if it shares 3 or more words with an incorrect guess
def is_consistent(group, history):
    for guess, result in history:
        if result == "Incorrect" and len(group & guess) >= 3:
            return False
    return True


# The latest "One Away!" guess whose words are all still on the board
def last_one_away(board, history):
    for guess, result in reversed(history):
        if result == "One Away!" and guess <= board:
            return guess
    return None


# Best split of the board. If one_away is given, the split must contain a group
# that shares exactly 3 words with it. Returns the groups, most confident first.
def best_split(board, options, one_away=None):
    if one_away is None:
        return search(board, options)

    best, best_total = None, -1.0
    for group, p in options.items():
        if len(group & one_away) != 3:
            continue
        rest = board - group
        rest_options = {g: q for g, q in options.items() if g <= rest}
        rest_split = search(rest, rest_options) if rest else []
        if rest_split is None:
            continue
        total = p * math.prod(rest_options[g] for g in rest_split)
        if total > best_total:
            best, best_total = [group] + rest_split, total
    if best is None:
        return None
    return sorted(best, key=options.get, reverse=True)


# Muhammed's grouping search, returning None when no full split is possible
def search(board, options):
    if any(not any(word in g for g in options) for word in board):
        return None
    try:
        return find_best_split(board, options)
    except (TypeError, ValueError):
        return None

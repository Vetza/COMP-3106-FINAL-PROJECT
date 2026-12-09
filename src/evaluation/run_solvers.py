"""Plays every puzzle in a split with each solver and compares the results.

Solvers:
    random          guesses 4 random words (baseline)
    meaning         guesses the group closest in meaning (baseline)
    hand agent      the learning agent with hand-picked feature weights
    scorer only     always guesses the group the trained scoring model likes best
    split agent     Muhammed's SplitAgent: trained scoring model + search + feedback
    full agent      trained scoring model + search over whole-board splits + game feedback

How the full agent works:
    1. Scores every group on the board once with the trained scoring model.
    2. Uses feedback to drop impossible groups: after "Incorrect", any group sharing 3 or
       more words with that guess; after "One Away!", the next split must contain a group
       sharing exactly 3 words with that guess.
    3. Uses the grouping search to find the best way to split the remaining words into
       groups of 4, and guesses the most confident group of that split.

For each solver it records wins, groups solved, mistakes, groups solved by colour and time,
and tests whether the full agent's differences from the other solvers could be luck.

Run from the project folder (validate on tune first, run test once at the end):
    py -m src.evaluation.run_solvers tune
    py -m src.evaluation.run_solvers test

Results are saved to results/<split>_puzzles.csv and results/<split>_summary.csv.
"""

import csv
import math
import os
import random
import sys
import time
import numpy as np
from scipy.stats import binomtest, wilcoxon
from src.agent.learning_agent import LearningAgent
from src.agent.split_agent import SplitAgent
from src.data.prepare_data import load_split
from src.game.game import nytConnections
from src.models.Scoringmodels import MODEL_DIR
from src.models.score_board import load_scorer, score_board
from src.search.groupingsearch import find_best_split
from src.simple_solvers.meaning_solver import make_meaning_solver
from src.simple_solvers.random_solver import random_solver

COLOURS = ["yellow", "green", "blue", "purple"]


class ScoringAgent:
    # use_search and use_feedback can be turned off for ablation testing
    def __init__(self, model, embeddings, use_search=True, use_feedback=True):
        self.model = model
        self.embeddings = embeddings
        self.use_search = use_search
        self.use_feedback = use_feedback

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
                   if g <= board and g not in guessed
                   and (not self.use_feedback or is_consistent(g, history))}
        if not options:
            return None
        if not self.use_search:
            return max(options, key=options.get)

        one_away = last_one_away(board, history) if self.use_feedback else None
        split = best_split(board, options, one_away)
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


# Muhammed's SplitAgent, scoring the board with the trained model first
def make_split_agent(model, embeddings):
    def split_agent(game):
        scores = score_board(game.return_current_board(), model, embeddings)
        try:
            return SplitAgent(scores).solve(game)
        except (TypeError, ValueError):
            # The search found no full split; the game ends where it is
            return game.is_won()
    return split_agent


# Plays one puzzle and returns what happened
def play(solver, puzzle):
    game = nytConnections([g["members"] for g in puzzle["groups"]])
    start = time.time()
    solver(game)
    row = {"id": puzzle["id"], "won": int(game.is_won()),
           "groups": len(game.connections), "mistakes": game.MAX_MISTAKES - game.mistakes_left,
           "seconds": round(time.time() - start, 2)}
    for g in puzzle["groups"]:
        row[COLOURS[g["level"]]] = int(set(g["members"]) in game.connections)
    return row


def summarize(name, rows):
    summary = {"solver": name, "puzzles": len(rows),
               "wins": sum(r["won"] for r in rows),
               "win_rate": np.mean([r["won"] for r in rows]),
               "avg_groups": np.mean([r["groups"] for r in rows]),
               "avg_mistakes": np.mean([r["mistakes"] for r in rows]),
               "avg_seconds": np.mean([r["seconds"] for r in rows])}
    for colour in COLOURS:
        summary[colour] = np.mean([r[colour] for r in rows])
    return summary


# Could the difference between two solvers be luck? (same puzzles, so paired tests)
def compare(rows_a, rows_b):
    a_only = sum(a["won"] and not b["won"] for a, b in zip(rows_a, rows_b))
    b_only = sum(b["won"] and not a["won"] for a, b in zip(rows_a, rows_b))
    # McNemar's exact test on wins
    win_p = binomtest(a_only, a_only + b_only).pvalue if a_only + b_only else 1.0
    # Wilcoxon signed-rank test on groups solved
    diffs = [a["groups"] - b["groups"] for a, b in zip(rows_a, rows_b)]
    groups_p = wilcoxon(diffs).pvalue if any(diffs) else 1.0
    return win_p, groups_p


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "tune"
    puzzles = load_split(split)
    model, embeddings = load_scorer()
    full_agent = ScoringAgent(model, embeddings)

    solvers = {
        "random": random_solver,
        "meaning": make_meaning_solver(embeddings),
        "hand agent": lambda game: LearningAgent(embeddings).solve(game),
        "scorer only": ScoringAgent(model, embeddings, use_search=False, use_feedback=False).solve,
        "split agent": make_split_agent(model, embeddings),
        "full agent": full_agent.solve,
    }

    random.seed(0)
    results = {}
    for name, solver in solvers.items():
        print(f"Playing {len(puzzles)} {split} puzzles with {name}...", flush=True)
        results[name] = [play(solver, p) for p in puzzles]

    summaries = [summarize(name, rows) for name, rows in results.items()]
    for s in summaries:
        if s["solver"] != "full agent":
            s["win_p_vs_full"], s["groups_p_vs_full"] = compare(results["full agent"],
                                                                results[s["solver"]])

    print()
    print(f"{'solver':12} {'wins':>8} {'groups':>7} {'mistakes':>9} "
          f"{'yellow':>7} {'green':>6} {'blue':>6} {'purple':>7} {'sec':>6}")
    for s in summaries:
        print(f"{s['solver']:12} {s['wins']:>4}/{s['puzzles']:<3} {s['avg_groups']:>7.2f} "
              f"{s['avg_mistakes']:>9.2f} {s['yellow']:>7.0%} {s['green']:>6.0%} "
              f"{s['blue']:>6.0%} {s['purple']:>7.0%} {s['avg_seconds']:>6.1f}")
    print("\nFull agent vs others (p-values, below 0.05 = unlikely to be luck):")
    for s in summaries:
        if "win_p_vs_full" in s:
            print(f"  vs {s['solver']:12} wins p = {s['win_p_vs_full']:.4f}, "
                  f"groups p = {s['groups_p_vs_full']:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, f"{split}_puzzles.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["solver"] + list(results["random"][0]))
        writer.writeheader()
        for name, rows in results.items():
            writer.writerows({"solver": name, **r} for r in rows)
    with open(os.path.join(MODEL_DIR, f"{split}_summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]) + ["win_p_vs_full",
                                                                    "groups_p_vs_full"])
        writer.writeheader()
        writer.writerows(summaries)
    print("\nSaved results to", os.path.normpath(MODEL_DIR))


if __name__ == "__main__":
    main()

"""Plays every puzzle in a split with the random, meaning and full solvers.

Run from the project folder (tune by default, test once at the end):
    py main.py tune
    py main.py test
"""

import random
import sys
from src.agent.full_solver import FullSolver
from src.data.prepare_data import load_split
from src.game.game import nytConnections
from src.models.score_board import load_scorer
from src.simple_solvers.meaning_solver import make_meaning_solver
from src.simple_solvers.random_solver import random_solver


# This function plays every puzzle with the given solver
def evaluate(solver, puzzles):
    wins = 0
    solved = 0
    for p in puzzles:
        game = nytConnections([g["members"] for g in p["groups"]])
        wins += solver(game)
        solved += len(game.connections)
    # return number of wins and avg number of groups solved per puzzle
    return wins, solved / len(puzzles)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "tune"
    puzzles = load_split(split)
    model, embeddings = load_scorer()

    solvers = {
        "Random": random_solver,
        "Meaning": make_meaning_solver(embeddings),
        "Full solver": FullSolver(model, embeddings).solve,
    }

    # Same seed every run so the random solver's results are repeatable
    random.seed(0)
    for name, solver in solvers.items():
        wins, avg = evaluate(solver, puzzles)
        print(f"{name}: {wins}/{len(puzzles)} wins, {avg:.2f} groups solved on average")

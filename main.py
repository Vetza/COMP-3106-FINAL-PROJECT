import random
import gensim.downloader
from src.data.prepare_data import load_split
from src.game.game import nytConnections
from src.simple_solvers.random_solver import random_solver
from src.simple_solvers.meaning_solver import make_meaning_solver

from src.models.score_board import load_scorer, score_board
from src.agent.split_agent import SplitAgent

# This function plays every puzzle with the given solver
def evaluate(solver, puzzles):
    wins = 0
    solved = 0

    for p in puzzles:
        game = nytConnections([g["members"] for g in p["groups"]])
        wins += solver(game)
        solved += game.MAX_CONNECTIONS - game.remaining_connections
    # return number of wins and avg number of groups solved per puzzle
    return wins, solved / len(puzzles)


def make_full_solver(model, embeddings):
    def full_solver(game):
        scores = score_board(game.return_current_board(), model, embeddings)
        return SplitAgent(scores).solve(game)
    return full_solver


if __name__ == "__main__":
    # ensure every run gets the same random seed so results are repeatable
    # CHANGE LATER FOR BETTER REPORT RESULTS?
    # random.seed(0)
    tune = load_split("tune")
    # tune = load_split("tune")[:15]
    wins, avg = evaluate(random_solver, tune)
    print(f"Random: {wins}/{len(tune)} wins, {avg:.2f} groups solved on average")

    model = gensim.downloader.load("glove-wiki-gigaword-100")
    wins, avg = evaluate(make_meaning_solver(model), tune)
    print(f"Meaning: {wins}/{len(tune)} wins, {avg:.2f} groups solved on average")

    scorer, embeddings = load_scorer()
    wins, avg = evaluate(make_full_solver(scorer, embeddings), tune)
    print(f"Full solver: {wins}/{len(tune)} wins, {avg:.2f} groups solved on average")
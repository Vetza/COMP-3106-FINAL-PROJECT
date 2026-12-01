from itertools import combinations
from src.agent.group_scorer import score_group

class LearningAgent:
    def __init__(self, model):
        self.model = model
        self.history = []
        self.ranked = []

    def rank_candidates(self, board):
        scored = []
        for group in combinations(board, 4):
            scored.append((score_group(group, self.model), set(group)))
        scored.sort(key=lambda x: x[0], reverse=True)
        self.ranked = scored
    
    def choose_guess(self, board):
        remaining = set(board)
        guessed = [g for g, _ in self.history]
        for score, group in self.ranked:
            if group <= remaining and group not in guessed:
                return group
        return None

    def solve(self, game, verbose=False):
        self.history = []
        self.rank_candidates(game.return_current_board())
        while not game.is_over():
            guess = self.choose_guess(game.return_current_board())
            if guess is None:
                break
            result = game.guess(list(guess))
            self.history.append((guess, result))
            if verbose:
                print(f"{sorted(guess)} -> {result}")
        return game.is_won()

if __name__ == "__main__":
    import gensim.downloader
    from src.data.prepare_data import load_split
    from src.game.game import nytConnections

    model = gensim.downloader.load("glove-wiki-gigaword-100")
    puzzle = load_split("train")[0]
    game = nytConnections([g["members"] for g in puzzle["groups"]])

    agent = LearningAgent(model)
    won = agent.solve(game, verbose=True)
    print("Won!" if won else "Lost")
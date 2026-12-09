from src.agent.learning_agent import LearningAgent
from src.search.groupingsearch import find_best_split

class SplitAgent(LearningAgent):
    def __init__(self, scores):
        super().__init__(model=None)
        # frozenset(group) -> probability
        self.scores = scores   

    def rank_candidates(self, board):
         # The search replaces the one-time ranking
        pass  

    def choose_guess(self, board):
        tried = [g for g, _ in self.history]
        near = None
        if self.history and self.history[-1][1] == "One Away!":
            near = self.history[-1][0]

        adjusted = {}
        for group, p in self.scores.items():
            if group in tried or not self.is_consistent(group):
                p = 0.001                       
            adjusted[group] = p

        if near is not None:
            options = [(p, g) for g, p in adjusted.items()
                       if len(g & near) == 3 and g <= set(board) and g not in tried]
            if options:
                return max(options, key=lambda x: x[0])[1]

        for group in find_best_split(board, adjusted):
            if group not in tried and self.is_consistent(group):
                return group
        return None
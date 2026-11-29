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

if __name__ == "__main__":
    import time
    import gensim.downloader
    from src.data.prepare_data import load_split

    model = gensim.downloader.load("glove-wiki-gigaword-100")
    puzzle = load_split("train")[0]

    agent = LearningAgent(model)
    t = time.time()
    agent.rank_candidates(puzzle["words"])
    print(f"Ranked {len(agent.ranked)} groups in {time.time() - t:.1f} seconds")

    for score, group in agent.ranked[:10]:
        print(f"{score:.3f}  {sorted(group)}")
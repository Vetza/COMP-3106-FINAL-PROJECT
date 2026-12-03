# We have 16 words, a score for every possible group of 4. We want the 4 groups that use all 16 words exactly once and have the best scores overall.

# words = the board
# scores = A dictionary where the key is a group (frozenset of 4 words), and the value is the probability it is real
# We output the list of 4 groups of the best split, most confident group first.
def find_best_split(words, scores):
    words = sorted(words)
    board = set(words)
    top = max(p for g, p in scores.items() if g <= board)

    # for each word: the groups that contain it, best first
    options = {w: [] for w in words}
    for group, p in scores.items():
        if group <= board:
            for w in group:
                options[w].append((p, group))
    for w in words:
        options[w].sort(key=lambda x: x[0], reverse=True)

    best = {"total": -1, "split": None}

    def search(remaining, chosen, total):
        if not remaining:
            best["total"], best["split"] = total, chosen
            return
        left = len(remaining) // 4
        first = min(remaining)
        for p, group in options[first]:
            if total * p * top ** (left - 1) <= best["total"]:
                break
            if group <= remaining:
                search(remaining - group, chosen + [group], total * p)

    search(frozenset(words), [], 1.0)
    return sorted(best["split"], key=lambda g: scores[g], reverse=True)

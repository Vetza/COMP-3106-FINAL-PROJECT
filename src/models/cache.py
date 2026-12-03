# Speeds up the relationship modules by remembering lookups that repeat on a board.
# The modules themselves are not edited and their results stay the same.

from functools import lru_cache
from src.relationships import category, phrases

CACHE_SIZE = 20000  # enough for a few boards without using too much memory


def add_caching():
    # Only wrap the functions once
    if hasattr(category._get_synsets, "cache_info"):
        return

    # lru_cache needs tuples instead of lists
    get_synsets = category._get_synsets
    category._get_synsets = lru_cache(CACHE_SIZE)(lambda clue: tuple(get_synsets(clue)))

    category._hypernym_set = lru_cache(CACHE_SIZE)(category._hypernym_set)
    category._best_pair_similarity = lru_cache(CACHE_SIZE)(category._best_pair_similarity)
    phrases.phrase_exists = lru_cache(CACHE_SIZE)(phrases.phrase_exists)

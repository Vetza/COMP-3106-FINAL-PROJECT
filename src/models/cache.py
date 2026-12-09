"""Makes feature extraction much faster by remembering repeated lookups.

Why it is needed:
    A board has 1,820 possible groups of 4, and each word appears in 455 of them.
    Without caching, the same WordNet and phrase lookups are repeated many times,
    and scoring one board takes about 110 seconds.

How it works:
    add_caching wraps four slow functions in the relationship modules with lru_cache,
    so each answer is computed once and then reused. This brings a board down to about
    2 seconds. The relationship files themselves are not edited, and the results are
    exactly the same.

    features.py calls add_caching automatically, so nothing else needs to be done.
"""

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

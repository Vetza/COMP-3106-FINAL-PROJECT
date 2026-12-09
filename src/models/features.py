"""Turns a group of 4 words into a list of 25 numbers (features).

How it works:
    get_features runs the five relationship modules on the 4 words:
        meaning   (4 features): how close the words are in meaning, using GloVe
        category  (4 features): whether they share a category, using WordNet
        phrases   (4 features): whether they form common phrases with the same word
        spelling  (7 features): shared starts, endings, letters and anagrams
        sound     (6 features): rhymes, homophones and similar sounds
    and returns the 25 numbers in the same order every time (FEATURE_NAMES).

    The words are sorted first, because some similarity checks give different results
    when two words are swapped.

    FEATURE_GROUPS lists the features by type, so one type can be turned off for
    ablation testing.
"""

from src.models.cache import add_caching
from src.relationships.category import compute_category_features
from src.relationships.meaning import compute_meaning_features
from src.relationships.phrases import compute_phrase_features
from src.relationships.sound import compute_sound_features
from src.relationships.spelling import compute_spelling_features

add_caching()

# Features grouped by type, so one type can be turned off for ablation testing
FEATURE_GROUPS = {
    "meaning": ["emb_mean_sim", "emb_min_sim", "emb_max_sim", "emb_oov_count"],
    "category": ["wn_mean_sim", "wn_max_sim", "wn_shared_hypernym_ratio", "wn_missing_count"],
    "phrases": ["phrase_best_coverage", "phrase_best_after_coverage",
                "phrase_best_before_coverage", "phrase_connector_count"],
    "spelling": ["spell_mean_seq_sim", "spell_mean_char_jaccard", "spell_common_prefix_len",
                 "spell_common_suffix_len", "spell_shared_substr_len", "spell_len_std",
                 "spell_anagram_ratio"],
    "sound": ["sound_mean_phoneme_sim", "sound_max_phoneme_sim", "sound_rhyme_ratio",
              "sound_homophone_ratio", "sound_syllable_std", "sound_missing_count"],
}

# The order of the numbers in every feature list
FEATURE_NAMES = [name for names in FEATURE_GROUPS.values() for name in names]


def get_features(words, embeddings):
    # Some similarity checks depend on word order, so sort to always get the same result
    words = sorted(words)

    features = {}
    features.update(compute_meaning_features(words, embeddings))
    features.update(compute_category_features(words))
    features.update(compute_phrase_features(words))  # WordNet only, as in the proposal
    features.update(compute_spelling_features(words))
    features.update(compute_sound_features(words))

    return [features[name] for name in FEATURE_NAMES]

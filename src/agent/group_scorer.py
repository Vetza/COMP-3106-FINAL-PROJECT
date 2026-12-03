from src.relationships.meaning import compute_meaning_features
from src.relationships.spelling import compute_spelling_features
from src.relationships.sound import compute_sound_features
from src.relationships.phrases import compute_phrase_features
from src.relationships.category import compute_category_features

WEIGHTS = {
    "emb_mean_sim": 1.0,
    "emb_min_sim": 1.0,
    "wn_mean_sim": 0.5,
    "phrase_best_coverage": 0.5,
    "spell_anagram_ratio": 1.0,
    "sound_rhyme_ratio": 0.5,
    "sound_homophone_ratio": 1.0,
}

def get_features(words, model):
    feats = {}
    feats.update(compute_meaning_features(words, model))
    feats.update(compute_spelling_features(words))
    feats.update(compute_sound_features(words))
    feats.update(compute_phrase_features(words, model))
    feats.update(compute_category_features(words))
    return feats

def score_group(words, model):
    feats = get_features(words, model)
    total = 0
    for name, w in WEIGHTS.items():
        value = feats[name]
        total += w * value
    return total

if __name__ == "__main__":
    import gensim.downloader
    model = gensim.downloader.load("glove-wiki-gigaword-100")

    real = ["SNOW", "HAIL", "RAIN", "SLEET"]
    mixed = ["SNOW", "HEAT", "KAYAK", "TAB"]

    real_feats = get_features(real, model)
    mixed_feats = get_features(mixed, model)

    print("real score:", score_group(real, model))
    print("mixed score:", score_group(mixed, model))

    for name in real_feats:
        print(f"{name:30} real={real_feats[name]:.3f}  mixed={mixed_feats[name]:.3f}")
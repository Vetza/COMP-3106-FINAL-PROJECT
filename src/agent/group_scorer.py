from src.relationships.meaning import compute_meaning_features
from src.relationships.spelling import compute_spelling_features
from src.relationships.sound import compute_sound_features
from src.relationships.phrases import compute_phrase_features
from src.relationships.category import compute_category_features

def get_features(words, model):
    feats = {}
    feats.update(compute_meaning_features(words, model))
    feats.update(compute_spelling_features(words))
    feats.update(compute_sound_features(words))
    feats.update(compute_phrase_features(words, model))
    feats.update(compute_category_features(words))
    return feats

if __name__ == "__main__":
    import gensim.downloader
    model = gensim.downloader.load("glove-wiki-gigaword-100")

    real = ["SNOW", "HAIL", "RAIN", "SLEET"]
    mixed = ["SNOW", "HEAT", "KAYAK", "TAB"]

    real_feats = get_features(real, model)
    mixed_feats = get_features(mixed, model)

    for name in real_feats:
        print(f"{name:30} real={real_feats[name]:.3f}  mixed={mixed_feats[name]:.3f}")
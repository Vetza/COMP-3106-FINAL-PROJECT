# Loads the word tools used by the scoring model: GloVe, WordNet and CMU.
# The first run downloads them to the user folder, outside the project.

import gensim.downloader
import nltk

EMBEDDING_MODEL = "glove-wiki-gigaword-100"


# Download WordNet and the CMU dictionary if they are missing
def load_nltk_data():
    for name in ("wordnet", "cmudict"):
        try:
            nltk.data.find(f"corpora/{name}.zip")
        except LookupError:
            if not nltk.download(name, quiet=True):
                raise RuntimeError(f"Could not download {name}")


# Load the GloVe word vectors
def load_embeddings():
    return gensim.downloader.load(EMBEDDING_MODEL)

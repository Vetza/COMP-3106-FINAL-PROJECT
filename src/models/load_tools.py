"""Loads the word tools that the scoring model needs.

How it works:
    - load_nltk_data: downloads WordNet (word categories) and the CMU Pronouncing
      Dictionary (word sounds) if they are missing.
    - load_embeddings: loads GloVe word vectors (glove-wiki-gigaword-100), which give each
      word a list of 100 numbers so that words with similar meanings have similar numbers.

The first run downloads everything to the user folder (about 130 MB), not into the project.
Loading GloVe takes about a minute, so only load it once per run.
"""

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

Adnan Kazi 101304031
Marko Celenkovic 101313325
Muhammed Imran 101301582


**Claude Disclaimer: "Why do I see Claude as a collaborator?"**

We were using Claude to plan what each of us would do at the beginning of the project, and since it was set to auto-update by accident, it tried to add its own project structure files. This added Claude as a collaborator which could not be removed. You can also refer to the commit history and see that it was added on day 1 before anything was actually done, and you may also observe that not a single commit was pushed by AI. Please disregard this error!

# NYT Connections Solver

An AI solver for NYT Connections. It combines a scoring model trained on past puzzles,
a search over ways to split the board into four groups, and an agent that uses the
game's feedback ("Correct", "One Away!", "Incorrect").

## Setup

Uses Python 3.11 or 3.12 (`gensim` does not support newer versions yet).

```
python -m pip install gensim nltk numpy scikit-learn
```

WordNet, the CMU Pronouncing Dictionary and the GloVe word vectors download automatically
the first time they are needed (about 130 MB, saved outside the project).

## Dataset

We use 628 NYT Connections puzzles (2023-06-12 to 2025-02-28) from the
[eric27n/NYT-Connections](https://huggingface.co/datasets/eric27n/NYT-Connections) dataset,
split by date into train (377), tune (126) and test (125) puzzles.
The processed splits are already in the repo. To rebuild them:

```
python src/data/download_data.py    # download the raw CSV to src/data/raw/
python src/data/prepare_data.py     # build src/data/processed/train.json, tune.json, test.json
```

In code: `from src.data.prepare_data import load_split` then `load_split("train")`.

See [docs/DATASET.md](docs/DATASET.md) for the dataset format and preparation steps.

## Train the scoring model

Run once, in this order. Everything is saved to `results/`.

```
python -m src.models.training_data    # build training examples from the train puzzles
python -m src.models.Scoringmodels    # train the models
python -m src.models.evaluate_tune    # calibrate and test them on the tune puzzles
```

The model settings were chosen with `python -m src.models.tune_models` (5-fold
cross-validation on the train puzzles, which takes several hours). Its chosen settings are
already written into the code, so it does not need to be run again.

See [docs/SCORING_MODEL.md](docs/SCORING_MODEL.md) for how the scoring model works.

## Run the solvers

```
python main.py tune    # validate on the tune puzzles (default)
python main.py test    # final results on the test puzzles
```

This plays every puzzle in the split with the three solvers and prints, for each one,
the number of wins and the average number of groups solved (out of 4).

## Solvers

- **Random:** guesses 4 random words each turn until the game ends. This is the lowest
  score a solver can get.
- **Meaning:** guesses the group whose words are closest in meaning (average GloVe
  similarity). It ignores the game's feedback.
- **Full solver:** scores every possible group of 4 with the trained model, uses the
  grouping search to find the best split of the board, and guesses its most confident
  group. After "Incorrect" it rules out groups sharing 3 or more words with that guess,
  and after "One Away!" its next guess keeps exactly 3 of those words.

## Results on the tune puzzles

```
Random: 0/126 wins, 0.02 groups solved on average
Meaning: 6/126 wins, 0.52 groups solved on average
Full solver: 18/126 wins, 1.17 groups solved on average
```

The random seed is fixed, so these results are the same on every run.

## Project layout

| Folder | Contents |
| --- | --- |
| `src/data/` | Dataset download, preparation and splits |
| `src/game/` | Game simulator |
| `src/relationships/` | Word relationship checks: meaning, category, phrases, spelling, sound |
| `src/simple_solvers/` | Random and meaning solvers |
| `src/models/` | Features, training, tuning and evaluation of the scoring model |
| `src/search/` | Grouping search |
| `src/agent/` | Full solver |
| `docs/` | Dataset and scoring model notes |
| `results/` | Trained models and outputs (not in the repo, created by the scripts above) |

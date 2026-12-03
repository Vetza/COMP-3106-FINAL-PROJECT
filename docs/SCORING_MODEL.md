# Scoring Model

The scoring model looks at any 4 words on the board and gives the chance that they are a correct group. The search uses these scores to decide which groups to guess.

## Setup

The trained models are not in the repo, so build them once (about 15 minutes):

```
py -m src.models.training_data
py -m src.models.Scoringmodels
py -m src.models.evaluate_tune
```

## How to use it

```python
from src.models.score_board import load_scorer, score_board

model, embeddings = load_scorer()              # slow, only do this once
scores = score_board(words, model, embeddings)
scores[frozenset(["SNOW", "HAIL", "RAIN", "SLEET"])]   # chance this group is correct
```

`words` can be the full board or just the words that are left.

## How it works

1. **Features:** for each group of 4 words, we measure how related they are by meaning, category, common phrases, spelling and sound.
2. **Training:** the model learns from past puzzles, using correct groups, random groups and "one away" groups.
3. **Models:** we tried logistic regression and boosted trees. Boosted trees did better, so they are the default.
4. **Calibration:** the scores are adjusted so they match the real chance of a group being correct.

## Results on the tune set

| Scorer | Top guess correct |
|--------|-------------------|
| Meaning only | 16% |
| Logistic regression | 21% |
| Boosted trees | 38% |

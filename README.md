# Recommender Systems: a TikTok-style feed

Project for the Recommender Systems elective (Data Science, BUas). It builds a recommender that produces a ranked feed of 10 short videos per user, following the retrieval → ranking → reordering design, and compares it with LightGCN (He et al., 2020).

## Contents

```
project/
├── data/                  synthetic TikTok-style dataset (users, videos, interactions)
├── recommender.ipynb      the full project: exploration, pipeline, evaluation, discussion
├── src/recsys/            the same models as a Python package (used by the demo)
└── app/                   Streamlit demo with a phone-style feed
self_study/                practice notebooks on MovieLens (content-based, collaborative filtering)
```

## Setup

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```
uv sync
```

This creates a `.venv` with Python 3.12 and all dependencies.

## Running

**Notebook:** open `project/recommender.ipynb` with the `.venv` kernel and run all cells (a few minutes, mostly LightGCN training).

**Demo:**

```
uv run streamlit run project/app/streamlit_app.py
```

The first start trains all models (about 30 seconds) and caches them in `project/models/`; later starts take a few seconds. The demo shows a user's feed on a phone, lets you switch models, limit videos per category and hide categories ("not interested"), and includes the model comparison and a view of LightGCN's graph for the selected user.

## Approach

1. **Candidate generation:** about 210 videos per user from SVD embeddings of an engagement matrix and from the user's preferred categories.
2. **Ranking:** a LambdaRank model (LightGBM) over engagement features, trained on a label window at the end of the training period.
3. **Reordering:** at most 3 videos per category in the top 10.

Evaluation uses a temporal split (train before 2025-10-16, test after), NDCG@10 and Recall@10, a popularity baseline, and coverage, novelty and category diversity.

## Results (test period, all with max 3 per category)

| System | NDCG@10 | Recall@10 | Categories@10 | Coverage |
|---|---|---|---|---|
| Popularity (no reordering) | 0.018 | 0.019 | 3.2 | 3% |
| Rule: preferred categories | 0.061 | 0.057 | 4.0 | 21% |
| Pipeline (candidates → LambdaRank) | 0.046 | 0.040 | 4.2 | 47% |
| LightGCN | 0.055 | 0.049 | 4.2 | 67% |
| Switching hybrid (LightGCN, rule for new users) | 0.058 | 0.053 | 4.2 | 65% |

See section 12 of the notebook for the discussion of these results, the design choices, and responsibility considerations (feedback loops, popularity bias, engagement as a proxy).

## Data

The project dataset is synthetic; as the brief states, results demonstrate recommender-system methodology rather than performance on a real platform. The self-study notebooks use MovieLens `ml-latest-small` from [GroupLens](https://grouplens.org/datasets/movielens/latest/).

The data files are not included in this repository; the saved notebook outputs show every result without them. To run the notebooks:

- **Project:** place the course dataset (`users.csv`, `videos.csv`, `interactions.csv`) in `project/data/`.
- **Self-study:** download `ml-latest-small` from [GroupLens](https://grouplens.org/datasets/movielens/latest/) and place its CSV files in `self_study/self_study_data/`.

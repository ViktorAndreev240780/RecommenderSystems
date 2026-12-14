"""Ranking metrics and properties beyond accuracy."""
import numpy as np
import pandas as pd


def recall_at_k(recs, relevant, k=10):
    return len(set(recs[:k]) & relevant) / len(relevant)


def ndcg_at_k(recs, relevant, k=10):
    dcg = sum(1 / np.log2(i + 2) for i, v in enumerate(recs[:k]) if v in relevant)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg


def evaluate(recommend, users, truth, category, pop_share, n_videos, k=10):
    """Mean NDCG@k, Recall@k, Categories@k and Novelty over `users`, plus catalogue coverage."""
    rows, shown = [], set()
    for u in users:
        recs = recommend(u, k)
        shown.update(recs)
        rows.append({
            "NDCG@10": ndcg_at_k(recs, truth[u], k),
            "Recall@10": recall_at_k(recs, truth[u], k),
            "Categories@10": category[recs].nunique(),
            "Novelty": float(-np.log2(pop_share[recs]).mean()),
        })
    out = pd.DataFrame(rows).mean()
    out["Coverage"] = len(shown) / n_videos
    return out

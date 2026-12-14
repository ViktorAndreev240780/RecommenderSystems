"""Stage 2: the LambdaRank ranker over engagement features."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import targets
from .retrieval import candidates, fit_retrieval

FEATURES = ["emb_score", "in_preferred", "user_cat_share", "log_pop", "video_age", "user_activity",
            "user_completion", "video_completion", "video_positive_rate", "creator_affinity"]


def fit_state(catalog, history):
    """Retrieval state plus the per-user and per-video statistics the ranker uses."""
    st = fit_retrieval(catalog, history)
    pos = history[history.positive]
    counts = pd.crosstab(pos.user_id.map(catalog.user_index), pos.video_id.map(dict(zip(catalog.video_ids, catalog.video_cat))))
    counts = counts.reindex(index=range(catalog.n_users), columns=range(len(catalog.categories)), fill_value=0).to_numpy(float)
    st.user_cat_share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    st.user_creator = pos.assign(cr=pos.video_id.map(dict(zip(catalog.video_ids, catalog.creator_of)))).groupby(["user_id", "cr"]).size().to_dict()
    users = catalog.users.user_id
    st.user_n = history.groupby("user_id").size().reindex(users, fill_value=0).to_numpy()
    st.user_compl = history.groupby("user_id").completion_rate.mean().reindex(users).fillna(history.completion_rate.mean()).to_numpy()
    per_video = history.groupby("video_id").agg(compl=("completion_rate", "mean"), pos=("positive", "mean")).reindex(catalog.video_ids)
    st.video_compl = per_video.compl.fillna(history.completion_rate.mean()).to_numpy()
    st.video_pos = per_video.pos.fillna(history.positive.mean()).to_numpy()
    st.video_age = np.clip((history.interaction_timestamp.max() - catalog.videos.upload_date).dt.days.to_numpy(), 0, None)
    return st


def features(catalog, st, user_id, J):
    """Feature matrix for one user and candidate video positions J (one row per candidate)."""
    i = catalog.user_index[user_id]
    n = len(J)
    return np.column_stack([
        st.emb_scores[i, J],
        catalog.preferred[i, catalog.video_cat[J]].astype(float),
        st.user_cat_share[i, catalog.video_cat[J]],
        np.log1p(st.pop[J]),
        st.video_age[J],
        np.full(n, np.log1p(st.user_n[i])),
        np.full(n, st.user_compl[i]),
        st.video_compl[J],
        st.video_pos[J],
        np.array([st.user_creator.get((user_id, catalog.creator_of[j]), 0) for j in J], dtype=float),
    ])


def training_rows(catalog, train, cut_from, cut_to):
    """Features from history before `cut_from`, labels from [cut_from, cut_to)."""
    history = train[train.interaction_timestamp < cut_from]
    window = train[(train.interaction_timestamp >= cut_from) & (train.interaction_timestamp < cut_to)]
    st_w, labels = fit_state(catalog, history), targets(history, window)
    X, y, groups = [], [], []
    for u in sorted(labels):
        J = candidates(catalog, st_w, u)
        X.append(features(catalog, st_w, u, J))
        y.append(np.isin(catalog.video_ids[J], list(labels[u])).astype(int))
        groups.append(len(J))
    return np.vstack(X), np.concatenate(y), groups


def train_ranker(catalog, train, cutoff):
    """LambdaRank fitted on the last label window of the training period (from its 80% point to the cut-off)."""
    window_start = train.interaction_timestamp.quantile(0.8).floor("D")
    X, y, groups = training_rows(catalog, train, window_start, cutoff)
    return lgb.LGBMRanker(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                          random_state=0, verbose=-1).fit(X, y, group=groups)

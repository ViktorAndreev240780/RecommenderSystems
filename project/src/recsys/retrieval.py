"""Stage 1: candidate generation from two sources (embedding similarity and preferred categories)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

N_EMB, N_CAT = 100, 200


def engagement_matrix(catalog, history):
    """User x video matrix of summed engagement (skips count 0), log-scaled."""
    w = (history.interaction_type != "skip") * (history.completion_rate + history.liked + history.shared + history.commented)
    pairs = pd.DataFrame({"u": history.user_id.map(catalog.user_index), "v": history.video_id.map(catalog.video_index), "w": w}).groupby(["u", "v"]).w.sum()
    return csr_matrix((np.log1p(pairs.to_numpy()), (pairs.index.get_level_values(0), pairs.index.get_level_values(1))),
                      shape=(catalog.n_users, catalog.n_videos))


def fit_retrieval(catalog, history, k=16):
    """Everything the candidate sources need, computed from `history` only."""
    st = SimpleNamespace()
    st.seen = history.groupby("user_id").video_id.agg(set).to_dict()
    R = engagement_matrix(catalog, history)
    svd = TruncatedSVD(k, random_state=0).fit(R)
    st.user_emb, st.video_emb = svd.transform(R), svd.components_.T
    st.emb_scores = st.user_emb @ st.video_emb.T
    st.pop = history[history.positive].video_id.value_counts().reindex(catalog.video_ids, fill_value=0).to_numpy()
    return st


def unseen(catalog, st, user_id, order):
    """Video positions in the given order, minus what the user already saw."""
    s = st.seen.get(user_id, set())
    return [j for j in order if catalog.video_ids[j] not in s]


def source_embedding(catalog, st, user_id):
    return unseen(catalog, st, user_id, np.argsort(-st.emb_scores[catalog.user_index[user_id]]))


def source_category(catalog, st, user_id):
    in_pref = catalog.preferred[catalog.user_index[user_id], catalog.video_cat]
    return unseen(catalog, st, user_id, np.lexsort((-st.pop, ~in_pref)))   # preferred categories first, then by popularity


def candidates(catalog, st, user_id):
    """Top 100 from the embedding source plus top 200 from the category source, duplicates removed (video positions)."""
    return np.array(list(dict.fromkeys(source_embedding(catalog, st, user_id)[:N_EMB] + source_category(catalog, st, user_id)[:N_CAT])))

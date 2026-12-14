"""The complete system for the demo: every model trained once at the cut-off, then cached on disk."""
import pickle
from pathlib import Path

import numpy as np

from .data import DATA_DIR, Catalog, load, targets, temporal_split
from .lightgcn import train_lightgcn
from .metrics import evaluate
from .ranking import features, fit_state, train_ranker
from .reorder import reorder
from .retrieval import candidates, source_category

MODELS = {
    "Switching hybrid": "LightGCN for users with a history, the preferred-category rule for new users.",
    "LightGCN": "Graph neural network trained on who engaged with what (He et al., 2020).",
    "Pipeline": "Candidates from SVD embeddings and preferred categories, ordered by the LambdaRank ranker.",
    "Rule": "Videos in the user's preferred categories, most popular first.",
    "Popularity": "The most popular videos, the same for everyone.",
}

CACHE = Path(__file__).resolve().parents[2] / "models" / "system.pkl"


class RecommenderSystem:
    def __init__(self, data_dir=DATA_DIR):
        self.interactions, self.users, self.videos = load(data_dir)
        self.train, self.test, self.cutoff = temporal_split(self.interactions)
        self.catalog = Catalog(self.users, self.videos)
        self.truth = targets(self.train, self.test)
        self.eval_users = sorted(self.truth)
        self.state = fit_state(self.catalog, self.train)
        self.ranker = train_ranker(self.catalog, self.train, self.cutoff)
        self.embeddings = train_lightgcn(self.catalog, self.train)
        n = self.catalog.n_users
        self.lightgcn_scores = self.embeddings[:n] @ self.embeddings[n:].T
        self.popular = list(self.train[self.train.positive].video_id.value_counts().index)
        counts = self.train.video_id.value_counts().reindex(self.catalog.video_ids, fill_value=0)
        self.pop_share = (counts + 1) / (counts + 1).sum()

    @classmethod
    def load_or_build(cls, path=CACHE):
        """Load the trained system from disk, or train it (about a minute) and save it."""
        path = Path(path)
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        system = cls()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(system, f)
        return system

    def has_history(self, user_id):
        return user_id in self.state.seen

    def ranked(self, model, user_id):
        """The model's full ranking of unseen videos for this user, before reordering."""
        c, seen = self.catalog, self.state.seen.get(user_id, set())
        if model == "Switching hybrid":
            return self.ranked("LightGCN" if self.has_history(user_id) else "Rule", user_id)
        if model == "LightGCN":
            order = np.argsort(-self.lightgcn_scores[c.user_index[user_id]])
            return [v for v in c.video_ids[order] if v not in seen]
        if model == "Pipeline":
            J = candidates(c, self.state, user_id)
            return list(c.video_ids[J[np.argsort(-self.ranker.predict(features(c, self.state, user_id, J)))]])
        if model == "Rule":
            return list(c.video_ids[source_category(c, self.state, user_id)])
        if model == "Popularity":
            return [v for v in self.popular if v not in seen]
        raise ValueError(f"unknown model: {model}")

    def recommend(self, model, user_id, k=10, max_per_category=3, exclude=()):
        return reorder(self.ranked(model, user_id), self.catalog.category, k, max_per_category, exclude)

    def evaluate(self, model, max_per_category=3):
        return evaluate(lambda u, k: self.recommend(model, u, k, max_per_category), self.eval_users, self.truth,
                        self.catalog.category, self.pop_share, self.catalog.n_videos)

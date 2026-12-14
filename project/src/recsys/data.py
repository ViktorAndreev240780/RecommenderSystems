"""Loading the data, the relevance rule, the temporal split and the catalogue lookups."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load(data_dir=DATA_DIR):
    """Read the three CSV files and mark each interaction as positive (relevant) or not."""
    interactions = pd.read_csv(Path(data_dir) / "interactions.csv", parse_dates=["interaction_timestamp"])
    users = pd.read_csv(Path(data_dir) / "users.csv")
    videos = pd.read_csv(Path(data_dir) / "videos.csv", parse_dates=["upload_date"])
    interactions = interactions.sort_values("interaction_timestamp").reset_index(drop=True)
    signals = interactions[["liked", "shared", "commented"]].sum(axis=1) > 0
    interactions["positive"] = (interactions.interaction_type != "skip") & ((interactions.completion_rate >= 0.8) | signals)
    return interactions, users, videos


def temporal_split(interactions, quantile=0.8):
    """Train on everything before the cut-off day, test on everything after it."""
    cutoff = interactions.interaction_timestamp.quantile(quantile).floor("D")
    ts = interactions.interaction_timestamp
    return interactions[ts < cutoff], interactions[ts >= cutoff], cutoff


def targets(history, window):
    """Per user: new videos (not seen in history) they engaged with positively during the window."""
    seen = history.groupby("user_id").video_id.agg(set).to_dict()
    new = np.array([v not in seen.get(u, set()) for u, v in zip(window.user_id, window.video_id)])
    return window[new & window.positive].groupby("user_id").video_id.agg(set).to_dict()


class Catalog:
    """Index lookups for users, videos and categories, shared by every model."""

    def __init__(self, users, videos):
        self.users, self.videos = users, videos
        self.n_users, self.n_videos = len(users), len(videos)
        self.user_index = {u: i for i, u in enumerate(users.user_id)}
        self.video_ids = videos.video_id.to_numpy()
        self.video_index = {v: i for i, v in enumerate(self.video_ids)}
        self.categories = sorted(videos.category.unique())
        self.video_cat = videos.category.map({c: k for k, c in enumerate(self.categories)}).to_numpy()
        self.preferred = np.array([[c in p.split("|") for c in self.categories] for p in users.preferred_categories])
        self.category = videos.set_index("video_id").category
        self.creator_of = videos.creator_id.to_numpy()

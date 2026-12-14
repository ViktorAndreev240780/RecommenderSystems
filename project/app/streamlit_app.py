"""Interactive demo of the recommender.

Run from the repository root:
    uv run streamlit run project/app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from phone import phone_html
from recsys import MODELS, RecommenderSystem
from recsys.metrics import ndcg_at_k

st.set_page_config(page_title="Short-video recommender", layout="wide")


@st.cache_resource(show_spinner="Loading the models (the first run trains them, about half a minute)...")
def get_system():
    return RecommenderSystem.load_or_build()


@st.cache_data(show_spinner="Evaluating every model on the test period...")
def comparison(max_per_category):
    system = get_system()
    return pd.DataFrame({m: system.evaluate(m, max_per_category) for m in MODELS}).T


system = get_system()
catalog = system.catalog
category = catalog.category
liked = system.train[system.train.positive]

# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
if "user" not in st.session_state:
    st.session_state.user = system.eval_users[0]
if st.sidebar.button("Random user"):
    st.session_state.user = str(np.random.default_rng().choice(system.eval_users))
user = st.sidebar.selectbox("User (active in the test period)", system.eval_users, key="user")
model = st.sidebar.radio("Model", list(MODELS))
st.sidebar.caption(MODELS[model])
max_per_category = st.sidebar.slider("Max videos per category", 1, 10, 3, help="10 means no limit.")
exclude = st.sidebar.multiselect("Not interested in", catalog.categories, key="exclude",
                                 help="Removes these categories from the feed, like a 'not interested' button.")


def hide_category(c):
    st.session_state.exclude = sorted(set(st.session_state.get("exclude", [])) | {c})


def show_all_categories():
    st.session_state.exclude = []

# ---------------------------------------------------------------- profile
profile = system.users.set_index("user_id").loc[user]
preferred = profile.preferred_categories.split("|")
history = system.train[system.train.user_id == user]
returning = system.has_history(user)

st.title(f"Feed for {user}")
st.caption(f"The models were trained on everything before {system.cutoff.date()}. The feed is what the model recommends "
           "at that moment; videos the user really engaged with afterwards are marked as hits.")
cols = st.columns(4)
cols[0].metric("Preferred categories", len(preferred), ", ".join(preferred), delta_color="off")
cols[1].metric("Activity level", profile.activity_level)
cols[2].metric(f"Interactions before {system.cutoff.date()}", len(history))
cols[3].metric("User type", "returning" if returning else "new (cold start)")

feed = system.recommend(model, user, k=10, max_per_category=max_per_category, exclude=tuple(exclude))
hits = [v in system.truth[user] for v in feed]

feed_tab, details_tab, compare_tab, graph_tab = st.tabs(["Feed", "Details", "Model comparison", "How LightGCN sees this user"])

# ---------------------------------------------------------------- feed (phone)
with feed_tab:
    phone_col, side_col = st.columns([3, 2])
    with side_col:
        st.subheader(model)
        st.caption(MODELS[model])
        show_hits = st.toggle("Show hits", help="Marks the videos this user really engaged with after the cut-off.")
        if feed:
            a, b = st.columns(2)
            a.metric("Hits in the feed", sum(hits))
            b.metric("Categories in the feed", category[feed].nunique())
            st.markdown("**Not interested?**")
            for c in dict.fromkeys(category[feed]):
                st.button(f"Not interested in {c}", key=f"hide_{c}", on_click=hide_category, args=(c,))
        if exclude:
            st.caption("Hidden: " + ", ".join(exclude))
            st.button("Show everything again", on_click=show_all_categories)
    with phone_col:
        if not feed:
            st.warning("Nothing left to recommend with these settings.")
        else:
            videos = system.videos.set_index("video_id").loc[feed].copy()
            videos["days_old"] = (system.cutoff - videos.upload_date).dt.days
            st.iframe(phone_html(videos, preferred, set(system.truth[user]), show_hits, model), height=760)
            st.caption("Scroll inside the phone. The dataset has no video footage, so each card shows a video's "
                       "category, creator, hashtags, length, upload date, likes and views.")

# ---------------------------------------------------------------- details
with details_tab:
    left, right = st.columns([2, 3])
    with left:
        st.subheader("What they liked before")
        if returning and len(liked[liked.user_id == user]):
            user_liked = liked[liked.user_id == user]
            st.bar_chart(category[user_liked.video_id].value_counts(), horizontal=True, x_label="liked videos")
            recent = user_liked.tail(8).merge(system.videos, on="video_id")
            st.dataframe(pd.DataFrame({"date": recent.interaction_timestamp.dt.date, "video": recent.video_id, "category": recent.category}),
                         hide_index=True, width="stretch")
        else:
            st.info("No history before the cut-off. Only their stated preferred categories are known.")
    with right:
        st.subheader(f"Top 10: {model}")
        if not feed:
            st.warning("Nothing left to recommend with these settings.")
        else:
            info = system.videos.set_index("video_id").loc[feed]
            st.dataframe(pd.DataFrame({
                "rank": range(1, len(feed) + 1), "video": feed, "category": info.category.to_numpy(),
                "preferred category": ["yes" if c in preferred else "no" for c in info.category],
                "creator": info.creator_id.to_numpy(), "length (s)": info.video_length.to_numpy(),
                "hit": ["engaged later" if h else "" for h in hits],
            }), hide_index=True, width="stretch")
            a, b, c = st.columns(3)
            a.metric("Hits in the top 10", f"{sum(hits)} of {len(system.truth[user])} relevant")
            b.metric("NDCG@10 for this user", f"{ndcg_at_k(feed, system.truth[user]):.3f}")
            c.metric("Categories in the feed", category[feed].nunique())

# ---------------------------------------------------------------- comparison
with compare_tab:
    st.subheader(f"All models on the test period, max {max_per_category} per category")
    st.caption(f"Averaged over {len(system.eval_users)} users. One standard error of NDCG@10 is about 0.006. "
               "Use the slider in the sidebar to change the reordering.")
    table = comparison(max_per_category)
    st.dataframe(table.style.format("{:.3f}"), width="stretch")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(table["Categories@10"], table["NDCG@10"], s=60)
    for name, row in table.iterrows():
        ax.annotate(name, (row["Categories@10"], row["NDCG@10"]), textcoords="offset points", xytext=(7, -3), fontsize=9)
    ax.set(xlabel="distinct categories in the top 10", ylabel="NDCG@10", title="Accuracy vs diversity")
    ax.set_xlim(right=table["Categories@10"].max() + 1.5)
    st.pyplot(fig)

# ---------------------------------------------------------------- LightGCN graph
with graph_tab:
    my_videos = sorted(liked[liked.user_id == user].video_id.unique())
    if not my_videos:
        st.info("This user has no liked videos before the cut-off, so they have no place in LightGCN's graph. "
                "That is why the switching hybrid serves new users with the category rule instead.")
    else:
        my_videos = my_videos[:15]
        liked_by = liked.groupby("user_id").video_id.agg(set).to_dict()
        likers = liked.groupby("video_id").user_id.agg(set).to_dict()
        overlap = pd.Series({w: len(liked_by[w] & set(my_videos)) for v in my_videos for w in likers.get(v, ()) if w != user})
        neighbours = list(overlap.sort_values(ascending=False).index[:12])
        recs = system.recommend("LightGCN", user, k=10, max_per_category=10)
        column = lambda items: {it: (len(items) - 1) / 2 - k for k, it in enumerate(items)}
        y1, y2, y3 = column(my_videos), column(neighbours), column(recs)
        colour = lambda v: "C0" if category[v] in preferred else "C1"

        fig, ax = plt.subplots(figsize=(11, 7))
        for v in my_videos:
            ax.plot([0, 1], [0, y1[v]], color="grey", lw=0.8, alpha=0.6)
        for w in neighbours:
            for v in liked_by[w] & set(my_videos):
                ax.plot([1, 2], [y1[v], y2[w]], color="grey", lw=0.6, alpha=0.4)
            for r in liked_by[w] & set(recs):
                ax.plot([2, 3], [y2[w], y3[r]], color="grey", lw=0.6, alpha=0.4)
        ax.scatter([0], [0], s=400, marker="s", color="black", zorder=3)
        ax.scatter([1] * len(my_videos), [y1[v] for v in my_videos], s=120, color=[colour(v) for v in my_videos], zorder=3)
        ax.scatter([2] * len(neighbours), [y2[w] for w in neighbours], s=120, marker="s", color="grey", zorder=3)
        ax.scatter([3] * len(recs), [y3[r] for r in recs], s=160, color=[colour(r) for r in recs], zorder=3,
                   edgecolors=["black" if r in system.truth[user] else "none" for r in recs], linewidths=2.5)
        for v in my_videos:
            ax.annotate(category[v], (1, y1[v]), textcoords="offset points", xytext=(-12, -4), fontsize=9, ha="right")
        for r in recs:
            ax.annotate(category[r] + (", engaged later" if r in system.truth[user] else ""), (3, y3[r]),
                        textcoords="offset points", xytext=(12, -4), fontsize=9)
        ax.set_xticks([0, 1, 2, 3], [user, "videos they liked\n(layer 1)", "others who liked those\n(layer 2)", "LightGCN top 10\n(before reordering)"])
        ax.set_yticks([])
        ax.grid(False)
        for side in ["left", "top", "right"]:
            ax.spines[side].set_visible(False)
        ax.set_xlim(-0.2, 3.9)
        ax.scatter([], [], color="C0", label="video in a preferred category")
        ax.scatter([], [], color="C1", label="video in another category")
        ax.scatter([], [], marker="s", color="grey", label="other user")
        ax.scatter([], [], color="white", edgecolors="black", linewidths=2.5, label="engaged with it later")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
        st.pyplot(fig)
        st.caption(f"Showing the 12 of {len(overlap)} users who share the most liked videos with {user}. "
                   f"Before reordering: {category[recs].value_counts().to_dict()}. "
                   f"After max {max_per_category} per category: {category[system.recommend('LightGCN', user, 10, max_per_category)].value_counts().to_dict()}.")

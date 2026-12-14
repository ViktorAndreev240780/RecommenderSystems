"""Stage 3: reordering for diversity."""


def reorder(ranked_ids, category, k=10, max_per_category=3, exclude=()):
    """Walk down a ranked list, skipping a video once its category has `max_per_category` videos in the feed.

    `exclude` removes whole categories first (the "not interested" control in the demo).
    If the limit leaves the feed short, it is topped up from the ranked list.
    """
    ranked_ids = [v for v in ranked_ids if category[v] not in exclude]
    feed, per_cat = [], {}
    for v in ranked_ids:
        c = category[v]
        if per_cat.get(c, 0) < max_per_category:
            feed.append(v)
            per_cat[c] = per_cat.get(c, 0) + 1
            if len(feed) == k:
                return feed
    return feed + [v for v in ranked_ids if v not in feed][: k - len(feed)]

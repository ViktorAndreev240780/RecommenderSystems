"""Renders a top-10 feed as a phone with full-screen, snap-scrolling video cards (HTML/CSS only).

There is no video footage in the dataset, so each card stands in for a video with a colour theme
per category plus the metadata the dataset does have: creator, hashtags, length, upload date,
likes and views.
"""
from html import escape

THEMES = {
    "Comedy": ("#f7b733", "#fc4a1a"), "Cooking": ("#f2994a", "#b83b3b"), "Dance": ("#c471f5", "#e0479e"),
    "Education": ("#3a7bd5", "#00a8c5"), "Entertainment": ("#f857a6", "#c0392b"), "Lifestyle": ("#2bb673", "#138a8a"),
    "Music": ("#667eea", "#764ba2"), "News": ("#485563", "#1f262d"), "Sports": ("#11998e", "#2f9e44"),
    "Technology": ("#2b5876", "#4e4376"), "Travel": ("#00a3e0", "#0052a3"),
}

HEART = '<svg viewBox="0 0 24 24"><path d="M12 21s-7.5-4.6-9.6-9.2C.9 8.4 3.1 4.5 6.9 4.5c2.1 0 3.6 1.1 5.1 2.9 1.5-1.8 3-2.9 5.1-2.9 3.8 0 6 3.9 4.5 7.3C19.5 16.4 12 21 12 21z"/></svg>'
EYE = '<svg viewBox="0 0 24 24"><path d="M12 5C6.5 5 2.4 9.2 1 12c1.4 2.8 5.5 7 11 7s9.6-4.2 11-7c-1.4-2.8-5.5-7-11-7zm0 11a4 4 0 110-8 4 4 0 010 8z"/></svg>'
SHARE = '<svg viewBox="0 0 24 24"><path d="M14 4l8 8-8 8v-5c-6 0-9.5 1.8-12 6 1-6 4-11.5 12-12.5V4z"/></svg>'
PLAY = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>'

CSS = """
* { box-sizing: border-box; margin: 0; }
body { background: transparent; font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.phone { width: 360px; height: 720px; margin: 8px auto; border: 12px solid #111; border-radius: 44px; overflow: hidden;
         background: #000; box-shadow: 0 12px 40px rgba(0,0,0,.35); position: relative; }
.notch { position: absolute; top: 0; left: 50%; transform: translateX(-50%); width: 120px; height: 22px; background: #111;
         border-radius: 0 0 14px 14px; z-index: 5; }
.feed { height: 100%; overflow-y: scroll; scroll-snap-type: y mandatory; scrollbar-width: none; }
.feed::-webkit-scrollbar { display: none; }
.card { height: 100%; scroll-snap-align: start; position: relative; color: #fff; overflow: hidden; }
.scrim { position: absolute; inset: 0; background: linear-gradient(transparent 45%, rgba(0,0,0,.65)); }
.top { position: absolute; top: 32px; width: 100%; text-align: center; font-weight: 700; font-size: 16px; z-index: 2; }
.top span { opacity: .7; font-weight: 500; margin-left: 8px; }
.center { position: absolute; top: 38%; width: 100%; text-align: center; transform: translateY(-50%); z-index: 2; }
.center .cat { font-size: 34px; font-weight: 800; letter-spacing: .5px; text-shadow: 0 2px 12px rgba(0,0,0,.35); }
.center .play { width: 64px; height: 64px; margin: 18px auto 0; border-radius: 50%; background: rgba(255,255,255,.22);
                display: flex; align-items: center; justify-content: center; }
.center .play svg { width: 30px; fill: #fff; margin-left: 4px; }
.side { position: absolute; right: 10px; bottom: 120px; display: flex; flex-direction: column; gap: 18px; z-index: 2; }
.side div { text-align: center; font-size: 12px; font-weight: 600; }
.side svg { width: 32px; height: 32px; fill: #fff; display: block; margin: 0 auto 2px; filter: drop-shadow(0 1px 3px rgba(0,0,0,.4)); }
.bottom { position: absolute; left: 14px; right: 70px; bottom: 22px; z-index: 2; }
.bottom b { font-size: 16px; }
.bottom p { margin-top: 6px; font-size: 14px; line-height: 1.35; }
.bottom small { display: block; margin-top: 6px; opacity: .8; font-size: 12px; }
.hit { position: absolute; top: 64px; left: 50%; transform: translateX(-50%); z-index: 3; background: #fff; color: #111;
       font-size: 13px; font-weight: 700; padding: 5px 12px; border-radius: 99px; white-space: nowrap; }
.pref { display: inline-block; margin-top: 8px; font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 99px;
        background: rgba(255,255,255,.22); }
.end { height: 100%; scroll-snap-align: start; background: #111; color: #ddd; display: flex; flex-direction: column;
       align-items: center; justify-content: center; text-align: center; padding: 30px; gap: 10px; }
.end b { font-size: 20px; color: #fff; }
"""


def compact(n):
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def ago(days):
    if days <= 0:
        return "new"
    if days < 7:
        return f"{days} days ago"
    if days < 60:
        return f"{days // 7} weeks ago"
    if days < 365:
        return f"{days // 30} months ago"
    return f"{days // 365} year{'s' if days >= 730 else ''} ago"


def phone_html(videos, preferred, hits, show_hits, model_name):
    """`videos`: DataFrame rows for the feed in order (needs category, creator_id, hashtags, video_length, likes, views, days_old)."""
    cards = []
    n = len(videos)
    for k, (vid, row) in enumerate(videos.iterrows(), start=1):
        c1, c2 = THEMES.get(row.category, ("#555", "#222"))
        tags = " ".join("#" + escape(t) for t in str(row.hashtags).split("|"))
        minutes, seconds = divmod(int(row.video_length), 60)
        badge = '<div class="hit">✓ watched after the cut-off</div>' if show_hits and vid in hits else ""
        pref = '<span class="pref">in your preferred categories</span>' if row.category in preferred else '<span class="pref">something different</span>'
        cards.append(f"""
        <div class="card" style="background: linear-gradient(160deg, {c1}, {c2});">
          <div class="scrim"></div>
          <div class="top">For You<span>{k} / {n}</span></div>
          {badge}
          <div class="center"><div class="cat">{escape(row.category)}</div><div class="play">{PLAY}</div></div>
          <div class="side">
            <div>{HEART}{compact(row.likes)}</div>
            <div>{EYE}{compact(row.views)}</div>
            <div>{SHARE}Share</div>
          </div>
          <div class="bottom">
            <b>@{escape(row.creator_id)}</b>
            <p>{tags}</p>
            <small>{minutes}:{seconds:02d} · {ago(int(row.days_old))} · {escape(vid)}</small>
            {pref}
          </div>
        </div>""")
    cards.append(f'<div class="end"><b>That was the top {n}</b><span>Recommended by: {escape(model_name)}</span>'
                 '<span>Change the model or the settings to get a different feed.</span></div>')
    return f'<!doctype html><html><head><style>{CSS}</style></head><body><div class="phone"><div class="notch"></div><div class="feed">{"".join(cards)}</div></div></body></html>'

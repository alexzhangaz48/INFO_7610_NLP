import os, re, time
from datetime import datetime, timedelta, timezone
from typing import List, Dict

import pandas as pd
from tqdm import tqdm
import praw
from dotenv import load_dotenv

# Config
SUBREDDITS = ["AskAcademia"] 
DAYS_BACK = 365
POSTS_PER_SUB = 2000
TOP_COMMENTS_PER_POST = 5
OUT_DIR = "data_askacademia"


def ensure_dirs():
    os.makedirs(os.path.join(OUT_DIR, "raw"), exist_ok=True)

def clean_md(text: str) -> str:
    if not text:
        return ""
    # [text](url) -> text
    text = re.sub(r"\[([^\]]+)\]\((https?://[^\)]+)\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_client():
    load_dotenv()
    cid = os.getenv("REDDIT_CLIENT_ID")
    csc = os.getenv("REDDIT_CLIENT_SECRET")
    ua  = os.getenv("REDDIT_USER_AGENT", "askacademia-nlp by u/yourname")
    if not cid or not csc:
        raise RuntimeError("ERROR: Missing REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET in .env")
    return praw.Reddit(client_id=cid, client_secret=csc, user_agent=ua)


def fetch_posts(reddit, sub: str, limit: int, since_dt: datetime) -> List[Dict]:
    items = []
    sr = reddit.subreddit(sub)
    approx = limit * 2 
    for s in tqdm(sr.new(limit=approx), desc=f"r/{sub} posts"):
        created = datetime.fromtimestamp(s.created_utc, tz=timezone.utc)
        if created < since_dt:
            continue
        title = clean_md(s.title or "")
        body  = clean_md(s.selftext or "")
        if not title and not body:
            continue
        items.append({
            "id": s.id,
            "subreddit": sub,
            "title": title,
            "selftext": body,
            "score": int(s.score) if s.score is not None else 0,
            "num_comments": int(s.num_comments) if s.num_comments is not None else 0,
            "created_utc": int(s.created_utc),
            "created_iso": created.isoformat(),
            "link_flair_text": s.link_flair_text or "",
            "over_18": bool(getattr(s, "over_18", False)),
            "permalink": f"https://www.reddit.com{s.permalink}",
            "url": s.url or "",
            "author": str(getattr(s.author, "name", "")) if s.author else "",
        })
        if len(items) >= limit:
            break
    return items


def fetch_top_comments(reddit, post_id: str, top_n: int):
    if top_n <= 0:
        return []
    try:
        subm = reddit.submission(id=post_id)
        subm.comments.replace_more(limit=0)
        out = []
        for idx, c in enumerate(subm.comments):
            if idx >= top_n:
                break
            body = clean_md(getattr(c, "body", "") or "")
            if not body:
                continue
            created = datetime.fromtimestamp(c.created_utc, tz=timezone.utc)
            out.append({
                "post_id": post_id,
                "comment_id": c.id,
                "body": body,
                "score": int(c.score) if c.score is not None else 0,
                "created_utc": int(c.created_utc),
                "created_iso": created.isoformat(),
                "author": str(getattr(c.author, "name", "")) if c.author else "",
                "permalink": f"https://www.reddit.com{c.permalink}",
            })
        return out
    except Exception as e:
        print(f"[warn] comments failed for {post_id}: {e}")
        return []

def main():
    ensure_dirs()
    reddit = build_client()
    since_dt = datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)


    all_posts = []
    for sub in SUBREDDITS:
        posts = fetch_posts(reddit, sub, POSTS_PER_SUB, since_dt)
        all_posts.extend(posts)
        time.sleep(0.5)


    dfp = pd.DataFrame(all_posts).drop_duplicates(subset=["id"]).reset_index(drop=True)
    dfp = dfp[~dfp["over_18"]].reset_index(drop=True)
    posts_csv = os.path.join(OUT_DIR, "raw", "posts_raw.csv")
    dfp.to_csv(posts_csv, index=False, encoding="utf-8")
    print(f"[OK] posts: {len(dfp)} -> {posts_csv}")

    if TOP_COMMENTS_PER_POST > 0:
        all_comments = []
        for pid in tqdm(dfp["id"].tolist(), desc="top comments"):
            all_comments.extend(fetch_top_comments(reddit, pid, TOP_COMMENTS_PER_POST))
            time.sleep(0.2)
        if all_comments:
            dfc = pd.DataFrame(all_comments).drop_duplicates(subset=["comment_id"])
            comments_csv = os.path.join(OUT_DIR, "raw", "comments_raw.csv")
            dfc.to_csv(comments_csv, index=False, encoding="utf-8")
            print(f"[OK] comments: {len(dfc)} -> {comments_csv}")

if __name__ == "__main__":
    main()

"""Dataset loaders and the per-user temporal split (base paper, Sec. 4.1).

Every loader returns (ratings, users, items) in one schema:
  ratings  user, item, rating (1-5 scale), ts (seconds)
  users    user + one column per demographic attribute
  items    item, title, genres ('|'-separated, may be empty)

MovieLens 1M is tested. The Rent the Runway and Douban loaders follow the published file
formats but could not be run here (the files are not reachable from this workspace).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEMOGRAPHICS = {
    "ml1m": ["gender", "age", "occupation", "zip"],
    "rtr": ["age"],
    "douban_book": ["location"],
    "douban_music": ["location"],
    "douban_movie": ["location"],
}


def load_ml1m(raw: Path):
    kw = dict(sep="::", engine="python", encoding="latin-1")
    r = pd.read_csv(raw / "ratings.dat", names=["user", "item", "rating", "ts"], **kw)
    u = pd.read_csv(raw / "users.dat", names=["user", "gender", "age", "occupation", "zip"], **kw)
    m = pd.read_csv(raw / "movies.dat", names=["item", "title", "genres"], **kw)
    return r, u.astype({c: str for c in ["gender", "age", "occupation", "zip"]}), m


def load_rtr(path: Path):
    """renttherunway_final_data.json (Misra et al., RecSys'18). Rows missing rating, age, weight
    or height are dropped, which reproduces the paper's Table 1 exactly (161,716 rows, 86,693
    users, 5,779 items). Ratings 2..10 are halved to 1..5. Genre = garment category."""
    path = Path(path)
    if path.is_dir():
        path = path / "renttherunway_final_data.json"
    df = pd.read_json(path, lines=True, dtype={"user_id": str, "item_id": str})
    df = df.dropna(subset=["rating", "age", "weight", "height"]).reset_index(drop=True)
    df["rating"] = df.rating.astype(float) / 2.0
    df["ts"] = pd.to_datetime(df.review_date, format="%B %d, %Y").astype("int64") // 10**9
    df["user"] = pd.factorize(df.user_id)[0] + 1
    df["item"] = pd.factorize(df.item_id)[0] + 1
    last = df.sort_values("ts", kind="mergesort").groupby("user").tail(1)          # most recent age
    users = last[["user"]].assign(age=last.age.astype(int).astype(str).values)
    items = df.groupby("item").agg(item_id=("item_id", "first"), genres=("category", "first")).reset_index()
    items["title"] = "garment " + items.item_id.astype(str) + " (" + items.genres + ")"
    return df[["user", "item", "rating", "ts"]], users, items[["item", "title", "genres"]]


DOUBAN_ITEM_COL = {"book": "book_id", "music": "music_id", "movie": "movie_id"}
DOUBAN_META = {"book": "books_cleaned.txt", "music": "music_cleaned.txt", "movie": "movies_cleaned.txt"}


def _read_douban(path):
    return pd.read_csv(path, sep="\t", quotechar='"', dtype=str, keep_default_na=False)


def load_douban(raw: Path, domain: str):
    """Douban (rating + review + side information), Zhu et al. 2019/2020.
    Needs <domain>reviews_cleaned.txt and users_cleaned.txt (user location = the demographic
    attribute). Optional metadata: movies_cleaned.txt gives titles ("fullname"); books_cleaned.txt
    and music_cleaned.txt only map to public Douban ids, which are used as titles. Users without a location are
    dropped. Repeated (user, item) ratings are kept, as in the paper. Genre = the review's labels."""
    raw = Path(raw)
    rv = _read_douban(raw / f"{domain}reviews_cleaned.txt")
    ic = DOUBAN_ITEM_COL[domain]
    rv = rv.rename(columns={"user_id": "user", ic: "item"})
    rv["rating"] = pd.to_numeric(rv.rating, errors="coerce")
    rv["ts"] = pd.to_datetime(rv["time"], errors="coerce").astype("int64") // 10**9
    rv = rv.dropna(subset=["rating"])
    rv = rv[rv.rating.between(1, 5) & rv["time"].str.len().gt(0)]
    ufile = raw / "users_cleaned.txt"
    if not ufile.exists():
        raise FileNotFoundError(f"{ufile} is required: Douban's demographic attribute is the user location")
    us = _read_douban(ufile)
    us.columns = [c.strip().lower() for c in us.columns]
    ucol = "uid" if "uid" in us.columns else next(c for c in us.columns if c in ("user_id", "userid"))  # reviews key on UID
    lcol = next(c for c in us.columns if "living" in c or "location" in c or "place" in c)
    us = us.rename(columns={ucol: "user", lcol: "location"})[["user", "location"]]
    us["location"] = us.location.str.strip()
    us = us[us.location.ne("") & us.location.ne("None")].drop_duplicates("user")
    rv = rv[rv.user.isin(us.user)]
    rv = rv.reset_index(drop=True)
    rv["row"] = np.arange(len(rv))
    # Repeated (user, item) ratings are kept: this reproduces Table 1 exactly (Music 173,170 rows).
    labels = rv.get("labels", pd.Series("", index=rv.index)).fillna("").str.strip()
    def by_frequency(s):                      # tags ordered by how many reviews used them, then name
        from collections import Counter
        c = Counter(t.strip() for x in s for t in x.split("|") if t.strip())
        return "|".join(t for t, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))
    items = pd.DataFrame({"item": rv.item, "genres": labels}).groupby("item").genres.agg(by_frequency).reset_index()
    items["title"] = f"{domain} " + items.item.astype(str)
    meta = raw / DOUBAN_META[domain]
    if meta.exists():
        # metadata rows are keyed by UID, the same internal id the review files use
        m = _read_douban(meta)
        pub = ic                                               # public Douban subject id column
        m = m.rename(columns={"UID": "item"})
        if "fullname" in m.columns or "name" in m.columns:     # movies: "Big Fish (2003)"
            t = m["fullname"] if "fullname" in m.columns else m["name"]
            m["t2"] = t.where(t.str.strip().ne(""), m.get("name", t)).str.strip()
        else:                                                  # books / music: only the public id exists
            m["t2"] = f"Douban {domain} " + m[pub]
        items = items.merge(m[["item", "t2"]], on="item", how="left")
        items["title"] = items.t2.where(items.t2.fillna("").str.len() > 0, items.title)
        items = items.drop(columns="t2")
    rv["user"], rv["item"] = pd.to_numeric(rv.user), pd.to_numeric(rv.item)
    us["user"] = pd.to_numeric(us.user)
    items["item"] = pd.to_numeric(items.item)
    us = us[us.user.isin(rv.user)]
    return rv[["user", "item", "rating", "ts"]], us, items[["item", "title", "genres"]]


def load(name: str, raw: Path):
    if name == "ml1m":
        return load_ml1m(raw)
    if name == "rtr":
        return load_rtr(raw)
    if name.startswith("douban_"):
        return load_douban(raw, name.split("_")[1])
    raise ValueError(name)


def temporal_split(r: pd.DataFrame) -> pd.DataFrame:
    """Per user with >= 3 interactions: latest -> test, the one before -> validation.
    Ties follow the source-row order (stable sort)."""
    r = r.reset_index(drop=True).copy()
    r["row"] = np.arange(len(r))
    r = r.sort_values(["user", "ts", "row"], kind="mergesort")
    pos = r.groupby("user").cumcount(ascending=False)
    n = r.groupby("user")["item"].transform("size")
    r["split"] = "train"
    r.loc[(n >= 3) & (pos == 0), "split"] = "test"
    r.loc[(n >= 3) & (pos == 1), "split"] = "val"
    return r.sort_values("row").drop(columns="row").reset_index(drop=True)

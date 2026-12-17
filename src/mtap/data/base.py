"""k-core filtering, index densification and leave-one-out split.

Ported from the old repo's dataset/base.py with unchanged logic.
split: sort by (timestamp, sid); train = items[:-2], val = items[-2], test = items[-1].
"""
import pandas as pd


def filter_triplets(df: pd.DataFrame, min_uc: int = 6, min_sc: int = 6) -> pd.DataFrame:
    """Iterative k-core filter on (uid, sid)."""
    if min_sc > 1 or min_uc > 1:
        item_sizes = df.groupby("sid").size()
        good_items = item_sizes.index[item_sizes >= min_sc]
        user_sizes = df.groupby("uid").size()
        good_users = user_sizes.index[user_sizes >= min_uc]
        while len(good_items) < len(item_sizes) or len(good_users) < len(user_sizes):
            if min_sc > 1:
                item_sizes = df.groupby("sid").size()
                good_items = item_sizes.index[item_sizes >= min_sc]
                df = df[df["sid"].isin(good_items)]
            if min_uc > 1:
                user_sizes = df.groupby("uid").size()
                good_users = user_sizes.index[user_sizes >= min_uc]
                df = df[df["uid"].isin(good_users)]
            item_sizes = df.groupby("sid").size()
            good_items = item_sizes.index[item_sizes >= min_sc]
            user_sizes = df.groupby("uid").size()
            good_users = user_sizes.index[user_sizes >= min_uc]
    return df


def densify_index(df: pd.DataFrame):
    """Map uid/sid to 1..N. Order is made deterministic (sorted) -- the old code
    used set() order, which is not reproducible across runs."""
    df = df.copy()
    umap = {u: i for i, u in enumerate(sorted(set(df["uid"])), start=1)}
    smap = {s: i for i, s in enumerate(sorted(set(df["sid"])), start=1)}
    df["uid"] = df["uid"].map(umap)
    df["sid"] = df["sid"].map(smap)
    return df, umap, smap


def split_df(df: pd.DataFrame, user_count: int):
    """Leave-one-out split. Returns dicts user -> list of item ids."""
    user2items = {
        uid: list(d.sort_values(by=["timestamp", "sid"])["sid"])
        for uid, d in df.groupby("uid")
    }
    train, val, test = {}, {}, {}
    for user in range(1, user_count + 1):
        items = user2items[user]
        train[user], val[user], test[user] = items[:-2], items[-2:-1], items[-1:]
    return train, val, test

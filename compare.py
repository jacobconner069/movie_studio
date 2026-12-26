"""Compare recommenders on every eligible user: one liked movie hidden, five as seeds.

Shrinkage is chosen on one half of the users and reported on the other half.
Usage: python compare.py
"""
import numpy as np
from scipy import sparse

import core
from evaluate import LIKE_THRESHOLD, SEED_SIZE


def centred_matrices(table, ratings):
    """Previous method: user-mean-centred ratings, kept for comparison."""
    r = ratings[ratings.movieId.isin(table.movieId)]
    c = r.rating - r.groupby("userId").rating.transform("mean")
    mid = core.pd.Index(table.movieId)
    uid = core.pd.Index(r.userId.unique())
    ij = (mid.get_indexer(r.movieId), uid.get_indexer(r.userId))
    C = sparse.csr_matrix((c.values, ij), shape=(len(mid), len(uid)))
    B = sparse.csr_matrix((np.ones(len(r)), ij), shape=C.shape)
    norms = np.sqrt(np.asarray(C.multiply(C).sum(axis=1)).ravel())
    norms[norms == 0] = 1
    return (sparse.diags(1 / norms) @ C).tocsr(), B, mid


def main(k=10, seed=0):
    rng = np.random.default_rng(seed)
    t = core.movie_table()
    _, ratings = core.load_raw()
    ratings = ratings[ratings.movieId.isin(t.movieId)]
    eligible = set(t.movieId[t.n_ratings >= core.REC_MIN_RATINGS])
    cases = []
    for user, group in ratings[ratings.rating >= LIKE_THRESHOLD].groupby("userId"):
        liked = group.movieId.tolist()
        pool = [m for m in liked if m in eligible]
        if len(liked) <= SEED_SIZE or not pool:
            continue
        held = int(rng.choice(pool))
        seeds = rng.choice([m for m in liked if m != held], SEED_SIZE, replace=False)
        cases.append((user, held, seeds.tolist()))

    hidden = core.pd.MultiIndex.from_tuples([(u, h) for u, h, _ in cases])
    keep = ~core.pd.MultiIndex.from_frame(ratings[["userId", "movieId"]]).isin(hidden)
    train = ratings[keep]
    order = rng.permutation(len(cases))
    val, test = order[: len(cases) // 2], order[len(cases) // 2:]

    def hits(matrices, shrink, idx):
        core.SHRINK = shrink
        return np.array([cases[i][1] in set(core.recommend(
            cases[i][2], n=k, matrices=matrices, table=t).movieId) for i in idx], dtype=float)

    popular = t[t.movieId.isin(eligible)].sort_values("n_ratings", ascending=False).movieId
    pop = np.array([cases[i][1] in set(popular[~popular.isin(cases[i][2])].head(k))
                    for i in test], dtype=float)
    original = core.SHRINK
    print(f"{len(cases)} users ({len(val)} validation, {len(test)} test); popularity: {pop.mean():.1%}")
    for name, m in [("mean-centred (previous)", centred_matrices(t, train)),
                    ("implicit likes (app)", core.build_item_matrix(t, train))]:
        best = max([5, 10, 25, 50], key=lambda s: hits(m, s, val).mean())
        h = hits(m, best, test)
        # paired bootstrap: 95% interval for (model - popularity)
        diff = h - pop
        boot = rng.choice(diff, (5000, len(diff))).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{name}: shrink={best} hit@{k}={h.mean():.1%} "
              f"vs popularity {diff.mean():+.1%} [95% CI {lo:+.1%}, {hi:+.1%}]")
    core.SHRINK = original


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .neighbors import (
    graph_cosines,
    graph_neighbors,
    pair_cosines,
    sparse_neighbors,
    union,
)


def tfidf(texts, chars=False):
    params = (
        {"analyzer": "char_wb", "ngram_range": (3, 4)}
        if chars
        else {"token_pattern": r"(?u)\b[^\W\d_]{4,}\b"}
    )
    return TfidfVectorizer(
        dtype=np.float32,
        sublinear_tf=True,
        min_df=2,
        max_df=0.25,
        max_features=120000,
        **params,
    ).fit_transform(texts)


def topk(scores, start, k):
    scores[np.arange(len(scores)), start + np.arange(len(scores))] = -np.inf
    return np.argpartition(-scores, k - 1, axis=1)[:, :k]


def dot_pairs(x, a, b, block=5000):
    out = np.empty(len(a), dtype="f")
    for start in range(0, len(a), block):
        s = slice(start, start + block)
        out[s] = np.asarray(x[a[s]].multiply(x[b[s]]).sum(axis=1)).ravel()
    return out


def candidates(history, z, titles, graph_k=60, cf_k=60, title_k=30):
    """Объединение трёх списков. Каждая направленная пара встречается один раз."""
    pos = (history > 0).T.tocsr().astype("f")
    cf = normalize(pos)
    char = tfidf(titles, chars=True)
    n = len(titles)
    frames = []
    for start in range(0, n, 256):
        s = slice(start, start + 256)
        g = z[s] @ z.T
        c = (cf[s] @ cf.T).toarray()
        t = (char[s] @ char.T).toarray()
        picks = np.hstack(
            [topk(g, start, graph_k), topk(c, start, cf_k), topk(t, start, title_k)]
        )
        mask = np.zeros(g.shape, bool)
        np.put_along_axis(mask, picks, True, axis=1)
        a, b = mask.nonzero()
        frames.append(
            pd.DataFrame(
                {
                    "anchor": np.int32(a + start),
                    "item": np.int32(b),
                    "graph": g[a, b],
                    "cf": c[a, b],
                    "chars": t[a, b],
                }
            )
        )
    pairs = pd.concat(frames, ignore_index=True)
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    pairs["words"] = dot_pairs(tfidf(titles), a, b)
    return add_statistics(pairs, pos, history)


def full_candidates(history, z, titles, graph_k=60, cf_k=60, title_k=30):
    """Поиск по всему каталогу, включая статьи без лайков."""
    pos = (history > 0).T.tocsr().astype("f")
    cf = normalize(pos)
    warm = np.diff(pos.indptr) > 0
    z = z.copy()
    z[~warm] = 0
    graph = graph_neighbors(z, warm, graph_k)
    collaborative = sparse_neighbors(cf, cf_k)
    char = tfidf(titles, chars=True)
    by_title = sparse_neighbors(char, title_k)
    a, b = union((graph, collaborative, by_title))
    del graph, collaborative, by_title
    pairs = pd.DataFrame(
        {
            "anchor": a,
            "item": b,
            "graph": graph_cosines(z, a, b),
            "cf": pair_cosines(cf, a, b),
            "chars": pair_cosines(char, a, b),
            "words": pair_cosines(tfidf(titles), a, b),
        },
        copy=False,
    )
    return add_statistics(pairs, pos, history)


def add_statistics(pairs, pos, history):
    n = history.shape[1]
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    likes = np.diff(pos.indptr).astype("f")
    views = np.bincount(history.indices, minlength=n).astype("f")
    pairs["common"] = np.rint(pairs.cf * np.sqrt(likes[a] * likes[b]))
    pairs["conditional"] = pairs.common / np.maximum(likes[a], 1)
    for name, ids in [("src", a), ("dst", b)]:
        pairs[name + "_likes"] = likes[ids]
        pairs[name + "_rate"] = (likes[ids] + 10) / (views[ids] + 50)
    return pairs


def weak_labels(pairs, bodies, cutoff, similarity=pair_cosines):
    text = tfidf(bodies)
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    sim = similarity(text, a, b)
    valid = np.diff(text.indptr) >= 10
    return np.where(valid[a] & valid[b], (sim >= cutoff).astype("i1"), -1), sim


FEATURES = [
    "graph",
    "cf",
    "chars",
    "words",
    "common",
    "conditional",
    "src_likes",
    "src_rate",
    "dst_likes",
    "dst_rate",
]


def booster(seed, trees):
    return LGBMClassifier(
        n_estimators=trees,
        learning_rate=0.08,
        num_leaves=31,
        min_child_samples=100,
        random_state=seed,
        n_jobs=1,  # Один поток, чтобы избежать конфликта OpenMP с PyTorch на macOS.
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )


def predict(model, pairs, features):
    scores = np.empty(len(pairs), dtype="f")
    for start in range(0, len(pairs), 200000):
        s = slice(start, start + 200000)
        scores[s] = model.predict_proba(pairs.iloc[s][features])[:, 1]
    return scores


def relevance(pairs, labels, seed, trees=100):
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    # Оба направления пары всегда попадают в одну часть.
    key = np.minimum(a, b).astype("i8") * (int(a.max()) + 1) + np.maximum(a, b)
    valid = pd.util.hash_array(key) % 5 == 0
    train = ~valid & (labels >= 0)
    model = booster(seed, trees).fit(pairs.loc[train, FEATURES], labels[train])
    pairs["rel"] = predict(model, pairs, FEATURES)
    return valid & (labels >= 0)

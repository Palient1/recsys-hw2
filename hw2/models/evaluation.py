"""Макроусреднение по пользователям с хотя бы одной доступной целью."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .data import ratings, rows


def metrics(recs, targets, names):
    k = recs.shape[2]
    sizes = np.diff(targets.indptr)
    eligible = sizes > 0
    weights = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(weights)[np.minimum(sizes[eligible], k) - 1]
    result = []
    users = np.arange(len(sizes))[:, None]
    for name, predicted in zip(names, recs, strict=True):
        # -1 обозначает незаполненную позицию в коротком списке.
        hits = targets[users, predicted.clip(0)].toarray() & (predicted >= 0)
        hits = hits[eligible]
        result.append(
            [
                name,
                np.mean((hits @ weights) / ideal),
                np.mean(hits.sum(axis=1) / sizes[eligible]),
            ]
        )
    return pd.DataFrame(
        result, columns=["Метод", f"NDCG@{k}", f"Recall@{k}"]
    ).set_index("Метод")


def check_tens(recs, known):
    assert recs.shape[1:] == (known.shape[0], 10)
    assert recs.min() >= 0 and recs.max() < known.shape[1]
    assert (np.diff(np.sort(recs, axis=2), axis=2) > 0).all()
    for predicted in recs:
        assert not known[np.arange(known.shape[0])[:, None], predicted].nnz


def test_targets(catalog, known):
    mapping = {str(k): i for i, k in enumerate(catalog)}
    ptr, idx = [0], []
    total = outside = repeated = empty = 0
    for u, (_, _, _, test) in enumerate(rows("user_ratings.gz")):
        positive = [key for key, value in ratings(test).items() if value == 1]
        total += len(positive)
        empty += int(not positive)
        seen = set(known.indices[known.indptr[u] : known.indptr[u + 1]])
        for key in positive:
            if key not in mapping:
                outside += 1
            elif mapping[key] in seen:
                repeated += 1
            else:
                idx.append(mapping[key])
        ptr.append(len(idx))
    assert len(ptr) == known.shape[0] + 1
    assert total == outside + repeated + len(idx)
    targets = csr_matrix((np.ones(len(idx), bool), idx, ptr), shape=known.shape)
    excluded = int((np.diff(ptr) == 0).sum())
    return targets, pd.Series(
        {
            "Пользователи всего": known.shape[0],
            "Без единиц в тесте": empty,
            "Потеряли все цели при фильтрации": excluded - empty,
            "Исключено пользователей всего": excluded,
            "Осталось пользователей": known.shape[0] - excluded,
            "Единицы в тесте": total,
            "Вне каталога": outside,
            "Уже оценены в train (в каталоге)": repeated,
            "Исключено целей всего": outside + repeated,
            "Осталось целей": len(idx),
        }
    )

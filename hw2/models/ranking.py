"""Обучение на наблюдаемых оценках и агрегация готовых списков."""

import numpy as np
from numba import njit

from .pairs import FEATURES, booster, predict


def edges(pairs, n):
    src = pairs.anchor.to_numpy()
    assert np.all(src[:-1] <= src[1:])
    return np.r_[0, np.bincount(src, minlength=n).cumsum()], pairs.item.to_numpy()


def arrays(mat):
    return mat.indptr, mat.indices, mat.data


@njit
def observations(h, other, lists, n):
    hp, hi, hy = h
    op, oi, oy = other
    ptr, dst = lists
    rating = np.zeros(n, np.int8)
    counts = np.zeros((len(dst), 2), np.int32)
    for u in range(len(hp) - 1):
        for j in range(op[u], op[u + 1]):
            rating[oi[j]] = oy[j]
        for j in range(hp[u], hp[u + 1]):
            if hy[j] != 1:
                continue
            a = hi[j]
            for k in range(ptr[a], ptr[a + 1]):
                y = rating[dst[k]]
                if y != 0:
                    counts[k, int(y > 0)] += 1
        for j in range(op[u], op[u + 1]):
            rating[oi[j]] = 0
    return counts


def attractiveness(history, train, pairs, seed, trees=100):
    n = history.shape[1]
    counts = observations(arrays(history), arrays(train), edges(pairs, n), n)
    # Сжимаем повторные примеры с одинаковыми признаками и меткой.
    row, y = counts.nonzero()
    features = FEATURES + ["rel"]
    model = booster(seed, trees).fit(
        pairs.iloc[row][features], y, sample_weight=counts[row, y]
    )
    pairs["attr"] = predict(model, pairs, features)
    return counts.sum(axis=0)


def sorted_lists(pairs, score, n):
    order = pairs[["anchor", "item", score]].sort_values(
        ["anchor", score, "item"], ascending=[True, False, True]
    )
    return edges(order, n)


@njit
def group_scores(h, val, rel_lists, attr_lists, n):
    hp, hi, hy = h
    vp, vi, vy = val
    ptr, first = rel_lists
    _, second = attr_lists
    rating = np.zeros(n, np.int8)
    discounts = 1 / np.log2(np.arange(2, 12))
    ideal = np.cumsum(discounts)
    # Все группы с хотя бы одной единицей и подмножество с обоими классами.
    totals = np.zeros((2, 3))
    groups = 0
    for u in range(len(hp) - 1):
        for j in range(vp[u], vp[u + 1]):
            rating[vi[j]] = vy[j]
        for j in range(hp[u], hp[u + 1]):
            if hy[j] != 1:
                continue
            a = hi[j]
            hits = rated = 0
            dcg = np.zeros(2)
            for k in range(ptr[a], ptr[a + 1]):
                y = rating[first[k]]
                if y == 1:
                    if rated < 10:
                        dcg[0] += discounts[rated]
                    hits += 1
                rated += int(y != 0)
            groups += 1
            if hits == 0:
                continue
            rank = 0
            for k in range(ptr[a], ptr[a + 1]):
                y = rating[second[k]]
                if y == 1:
                    dcg[1] += discounts[rank]
                rank += int(y != 0)
                if rank == 10:
                    break
            for subset in range(1 + int(hits < rated)):
                totals[subset, 0] += 1
                totals[subset, 1:] += dcg / ideal[min(10, hits) - 1]
        for j in range(vp[u], vp[u + 1]):
            rating[vi[j]] = 0
    return groups, totals


def compare_orders(history, val, pairs):
    n = history.shape[1]
    groups, sums = group_scores(
        arrays(history),
        arrays(val),
        sorted_lists(pairs, "rel", n),
        sorted_lists(pairs, "attr", n),
        n,
    )
    sums[:, 1:] /= sums[:, :1]
    return groups, sums


@njit
def top_lists(h, lists, rel, attr, keep, limit, popularity):
    """Три порядка с общими опорами. Равные баллы разрешаем по индексу."""
    hp, hi, hy = h
    ptr, dst = lists
    n = len(ptr) - 1
    seen = np.zeros(n, np.bool_)
    score = np.zeros((3, n), np.float64)
    touched = np.empty(n, np.int32)
    result = np.full((3, len(hp) - 1, limit), -1, np.int32)
    lengths = np.zeros((len(hp) - 1, 2), np.int32)
    pop = np.empty((len(hp) - 1, 10), np.int32)
    for u in range(len(hp) - 1):
        size = 0
        for j in range(hp[u], hp[u + 1]):
            seen[hi[j]] = True
        for j in range(hp[u], hp[u + 1]):
            if hy[j] != 1:
                continue
            a = hi[j]
            for k in range(ptr[a], ptr[a + 1]):
                b = dst[k]
                if seen[b]:
                    continue
                if score[0, b] == 0:
                    touched[size] = b
                    size += 1
                score[0, b] += rel[k]
                if keep[k]:
                    if score[1, b] == 0:
                        lengths[u, 1] += 1
                    score[1, b] += rel[k]
                    score[2, b] += attr[k]
        lengths[u, 0] = size
        for method in range(3):
            row = result[method, u]
            used = 0
            for j in range(size):
                b = touched[j]
                value = score[method, b]
                if value == 0:
                    continue
                idx = used
                while idx > 0:
                    prev = row[idx - 1]
                    if score[method, prev] > value or (
                        score[method, prev] == value and prev < b
                    ):
                        break
                    if idx < limit:
                        row[idx] = prev
                    idx -= 1
                if idx < limit:
                    row[idx] = b
                    used = min(used + 1, limit)
            for j in range(size):
                score[method, touched[j]] = 0
        rank = 0
        for item in popularity:
            if not seen[item]:
                pop[u, rank] = item
                rank += 1
                if rank == 10:
                    break
        assert rank == 10
        for j in range(hp[u], hp[u + 1]):
            seen[hi[j]] = False
    return result, lengths, pop


def recommend(known, pairs, threshold, limit):
    assert limit >= 10
    n = known.shape[1]
    items = np.arange(n, dtype="i4")
    # Индексы каталога уже отсортированы по лайкам истории.
    return top_lists(
        arrays(known),
        edges(pairs, n),
        pairs.rel.to_numpy(),
        pairs.attr.to_numpy(),
        pairs.rel.to_numpy() >= threshold,
        limit,
        items,
    )


def final_tens(result, pop):
    tens = result[:, :, :10].copy()
    for method, u in zip(*np.where(tens[:, :, -1] < 0)):
        row = tens[method, u]
        tail = [x for x in pop[u] if x not in row]
        row[row < 0] = tail[: (row < 0).sum()]
    return np.concatenate([pop[None], tens])

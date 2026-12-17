"""Поиск соседей без хранения квадратной матрицы каталога."""

from concurrent.futures import ThreadPoolExecutor
from heapq import heappush, heapreplace

import numpy as np
import torch
from numba import njit


def blocks(worker, n, *args):
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [
            pool.submit(worker, start, min(start + 512, n), *args)
            for start in range(0, n, 512)
        ]
        for task in tasks:
            task.result()


@njit(nogil=True)
def _sparse_neighbors(start, stop, x, trans, result):
    ptr, idx, data = x
    tptr, tidx, tdata = trans
    n, k = result.shape
    scores = np.zeros(n, dtype=np.float32)
    touched = np.empty(n, dtype=np.int32)
    for i in range(start, stop):
        size = 0
        for p in range(ptr[i], ptr[i + 1]):
            col = idx[p]
            for q in range(tptr[col], tptr[col + 1]):
                j = tidx[q]
                if scores[j] == 0:
                    touched[size] = j
                    size += 1
                scores[j] += data[p] * tdata[q]
        heap = [(np.float32(0), np.int64(0)) for _ in range(0)]
        for p in range(size):
            j = touched[p]
            if j != i:
                entry = (scores[j], -np.int64(j))
                if len(heap) < k:
                    heappush(heap, entry)
                elif entry > heap[0]:
                    heapreplace(heap, entry)
            scores[j] = 0
        for p, (_, neg) in enumerate(heap):
            result[i, p] = -neg


def arrays(matrix):
    return matrix.indptr, matrix.indices, matrix.data


def sparse_neighbors(x, k):
    """Точный top-k положительных косинусов по обратному индексу."""
    result = np.full((x.shape[0], k), -1, dtype="i4")
    blocks(_sparse_neighbors, len(result), arrays(x), arrays(x.T.tocsr()), result)
    return result


def graph_neighbors(z, warm, k):
    """В графовом поиске участвуют только статьи с рёбрами в истории."""
    result = np.full((len(z), k), -1, dtype="i4")
    ids = np.flatnonzero(warm)
    vectors = torch.from_numpy(z[ids])
    k = min(k, len(ids) - 1)
    if k <= 0:
        return result
    for start in range(0, len(ids), 256):
        s = slice(start, start + 256)
        scores = vectors[s] @ vectors.T
        scores.diagonal(offset=start).fill_(-torch.inf)
        result[ids[s], :k] = ids[scores.topk(k, sorted=False).indices.numpy()]
    return result


def union(neighbors):
    """Объединить источники по строкам и удалить пустые позиции (-1)."""
    matrix = np.hstack(neighbors)
    matrix.sort(axis=1)
    keep = matrix >= 0
    keep[:, 1:] &= matrix[:, 1:] != matrix[:, :-1]
    return np.repeat(np.arange(len(matrix), dtype="i4"), keep.sum(1)), matrix[keep]


@njit(nogil=True)
def _dots(start, stop, x, offsets, dst, width, out):
    ptr, idx, data = x
    buf = np.zeros(width, dtype=np.float32)
    for i in range(start, stop):
        for p in range(ptr[i], ptr[i + 1]):
            buf[idx[p]] = data[p]
        for j in range(offsets[i], offsets[i + 1]):
            item = dst[j]
            score = 0.0
            for q in range(ptr[item], ptr[item + 1]):
                score += buf[idx[q]] * data[q]
            out[j] = score
        for p in range(ptr[i], ptr[i + 1]):
            buf[idx[p]] = 0


def pair_cosines(x, a, b):
    """Косинусы нормированных строк только для пар из готовых списков."""
    assert np.all(a[1:] >= a[:-1])
    offsets = np.r_[0, np.bincount(a, minlength=x.shape[0]).cumsum()]
    out = np.empty(len(a), dtype="f")
    blocks(_dots, x.shape[0], arrays(x), offsets, b, x.shape[1], out)
    return out


def graph_cosines(z, a, b):
    out = np.empty(len(a), dtype="f")
    for start in range(0, len(a), 65536):
        s = slice(start, start + 65536)
        out[s] = np.einsum("ij,ij->i", z[a[s]], z[b[s]])
    return out

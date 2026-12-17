"""Сравнение размеров каталога на валидации. Все метки взяты из trainRatings."""

from pathlib import Path

import numpy as np
import pandas as pd
from models.data import catalog_split, metadata, prepare, split_train
from models.evaluation import check_tens, metrics
from models.graph import lightgcn
from models.pairs import candidates, dot_pairs, relevance, weak_labels
from models.ranking import attractiveness, final_tens, recommend
from threadpoolctl import threadpool_limits

SEED = 42
SMALL, LARGE = 12_000, 30_000
KEEP = 0.04


def fit_and_predict(size):
    ids, (history, train, val) = catalog_split(split_train(SEED), size)
    titles, bodies = metadata(ids)
    print(f"Каталог {size}, оценок {history.nnz + train.nnz + val.nnz:,}")
    z, _ = lightgcn(history, SEED)
    with threadpool_limits(limits=4, user_api="blas"):
        pairs = candidates(history, z, titles)
    labels, _ = weak_labels(pairs, bodies, 0.08, similarity=dot_pairs)
    del bodies, titles
    relevance(pairs, labels, SEED)
    filtered = pairs.loc[pairs.rel >= KEEP].copy()
    del pairs
    attractiveness(history, train, filtered, SEED)

    def predict(frame, suffix=""):
        # Для всех вариантов интересует только порядок по аттрактивности.
        rec, sizes, pop = recommend(history, frame, KEEP, 100)
        tens = final_tens(rec, pop)[-1:]
        check_tens(tens, history)
        if suffix:
            assert tens.max() < SMALL
        np.savez(
            f"data/scale_{size}{suffix}.npz",
            t=tens[0],
            r=rec[2],
            s=sizes[:, 1],
            ids=ids,
        )

    predict(filtered)
    if size == LARGE:
        # Разрешаем дополнительные опоры, но ограничиваем сами рекомендации.
        predict(filtered.loc[filtered.item < SMALL], "_head")


def paired_scores(tens, targets):
    """Индивидуальные значения метрик для оценки парной разности."""
    n = np.diff(targets.indptr)
    valid = n > 0
    hits = targets[np.arange(len(n))[:, None], tens].toarray()[valid]
    weights = 1 / np.log2(np.arange(2, 12))
    ideal = weights.cumsum()[np.minimum(n[valid], 10) - 1]
    scores = np.column_stack(((hits @ weights) / ideal, hits.sum(axis=1) / n[valid]))
    expected = metrics(tens[None], targets, ["check"]).to_numpy()[0]
    np.testing.assert_allclose(scores.mean(axis=0), expected)
    return scores, hits, valid


def compare(full_targets=False):
    raw = split_train(SEED)
    ids, (_, _, val) = catalog_split(raw, None if full_targets else LARGE)
    targets = val > 0
    total = int(((raw[3] == 1) & (raw[4] == 2)).sum())
    del raw
    for size in (SMALL, LARGE):
        subset = targets[:, :size]
        print(
            f"{size} статей: {subset.nnz}/{total} целей, "
            f"{subset.nnz / total:.2%}, {(np.diff(subset.indptr) > 0).sum()} пользователей"
        )

    rows = []
    baseline = None
    for key in [str(SMALL), f"{LARGE}_head", str(LARGE)]:
        with np.load(Path("data") / f"scale_{key}.npz") as pred:
            assert np.array_equal(pred["ids"], ids[: len(pred["ids"])])
            tens = pred["t"]
            scores, hits, valid = paired_scores(tens, targets)
            recall100 = metrics(pred["r"][None], targets, [key]).iloc[0, 1]
            new = tens[valid] >= SMALL
            rows.append(
                [
                    key,
                    *scores.mean(axis=0),
                    recall100,
                    hits.sum(),
                    (hits & new).sum(),
                    np.unique(tens[valid]).size,
                ]
            )
            if baseline is None:
                baseline = scores
                continue
            delta = scores - baseline
            mean = delta.mean(axis=0)
            margin = 1.96 * delta.std(axis=0, ddof=1) / np.sqrt(len(delta))
            for i, metric in enumerate(["NDCG@10", "Recall@10"]):
                print(
                    f"{key} Δ{metric} {mean[i]:+.6f}, "
                    f"95% ДИ [{mean[i] - margin[i]:+.6f}, {mean[i] + margin[i]:+.6f}]"
                )
    return pd.DataFrame(
        rows,
        columns=[
            "Каталог",
            "NDCG@10",
            "Recall@10",
            "Recall@100",
            "Попадания@10",
            "Из новых",
            "Разных статей@10",
        ],
    )


if __name__ == "__main__":
    prepare()
    for catalog_size in (SMALL, LARGE):
        fit_and_predict(catalog_size)
    print("Общие цели из первых 30 тысяч статей")
    print(compare().to_string(index=False))
    print("Все цели для сопоставления с полным каталогом в ноутбуке")
    print(compare(full_targets=True).to_string(index=False))

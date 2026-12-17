"""Полный каталог, холодные статьи и точность блочного поиска."""

import unittest

import numpy as np
from models.data import catalog_split
from models.neighbors import graph_neighbors, pair_cosines, sparse_neighbors, union
from models.pairs import full_candidates
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class FullCatalogTest(unittest.TestCase):
    def test_keep_items_without_history(self):
        raw = tuple(
            np.asarray(x)
            for x in (
                [30, 20, 10, 40],
                [0, 3, 5],
                [0, 1, 2, 0, 3],
                [1, 0, 1, 1, 1],
                [0, 0, 2, 0, 1],
            )
        )
        ids, (h, train, val) = catalog_split(raw)
        np.testing.assert_array_equal(ids, [30, 10, 20, 40])
        self.assertEqual(h[0, 2], -1)
        self.assertEqual(val[0, 1], 1)
        self.assertEqual(train[1, 3], 1)
        self.assertEqual(h.nnz + train.nnz + val.nnz, 5)

    def test_cold_item_gets_text_neighbors(self):
        history = csr_matrix([[1, 1, 0, 0, 0, 0, 0, 0, 0]])
        titles = [
            "лесная ягода",
            "домашняя кошка",
            "лесная дорога",
            "уютная кошка",
            "городской транспорт",
            "зимняя дорога",
            "лесной транспорт",
            "трудный вопрос",
            "зимняя ягода",
        ]
        z = np.eye(9, dtype="f")
        pairs = full_candidates(history, z, titles, graph_k=1, cf_k=1, title_k=2)
        cold = pairs[(pairs.anchor >= 2) | (pairs.item >= 2)]
        self.assertIn(0, cold[cold.anchor == 2].item.to_list())
        self.assertIn(2, cold[cold.anchor == 0].item.to_list())
        self.assertTrue((cold.chars > 0).all())
        self.assertTrue((cold[["graph", "cf", "conditional"]] == 0).all().all())
        self.assertFalse((pairs.anchor == pairs.item).any())
        self.assertTrue(np.isfinite(pairs.to_numpy()).all())

    def test_sparse_and_block_search_match_dense(self):
        rng = np.random.default_rng(42)
        values = rng.random((600, 32), dtype=np.float32)
        values[values < 0.6] = 0
        values[3] = 0
        z = normalize(values)
        x = csr_matrix(z)
        scores = z @ z.T
        warm = np.any(z != 0, axis=1)
        g = graph_neighbors(z, warm, 5)
        s = sparse_neighbors(x, 5)
        a, b = union((g, s))
        np.testing.assert_allclose(pair_cosines(x, a, b), scores[a, b], atol=1e-6)
        self.assertFalse(np.any(a == b))
        self.assertTrue((g[3] == -1).all() and (s[3] == -1).all())
        np.fill_diagonal(scores, -np.inf)
        scores[:, ~warm] = -np.inf
        for indices in [g, s]:
            found = np.take_along_axis(scores, indices, axis=1)
            np.testing.assert_allclose(
                np.sort(found[warm]), np.sort(scores[warm])[:, -5:], atol=1e-6
            )

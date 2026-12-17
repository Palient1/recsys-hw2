"""Проверки на искусственных оценках, без загрузки Дзена."""

import unittest

import numpy as np
import pandas as pd
from models.evaluation import check_tens, metrics
from models.ranking import compare_orders, final_tens, recommend
from scipy.sparse import csr_matrix


class ProtocolTest(unittest.TestCase):
    def test_missed_targets_and_empty_users(self):
        target = csr_matrix(
            [[True, True, False], [False, False, False], [False, False, True]]
        )
        recs = np.array([[[0, -1], [1, 0], [1, 0]]])
        ndcg, recall = metrics(recs, target, ["model"]).iloc[0]
        self.assertAlmostEqual(recall, 0.25)
        self.assertAlmostEqual(ndcg, 0.5 / (1 + 1 / np.log2(3)))

    def test_group_order(self):
        history = csr_matrix([[1, 0, 0, 0]])
        val = csr_matrix([[0, -1, 1, 0]])
        pairs = pd.DataFrame(
            {
                "anchor": [0, 0, 0],
                "item": [1, 2, 3],
                "rel": [0.7, 0.5, 0.9],
                "attr": [0.3, 0.8, 0.9],
            }
        )
        groups, summary = compare_orders(history, val, pairs)
        self.assertEqual(groups, 1)
        np.testing.assert_allclose(summary, [[1, 1 / np.log2(3), 1]] * 2)

    def test_filter_duplicates_and_seen_items(self):
        history = csr_matrix([[1, 1, -1] + [0] * 12, [0] * 15])
        pairs = pd.DataFrame(
            {
                "anchor": [0, 0, 0, 1, 1],
                "item": [1, 2, 4, 4, 5],
                "rel": [0.9, 0.8, 0.3, 0.4, 0.6],
                "attr": [0.9, 0.8, 0.2, 0.4, 0.7],
            }
        )
        top, sizes, pop = recommend(history, pairs, 0.35, 10)
        np.testing.assert_array_equal(sizes, [[2, 2], [0, 0]])
        np.testing.assert_array_equal(top[:, 0, :2], [[4, 5], [5, 4], [5, 4]])
        result = final_tens(top, pop)
        check_tens(result, history)
        np.testing.assert_array_equal(result[:, 1], np.tile(np.arange(10), (4, 1)))

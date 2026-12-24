import unittest

import matplotlib.pyplot as plt
import pandas as pd

import missingno as msno


class TestHeatmapAnnotations(unittest.TestCase):
    def test_perfect_and_near_perfect_correlations(self):
        for n, positive, negative in [(500, '1', '-1'), (501, '<1', '>-1'),
                                      (510, '<1', '>-1')]:
            values = [None] * n + [1] * (1000 - n)
            for column, expected in [(values, positive), (values[::-1], negative)]:
                with self.subTest(n=n, expected=expected):
                    df = pd.DataFrame({'a': [None] * 500 + [1] * 500, 'b': column})
                    fig, ax = plt.subplots()
                    try:
                        msno.heatmap(df, ax=ax)
                        self.assertEqual([t.get_text() for t in ax.texts], [expected])
                    finally:
                        plt.close(fig)

import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from evaluate import read_series, walk, summarize


def data(values):
    return [(date(2020, 1, 1) + timedelta(i), x) for i, x in enumerate(values)]


class WalkTests(unittest.TestCase):
    def test_next_row_and_baseline(self):
        result = list(walk(data([8, 9, 10, 11, 12, 13]), 4))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["origin"], "2020-01-04")
        self.assertEqual(result[0]["target"], "2020-01-05")
        self.assertEqual(summarize(result)["persistence"]["mae"], 1)
        self.assertEqual(summarize(result)["linear"]["rmse"], 0)

    def test_future_prices_do_not_change_forecast(self):
        a = list(walk(data([10, 8, 12, 9, 15, 22]), 4))
        b = list(walk(data([10, 8, 12, 9, 90, 92]), 4))
        self.assertEqual(a[0]["linear"], b[0]["linear"])
        self.assertNotEqual(a[0]["observed"], b[0]["observed"])

    def test_matches_batch_fit(self):
        values = [11, 9, 13, 10, 15, 22, 19, 16]
        for n, pred in enumerate(walk(data(values), 4), 4):
            delta = [values[i] - values[i-1] for i in range(1, n)]
            x, y = delta[:-1], delta[1:]
            k = len(x)
            slope = (k*sum(a*b for a, b in zip(x,y)) - sum(x)*sum(y)) / (
                k*sum(a*a for a in x) - sum(x)**2)
            expected = values[n-1] + sum(y)/k + slope*(delta[-1] - sum(x)/k)
            self.assertAlmostEqual(pred["linear"], expected)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            list(walk(data([1,2,3]), 3))

    def test_invalid_input(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"prices.csv"
            for row in ["2020-01-02,2","2020-01-01,4","2020-01-03,nan","2020-01-03,0"]:
                path.write_text("Date,Close\n2020-01-02,1\n" + row)
                with self.assertRaises(ValueError):
                    read_series(path,"Close")

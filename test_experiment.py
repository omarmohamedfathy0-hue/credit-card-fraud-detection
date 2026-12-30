import unittest

import numpy as np
import pandas as pd

from experiment import FEATURES, best_f1_threshold, run, split_time


def fixture():
    rng = np.random.default_rng(7)
    data = pd.DataFrame(rng.normal(size=(240, len(FEATURES))), columns=FEATURES)
    data['Time'] = np.arange(len(data)) // 5
    data['Class'] = (np.arange(len(data)) % 7 == 0).astype(int)
    return data


class ExperimentTests(unittest.TestCase):
    def test_windows_are_ordered_and_disjoint(self):
        rows = fixture()
        parts = split_time(pd.concat([rows.sample(frac=1, random_state=1), rows.head()]))
        self.assertEqual(sum(map(len, parts)), len(rows))
        for a, b in zip(parts, parts[1:]):
            self.assertLess(a.Time.max(), b.Time.min())

    def test_invalid_data(self):
        for invalid in (fixture().drop(columns='Amount'), fixture().assign(Class=0),
                        fixture().assign(V2=np.inf)):
            with self.assertRaises(ValueError):
                split_time(invalid)

    def test_validation_threshold(self):
        self.assertAlmostEqual(best_f1_threshold([0, 1, 0, 1], [.1, .8, .2, .9]), .8)

    def test_end_to_end(self):
        report = run(fixture())
        self.assertEqual(report['selected'], max(report['validation_ap'], key=report['validation_ap'].get))
        test = report['test']
        self.assertEqual(sum(test[k] for k in ('tp', 'tn', 'fp', 'fn')), report['windows']['test']['rows'])


if __name__ == '__main__':
    unittest.main()

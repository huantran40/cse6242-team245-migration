"""inputs: synthetic state panels. outputs: temporal, prediction, and export checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import model_random_forest as forest
from download_state_rents import cached
from prepare_model_data import build_panel


class ForestTests(unittest.TestCase):
    def test_validation_keeps_whole_years_in_time_order(self):
        """inputs: shuffled year rows. outputs: verified chronological indices."""
        frame = pd.DataFrame({'year': [2018, 2016, 2017, 2018]}, index=[10, 12, 14, 16])
        train, validation = forest.validation_indices(frame)[0]
        self.assertEqual(set(frame.iloc[train].year), {2016, 2017})
        self.assertEqual(set(frame.iloc[validation].year), {2018})
        with self.assertRaises(ValueError):
            forest.validation_indices(frame[frame.year.eq(2018)])

    def test_net_scores_require_two_reported_directions(self):
        """inputs: two paired routes and one unmatched route. outputs: checked net scores."""
        frame = pd.DataFrame(dict(year=[2021] * 3, origin=['CA', 'UT', 'TX'],
            destination=['UT', 'CA', 'CA'], count=[200, 80, 50], prediction=[150, 100, 60]))
        paired = forest.net_flows(frame)
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired.actual_net.iloc[0], 120)
        self.assertEqual(paired.predicted_net.iloc[0], 50)
        self.assertEqual(forest.evaluate(frame)['net_mae'], 70)

    def test_panel_preserves_suppression_and_rent_gap_units(self):
        """inputs: flows and state predictors. outputs: checked gaps and missing counts."""
        flows = pd.DataFrame(dict(year=[2020, 2020], origin=['CA', 'UT'],
                                 destination=['UT', 'CA'], count=[100, np.nan]))
        rents = pd.DataFrame(dict(year=[2020, 2020], state=['CA', 'UT'],
                                  median_gross_rent_usd=[1600, 1100]))
        populations = pd.DataFrame(dict(year=[2020, 2020], state=['CA', 'UT'], population=[39e6, 3e6]))
        pairs = pd.DataFrame(dict(origin=['CA', 'UT'], destination=['UT', 'CA'],
                                 distance_km=[800, 800], shared_border=[0, 0]))
        panel = build_panel(flows, rents, populations, pairs)
        np.testing.assert_allclose(panel.rent_gap_100, [5, -5])
        self.assertTrue(np.isnan(panel['count'].iloc[1]))
        self.assertTrue(panel.period.eq('post').all())
        with self.assertRaises(ValueError):
            build_panel(flows, rents.iloc[:1], populations, pairs)

    def test_cached_source_rejects_changed_contents(self):
        """inputs: altered cached file and source hash. outputs: rejected cache mismatch."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.csv'
            path.write_text('changed data')
            path.with_suffix('.csv.source.json').write_text(json.dumps(
                dict(url='https://example.com/source.csv', sha256='incorrect')))
            with self.assertRaises(ValueError):
                cached('https://example.com/source.csv', root)

    def test_period_fit_exports_and_reloads_selected_model(self):
        """inputs: synthetic routes and a small grid. outputs: checked models and exports."""
        rows = []
        states = ['CA', 'UT', 'TX', 'FL']
        for year in range(2016, 2020):
            for i, origin in enumerate(states):
                for j, destination in enumerate(states):
                    if origin != destination:
                        rows.append(dict(year=year, period='pre', origin=origin, destination=destination,
                            count=100 + i * 20 + j * 5 + year - 2016, rent_gap_100=float(i - j),
                            origin_population=1e6 * (i + 1), destination_population=1e6 * (j + 1),
                            distance_km=100 * abs(i - j), shared_border=int(abs(i - j) == 1)))
        frame = pd.DataFrame(rows)
        grid = dict(n_estimators=[5], max_depth=[2, None], min_samples_leaf=[1], max_features=[1.0])

        # check nested evaluation and final model persistence
        with tempfile.TemporaryDirectory() as directory, patch.object(forest, 'GRID', grid):
            folder = Path(directory) / 'pre'
            scores, yearly, importance, metadata = forest.fit_period(frame, folder, jobs=1, repeats=2)
            self.assertEqual(set(yearly.test_year), {2018, 2019})
            self.assertEqual(metadata['fit_rows'], len(frame))
            self.assertEqual(set(importance.feature), set(forest.FEATURES))
            self.assertGreaterEqual(scores['mae'], 0)
            model = joblib.load(folder / 'model.joblib')
            predictions = model.predict(frame[forest.FEATURES])
            self.assertTrue(np.isfinite(predictions).all())
            self.assertTrue((predictions >= 0).all())
            grid_scores = pd.read_csv(folder / 'grid_search_final.csv')
            self.assertEqual(len(grid_scores), 2)
            best = grid_scores.sort_values('rank_test_score').iloc[0]
            self.assertEqual(json.loads(best.parameters), metadata['parameters'])
            held_out = pd.read_csv(folder / 'held_out_predictions.csv')
            self.assertEqual(set(held_out.year), {2018, 2019})
            self.assertAlmostEqual(forest.evaluate(held_out)['mae'], scores['mae'])


if __name__ == '__main__':
    unittest.main()

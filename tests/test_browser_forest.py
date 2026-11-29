"""inputs: small fitted forests. outputs: browser export compatibility checks."""
import gzip
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from prepare_visualization import write_forest


class BrowserForestTests(unittest.TestCase):
    def check_export(self, model, rows):
        """inputs: fitted forest and test rows. outputs: checked browser-format predictions."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'forest.gz'
            metadata = write_forest(model, path)
            binary = gzip.decompress(path.read_bytes())
        magic, count, trees, features = struct.unpack_from('<4sIII', binary)
        self.assertEqual(magic, b'MRF1')
        self.assertEqual(trees, len(model.estimators_))
        self.assertEqual(features, 5)
        self.assertEqual(metadata['nodes'], count)
        roots = np.frombuffer(binary, dtype='<u4', count=trees, offset=16)
        word_offset = ((16 + trees * 4 + 7) // 8) * 8
        value_offset = ((word_offset + count * 4 + 7) // 8) * 8
        words = np.frombuffer(binary, dtype='<u4', count=count, offset=word_offset)
        values = np.frombuffer(binary, dtype='<f8', count=count, offset=value_offset)
        predictions = []

        # apply the browser tree traversal to float32 inputs
        for row in np.asarray(rows, dtype=np.float32):
            total = 0
            for root in roots:
                index = int(root)
                while int(words[index]) >> 29 != 7:
                    word = int(words[index])
                    feature = word >> 29
                    index = index + 1 if row[feature] <= values[index] else word & 0x1fffffff
                total += values[index]
            predictions.append(total / trees)
        np.testing.assert_allclose(predictions, model.predict(rows), rtol=0, atol=1e-10)

    def test_branching_forest_keeps_exact_predictions(self):
        """inputs: signed and large predictors. outputs: exact exported forest predictions."""
        rng = np.random.default_rng(245)
        rows = rng.normal(size=(120, 5))
        rows[:, 1:3] *= 1e7
        target = 100 + 50 * (rows[:, 0] > 0) + rng.integers(0, 20, len(rows))
        model = RandomForestRegressor(n_estimators=3, random_state=245).fit(rows, target)
        self.check_export(model, rows)

    def test_constant_forest_and_odd_alignment(self):
        """inputs: single-leaf trees and odd tree count. outputs: aligned leaf predictions."""
        rows = np.ones((10, 5))
        model = RandomForestRegressor(n_estimators=3, random_state=245).fit(rows, np.repeat(42, 10))
        self.check_export(model, rows)


if __name__ == '__main__':
    unittest.main()

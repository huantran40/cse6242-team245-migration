"""inputs: synthetic migration files. outputs: database and csv validation checks."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
spec = importlib.util.spec_from_file_location('pipeline', ROOT / 'src/process_irs.py')
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


class PipelineTests(unittest.TestCase):
    def test_county_export_and_preserved_slices(self):
        """inputs: synthetic records. outputs: checked migration behavior."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = pipeline.connect(root / 'migration.sqlite3')
            self.addCleanup(db.close)
            source = root / 'county.csv'
            source.write_bytes(('y1_statefips,y1_countyfips,y2_statefips,y2_countyfips,y2_countyname,n1,n2,agi\n'
                               '06,001,06,003,Doña County,20,40,100\n'
                               '06,001,06,001,Non-migrants,100,200,1000\n'
                               '06,001,58,000,Other flows,20,30,-1\n').encode('cp1252'))
            for year in (2018, 2019):
                pipeline.ingest(db, source, 'county', year, year + 1)
            output = root / 'county_to_county_2019-2019.csv'
            self.assertEqual(pipeline.export_flows(db, output, 'county', 2019, 2019), 1)
            original = output.read_bytes()
            pipeline.export_flows(db, output, 'county', 2019, 2019)
            self.assertEqual(output.read_bytes(), original)
            self.assertTrue((root / 'county_to_county_2019-2019_run-002.csv').exists())
            with output.open() as handle:
                self.assertEqual(list(csv.DictReader(handle)),
                                 [dict(year='2019', origin='06001', destination='06003', count='40')])
            with self.assertRaises(ValueError):
                pipeline.export_flows(db, root / 'missing.csv', 'county', 2018, 2020)

    def test_source_urls(self):
        """inputs: synthetic records. outputs: checked migration behavior."""
        self.assertTrue(pipeline.source_url('state', 2016).endswith('stateoutflow1617.csv'))
        self.assertTrue(pipeline.source_url('state', 2022).endswith('stateoutflow2223.csv'))
        self.assertTrue(pipeline.source_url('state', 2023).endswith('stateoutflow2324.csv'))
        with self.assertRaises(ValueError):
            pipeline.source_url('state', 2024)

    def test_multiple_periods(self):
        """inputs: synthetic records. outputs: checked migration behavior."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = pipeline.connect(root / 'migration.sqlite3')
            self.addCleanup(db.close)
            source = ROOT / 'data/examples/synthetic_stateoutflow.csv'
            for year in (2018, 2019):
                pipeline.ingest(db, source, 'state', year, year + 1)
            output = root / 'states.csv'
            self.assertEqual(pipeline.export_states(db, output), 6)
            with output.open() as handle:
                self.assertEqual({r['year'] for r in csv.DictReader(handle)}, {'2019', '2020'})

    def test_ingestion_export_and_rollback(self):
        """inputs: synthetic records. outputs: checked migration behavior."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = pipeline.connect(root / 'migration.sqlite3')
            self.addCleanup(db.close)
            source = ROOT / 'data/examples/synthetic_stateoutflow.csv'
            pipeline.ingest(db, source, 'state', 2022, 2023)
            pipeline.ingest(db, source, 'state', 2022, 2023)
            self.assertEqual(db.execute('SELECT count(*) FROM migration_records').fetchone()[0], 6)
            county = root / 'county.csv'
            county.write_text('y1_statefips,y1_countyfips,y2_statefips,y2_countyfips,y2_countyname,n1,n2,agi\n06,001,08,001,Adams County,20,40,100\n06,001,58,000,Other flows,20,30,-1\n')
            pipeline.ingest(db, county, 'county', 2022, 2023)
            output = root / 'state.csv'
            self.assertEqual(pipeline.export_states(db, output), 3)
            with output.open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ['year', 'origin', 'destination', 'count'])
                rows = list(reader)
            self.assertEqual(rows[0], dict(year='2023', origin='AL', destination='CA', count='35'))
            self.assertEqual(rows[1]['count'], '')
            self.assertEqual(db.execute('SELECT agi_thousands_usd FROM migration_records WHERE agi_thousands_usd < 0').fetchone()[0], -500)
            bad = root / 'bad.csv'
            bad.write_text(source.read_text().replace('20,35,1200', 'invalid,35,1200'))
            with self.assertRaises(ValueError):
                pipeline.ingest(db, bad, 'state', 2022, 2023)
            self.assertEqual(db.execute("SELECT count(*) FROM datasets").fetchone()[0], 2)
            self.assertEqual(pipeline.export_states(db, output), 3)
            with self.assertRaises(ValueError):
                pipeline.ingest(db, source, 'county', 2022, 2023)
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')


if __name__ == '__main__':
    unittest.main()

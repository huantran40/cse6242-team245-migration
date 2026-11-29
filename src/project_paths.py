"""inputs: repository location. outputs: shared data and model paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ('state_flows', 'county_flows', 'rent', 'population', 'geography', 'visualization')
RAW = {category: ROOT / 'data/raw' / category for category in CATEGORIES}
PROCESSED = {category: ROOT / 'data/processed' / category for category in CATEGORIES}
MODELS = ROOT / 'data/processed/models'
DATABASE = ROOT / 'data/database/migration.sqlite3'
LOGS = ROOT / 'data/logs'

FEATURES = ['rent_gap_100', 'origin_population', 'destination_population',
            'distance_km', 'shared_border']

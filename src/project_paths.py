"""Shared locations for source data, exported tables, and analysis results."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ('state_flows', 'county_flows', 'rent', 'geography')
RAW = {category: ROOT / 'data/raw' / category for category in CATEGORIES}
PROCESSED = {category: ROOT / 'data/processed' / category for category in CATEGORIES}
MODELS = ROOT / 'data/processed/models'
DATABASE = ROOT / 'data/database/migration.sqlite3'
REPORTS = ROOT / 'reports/iterations'

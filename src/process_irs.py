"""inputs: irs outflow files. outputs: sqlite records and migration csvs."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.request import Request, urlopen

from project_paths import ROOT, RAW, PROCESSED, DATABASE
STATE_FIPS = set('01 02 04 05 06 08 09 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56'.split())
STATE_ABBR = dict(zip(sorted(STATE_FIPS), 'AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()))
FIELDS = ['year', 'origin', 'destination', 'count']
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    geography TEXT NOT NULL CHECK(geography IN ('state', 'county')),
    origin_year INTEGER NOT NULL,
    destination_year INTEGER NOT NULL CHECK(destination_year = origin_year + 1),
    source_file TEXT NOT NULL,
    source_url TEXT,
    sha256 TEXT NOT NULL,
    ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(geography, origin_year, destination_year)
)""",
    """CREATE TABLE IF NOT EXISTS migration_records (
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    source_line INTEGER NOT NULL,
    origin_state_fips TEXT NOT NULL,
    destination_state_fips TEXT NOT NULL,
    origin_county_fips TEXT,
    destination_county_fips TEXT,
    counterpart_name TEXT,
    returns INTEGER CHECK(returns >= 0),
    individuals INTEGER CHECK(individuals >= 0),
    agi_thousands_usd INTEGER,
    returns_suppressed INTEGER NOT NULL CHECK(returns_suppressed IN (0,1)),
    individuals_suppressed INTEGER NOT NULL CHECK(individuals_suppressed IN (0,1)),
    agi_suppressed INTEGER NOT NULL CHECK(agi_suppressed IN (0,1)),
    PRIMARY KEY(dataset_id, source_line),
    CHECK((returns IS NULL) = returns_suppressed),
    CHECK((individuals IS NULL) = individuals_suppressed),
    CHECK((agi_thousands_usd IS NULL) = agi_suppressed)
)""",
    """CREATE INDEX IF NOT EXISTS migration_origin ON migration_records(dataset_id, origin_state_fips, origin_county_fips)""",
    """CREATE INDEX IF NOT EXISTS migration_destination ON migration_records(dataset_id, destination_state_fips, destination_county_fips)""",
)


def connect(path):
    """inputs: database path. outputs: open connection with migration tables."""
    # create the database tables
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute('PRAGMA foreign_keys = ON')
    for statement in SCHEMA:
        db.execute(statement)
    return db


def number(value, count=False):
    """inputs: source value and count flag. outputs: number and suppression flag."""
    value = value.strip().replace(',', '')
    if value == '-1':
        return None, 1
    result = int(value)
    if count and result < 0:
        raise ValueError(f'Invalid negative count: {value}')
    return result, 0


def code(value, width):
    """inputs: source code and width. outputs: zero-padded fips code."""
    value = value.strip()
    if not re.fullmatch(r'[0-9]{1,' + str(width) + '}', value):
        raise ValueError(f'Invalid FIPS code: {value!r}')
    return value.zfill(width)


def source_url(geography, year):
    """inputs: geography and origin filing year. outputs: irs download url."""
    if geography not in ('state', 'county'):
        raise ValueError('Unsupported geography')
    if not 2016 <= year <= 2023:
        raise ValueError('Downloads support periods 2016-2017 through 2023-2024.')
    suffix = f'{year % 100:02d}{(year + 1) % 100:02d}'
    return f'https://www.irs.gov/pub/irs-soi/{geography}outflow{suffix}.csv'


def csv_encoding(path):
    # detect the source encoding
    """inputs: csv path. outputs: detected text encoding."""
    try:
        with path.open(encoding='utf-8-sig') as handle:
            while handle.read(1024 * 1024):
                pass
        return 'utf-8-sig'
    except UnicodeDecodeError:
        return 'cp1252'


def download(url, directory, refresh=False):
    """inputs: url, cache folder, refresh flag. outputs: cached csv path."""
    # reuse or download a source file
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / url.rsplit('/', 1)[1]
    if target.exists() and not refresh:
        print(f'Using cached source: {target}')
        return target
    temp = None
    try:
        with urlopen(Request(url, headers={'User-Agent': 'migration-data/1.0'}), timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
                temp = Path(handle.name)
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        with temp.open(newline='', encoding=csv_encoding(temp)) as handle:
            headers = {h.strip().lower() for h in next(csv.reader(handle), [])}
        if not {'y1_statefips', 'y2_statefips', 'n1', 'n2', 'agi'} <= headers:
            raise ValueError(f'Download is not a supported IRS CSV: {url}')
        os.replace(temp, target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f'Downloaded: {target}')
    return target


def ingest(db, path, geography, origin_year, destination_year, url=None):
    """inputs: database, csv, geography, filing years. outputs: imported row count."""
    if destination_year != origin_year + 1:
        raise ValueError('Migration years must be consecutive.')
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    # replace one geography and filing period
    with db:
        db.execute('DELETE FROM datasets WHERE geography=? AND origin_year=? AND destination_year=?',
                   (geography, origin_year, destination_year))
        dataset_id = db.execute('INSERT INTO datasets(geography,origin_year,destination_year,source_file,source_url,sha256) VALUES(?,?,?,?,?,?)',
                                (geography, origin_year, destination_year, path.name, url, digest)).lastrowid
        seen, count = set(), 0
        with path.open(newline='', encoding=csv_encoding(path)) as handle:
            reader = csv.DictReader(handle)
            headers = [h.strip().lower() for h in reader.fieldnames or []]
            reader.fieldnames = headers
            name_column = 'y2_countyname' if geography == 'county' else 'y2_state_name'
            required = {'y1_statefips', 'y2_statefips', 'n1', 'n2', 'agi', name_column}
            if geography == 'county':
                required |= {'y1_countyfips', 'y2_countyfips'}
            if len(set(headers)) != len(headers) or not required <= set(headers):
                raise ValueError(f'Invalid {geography} outflow schema. Required columns: {sorted(required)}')
            if geography == 'state' and any('county' in h for h in headers):
                raise ValueError('County data cannot be loaded as state data.')
            for line, raw in enumerate(reader, 2):
                try:
                    if None in raw or any(v is None for v in raw.values()):
                        raise ValueError('Malformed CSV row')
                    origin, dest = code(raw['y1_statefips'], 2), code(raw['y2_statefips'], 2)
                    oc = code(raw['y1_countyfips'], 3) if geography == 'county' else None
                    dc = code(raw['y2_countyfips'], 3) if geography == 'county' else None
                    if geography == 'state' and origin in STATE_FIPS and dest in STATE_FIPS and origin != dest:
                        if (origin, dest) in seen:
                            raise ValueError('Duplicate interstate flow')
                        seen.add((origin, dest))
                    n1, s1 = number(raw['n1'], True)
                    n2, s2 = number(raw['n2'], True)
                    agi, sa = number(raw['agi'])
                    db.execute('INSERT INTO migration_records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                               (dataset_id, line, origin, dest, oc, dc, raw[name_column], n1, n2, agi, s1, s2, sa))
                    count += 1
                except (ValueError, sqlite3.Error) as exc:
                    raise ValueError(f'{path.name}, line {line}: {exc}') from exc
        if not count or (geography == 'state' and not seen):
            raise ValueError('No usable migration records found')
    print(f'Ingested {count:,} {geography} records for {origin_year}-{destination_year}')
    return count


def export_flows(db, output=None, geography='state', start_year=None, end_year=None,
                 count_metric='individuals', year_basis='destination', overwrite=False):
    """inputs: database and export filters. outputs: csv and exported row count."""
    if geography not in ('state', 'county'):
        raise ValueError('Invalid geography')
    if count_metric not in ('individuals', 'returns') or year_basis not in ('origin', 'destination'):
        raise ValueError('Invalid export metric or year basis')
    available = {r[0] for r in db.execute(
        f'SELECT {year_basis}_year FROM datasets WHERE geography=?', (geography,))}
    if not available:
        raise ValueError(f'No {geography} data available')
    first = min(available) if start_year is None else start_year
    last = max(available) if end_year is None else end_year
    if first > last:
        raise ValueError('Start year must not exceed end year')
    missing = set(range(first, last + 1)) - available
    if missing:
        raise ValueError(f'Missing {geography} years: {sorted(missing)}. Ingest them first')
    # name the export by geography and years
    suffix = '' if count_metric == 'individuals' else '_returns'
    suffix += '' if year_basis == 'destination' else '_origin_year'
    filename = f'{geography}_to_{geography}_{first:04d}-{last:04d}{suffix}.csv'
    output = output or PROCESSED[geography + '_flows'] / filename
    if output.exists() and not overwrite:
        stem = output.stem
        version = 2
        while output.exists():
            output = output.with_name(f'{stem}_run-{version:03d}.csv')
            version += 1
    # read the requested database slice
    rows = db.execute(f"""SELECT d.{year_basis}_year,r.origin_state_fips,
        r.destination_state_fips,r.origin_county_fips,r.destination_county_fips,
        r.{count_metric} FROM migration_records r JOIN datasets d ON d.id=r.dataset_id
        WHERE d.geography=? AND d.{year_basis}_year BETWEEN ? AND ?
        ORDER BY d.{year_basis}_year,r.origin_state_fips,r.origin_county_fips,
                 r.destination_state_fips,r.destination_county_fips""", (geography, first, last))
    output.parent.mkdir(parents=True, exist_ok=True)
    temp, count = None, 0
    try:
        with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8', dir=output.parent, delete=False) as handle:
            temp = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(FIELDS)
            # exclude totals, foreign moves, and nonmigrants
            for year, origin, dest, oc, dc, value in rows:
                if origin not in STATE_FIPS or dest not in STATE_FIPS:
                    continue
                if geography == 'state':
                    if origin == dest:
                        continue
                    origin_id, dest_id = STATE_ABBR[origin], STATE_ABBR[dest]
                else:
                    if oc in (None, '000') or dc in (None, '000'):
                        continue
                    origin_id, dest_id = origin + oc, dest + dc
                    if origin_id == dest_id:
                        continue
                writer.writerow([year, origin_id, dest_id, value])
                count += 1
        if not count:
            raise ValueError(f'No {geography}-to-{geography} flows available to export')
        os.replace(temp, output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f'Exported {count:,} {geography} flows: {output}')
    return count


def export_states(db, output, count_metric='individuals', year_basis='destination'):
    """inputs: database, output path, count and year choices. outputs: csv row count."""
    return export_flows(db, output, count_metric=count_metric, year_basis=year_basis, overwrite=True)


def main():
    """inputs: command-line options. outputs: imported records and flow exports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origin-year', type=int, default=2023)
    parser.add_argument('--destination-year', type=int, default=2024)
    parser.add_argument('--start-year', type=int, help='First destination year to ingest and export')
    parser.add_argument('--end-year', type=int, help='Last destination year to ingest and export')
    parser.add_argument('--geography', choices=['state', 'county', 'both'], default='state')
    parser.add_argument('--include-counties', action='store_true', help='Alias for --geography both')
    parser.add_argument('--state-input', type=Path)
    parser.add_argument('--county-input', type=Path)
    parser.add_argument('--database', type=Path, default=DATABASE)
    parser.add_argument('--output', type=Path, help='Explicit CSV path, only with a single geography')
    parser.add_argument('--overwrite', action='store_true', help='Replace matching outputs instead of preserving runs')
    parser.add_argument('--count-metric', choices=['individuals', 'returns'], default='individuals')
    parser.add_argument('--year-basis', choices=['destination', 'origin'], default='destination')
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    try:
        if args.destination_year != args.origin_year + 1:
            raise ValueError('Migration years must be consecutive')
        if (args.start_year is None) != (args.end_year is None):
            raise ValueError('Supply both --start-year and --end-year')
        if args.start_year is not None:
            if not 2017 <= args.start_year <= args.end_year <= 2024:
                raise ValueError('Destination-year range must be within 2017-2024')
            if args.state_input or args.county_input:
                raise ValueError('Local inputs cannot be combined with year ranges')
        geography = 'both' if args.include_counties else args.geography
        if args.county_input and geography == 'state':
            geography = 'both'
        geographies = ['state', 'county'] if geography == 'both' else [geography]
        if args.output and len(geographies) > 1:
            raise ValueError('--output requires a single geography')
        if args.output:
            if any(p and p.resolve() == args.output.resolve() for p in [args.database, args.state_input, args.county_input]):
                raise ValueError('Output must differ from database and input files')
            if args.output.resolve().is_relative_to((ROOT / 'data/raw').resolve()):
                raise ValueError('Output cannot be written inside raw data')
        if args.export_only and not args.database.exists():
            raise ValueError('Database does not exist')
        # ingest and export the selected periods
        db = connect(args.database)
        try:
            if not args.export_only:
                years = range(args.start_year, args.end_year + 1) if args.start_year is not None else [args.destination_year]
                for destination_year in years:
                    origin_year = destination_year - 1
                    for geo in geographies:
                        local = args.state_input if geo == 'state' else args.county_input
                        url = None if local else source_url(geo, origin_year)
                        path = local or download(url, RAW[geo + '_flows'], args.refresh)
                        if path.resolve() == args.database.resolve():
                            raise ValueError('Input and database paths must differ')
                        ingest(db, path, geo, origin_year, destination_year, url)
            for geo in geographies:
                start = args.start_year
                end = args.end_year
                if args.year_basis == 'origin' and start is not None:
                    start, end = start - 1, end - 1
                export_flows(db, args.output, geo, start, end, args.count_metric,
                             args.year_basis, args.overwrite)
        finally:
            db.close()
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()

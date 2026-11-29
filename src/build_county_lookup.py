"""inputs: county references and overrides. outputs: county labels and lookup table."""
import csv
import hashlib
import json
import re
from pathlib import Path
import sqlite3
from urllib.request import urlopen
from process_irs import STATE_ABBR
from project_paths import ROOT, RAW, PROCESSED, DATABASE

URL = 'https://countyatlas.org/data/counties.csv'
FIELDS = ['county_fips','county_name','state_fips','state','representative_city',
          'rep_city_selection_method']


POPULATION_URL = 'https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/cities/totals/sub-est2023.csv'


def load_populations():
    """inputs: census population file. outputs: place population index."""
    path = RAW['geography'] / 'sub-est2023.csv'
    if not path.exists():
        with urlopen(POPULATION_URL, timeout=60) as response:
            data = response.read()
        if not data.startswith(b'SUMLEV,'):
            raise ValueError('Unexpected Census population response')
        path.write_bytes(data)
    index = {}
    with path.open(encoding='cp1252', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['SUMLEV'] not in ('162', '061'):
                continue
            name = re.sub(r' (city|town|village|borough|municipality)$', '', row['NAME']).casefold()
            key = (row['STATE'], row['SUMLEV'], name)
            index.setdefault(key, []).append((row['COUNTY'], int(row['POPESTIMATE2023'])))
    return index


def seat_population(record, seat, populations):
    # match vermont seats to towns
    """inputs: county record, seat, population index. outputs: seat population."""
    level = '061' if record['state_fips'] == '50' else '162'
    matches = populations.get((record['state_fips'], level, seat.casefold()), [])
    if level == '061':
        matches = [m for m in matches if m[0] == record['geoid'][2:]]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely match county seat population: {record['geoid']} {seat}")
    return matches[0][1]


def choose_label(record, populations=None):
    """inputs: county record and populations. outputs: representative city and selection method."""
    seats = sorted({s.strip() for s in record['county_seat'].split(';') if s.strip()}, key=str.casefold)
    if seats:
        if len(seats) == 1:
            return seats[0], 'Selected the county seat'
        ranked = sorted(seats, key=lambda seat: (-seat_population(record, seat, populations), seat.casefold()))
        tied = seat_population(record, ranked[0], populations) == seat_population(record, ranked[1], populations)
        note = 'Selected the most populous county seat using 2023 Census population estimates'
        if tied:
            note += '. Equal populations resolved alphabetically'
        return ranked[0], note
    name = record['name'].strip()
    suffixes = {'city': ' city', 'city (independent)': ' city',
                'City and Borough': ' City and Borough', 'Municipality': ' Municipality'}
    if record['noun'] in suffixes:
        return name.removesuffix(suffixes[record['noun']]), 'Inferred representative city from county name'
    return name, 'Used county name because no representative city was available'


def build():
    """inputs: county sources, overrides, migration database. outputs: lookup csv and database table."""
    source = RAW['geography'] / 'countyatlas_counties.csv'
    if not source.exists():
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(data)
    with source.open(encoding='utf-8-sig', newline='') as handle:
        records = list(csv.DictReader(handle))
    if not records or not {'geoid','name','county_seat'} <= records[0].keys():
        raise ValueError('Unsupported county reference schema')
    populations = load_populations()
    rows = {}
    for record in records:
        fips = record['geoid'].zfill(5)
        if fips[:2] not in STATE_ABBR:
            continue
        if len(fips) != 5 or not fips.isdigit() or fips in rows:
            raise ValueError(f'Invalid/duplicate FIPS: {fips}')
        city, method = choose_label(record, populations)
        rows[fips] = dict(zip(FIELDS, [fips,record['name'],fips[:2],STATE_ABBR[fips[:2]],
                                      city,method]))
    db = sqlite3.connect(DATABASE)
    try:
        # retain historical county identifiers
        for os, oc, ds, dc, name in db.execute('''SELECT origin_state_fips,origin_county_fips,
            destination_state_fips,destination_county_fips,counterpart_name FROM migration_records
            JOIN datasets ON datasets.id=dataset_id WHERE geography='county' ORDER BY destination_year DESC'''):
            for state, county in [(os,oc),(ds,dc)]:
                if state not in STATE_ABBR or county in (None,'000'):
                    continue
                fips = state + county
                if fips not in rows:
                    rows[fips] = dict(zip(FIELDS,[fips,'',state,STATE_ABBR[state],'',
                        'Used historical county name because no representative city was available']))
            fips = ds + (dc or '')
            if fips in rows and not rows[fips]['county_name'] and name and 'flow' not in name.lower() and 'total' not in name.lower():
                rows[fips]['county_name'] = name.replace(' Non-migrants','').strip()
        overrides = ROOT / 'config/county_city_overrides.csv'
        with overrides.open(newline='',encoding='utf-8') as handle:
            for override in csv.DictReader(handle):
                fips = override['county_fips']
                if fips not in rows or not override['source'] or not override['reason']:
                    raise ValueError(f'Invalid override {fips}')
                rows[fips].update(representative_city=override['representative_city'],
                    rep_city_selection_method='Used a documented representative-city override')
        for row in rows.values():
            county = row['county_name'] or ('County FIPS ' + row['county_fips'])
            if not row['representative_city'].strip():
                row['representative_city'] = county
        ordered = [rows[key] for key in sorted(rows)]
        output = PROCESSED['geography'] / 'county_lookup.csv'
        with output.open('w',newline='',encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(ordered)
        with db:
            db.execute('DROP TABLE IF EXISTS county_lookup')
            db.execute('CREATE TABLE county_lookup (' + ','.join(f'{f} TEXT' + (' PRIMARY KEY' if f=='county_fips' else '') for f in FIELDS) + ')')
            db.execute('DELETE FROM county_lookup')
            db.executemany('INSERT INTO county_lookup VALUES ('+','.join('?' for _ in FIELDS)+')',
                           [[r[f] for f in FIELDS] for r in ordered])
        audit = {'source_url':URL,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                 'population_source_url':POPULATION_URL,
                 'population_sha256':hashlib.sha256((RAW['geography'] / 'sub-est2023.csv').read_bytes()).hexdigest(),
                 'counties':len(rows),'reviewed':sum(r['rep_city_selection_method']=='Used a documented representative-city override' for r in ordered),
                 'blank_labels':[r['county_fips'] for r in ordered if not r['representative_city']],
                 'county_name_fallbacks':[r['county_fips'] for r in ordered if 'no representative city' in r['rep_city_selection_method']],
                 'historical':[r['county_fips'] for r in ordered if r['rep_city_selection_method']=='Used historical county name because no representative city was available']}
        (PROCESSED['geography'] / 'county_lookup_audit.json').write_text(json.dumps(audit,indent=2))
        print(f"Saved county labels for {len(rows):,} counties and county equivalents: {output}")
    finally:
        db.close()


if __name__ == '__main__':
    build()

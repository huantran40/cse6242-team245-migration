"""inputs: census rent sources. outputs: annual state rent csv and cached sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen
import zipfile

import pandas as pd

from process_irs import STATE_ABBR
from project_paths import RAW, PROCESSED

CENSUS = 'https://www2.census.gov/programs-surveys/'
STATE_NAMES = dict(zip(STATE_ABBR.values(), 'Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|District of Columbia|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming'.split('|')))


def cached(url, directory):
    """inputs: source url and cache folder. outputs: file path and source metadata."""
    path = directory / url.rsplit('/', 1)[1]

    # download missing source files
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if not data or data.lstrip().startswith(b'<'):
            raise ValueError(f'Invalid source: {url}')
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
            handle.write(data)
            temporary = Path(handle.name)
        temporary.replace(path)

    # check cached files against their recorded hashes
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar = path.with_suffix(path.suffix + '.source.json')
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text())
        if metadata['url'] != url or metadata['sha256'] != digest:
            raise ValueError(f'Source metadata mismatch: {path}')
    else:
        sidecar.write_text(json.dumps(dict(url=url, sha256=digest), indent=2) + '\n')
    return path


def extract_state(year, fips, abbr, sequence, position):
    """inputs: year, state codes, rent layout. outputs: one state rent record."""
    base = CENSUS + f'acs/summary_file/{year}/data/1_year_seq_by_state/'
    base += STATE_NAMES[abbr].replace(' ', '') + '/'
    folder = RAW['rent'] / f'acs_{year}'

    # find the state record in the geography file
    geo_path = cached(base + f'g{year}1{abbr.lower()}.csv', folder)
    geo = list(csv.reader(io.StringIO(geo_path.read_text(encoding='cp1252'))))
    matches = [row for row in geo if row[2] == '040' and row[3] == '00']
    if len(matches) != 1 or matches[0][48] != '04000US' + fips:
        raise ValueError(f'Invalid state geography: {abbr}')
    record = int(matches[0][4])
    archive = cached(base + f'{year}1{abbr.lower()}{sequence}000.zip', folder)

    # read the rent estimate and margin of error
    measures = {}
    with zipfile.ZipFile(archive) as source:
        for prefix in ('e', 'm'):
            member = f'{prefix}{year}1{abbr.lower()}{sequence}000.txt'
            rows = csv.reader(io.StringIO(source.read(member).decode('cp1252')))
            selected = [row for row in rows if int(row[5]) == record]
            if len(selected) != 1:
                raise ValueError(f'Invalid rent coverage: {year} {abbr}')
            measures[prefix] = int(selected[0][position - 1])
    return dict(year=year, state=abbr, median_gross_rent_usd=measures['e'],
                margin_of_error_90_usd=measures['m'])


def sequence_rents(year):
    """inputs: rent year. outputs: state rents from census sequence files."""
    url = CENSUS + f'acs/summary_file/{year}/documentation/user_tools/ACS_1yr_Seq_Table_Number_Lookup.txt'
    path = cached(url, RAW['rent'] / f'acs_{year}')
    with path.open(encoding='cp1252', newline='') as handle:
        layout = [row for row in csv.DictReader(handle)
                  if row['Table ID'] == 'B25064' and row['Start Position']]
    if len(layout) != 1:
        raise ValueError(f'Invalid rent layout: {year}')
    sequence = layout[0]['Sequence Number'].zfill(4)
    position = int(layout[0]['Start Position'])

    # extract all states using the same table layout
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(extract_state, year, fips, abbr, sequence, position)
                   for fips, abbr in STATE_ABBR.items()]
        return pd.DataFrame([future.result() for future in futures])


def table_rents(year):
    """inputs: rent year. outputs: state rents from a census table file."""
    directory = 'prototype' if year in (2018, 2019) else 'table-based-SF/data'
    url = CENSUS + f'acs/summary_file/{year}/{directory}/1YRData/acsdt1y{year}-b25064.dat'
    path = cached(url, RAW['rent'] / f'acs_{year}')
    frame = pd.read_csv(path, sep='|', dtype=str)
    frame.columns = frame.columns.str.lstrip('#')
    selected = frame.loc[frame.GEO_ID.str.fullmatch('0400000US[0-9]{2}')].copy()
    selected['state'] = selected.GEO_ID.str[-2:].map(STATE_ABBR)

    # support both census column layouts
    estimate = 'B25064_001E' if 'B25064_001E' in frame else 'B25064_E001'
    margin = 'B25064_001M' if 'B25064_001M' in frame else 'B25064_M001'
    selected['median_gross_rent_usd'] = pd.to_numeric(selected[estimate], errors='raise')
    selected['margin_of_error_90_usd'] = pd.to_numeric(selected[margin], errors='raise')
    return selected.loc[selected.state.notna(), ['state', 'median_gross_rent_usd',
                                                'margin_of_error_90_usd']].assign(year=year)


def experimental_rents():
    """inputs: census 2020 experimental workbook. outputs: state rent records."""
    url = CENSUS + 'acs/experimental/2020/data/XK202511.xlsx'
    path = cached(url, RAW['rent'] / 'acs_2020')
    table = pd.read_excel(path, header=None)
    if table.iloc[8, 0] != 'Median gross rent':
        raise ValueError('Invalid 2020 rent workbook')
    names = {name: state for state, name in STATE_NAMES.items()}
    rows = []

    # read the state columns from the experimental table
    for column, name in enumerate(table.iloc[6]):
        if name in names:
            rows.append(dict(year=2020, state=names[name],
                median_gross_rent_usd=float(str(table.iloc[8, column]).replace(',', '')),
                margin_of_error_90_usd=float(str(table.iloc[8, column + 1]).replace(',', '').replace('+/-', ''))))
    return pd.DataFrame(rows)


def prepare_rents(start=2016, end=2023):
    """inputs: first and last years. outputs: validated annual rents and rent csv."""
    frames = []
    for year in range(start, end + 1):
        # reuse sequence files where they are already available
        existing = RAW['rent'] / f'acs_{year}'
        if year == 2020:
            frame = experimental_rents()
        elif year < 2018 or (existing / f'g{year}1al.csv').exists():
            frame = sequence_rents(year)
        else:
            frame = table_rents(year)
        if (len(frame) != 51 or set(frame.state) != set(STATE_ABBR.values())
                or frame.median_gross_rent_usd.isna().any()
                or frame.median_gross_rent_usd.le(0).any()
                or frame.margin_of_error_90_usd.isna().any()
                or frame.margin_of_error_90_usd.lt(0).any()):
            raise ValueError(f'Invalid state rents: {year}')
        frames.append(frame)
        print(f'State rents prepared: {year}', flush=True)
    rents = pd.concat(frames, ignore_index=True).sort_values(['year', 'state'])
    output = PROCESSED['rent'] / f'state_rents_{start}-{end}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    rents.to_csv(output, index=False)
    return rents


def main():
    """inputs: command-line year range. outputs: annual state rent csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-year', type=int, default=2016)
    parser.add_argument('--end-year', type=int, default=2023)
    args = parser.parse_args()
    if not 2016 <= args.start_year <= args.end_year <= 2023:
        parser.error('Supported rent years: 2016-2023')
    prepare_rents(args.start_year, args.end_year)


if __name__ == '__main__':
    main()

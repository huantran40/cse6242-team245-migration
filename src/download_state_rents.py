"""Extract official ACS 2019 one-year median gross rent and its margin of error by state."""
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

from process_irs import STATE_ABBR
from project_paths import RAW, PROCESSED

BASE = 'https://www2.census.gov/programs-surveys/acs/summary_file/2019/'
LOOKUP_URL = BASE + 'documentation/user_tools/ACS_1yr_Seq_Table_Number_Lookup.txt'
STATE_NAMES = dict(zip(STATE_ABBR.values(), 'Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|District of Columbia|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming'.split('|')))
CACHE = RAW['rent'] / 'acs_2019'
OUTPUT = PROCESSED['rent']


def cached(url):
    path = CACHE / url.rsplit('/', 1)[1]
    if not path.exists():
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if data.lstrip().startswith(b'<'):
            raise ValueError(f'Unexpected HTML from {url}')
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as handle:
            handle.write(data)
            tmp = Path(handle.name)
        tmp.replace(path)
    return path


def extract_state(fips, abbr, sequence, position):
    directory = STATE_NAMES[abbr].replace(' ', '')
    base = BASE + f'data/1_year_seq_by_state/{directory}/'
    geography_url = base + f'g20191{abbr.lower()}.csv'
    geography_path = cached(geography_url)
    geo = list(csv.reader(io.StringIO(geography_path.read_text(encoding='cp1252'))))
    matches = [r for r in geo if r[2] == '040' and r[3] == '00']
    if len(matches) != 1 or matches[0][48] != '04000US' + fips:
        raise ValueError(f'Invalid state geography: {abbr} {matches[:1]}')
    logrecno = int(matches[0][4])
    zip_url = base + f'20191{abbr.lower()}{sequence}000.zip'
    archive = cached(zip_url)
    measures = {}
    with zipfile.ZipFile(archive) as z:
        for prefix in ('e', 'm'):
            member = f'{prefix}20191{abbr.lower()}{sequence}000.txt'
            data = list(csv.reader(io.StringIO(z.read(member).decode('cp1252'))))
            selected = [r for r in data if int(r[5]) == logrecno]
            if len(selected) != 1:
                raise ValueError(f'No unique rent record: {abbr}')
            measures[prefix] = int(selected[0][position - 1])
    if measures['e'] <= 0 or measures['m'] < 0:
        raise ValueError(f'Missing/sentinel rent: {abbr}')
    row = dict(year=2019, state=abbr, state_fips=fips, state_name=STATE_NAMES[abbr],
               median_gross_rent_usd=measures['e'], margin_of_error_90_usd=measures['m'])
    provenance = [dict(url=url, filename=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                  for url, p in [(geography_url, geography_path), (zip_url, archive)]]
    return row, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--states', nargs='*', help='Optional subset for inspecting extraction')
    args = parser.parse_args()
    path = cached(LOOKUP_URL)
    with path.open(encoding='cp1252', newline='') as handle:
        match = [r for r in csv.DictReader(handle) if r['Table ID'] == 'B25064' and r['Start Position']]
    if len(match) != 1:
        raise ValueError('No unique B25064 layout')
    seq, position = match[0]['Sequence Number'], int(match[0]['Start Position'])
    states = [(f,a) for f,a in STATE_ABBR.items() if not args.states or a in args.states]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda fa: extract_state(*fa, seq, position), states))
    for row, _ in results:
        print(f"{row['state']}: ${row['median_gross_rent_usd']} per month; 90% margin of error: ${row['margin_of_error_90_usd']}")
    if args.states:
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'state_rents_2019.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0][0]))
        writer.writeheader()
        writer.writerows(r for r, _ in results)
    manifest = dict(dataset='ACS 2019 1-year', table='B25064', variable='B25064_001E',
                    units='monthly 2019 US dollars', sequence=seq, start_position=position,
                    layout_url=LOOKUP_URL, layout_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    sources=[source for _, sources in results for source in sources])
    (OUTPUT / 'rent_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

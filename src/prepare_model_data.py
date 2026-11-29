"""inputs: irs and census sources. outputs: state features and a migration model panel."""
import argparse
import io
import zipfile

import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import shape

from download_state_rents import CENSUS, cached, prepare_rents
from process_irs import STATE_ABBR, connect, download, export_flows, ingest, source_url
from project_paths import DATABASE, RAW, PROCESSED



def state_flows(start, end):
    """inputs: approximate moving-year range. outputs: sqlite records and state flow table."""
    database = connect(DATABASE)
    try:
        # import state outflows through the existing irs loader
        for year in range(start, end + 1):
            url = source_url('state', year)
            path = download(url, RAW['state_flows'])
            ingest(database, path, 'state', year, year + 1, url)
        output = PROCESSED['state_flows'] / f'state_to_state_{start + 1}-{end + 1}.csv'
        export_flows(database, output, 'state', start + 1, end + 1, overwrite=True)
        flows = pd.read_sql_query('''SELECT d.origin_year AS year,
            d.destination_year AS irs_destination_filing_year,
            r.origin_state_fips, r.destination_state_fips, r.individuals AS count
            FROM migration_records r JOIN datasets d ON d.id = r.dataset_id
            WHERE d.geography = 'state' AND d.origin_year BETWEEN ? AND ?''',
            database, params=(start, end))
    finally:
        database.close()

    # keep domestic moves between distinct states
    flows['origin'] = flows.origin_state_fips.map(STATE_ABBR)
    flows['destination'] = flows.destination_state_fips.map(STATE_ABBR)
    flows = flows.loc[flows.origin.notna() & flows.destination.notna()
                      & flows.origin.ne(flows.destination)].copy()
    flows['irs_origin_filing_year'] = flows.year
    columns = ['year', 'origin', 'destination', 'count',
               'irs_origin_filing_year', 'irs_destination_filing_year']
    flows = flows[columns].sort_values(columns[:3]).reset_index(drop=True)
    if flows.duplicated(columns[:3]).any() or flows['count'].dropna().lt(0).any():
        raise ValueError('Invalid state migration records')
    return flows


def state_populations(start, end):
    """inputs: year range and census files. outputs: state population table and csv."""
    sources = [
        (CENSUS + 'popest/datasets/2010-2019/national/totals/nst-est2019-alldata.csv', range(2010, 2020)),
        (CENSUS + 'popest/datasets/2020-2025/state/totals/NST-EST2025-ALLDATA.csv', range(2020, 2026)),
    ]
    rows = []
    for url, years in sources:
        path = cached(url, RAW['population'])
        frame = pd.read_csv(path, encoding='cp1252', dtype={'STATE': str, 'SUMLEV': str})
        selected = frame.loc[frame.SUMLEV.eq('040') & frame.STATE.isin(STATE_ABBR)]

        # select the annual population estimates for each state
        for _, record in selected.iterrows():
            for year in years:
                if start <= year <= end:
                    rows.append(dict(year=year, state=STATE_ABBR[record.STATE],
                                     population=int(record[f'POPESTIMATE{year}'])))
    population = pd.DataFrame(rows).sort_values(['year', 'state'])
    if (len(population) != (end - start + 1) * 51
            or population.duplicated(['year', 'state']).any()
            or population.population.le(0).any()):
        raise ValueError('Invalid state population coverage')
    output = PROCESSED['population'] / f'state_populations_{start}-{end}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    population.to_csv(output, index=False)
    return population


def state_geography():
    """inputs: census boundaries and representative points. outputs: state and route csvs."""
    boundary = cached('https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_state_500k.zip', RAW['geography'])
    gazetteer = cached('https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_state_national.zip', RAW['geography'])
    with zipfile.ZipFile(gazetteer) as archive:
        points = pd.read_csv(archive.open(archive.namelist()[0]), sep='\t', dtype={'GEOID': str})
        points.columns = points.columns.str.strip()
        points = points.set_index('USPS')

    # match each state boundary with its representative point
    with zipfile.ZipFile(boundary) as archive:
        stem = 'cb_2024_us_state_500k'
        reader = shapefile.Reader(shp=io.BytesIO(archive.read(stem + '.shp')),
            dbf=io.BytesIO(archive.read(stem + '.dbf')), shx=io.BytesIO(archive.read(stem + '.shx')))
        states = {}
        for record in reader.iterShapeRecords():
            code = record.record['STATEFP']
            if code in STATE_ABBR:
                abbr = STATE_ABBR[code]
                states[abbr] = dict(state=abbr, name=record.record['NAME'], fips=code,
                    lat=float(points.loc[abbr, 'INTPTLAT']), lon=float(points.loc[abbr, 'INTPTLONG']),
                    geometry=shape(record.shape.__geo_interface__))
    if set(states) != set(STATE_ABBR.values()):
        raise ValueError('State geography must cover all states and dc')

    # calculate great-circle distance and shared boundaries
    pairs = []
    for origin, first in states.items():
        for destination, second in states.items():
            if origin == destination:
                continue
            lat1, lat2 = np.radians([first['lat'], second['lat']])
            delta_lon = np.radians(second['lon'] - first['lon'])
            haversine = np.sin((lat2 - lat1) / 2) ** 2
            haversine += np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
            distance = 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
            border = first['geometry'].boundary.intersection(second['geometry'].boundary).length > .01
            pairs.append(dict(origin=origin, destination=destination,
                              distance_km=float(distance), shared_border=int(border)))
    pairs = pd.DataFrame(pairs)
    records = pd.DataFrame([{key: value for key, value in row.items() if key != 'geometry'}
                            for row in states.values()])
    PROCESSED['geography'].mkdir(parents=True, exist_ok=True)
    records.to_csv(PROCESSED['geography'] / 'states.csv', index=False)
    pairs.to_csv(PROCESSED['geography'] / 'state_pairs.csv', index=False)
    return pairs


def build_panel(flows, rents, populations, pairs):
    """inputs: flows, rents, populations, route geography. outputs: validated model panel."""
    annual = rents.merge(populations, on=['year', 'state'], validate='one_to_one')
    panel = flows.merge(pairs, on=['origin', 'destination'], how='left', validate='many_to_one')

    # attach each state's annual predictors to its routes
    for side in ['origin', 'destination']:
        values = annual[['year', 'state', 'median_gross_rent_usd', 'population']].rename(columns={
            'state': side, 'median_gross_rent_usd': f'{side}_rent', 'population': f'{side}_population'})
        panel = panel.merge(values, on=['year', side], how='left', validate='many_to_one')
    required = ['origin_rent', 'destination_rent', 'origin_population',
                'destination_population', 'distance_km', 'shared_border']
    if panel[required].isna().any().any() or not np.isfinite(panel[required].to_numpy()).all():
        raise ValueError('Every migration route requires complete state predictors')
    if panel.duplicated(['year', 'origin', 'destination']).any():
        raise ValueError('Duplicate model routes')
    panel['rent_gap_100'] = (panel.origin_rent - panel.destination_rent) / 100
    panel['period'] = np.where(panel.year < 2020, 'pre', 'post')
    panel['irs_matching_change'] = panel.year.ge(2022)
    return panel.sort_values(['year', 'origin', 'destination']).reset_index(drop=True)


def main():
    """inputs: command-line year range. outputs: model panel and predictor files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-year', type=int, default=2016)
    parser.add_argument('--end-year', type=int, default=2023)
    args = parser.parse_args()
    if not 2016 <= args.start_year <= args.end_year <= 2023:
        parser.error('Supported model years: 2016-2023')

    # prepare source tables and combine the route predictors
    flows = state_flows(args.start_year, args.end_year)
    rents = prepare_rents(args.start_year, args.end_year)
    populations = state_populations(args.start_year, args.end_year)
    pairs = state_geography()
    panel = build_panel(flows, rents, populations, pairs)
    path = PROCESSED['state_flows'] / f'model_panel_{args.start_year}-{args.end_year}.csv'
    panel.to_csv(path, index=False)
    print(f'Model panel saved: {len(panel)} routes', flush=True)


if __name__ == '__main__':
    main()

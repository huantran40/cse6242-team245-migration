"""inputs: fitted forests and state predictors. outputs: browser-ready scenario predictions."""
import argparse
import gzip
import hashlib
import json
import struct

import joblib
import numpy as np
import pandas as pd

from model_random_forest import FEATURES
from project_paths import MODELS, PROCESSED, ROOT


def write_forest(model, path):
    """inputs: fitted forest and output path. outputs: compressed browser inference arrays."""
    trees = [estimator.tree_ for estimator in model.estimators_]
    sizes = np.array([tree.node_count for tree in trees], dtype=np.uint32)
    roots = np.r_[0, np.cumsum(sizes[:-1])].astype('<u4')
    count = int(sizes.sum())
    if count >= 2 ** 29:
        raise ValueError('Forest exceeds browser node capacity')
    words = np.empty(count, dtype='<u4')
    values = np.empty(count, dtype='<f8')

    # preserve the trained split thresholds and leaf values
    for root, tree in zip(roots, trees):
        internal = tree.children_left >= 0
        if not np.all(tree.children_left[internal] == np.flatnonzero(internal) + 1):
            raise ValueError('Forest node order is not supported')
        start = int(root)
        stop = start + tree.node_count
        feature = np.where(internal, tree.feature, 7).astype(np.uint32)
        right = np.where(internal, tree.children_right + start, 0).astype(np.uint32)
        words[start:stop] = (feature << 29) | right
        values[start:stop] = np.where(internal, tree.threshold, tree.value[:, 0, 0])
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack('<4sIII', b'MRF1', count, len(trees), model.n_features_in_)

    # align the arrays for zero-copy browser decoding
    root_padding = b'\0' * (-(16 + roots.nbytes) % 8)
    value_padding = b'\0' * (-words.nbytes % 8)
    with path.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=6, mtime=0) as archive:
        for block in [header, roots.tobytes(), root_padding, words.tobytes(), value_padding, values.tobytes()]:
            archive.write(block)
    return dict(file=path.name, nodes=count, trees=len(trees), bytes=path.stat().st_size)


def prepare(model_run='random_forest'):
    """inputs: model run and latest complete annual predictors. outputs: visualization json."""
    rents = pd.read_csv(PROCESSED['rent'] / 'state_rents_2016-2023.csv')
    populations = pd.read_csv(PROCESSED['population'] / 'state_populations_2016-2023.csv')
    states = pd.read_csv(PROCESSED['geography'] / 'states.csv')
    pairs = pd.read_csv(PROCESSED['geography'] / 'state_pairs.csv')
    positions = json.loads((ROOT / 'config/state_hex_layout.json').read_text())
    annual = rents.merge(populations, on=['year', 'state'], validate='one_to_one')
    years = [int(year) for year, frame in annual.groupby('year')
             if frame.state.nunique() == 51 and len(frame) == 51]
    if not years:
        raise ValueError('No complete state predictor year')
    year = max(years)
    latest = annual.loc[annual.year.eq(year)].copy()
    codes = set(states.state)
    if codes != set(latest.state) or codes != set(positions):
        raise ValueError('State predictors and hexagon positions must cover all states and dc')
    expected = {(origin, destination) for origin in codes for destination in codes if origin != destination}
    actual = set(map(tuple, pairs[['origin', 'destination']].to_numpy()))
    if actual != expected or len(pairs) != len(expected):
        raise ValueError('State pairs must include every directed interstate route')

    # attach the same annual inputs to both models
    panel = pairs.copy()
    for side in ['origin', 'destination']:
        values = latest[['state', 'median_gross_rent_usd', 'population']].rename(columns={
            'state': side, 'median_gross_rent_usd': f'{side}_rent', 'population': f'{side}_population'})
        panel = panel.merge(values, on=side, how='left', validate='many_to_one')
    panel['rent_gap_100'] = (panel.origin_rent - panel.destination_rent) / 100
    if panel[FEATURES].isna().any().any() or not np.isfinite(panel[FEATURES].to_numpy()).all():
        raise ValueError('Scenario predictors must be complete and finite')
    panel = panel.sort_values(['origin', 'destination']).reset_index(drop=True)
    models = {}

    # predict both directions before calculating net flows in the browser
    for period in ['pre', 'post']:
        folder = MODELS / model_run / period
        metadata = json.loads((folder / 'model.json').read_text())
        if metadata['features'] != FEATURES or metadata['period'] != period:
            raise ValueError(f'Unexpected {period} model metadata')
        model = joblib.load(folder / 'model.joblib')
        predictions = model.predict(panel[FEATURES])
        if not np.isfinite(predictions).all() or (predictions < 0).any():
            raise ValueError(f'Invalid {period} predictions')
        panel[period] = predictions
        binary = write_forest(model, PROCESSED['visualization'] / f'{period}.forest.gz')
        models[period] = dict(training_years=metadata['fitted_years'], browser_forest=binary,
            sha256=hashlib.sha256((folder / 'model.joblib').read_bytes()).hexdigest())
        del model

    # package state heights and scenario counts for the static page
    records = states.merge(latest, on='state', validate='one_to_one')
    state_data = {}
    for row in records.itertuples():
        state_data[row.state] = dict(name=row.name, rent=int(row.median_gross_rent_usd),
            population=int(row.population), margin=int(row.margin_of_error_90_usd),
            position=positions[row.state])
    flows = [[row.origin, row.destination, float(row.pre), float(row.post)]
             for row in panel.itertuples()]
    output = dict(input_year=year, model_run=model_run, prediction_type='same-input model scenarios',
                  states=state_data, models=models, flows=flows,
                  pairs=panel[['origin', 'destination', 'distance_km', 'shared_border']].values.tolist())
    folder = PROCESSED['visualization']
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'migration_predictions.json'
    path.write_text(json.dumps(output, separators=(',', ':'), allow_nan=False) + '\n')
    print(f'Visualization prepared: {year} inputs, {len(state_data)} states, {len(flows)} directed routes')
    return path


def main():
    """inputs: model run name. outputs: visualization predictions json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-run', default='random_forest')
    args = parser.parse_args()
    if not args.model_run or '/' in args.model_run or args.model_run in ('.', '..'):
        parser.error('Use a simple model run name')
    prepare(args.model_run)


if __name__ == '__main__':
    main()

"""inputs: state migration panel. outputs: two forests, predictions, scores, and logs."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, ParameterGrid
from threadpoolctl import threadpool_limits

from project_paths import LOGS, MODELS, PROCESSED

FEATURES = ['rent_gap_100', 'origin_population', 'destination_population',
            'distance_km', 'shared_border']
GRID = dict(n_estimators=[200, 500], max_depth=[8, 16, None],
            min_samples_leaf=[1, 5, 20], max_features=[.6, 1.0])
SEED = 245


def validation_indices(frame):
    """inputs: training rows with years. outputs: earlier-year and last-year indices."""
    years = sorted(frame.year.unique())
    if len(years) < 2:
        raise ValueError('Grid search requires at least two training years')
    train = np.flatnonzero(frame.year.lt(years[-1]).to_numpy())
    validation = np.flatnonzero(frame.year.eq(years[-1]).to_numpy())
    return [(train, validation)]


def fit_grid(frame, jobs, grid=None):
    """inputs: training panel, job count, parameter grid. outputs: refitted grid search."""
    search = GridSearchCV(RandomForestRegressor(random_state=SEED, n_jobs=1),
        GRID if grid is None else grid, scoring='neg_mean_absolute_error',
        cv=validation_indices(frame), n_jobs=jobs, pre_dispatch=jobs,
        refit=True, error_score='raise')
    search.fit(frame[FEATURES], frame['count'])
    return search


def save_grid(search, frame, path):
    """inputs: fitted search, training rows, csv path. outputs: validation scores csv."""
    result = pd.DataFrame(search.cv_results_)
    result['parameters'] = result.params.map(lambda value: json.dumps(value, sort_keys=True))
    result['validation_mae'] = -result.mean_test_score
    result['validation_year'] = int(frame.year.max())
    result['training_years'] = ','.join(map(str, sorted(frame.year.unique())[:-1]))
    result[['parameters', 'validation_mae', 'rank_test_score', 'training_years',
            'validation_year']].to_csv(path, index=False)


def net_flows(frame):
    """inputs: directed actual and predicted counts. outputs: paired net flow records."""
    keys = ['year', 'origin', 'destination']
    reverse = frame[keys + ['count', 'prediction']].rename(columns={
        'origin': 'destination', 'destination': 'origin',
        'count': 'reverse_count', 'prediction': 'reverse_prediction'})
    paired = frame.merge(reverse, on=keys, validate='one_to_one')
    paired = paired.loc[paired.origin.lt(paired.destination)].copy()
    paired['actual_net'] = paired['count'] - paired.reverse_count
    paired['predicted_net'] = paired.prediction - paired.reverse_prediction
    return paired


def evaluate(frame):
    """inputs: observed and predicted route counts. outputs: count and net flow scores."""
    paired = net_flows(frame)
    if paired.empty:
        raise ValueError('Net evaluation requires routes reported in both directions')
    observed = np.sign(paired.actual_net)
    predicted = np.sign(paired.predicted_net)
    nonzero = observed.ne(0)
    return dict(mae=float(mean_absolute_error(frame['count'], frame.prediction)),
        rmse=float(np.sqrt(mean_squared_error(frame['count'], frame.prediction))),
        r2=float(r2_score(frame['count'], frame.prediction)),
        net_mae=float(mean_absolute_error(paired.actual_net, paired.predicted_net)),
        net_direction_accuracy=float(observed[nonzero].eq(predicted[nonzero]).mean()),
        evaluated_routes=len(frame), evaluated_net_pairs=len(paired))


def fit_period(frame, folder, jobs, repeats):
    """inputs: period panel and search settings. outputs: saved model and evaluation tables."""
    folder.mkdir(parents=True)
    years = sorted(frame.year.unique())
    predictions, yearly, shuffles = [], [], []

    # test the two latest years using only earlier years
    for year in years[2:][-2:]:
        training = frame.loc[frame.year.lt(year)].copy()
        test = frame.loc[frame.year.eq(year)].copy()
        print(f'{frame.period.iloc[0]} {year}: searching {len(ParameterGrid(GRID))} configurations', flush=True)
        search = fit_grid(training, jobs)
        save_grid(search, training, folder / f'grid_search_{year}.csv')
        model = search.best_estimator_
        test['prediction'] = model.predict(test[FEATURES])
        predictions.append(test)
        yearly.append(dict(test_year=int(year),
            training_years=','.join(map(str, sorted(training.year.unique()))),
            parameters=json.dumps(search.best_params_), **evaluate(test)))

        # measure each predictor on held-out rows
        shuffled = permutation_importance(model, test[FEATURES], test['count'],
            scoring='neg_mean_absolute_error', n_repeats=repeats,
            random_state=SEED, n_jobs=jobs)
        for index, feature in enumerate(FEATURES):
            shuffles.extend(dict(feature=feature, test_year=int(year), repeat=repeat,
                mae_increase=float(value)) for repeat, value in enumerate(shuffled.importances[index]))
        print(f'{frame.period.iloc[0]} {year}: MAE {yearly[-1]["mae"]:.2f}', flush=True)

    # save the combined held-out results
    evaluated = pd.concat(predictions, ignore_index=True)
    keys = ['year', 'origin', 'destination', 'count', 'prediction']
    evaluated[keys].to_csv(folder / 'held_out_predictions.csv', index=False)
    net_flows(evaluated).to_csv(folder / 'net_predictions.csv', index=False)
    scores = evaluate(evaluated)
    scores['test_years'] = ','.join(map(str, sorted(evaluated.year.unique())))
    yearly = pd.DataFrame(yearly)
    yearly.to_csv(folder / 'yearly_performance.csv', index=False)
    shuffles = pd.DataFrame(shuffles)
    shuffles.to_csv(folder / 'permutation_repeats.csv', index=False)
    importance = shuffles.groupby('feature').mae_increase.agg(['mean', 'std']).reset_index()
    importance = importance.rename(columns={'mean': 'mae_increase', 'std': 'shuffle_std'})
    importance['relative_error_increase_pct'] = 100 * importance.mae_increase / scores['mae']
    importance = importance.sort_values('mae_increase', ascending=False)
    importance.to_csv(folder / 'variable_importance.csv', index=False)

    # select and refit the final forest on the whole period
    print(f'{frame.period.iloc[0]}: fitting final model', flush=True)
    search = fit_grid(frame, jobs)
    save_grid(search, frame, folder / 'grid_search_final.csv')
    joblib.dump(search.best_estimator_, folder / 'model.joblib', compress=3)
    metadata = dict(model='random_forest', period=str(frame.period.iloc[0]), features=FEATURES,
        fitted_years=list(map(int, years)), fit_rows=len(frame), parameters=search.best_params_,
        random_state=SEED, criterion='squared_error', bootstrap=True,
        year_basis='approximate moving year = destination filing year minus one',
        count_units='individuals on matched IRS tax returns',
        rent_gap_units='origin minus destination monthly rent, divided by 100',
        distance_units='great-circle kilometers between Census state representative points',
        sklearn_version=sklearn.__version__)
    (folder / 'model.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return scores, yearly, importance, metadata


def write_results(output, tables, input_hash):
    """inputs: period results and input hash. outputs: combined csvs, metadata, plain text log."""
    scores, yearly, importance, metadata = [], [], [], {}
    for period, (score, annual, weights, model) in tables.items():
        scores.append(dict(period=period, **score))
        yearly.append(annual.assign(period=period))
        importance.append(weights.assign(period=period))
        metadata[period] = model
    scores = pd.DataFrame(scores)
    yearly = pd.concat(yearly, ignore_index=True)
    importance = pd.concat(importance, ignore_index=True)

    # export the model scores and importance tables
    scores.to_csv(output / 'model_performance.csv', index=False)
    yearly.to_csv(output / 'yearly_performance.csv', index=False)
    importance.to_csv(output / 'variable_importance.csv', index=False)
    (output / 'parameter_grid.json').write_text(json.dumps(GRID, indent=2) + '\n')
    (output / 'input_sha256.txt').write_text(input_hash + '\n')
    lines = [
        'Model: random forest',
        'Pre-COVID years: 2016-2019',
        'Post-COVID years: 2020-2023',
        'Year: approximate moving year, destination filing year minus one',
        'Target: IRS individuals on matched tax returns',
        'Predictors: rent gap, origin population, destination population, distance, shared border',
        'Rows: reported current-year counts with complete predictors',
        'Grid search: 36 configurations, selected by validation MAE',
        'Validation: last training year, with earlier years used for fitting',
        'Tests: two latest eligible years per period, trained on earlier years only',
        'Final models: refitted on the full period after evaluation',
        'Rents: annual ACS median gross rent, experimental estimates for 2020',
        'Predictor timing: same approximate year as the migration count',
        'IRS matching method changes at approximate moving year 2022',
        'Importance: percent increase in held-out MAE after shuffling each predictor',
        'Importance values do not sum to 100 and do not measure causal effects',
        '', 'PERFORMANCE', scores.to_string(index=False, float_format=lambda value: f'{value:.4f}'),
        '', 'YEARLY PERFORMANCE',
        yearly[['period', 'test_year', 'mae', 'net_mae', 'net_direction_accuracy']].to_string(
            index=False, float_format=lambda value: f'{value:.4f}'),
        '', 'VARIABLE IMPORTANCE',
        importance[['period', 'feature', 'relative_error_increase_pct']].to_string(index=False,
            float_format=lambda value: f'{value:.4f}'),
        '', 'FINAL PARAMETERS',
    ]
    lines.extend(f'{period}: {json.dumps(value["parameters"])}' for period, value in metadata.items())
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f'{output.name}.txt').write_text('\n'.join(lines) + '\n')
    print(scores.to_string(index=False), flush=True)


def main():
    """inputs: panel path and run settings. outputs: pre-covid and post-covid forests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=PROCESSED['state_flows'] / 'model_panel_2016-2023.csv')
    parser.add_argument('--run-name', default='random_forest')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--permutation-repeats', type=int, default=20)
    args = parser.parse_args()
    if not args.run_name or '/' in args.run_name or args.run_name in ('.', '..'):
        parser.error('Use a simple run name')
    if args.jobs < 1 or args.permutation_repeats < 2:
        parser.error('Use at least one job and two permutation repeats')
    output = MODELS / args.run_name
    if output.exists() or (LOGS / f'{args.run_name}.txt').exists():
        parser.error('Run already exists. Choose a different run name')

    # validate the observed counts and predictors
    panel = pd.read_csv(args.input)
    if panel.duplicated(['year', 'origin', 'destination']).any():
        parser.error('Duplicate migration routes')
    if panel.year.lt(2016).any() or panel.year.gt(2023).any():
        parser.error('Supported model years: 2016-2023')
    if not panel.period.eq(np.where(panel.year < 2020, 'pre', 'post')).all():
        parser.error('Model periods do not match the moving years')
    if panel[FEATURES].isna().any().any() or not np.isfinite(panel[FEATURES].to_numpy()).all():
        parser.error('Predictors must be complete and finite')
    if panel['count'].dropna().lt(0).any():
        parser.error('Migration counts cannot be negative')
    data = panel.dropna(subset=['count']).copy()
    if not np.isfinite(data['count']).all():
        parser.error('Reported migration counts must be finite')
    for period in ['pre', 'post']:
        years = sorted(data.loc[data.period.eq(period), 'year'].unique())
        expected = list(range(2016, 2020)) if period == 'pre' else list(range(2020, 2024))
        if years != expected:
            parser.error(f'Missing {period} model years')

    # fit both periods and save their results
    output.mkdir(parents=True)
    panel.assign(used_for_model=panel['count'].notna()).groupby(['period', 'year']).agg(
        source_routes=('count', 'size'), used_routes=('used_for_model', 'sum')).to_csv(output / 'coverage.csv')
    with threadpool_limits(limits=1):
        tables = {period: fit_period(data.loc[data.period.eq(period)].copy(), output / period,
                                    args.jobs, args.permutation_repeats) for period in ['pre', 'post']}
    write_results(output, tables, hashlib.sha256(args.input.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()

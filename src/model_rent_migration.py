"""Compare historical destination shares with a rent model using a held-out year."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import scipy
from scipy.optimize import root_scalar
from scipy.special import softmax

from process_irs import STATE_ABBR
from project_paths import ROOT, PROCESSED, MODELS, DATABASE

YEAR_BASES = ("approximate_move_year", "destination_filing_year")
STATES = sorted(STATE_ABBR.values())
DEFAULT_RENTS = PROCESSED['rent'] / 'state_rents_2019.csv'


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'Empty output: {path}')
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_migration(path, required_years=(2017, 2018, 2019, 2020, 2021, 2022), year_basis='approximate_move_year'):
    if year_basis not in YEAR_BASES:
        raise ValueError('Choose approximate moving years or destination filing years')
    flows = {}
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ['year', 'origin', 'destination', 'count']:
            raise ValueError('Expected year,origin,destination,count')
        for row in reader:
            filing_year = int(row['year'])
            year = filing_year - 1 if year_basis == 'approximate_move_year' else filing_year
            if year not in required_years:
                continue
            o, d = row['origin'], row['destination']
            if o not in STATES or d not in STATES or o == d:
                raise ValueError('Invalid interstate route')
            key = (year, o, d)
            if key in flows:
                raise ValueError(f'Duplicate migration key: {key}')
            value = None if row['count'] == '' else int(row['count'])
            if value is not None and value < 0:
                raise ValueError('Negative migration count')
            flows[key] = value
    for year in required_years:
        if not any(k[0] == year for k in flows):
            raise ValueError(f'Missing required year {year}')
    return flows


def available_baseline_years(path, year_basis='approximate_move_year'):
    """Select all pre-2020 years present in the supplied migration export."""
    with path.open(newline='', encoding='utf-8-sig') as handle:
        years = {int(row['year']) - (year_basis == 'approximate_move_year')
                 for row in csv.DictReader(handle)}
    selected = tuple(sorted(year for year in years if year < 2020))
    if not selected:
        raise ValueError('No pre-COVID years are available in the migration input')
    if selected != tuple(range(min(selected), 2020)):
        raise ValueError('The historical input must contain consecutive years through 2019')
    return selected


def read_rents(path):
    with path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    rents = {}
    for r in rows:
        if r['state'] in rents or int(r['year']) != 2019:
            raise ValueError('Rent keys must be unique and refer to 2019')
        rent = int(r['median_gross_rent_usd'])
        if rent <= 0:
            raise ValueError('Invalid rent')
        rents[r['state']] = rent
    if set(rents) != set(STATES):
        raise ValueError('Rents must cover all 50 states and D.C.')
    return rents


def make_baseline(flows, rents, baseline_years=None):
    """Pool historical counts for routes observed in every selected baseline year."""
    if baseline_years is None:
        baseline_years = tuple(sorted({year for year, _, _ in flows if year < 2020}))
    if not baseline_years:
        raise ValueError('No historical years selected')
    groups = {}
    for o in STATES:
        group = []
        for d in STATES:
            if o == d:
                continue
            counts = [flows.get((year, o, d)) for year in baseline_years]
            if any(v is None for v in counts) or sum(counts) == 0:
                continue
            group.append(dict(origin=o, destination=d, baseline_count=sum(counts),
                              rent_gap_2019_usd=rents[o] - rents[d],
                              x=(rents[o] - rents[d]) / 100))
        if not group:
            raise ValueError(f'No baseline support for {o}')
        total = sum(r['baseline_count'] for r in group)
        for row in group:
            row['baseline_share'] = row['baseline_count'] / total
        groups[o] = group
    return groups


def shares(group, beta):
    scores = np.log([r['baseline_share'] for r in group]) + beta * np.array([r['x'] for r in group])
    return softmax(scores).tolist()


def training_groups(groups, train_counts):
    """Select reported training destinations separately for each origin/year."""
    training = []
    for year, annual_counts in sorted(train_counts.items()):
        for origin, group in groups.items():
            observed = [r for r in group if annual_counts.get((origin, r['destination'])) is not None]
            counts = np.array([annual_counts[(origin, r['destination'])] for r in observed], dtype=float)
            if not observed or counts.sum() <= 0 or not np.all(np.isfinite(counts)) or np.any(counts < 0):
                raise ValueError(f'No usable training observations for {origin} in {year}')
            training.append((observed, counts))
    if not training:
        raise ValueError('No training observations')
    return training


def fit_poisson(groups, train_counts):
    """Fit the rent coefficient with SciPy's Brent root solver."""
    training = training_groups(groups, train_counts)
    if not any(len({r['x'] for r in group}) > 1 for group, _ in training):
        raise ValueError('Training data do not contain enough rent variation to fit a coefficient')
    n = float(sum(counts.sum() for _, counts in training))
    arrays = [(np.log([r['baseline_share'] for r in g]),
               np.array([r['x'] for r in g]), counts) for g, counts in training]

    def score(beta):
        return float(sum(np.dot(counts, x) - counts.sum() * np.dot(softmax(base + beta*x), x)
                         for base, x, counts in arrays) / n)

    low, high = -1.0, 1.0
    for _ in range(12):
        if score(low) >= 0 >= score(high):
            break
        low *= 2
        high *= 2
    else:
        raise ValueError('No finite rent coefficient bracket; inspect training data')
    result = root_scalar(score, bracket=(low, high), method='brentq', xtol=1e-13)
    beta = float(result.root)
    residual = score(beta)
    if not result.converged or abs(residual) >= 1e-9:
        raise ValueError('Rent fit did not converge')
    return dict(beta_per_100_usd=beta, exp_beta=math.exp(beta),
                normalized_score=residual, iterations=int(result.iterations),
                solver='scipy.optimize.root_scalar (brentq)', scipy_version=scipy.__version__,
                training_individuals=n, training_route_years=sum(len(g) for g, _ in training),
                training_origin_years=len(training), training_years=sorted(train_counts))


def write_report(path, template, **values):
    text = (ROOT/'reports'/'templates'/template).read_text()
    path.write_text(text.format(**values))


def evaluate(groups, test_counts, beta, test_year=2022, share_predictor=None):
    routes, state_metrics = [], []
    for o, group in groups.items():
        # Compare both predictions over the same destinations with reported counts.
        observed = [r for r in group if test_counts.get((o, r['destination'])) is not None]
        total = sum(test_counts[(o, r['destination'])] for r in observed)
        if not observed or total <= 0:
            raise ValueError(f'No usable test observations: {o}')
        base = shares(observed, 0)
        rent = shares(observed, beta) if share_predictor is None else share_predictor(observed)
        per_state = []
        for r, b, p in zip(observed, base, rent):
            actual = test_counts[(o, r['destination'])]
            actual_share = actual / total
            eb, ep = 100 * (b - actual_share), 100 * (p - actual_share)
            row = dict(year=test_year, origin=o, destination=r['destination'],
                       rent_gap_2019_usd=r['rent_gap_2019_usd'],
                       actual_count=actual, evaluation_outbound_total=total,
                       baseline_share=b, rent_model_share=p, actual_share=actual_share,
                       baseline_predicted_count=b * total, rent_predicted_count=p * total,
                       baseline_error_pp=eb, rent_error_pp=ep,
                       baseline_absolute_error_pp=abs(eb), rent_absolute_error_pp=abs(ep),
                       improvement_pp=abs(eb) - abs(ep))
            routes.append(row)
            per_state.append(row)
        bmae = sum(r['baseline_absolute_error_pp'] for r in per_state) / len(per_state)
        pmae = sum(r['rent_absolute_error_pp'] for r in per_state) / len(per_state)
        state_metrics.append(dict(origin=o, evaluated_routes=len(per_state), excluded_routes=50-len(per_state),
                                  baseline_mae_pp=bmae, rent_mae_pp=pmae,
                                  improvement_pp=bmae-pmae,
                                  winner='rent' if pmae < bmae-1e-12 else 'baseline' if bmae < pmae-1e-12 else 'tie'))
    return routes, state_metrics


def filing_period(year, year_basis):
    end = year + 1 if year_basis == 'approximate_move_year' else year
    return dict(irs_origin_filing_year=end - 1, irs_destination_filing_year=end)


def add_period_columns(rows, year_basis):
    for row in rows:
        row['year_basis'] = year_basis
        row.update(filing_period(row['year'], year_basis))
    return rows


def store_results(database, run_id, summary, rent_rows, gaps, predictions, routes):
    """Keep rent data and named model runs in the existing project database."""
    with sqlite3.connect(database) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript("""
            CREATE TABLE IF NOT EXISTS model_runs (
                run_id TEXT PRIMARY KEY, year_basis TEXT NOT NULL,
                baseline_years TEXT NOT NULL, training_years TEXT NOT NULL,
                test_year INTEGER NOT NULL, beta_per_100_usd REAL NOT NULL,
                results_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS state_rents (
                year INTEGER NOT NULL, state TEXT NOT NULL, state_fips TEXT NOT NULL,
                state_name TEXT NOT NULL, median_gross_rent_usd REAL NOT NULL,
                margin_of_error_90_usd REAL NOT NULL, PRIMARY KEY(year,state));
            CREATE TABLE IF NOT EXISTS state_rent_gaps (
                rent_year INTEGER NOT NULL, origin TEXT NOT NULL, destination TEXT NOT NULL,
                origin_rent_2019_usd REAL NOT NULL, destination_rent_2019_usd REAL NOT NULL,
                rent_gap_2019_usd REAL NOT NULL, rent_gap_100_usd REAL NOT NULL,
                PRIMARY KEY(rent_year,origin,destination));
        """)
        with db:
            db.executemany('INSERT OR REPLACE INTO state_rents VALUES (?,?,?,?,?,?)',
                [(int(r['year']),r['state'],r['state_fips'],r['state_name'],
                  float(r['median_gross_rent_usd']),float(r['margin_of_error_90_usd'])) for r in rent_rows])
            db.executemany('INSERT OR REPLACE INTO state_rent_gaps VALUES (?,?,?,?,?,?,?)',
                [(2019,r['origin'],r['destination'],r['origin_rent_2019_usd'],
                  r['destination_rent_2019_usd'],r['rent_gap_2019_usd'],r['rent_gap_100_usd']) for r in gaps])
            db.execute('''INSERT INTO model_runs VALUES (?,?,?,?,?,?,?) ON CONFLICT(run_id) DO UPDATE SET
                year_basis=excluded.year_basis,baseline_years=excluded.baseline_years,
                training_years=excluded.training_years,test_year=excluded.test_year,
                beta_per_100_usd=excluded.beta_per_100_usd,results_json=excluded.results_json''',
                (run_id,summary['year_basis'],json.dumps(summary['baseline_years']),
                 json.dumps(summary['training_years']),summary['test_year'],
                 summary['fit']['beta_per_100_usd'],json.dumps(summary)))
            for table, records in [('model_predictions',predictions),('model_evaluations',routes)]:
                columns=list(records[0])
                definition=','.join(f'{c} '+('REAL' if isinstance(records[0][c],(int,float)) else 'TEXT') for c in columns)
                db.execute(f'CREATE TABLE IF NOT EXISTS {table} (run_id TEXT NOT NULL REFERENCES model_runs(run_id), {definition}, PRIMARY KEY(run_id,origin,destination))')
                db.execute(f'DELETE FROM {table} WHERE run_id=?',(run_id,))
                db.executemany(f'INSERT INTO {table} VALUES ({",".join("?" for _ in range(len(columns)+1))})',
                    [[run_id]+[r[c] for c in columns] for r in records])


def run(migration_path, rent_path, output, train_years=(2020,),
        test_year=2021, year_basis='approximate_move_year', database=DATABASE, baseline_years=None):
    baseline_years=tuple(sorted(set(baseline_years or available_baseline_years(migration_path,year_basis))))
    if not baseline_years or max(baseline_years)>2019:
        raise ValueError('Historical baseline years must precede 2020')
    train_years=tuple(sorted(set(train_years)))
    if not train_years or set(train_years) & set(baseline_years) or max(train_years)>=test_year or min(train_years)<=max(baseline_years):
        raise ValueError('Training years must follow the baseline and precede the test year')
    if output.exists():
        raise ValueError(f'Result folder already exists: {output}. Choose a new --run-name to preserve earlier results.')
    required=tuple(sorted(set(baseline_years)|set(train_years)|{test_year}))
    flows=read_migration(migration_path,required,year_basis)
    rents=read_rents(rent_path)
    groups=make_baseline(flows,rents,baseline_years)
    train={year:{(o,d):v for (y,o,d),v in flows.items() if y==year} for year in train_years}
    fitted=fit_poisson(groups,train)
    test={(o,d):v for (y,o,d),v in flows.items() if y==test_year}
    routes,states=evaluate(groups,test,fitted['beta_per_100_usd'],test_year)
    add_period_columns(routes,year_basis)
    predictions=add_period_columns([
        dict(year=test_year,origin=o,destination=r['destination'],baseline_share=r['baseline_share'],rent_model_share=p)
        for o,g in groups.items() for r,p in zip(g,shares(g,fitted['beta_per_100_usd']))],year_basis)
    inputs=add_period_columns([dict(year=y,origin=o,destination=d,count=v)
        for (y,o,d),v in sorted(flows.items())],year_basis)
    gaps=[dict(origin=o,destination=d,origin_rent_2019_usd=rents[o],destination_rent_2019_usd=rents[d],
               rent_gap_2019_usd=rents[o]-rents[d],rent_gap_100_usd=(rents[o]-rents[d])/100)
          for o in STATES for d in STATES if o!=d]
    baseline=[dict(origin=r['origin'],destination=r['destination'],baseline_pooled_count=r['baseline_count'],baseline_share=r['baseline_share'])
              for g in groups.values() for r in g]
    supported={(r['origin'],r['destination']) for g in groups.values() for r in g}
    coverage=[dict(origin=o,destination=d,baseline_supported=(o,d) in supported,
        training_missing_years=';'.join(str(y) for y in train_years if flows.get((y,o,d)) is None),
        test_observed=flows.get((test_year,o,d)) is not None,
        baseline_missing_years=';'.join(str(y) for y in baseline_years if flows.get((y,o,d)) is None))
        for o in STATES for d in STATES if o!=d]
    bmae=sum(r['baseline_absolute_error_pp'] for r in routes)/len(routes)
    pmae=sum(r['rent_absolute_error_pp'] for r in routes)/len(routes)
    summary=dict(run_id=output.name,year_basis=year_basis,fit=fitted,
        baseline_years=list(baseline_years),training_years=list(train_years),test_year=test_year,
        test_irs_filing_period=filing_period(test_year,year_basis),rent_year=2019,
        baseline_routes=len(baseline),evaluated_routes=len(routes),origins=len(states),
        baseline_mae_pp=bmae,rent_mae_pp=pmae,relative_mae_reduction_pct=100*(bmae-pmae)/bmae,
        baseline_origin_average_mae_pp=sum(r['baseline_mae_pp'] for r in states)/len(states),
        rent_origin_average_mae_pp=sum(r['rent_mae_pp'] for r in states)/len(states),
        states_rent_better=sum(r['winner']=='rent' for r in states),
        states_baseline_better=sum(r['winner']=='baseline' for r in states),
        winner='rent' if pmae<bmae else 'baseline',
        migration_input_sha256=hashlib.sha256(migration_path.read_bytes()).hexdigest(),
        rent_input_sha256=hashlib.sha256(rent_path.read_bytes()).hexdigest())
    output.mkdir(parents=True)
    tables={'migration_model_inputs.csv':inputs,f'baseline_shares_{min(baseline_years)}-{max(baseline_years)}.csv':baseline,
            f'predictions_{test_year}.csv':predictions,f'evaluation_routes_{test_year}.csv':routes,
            f'evaluation_states_{test_year}.csv':states,'route_coverage.csv':coverage}
    for filename,records in tables.items():
        write_csv(output/filename,records)
    PROCESSED['rent'].mkdir(parents=True,exist_ok=True)
    write_csv(PROCESSED['rent']/'state_rent_gaps_2019.csv',gaps)
    (output/'model_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    label='Approximate moving years' if year_basis=='approximate_move_year' else 'Destination filing years'
    period=summary['test_irs_filing_period']
    write_report(output/'RESULTS.md', 'ordinary_results.md',
                 test_year=test_year, label=label.lower(),
                 baseline_start=min(baseline_years), baseline_end=max(baseline_years),
                 training_years=', '.join(map(str,train_years)),
                 irs_origin=period['irs_origin_filing_year'], irs_destination=period['irs_destination_filing_year'],
                 baseline_mae=bmae, rent_mae=pmae, reduction=summary['relative_mae_reduction_pct'],
                 states_rent_better=summary['states_rent_better'], origins=len(states), routes=len(routes),
                 beta=fitted['beta_per_100_usd'], multiplier=fitted['exp_beta'])
    if database is not None:
        with rent_path.open(newline='',encoding='utf-8') as handle:
            rent_rows=list(csv.DictReader(handle))
        store_results(database,output.name,summary,rent_rows,gaps,predictions,routes)
    print(f'Results saved to {output}')
    print(f'Year convention: {label.lower()}')
    print(f'Training years: {", ".join(map(str,train_years))}; test year: {test_year}')
    print(f'Average route error: historical baseline {bmae:.4f}; rent model {pmae:.4f} percentage points')
    print(f'Rent model has lower error for {summary["states_rent_better"]} of {len(states)} origins')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--migration',type=Path,default=PROCESSED['state_flows']/'state_to_state_2017-2023.csv')
    parser.add_argument('--rents',type=Path,default=DEFAULT_RENTS)
    parser.add_argument('--baseline-years',type=int,nargs='+',help='Default: all available pre-2020 years')
    parser.add_argument('--train-years',type=int,nargs='+',default=[2020])
    parser.add_argument('--test-year',type=int,default=2021)
    parser.add_argument('--year-basis',choices=YEAR_BASES,default='approximate_move_year')
    parser.add_argument('--run-name',default='iteration_03_scipy')
    args=parser.parse_args()
    if not args.run_name or Path(args.run_name).name!=args.run_name or args.run_name in ('.','..'):
        parser.error('--run-name must be a simple folder name')
    try:
        run(args.migration,args.rents,MODELS/args.run_name,args.train_years,args.test_year,args.year_basis,baseline_years=args.baseline_years)
    except (OSError,ValueError,sqlite3.Error) as exc:
        parser.exit(1,f'Error: {exc}\n')

"""Compare Dirichlet-multinomial migration predictions with existing benchmarks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import digamma, softmax
from scipy.stats import dirichlet_multinomial, multinomial

from model_rent_migration import (
    DEFAULT_RENTS, STATES, add_period_columns, available_baseline_years, evaluate,
    filing_period, fit_poisson, make_baseline, read_migration, read_rents, shares,
    training_groups, write_csv, write_report,
)
from project_paths import MODELS, PROCESSED


def prepare_observations(groups, counts):
    """Keep full destination probabilities and select reported counts."""
    training_groups(groups, {0: counts})
    observations = []
    for origin, group in groups.items():
        indices = np.array([i for i,r in enumerate(group)
                            if counts.get((origin,r['destination'])) is not None])
        observed = np.array([counts[(origin,group[i]['destination'])] for i in indices])
        if not np.all(observed == np.floor(observed)):
            raise ValueError('Dirichlet-multinomial counts must be integers')
        observations.append((np.log([r['baseline_share'] for r in group]),
                             np.array([r['x'] for r in group]),indices,observed.astype(np.int64)))
    return observations


def likelihood(parameters, observations):
    """Calculate the negative log likelihood and its gradient."""
    beta, log_concentration = parameters
    concentration = np.exp(log_concentration)
    value, gradient = 0.0, np.zeros(2)
    for base,x,indices,counts in observations:
        probabilities = softmax(base+beta*x)
        alpha = concentration*probabilities[indices]
        total = int(counts.sum())
        value -= float(dirichlet_multinomial.logpmf(counts,alpha,total))
        derivative = (digamma(alpha.sum())-digamma(alpha.sum()+total)
                      +digamma(alpha+counts)-digamma(alpha))
        gradient[0] -= np.dot(derivative,alpha*(x[indices]-np.dot(probabilities,x)))
        gradient[1] -= np.dot(derivative,alpha)
    return value/len(observations), gradient/len(observations)


def fit_dirichlet(groups, training, fit_rent=True):
    """Estimate rent sensitivity and shared concentration with SciPy."""
    observations = [row for counts in training.values() for row in prepare_observations(groups,counts)]
    if not observations:
        raise ValueError('No training observations')
    if fit_rent and not any(np.ptp(x)>0 for _,x,_,_ in observations):
        raise ValueError('Training data need rent variation')
    initial_beta = fit_poisson(groups,training)['beta_per_100_usd'] if fit_rent else 0.0

    def objective(parameters):
        full = parameters if fit_rent else np.array([0.0,parameters[0]])
        value,gradient = likelihood(full,observations)
        return value, gradient if fit_rent else gradient[1:]

    bounds = [(-1.0,1.0),(-6.0,18.0)] if fit_rent else [(-6.0,18.0)]
    attempts = []
    for start in (4.0,8.0,12.0):
        initial = [initial_beta,start] if fit_rent else [start]
        result = minimize(objective,initial,method='L-BFGS-B',jac=True,bounds=bounds,
                          options={'ftol':1e-12,'gtol':1e-6,'maxiter':500})
        attempts.append(result)
    usable = [r for r in attempts if r.success and np.max(np.abs(r.jac))<1e-3]
    if not usable:
        raise ValueError('Dirichlet-multinomial optimization did not converge')
    result = min(usable,key=lambda r:r.fun)
    parameters = result.x if fit_rent else np.array([0.0,result.x[0]])
    if any(abs(v-limit)<1e-4 for v,bound in zip(result.x,bounds) for limit in bound):
        raise ValueError('The fit reached a parameter bound; inspect identifiability')
    return dict(beta_per_100_usd=float(parameters[0]),concentration=float(np.exp(parameters[1])),
                training_log_likelihood=float(-result.fun*len(observations)),
                training_origin_years=len(observations),training_years=sorted(training),
                fit_rent=fit_rent,solver='scipy.optimize.minimize (L-BFGS-B)',
                max_absolute_gradient=float(np.max(np.abs(result.jac))),
                successful_starts=len(usable),iterations=int(result.nit),
                numpy_version=np.__version__,scipy_version=scipy.__version__)


def heldout_log_score(groups, counts, beta, concentration=None):
    """Score the observed destination allocations with a frozen fitted model."""
    result = 0.0
    for base,x,indices,observed in prepare_observations(groups,counts):
        probabilities = softmax(base+beta*x)
        total = int(observed.sum())
        if concentration is None:
            p = probabilities[indices]/probabilities[indices].sum()
            result += float(multinomial.logpmf(observed,total,p))
        else:
            result += float(dirichlet_multinomial.logpmf(observed,concentration*probabilities[indices],total))
    return result/len(groups)


def run(migration, rents_path, output):
    if output.exists():
        raise ValueError(f'Result folder already exists: {output}. Choose another --run-name.')
    basis = 'approximate_move_year'
    years = available_baseline_years(migration,basis)
    flows = read_migration(migration,(*years,2020,2021),basis)
    groups = make_baseline(flows,read_rents(rents_path),years)
    train_counts = {(o,d):v for (y,o,d),v in flows.items() if y==2020}
    test = {(o,d):v for (y,o,d),v in flows.items() if y==2021}
    training = {2020:train_counts}
    ordinary = fit_poisson(groups,training)
    fitted = fit_dirichlet(groups,training)
    historical_dm = fit_dirichlet(groups,training,fit_rent=False)
    routes,states = evaluate(groups,test,fitted['beta_per_100_usd'],2021)
    ordinary_routes,ordinary_states = evaluate(groups,test,ordinary['beta_per_100_usd'],2021)
    predictions = []
    for origin,group in groups.items():
        for row,dm,p in zip(group,shares(group,fitted['beta_per_100_usd']),shares(group,ordinary['beta_per_100_usd'])):
            predictions.append(dict(year=2021,origin=origin,destination=row['destination'],
                                    baseline_share=row['baseline_share'],ordinary_rent_model_share=p,
                                    dirichlet_model_share=dm))
    for row,other in zip(routes,ordinary_routes):
        for key in list(row):
            if key.startswith('rent_') and key!='rent_gap_2019_usd':
                row[key.replace('rent_','dirichlet_',1)] = row.pop(key)
        row['ordinary_rent_model_share'] = other['rent_model_share']
        row['ordinary_rent_absolute_error_pp'] = other['rent_absolute_error_pp']
    for row,other in zip(states,ordinary_states):
        row['dirichlet_mae_pp'] = row.pop('rent_mae_pp')
        row['ordinary_rent_mae_pp'] = other['rent_mae_pp']
        row['winner'] = min(('baseline','ordinary_rent','dirichlet'),key=lambda name:row[f'{name}_mae_pp'])
    baseline_mae = float(np.mean([r['baseline_absolute_error_pp'] for r in routes]))
    ordinary_mae = float(np.mean([r['ordinary_rent_absolute_error_pp'] for r in routes]))
    dm_mae = float(np.mean([r['dirichlet_absolute_error_pp'] for r in routes]))
    comparisons = []
    for name,beta,kappa,mae in (
        ('historical_multinomial',0,None,baseline_mae),
        ('ordinary_rent_multinomial',ordinary['beta_per_100_usd'],None,ordinary_mae),
        ('historical_dirichlet_multinomial',0,historical_dm['concentration'],baseline_mae),
        ('rent_dirichlet_multinomial',fitted['beta_per_100_usd'],fitted['concentration'],dm_mae)):
        comparisons.append(dict(model=name,mae_pp=mae,reduction_vs_historical_pct=100*(baseline_mae-mae)/baseline_mae,
                                mean_test_log_score_per_origin=heldout_log_score(groups,test,beta,kappa)))
    diagnostics = []
    for origin,group in groups.items():
        observed = [r for r in group if train_counts.get((origin,r['destination'])) is not None]
        total = sum(train_counts[(origin,r['destination'])] for r in observed)
        probability_observed = sum(p for r,p in zip(group,shares(group,fitted['beta_per_100_usd'])) if r in observed)
        kappa = fitted['concentration']*probability_observed
        diagnostics.append(dict(origin=origin,training_outbound_total=total,
                                variance_multiplier_vs_multinomial=(total+kappa)/(1+kappa)))
    supported = {(o,r['destination']) for o,g in groups.items() for r in g}
    coverage = [dict(origin=o,destination=d,baseline_supported=(o,d) in supported,
                     baseline_missing_years=';'.join(str(y) for y in years if flows.get((y,o,d)) is None),
                     training_observed=train_counts.get((o,d)) is not None,test_observed=test.get((o,d)) is not None)
                for o in STATES for d in STATES if o!=d]
    summary = dict(run_id=output.name,year_basis=basis,baseline_years=list(years),training_years=[2020],
                   test_year=2021,test_irs_filing_period=filing_period(2021,basis),rent_year=2019,
                   fit=fitted,historical_dirichlet_fit=historical_dm,ordinary_fit=ordinary,
                   baseline_mae_pp=baseline_mae,ordinary_rent_mae_pp=ordinary_mae,dirichlet_mae_pp=dm_mae,
                   relative_mae_reduction_pct=100*(baseline_mae-dm_mae)/baseline_mae,
                   states_better_than_baseline=sum(r['dirichlet_mae_pp']<r['baseline_mae_pp'] for r in states),
                   states_better_than_ordinary=sum(r['dirichlet_mae_pp']<r['ordinary_rent_mae_pp'] for r in states),
                   baseline_routes=len(predictions),evaluated_routes=len(routes),model_comparison=comparisons,
                   migration_input_sha256=hashlib.sha256(migration.read_bytes()).hexdigest(),
                   rent_input_sha256=hashlib.sha256(rents_path.read_bytes()).hexdigest())
    output.mkdir(parents=True)
    tables = {'predictions_2021.csv':add_period_columns(predictions,basis),
              'evaluation_routes_2021.csv':add_period_columns(routes,basis),'evaluation_states_2021.csv':states,
              'model_comparison.csv':comparisons,'dispersion_by_origin.csv':diagnostics,'route_coverage.csv':coverage,
              'migration_model_inputs.csv':add_period_columns([dict(year=y,origin=o,destination=d,count=v)
                  for (y,o,d),v in sorted(flows.items())],basis),
              f'baseline_shares_{min(years)}-{max(years)}.csv':[dict(origin=o,destination=r['destination'],
                  baseline_pooled_count=r['baseline_count'],baseline_share=r['baseline_share']) for o,g in groups.items() for r in g]}
    for name,rows in tables.items():
        write_csv(output/name,rows)
    (output/'model_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_report(output/'RESULTS.md','dirichlet_results.md',baseline_start=min(years),baseline_end=max(years),
                 baseline_mae=baseline_mae,ordinary_mae=ordinary_mae,dirichlet_mae=dm_mae,
                 reduction=summary['relative_mae_reduction_pct'],routes=len(routes),
                 states_baseline=summary['states_better_than_baseline'],states_ordinary=summary['states_better_than_ordinary'],
                 beta=fitted['beta_per_100_usd'],concentration=fitted['concentration'],
                 variance_min=min(r['variance_multiplier_vs_multinomial'] for r in diagnostics),
                 variance_max=max(r['variance_multiplier_vs_multinomial'] for r in diagnostics))
    print(f'Dirichlet-multinomial results saved to {output}')
    print(f'Average route error: historical {baseline_mae:.6f}; ordinary rent {ordinary_mae:.6f}; Dirichlet rent {dm_mae:.6f} percentage points')
    print(f'Rent coefficient: {fitted["beta_per_100_usd"]:.6f}; concentration: {fitted["concentration"]:.2f}')
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--migration',type=Path,default=PROCESSED['state_flows']/'state_to_state_2017-2023.csv')
    parser.add_argument('--rents',type=Path,default=DEFAULT_RENTS)
    parser.add_argument('--run-name',default='iteration_04')
    args = parser.parse_args()
    if not args.run_name or Path(args.run_name).name!=args.run_name or args.run_name in ('.','..'):
        parser.error('--run-name must be a simple folder name')
    try:
        run(args.migration,args.rents,MODELS/'dirichlet'/args.run_name)
    except (OSError,ValueError) as exc:
        parser.exit(1,f'Error: {exc}\n')

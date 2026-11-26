"""Fit and evaluate a negative binomial rent adjustment with SciPy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import digamma, softmax
from scipy.stats import betabinom, nbinom, poisson

from model_rent_migration import (
    DEFAULT_RENTS, STATES, add_period_columns, available_baseline_years, evaluate,
    filing_period, fit_poisson, make_baseline, read_migration, read_rents, shares,
    training_groups, write_csv, write_report,
)
from project_paths import MODELS, PROCESSED


def prepare_training(groups, training):
    """Prepare each origin/year's reported counts and historical offsets."""
    observations = []
    for group,counts in training_groups(groups,training):
        if not np.all(counts==np.floor(counts)):
            raise ValueError('Negative binomial counts must be integers')
        observations.append((np.log([r['baseline_share'] for r in group]),
                             np.array([r['x'] for r in group]),counts.astype(np.int64)))
    return observations


def likelihood(parameters, observations):
    """Calculate NB2 negative log likelihood and gradient."""
    beta,log_alpha = parameters
    alpha,shape = np.exp(log_alpha),np.exp(-log_alpha)
    value,gradient,n = 0.0,np.zeros(2),0
    for base,x,counts in observations:
        p = softmax(base+beta*x)
        mean = counts.sum()*p
        probability = shape/(shape+mean)
        value -= float(nbinom.logpmf(counts,shape,probability).sum())
        gradient[0] -= np.dot((counts-mean)/(1+alpha*mean),x-np.dot(p,x))
        gradient[1] += shape*np.sum(digamma(counts+shape)-digamma(shape)
                                   +np.log(probability)+(mean-counts)/(shape+mean))
        n += len(counts)
    return value/n,gradient/n


def fit_negbinom(groups, training, fit_rent=True):
    """Estimate the rent effect and NB2 dispersion using SciPy."""
    observations = prepare_training(groups,training)
    initial_beta = fit_poisson(groups,training)['beta_per_100_usd'] if fit_rent else 0.0

    def objective(parameters):
        full = parameters if fit_rent else np.array([0.0,parameters[0]])
        value,gradient = likelihood(full,observations)
        return value,gradient if fit_rent else gradient[1:]

    bounds = [(-1.0,1.0),(-12.0,5.0)] if fit_rent else [(-12.0,5.0)]
    attempts = []
    for start in (-6.0,-3.0,0.0):
        result = minimize(objective,[initial_beta,start] if fit_rent else [start],
                          method='L-BFGS-B',jac=True,bounds=bounds,
                          options={'ftol':1e-12,'gtol':1e-7,'maxiter':500})
        attempts.append(result)
    usable = [r for r in attempts if r.success and np.max(np.abs(r.jac))<1e-4]
    if not usable:
        raise ValueError('Negative binomial optimization did not converge')
    result = min(usable,key=lambda r:r.fun)
    if any(abs(v-limit)<1e-4 for v,bound in zip(result.x,bounds) for limit in bound):
        raise ValueError('The fit reached a parameter bound; inspect identifiability')
    parameters = result.x if fit_rent else np.array([0.0,result.x[0]])
    return dict(beta_per_100_usd=float(parameters[0]),alpha=float(np.exp(parameters[1])),
                training_log_likelihood=float(-result.fun*sum(len(y) for _,_,y in observations)),
                training_origin_years=len(observations),training_years=sorted(training),
                fit_rent=fit_rent,solver='scipy.optimize.minimize (L-BFGS-B)',
                max_absolute_gradient=float(np.max(np.abs(result.jac))),
                successful_starts=len(usable),iterations=int(result.nit),
                numpy_version=np.__version__,scipy_version=scipy.__version__)


def marginal_scores(groups, counts, beta, family, dispersion=None):
    """Score each route's reported count under the chosen count distribution."""
    scores = []
    for origin,group in groups.items():
        full = np.array(shares(group,beta))
        indices = [i for i,r in enumerate(group) if counts.get((origin,r['destination'])) is not None]
        observed = np.array([counts[(origin,group[i]['destination'])] for i in indices])
        total = int(observed.sum())
        if total<=0 or not np.all(observed==np.floor(observed)) or np.any(observed<0):
            raise ValueError('Scoring requires reported integer counts and a positive total')
        p = full[indices]/full[indices].sum()
        mean = total*p
        if family=='poisson':
            values = poisson.logpmf(observed,mean)
        elif family=='negative_binomial':
            shape = 1/dispersion
            values = nbinom.logpmf(observed,shape,shape/(shape+mean))
        elif family=='dirichlet_multinomial':
            alpha = dispersion*full[indices]
            values = betabinom.logpmf(observed,total,alpha,alpha.sum()-alpha)
        else:
            raise ValueError('Unknown count distribution')
        scores.extend(float(v) for v in values)
    return float(np.mean(scores))


def load_dirichlet(path, metadata):
    """Load an existing Dirichlet result only when its study inputs match."""
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    for key in ('baseline_years','training_years','test_year','year_basis',
                'migration_input_sha256','rent_input_sha256'):
        if result[key]!=metadata[key]:
            raise ValueError(f'Dirichlet comparison has different {key}')
    return result


def run(migration, rents_path, output, dirichlet_path):
    if output.exists():
        raise ValueError(f'Result folder already exists: {output}. Choose another --run-name.')
    basis = 'approximate_move_year'
    years = available_baseline_years(migration,basis)
    flows = read_migration(migration,(*years,2020,2021),basis)
    groups = make_baseline(flows,read_rents(rents_path),years)
    train = {2020:{(o,d):v for (y,o,d),v in flows.items() if y==2020}}
    test = {(o,d):v for (y,o,d),v in flows.items() if y==2021}
    ordinary = fit_poisson(groups,train)
    fitted = fit_negbinom(groups,train)
    historical_nb = fit_negbinom(groups,train,fit_rent=False)
    summary = dict(run_id=output.name,year_basis=basis,baseline_years=list(years),training_years=[2020],
                   test_year=2021,test_irs_filing_period=filing_period(2021,basis),rent_year=2019,
                   fit=fitted,historical_negbinom_fit=historical_nb,ordinary_fit=ordinary,
                   migration_input_sha256=hashlib.sha256(migration.read_bytes()).hexdigest(),
                   rent_input_sha256=hashlib.sha256(rents_path.read_bytes()).hexdigest())
    dm = load_dirichlet(dirichlet_path,summary)
    routes,states = evaluate(groups,test,fitted['beta_per_100_usd'],2021)
    ordinary_routes,ordinary_states = evaluate(groups,test,ordinary['beta_per_100_usd'],2021)
    dm_routes,dm_states = evaluate(groups,test,dm['fit']['beta_per_100_usd'],2021) if dm else (None,None)
    for i,(row,other) in enumerate(zip(routes,ordinary_routes)):
        for key in list(row):
            if key.startswith('rent_') and key!='rent_gap_2019_usd':
                row[key.replace('rent_','negbinom_',1)] = row.pop(key)
        row['ordinary_rent_model_share'] = other['rent_model_share']
        row['ordinary_rent_absolute_error_pp'] = other['rent_absolute_error_pp']
        if dm:
            row['dirichlet_model_share'] = dm_routes[i]['rent_model_share']
            row['dirichlet_absolute_error_pp'] = dm_routes[i]['rent_absolute_error_pp']
        row['negbinom_count_variance'] = row['negbinom_predicted_count']+fitted['alpha']*row['negbinom_predicted_count']**2
    for i,(row,other) in enumerate(zip(states,ordinary_states)):
        row['negbinom_mae_pp'] = row.pop('rent_mae_pp')
        row['ordinary_rent_mae_pp'] = other['rent_mae_pp']
        names = ['baseline','ordinary_rent','negbinom']
        if dm:
            row['dirichlet_mae_pp'] = dm_states[i]['rent_mae_pp']
            names.append('dirichlet')
        row['winner'] = min(names,key=lambda name:row[f'{name}_mae_pp'])
    predictions = []
    for origin,group in groups.items():
        nb,p = shares(group,fitted['beta_per_100_usd']),shares(group,ordinary['beta_per_100_usd'])
        d = shares(group,dm['fit']['beta_per_100_usd']) if dm else None
        for i,r in enumerate(group):
            row = dict(year=2021,origin=origin,destination=r['destination'],baseline_share=r['baseline_share'],
                       ordinary_rent_model_share=p[i],negbinom_model_share=nb[i])
            if dm:
                row['dirichlet_model_share'] = d[i]
            predictions.append(row)
    bmae = float(np.mean([r['baseline_absolute_error_pp'] for r in routes]))
    pmae = float(np.mean([r['ordinary_rent_absolute_error_pp'] for r in routes]))
    nmae = float(np.mean([r['negbinom_absolute_error_pp'] for r in routes]))
    specifications = [('historical_poisson',0,'poisson',None,bmae),
                      ('ordinary_rent_poisson',ordinary['beta_per_100_usd'],'poisson',None,pmae),
                      ('historical_negbinom',0,'negative_binomial',historical_nb['alpha'],bmae),
                      ('rent_negbinom',fitted['beta_per_100_usd'],'negative_binomial',fitted['alpha'],nmae)]
    if dm:
        specifications.append(('rent_dirichlet_multinomial',dm['fit']['beta_per_100_usd'],
                               'dirichlet_multinomial',dm['fit']['concentration'],dm['dirichlet_mae_pp']))
    comparisons = [dict(model=name,mae_pp=mae,reduction_vs_historical_pct=100*(bmae-mae)/bmae,
                        mean_test_marginal_log_score_per_route=marginal_scores(groups,test,beta,family,dispersion))
                   for name,beta,family,dispersion,mae in specifications]
    summary.update(baseline_mae_pp=bmae,ordinary_rent_mae_pp=pmae,negbinom_mae_pp=nmae,
                   relative_mae_reduction_pct=100*(bmae-nmae)/bmae,
                   states_better_than_baseline=sum(r['negbinom_mae_pp']<r['baseline_mae_pp'] for r in states),
                   states_better_than_ordinary=sum(r['negbinom_mae_pp']<r['ordinary_rent_mae_pp'] for r in states),
                   baseline_routes=len(predictions),evaluated_routes=len(routes),model_comparison=comparisons,
                   dirichlet_comparison_source=str(dirichlet_path) if dm else None)
    if dm:
        summary['dirichlet_mae_pp'] = dm['dirichlet_mae_pp']
    supported = {(o,r['destination']) for o,g in groups.items() for r in g}
    coverage = [dict(origin=o,destination=d,baseline_supported=(o,d) in supported,
                     baseline_missing_years=';'.join(str(y) for y in years if flows.get((y,o,d)) is None),
                     training_observed=train[2020].get((o,d)) is not None,test_observed=test.get((o,d)) is not None)
                for o in STATES for d in STATES if o!=d]
    output.mkdir(parents=True)
    tables = {'predictions_2021.csv':add_period_columns(predictions,basis),
              'evaluation_routes_2021.csv':add_period_columns(routes,basis),'evaluation_states_2021.csv':states,
              'model_comparison.csv':comparisons,'route_coverage.csv':coverage,
              'migration_model_inputs.csv':add_period_columns([dict(year=y,origin=o,destination=d,count=v)
                  for (y,o,d),v in sorted(flows.items())],basis),
              f'baseline_shares_{min(years)}-{max(years)}.csv':[dict(origin=o,destination=r['destination'],
                  baseline_pooled_count=r['baseline_count'],baseline_share=r['baseline_share']) for o,g in groups.items() for r in g]}
    for name,rows in tables.items():
        write_csv(output/name,rows)
    (output/'model_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_report(output/'RESULTS.md','negbinom_results.md',baseline_start=min(years),baseline_end=max(years),
                 baseline_mae=bmae,ordinary_mae=pmae,negbinom_mae=nmae,
                 dirichlet_mae=f'{dm["dirichlet_mae_pp"]:.9f}' if dm else 'Not compared',
                 reduction=summary['relative_mae_reduction_pct'],routes=len(routes),
                 states_baseline=summary['states_better_than_baseline'],states_ordinary=summary['states_better_than_ordinary'],
                 beta=fitted['beta_per_100_usd'],alpha=fitted['alpha'])
    print(f'Negative binomial results saved to {output}')
    print(f'Average route error: historical {bmae:.6f}; ordinary rent {pmae:.6f}; negative binomial rent {nmae:.6f} percentage points')
    print(f'Rent coefficient: {fitted["beta_per_100_usd"]:.6f}; NB2 dispersion: {fitted["alpha"]:.6f}')
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--migration',type=Path,default=PROCESSED['state_flows']/'state_to_state_2017-2023.csv')
    parser.add_argument('--rents',type=Path,default=DEFAULT_RENTS)
    parser.add_argument('--dirichlet-results',type=Path,default=MODELS/'dirichlet'/'iteration_04'/'model_results.json')
    parser.add_argument('--run-name',default='iteration_05')
    args = parser.parse_args()
    if not args.run_name or Path(args.run_name).name!=args.run_name or args.run_name in ('.','..'):
        parser.error('--run-name must be a simple folder name')
    try:
        run(args.migration,args.rents,MODELS/'negbinom'/args.run_name,args.dirichlet_results)
    except (OSError,ValueError) as exc:
        parser.exit(1,f'Error: {exc}\n')

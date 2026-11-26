"""Fit and evaluate the separate Bayesian rent model with SciPy integration."""
import argparse
import hashlib
import json
import math
from functools import lru_cache

import numpy as np
import scipy
from scipy.special import softmax, logsumexp
from scipy.integrate import quad, quad_vec
from scipy.optimize import root_scalar
from dataclasses import dataclass
from typing import Callable
from pathlib import Path

from model_rent_migration import (
    DEFAULT_RENTS, add_period_columns, available_baseline_years,
    evaluate, filing_period, fit_poisson, make_baseline, read_migration,
    read_rents, shares, training_groups, write_csv, write_report,
)
from project_paths import MODELS, PROCESSED


@dataclass
class Posterior:
    center: float
    scale: float
    log_relative: Callable[[float], float]
    normalizer: float = 1.0

    def density(self, z):
        return math.exp(self.log_relative(self.center + self.scale*z))

    def cdf(self, z):
        if z <= 0:
            mass = quad(self.density, -np.inf, z, epsabs=1e-8, epsrel=1e-8)[0]
            return mass/self.normalizer
        tail = quad(self.density, z, np.inf, epsabs=1e-8, epsrel=1e-8)[0]
        return 1-tail/self.normalizer


def fit_posterior(groups, training, prior_sd=.1):
    """Integrate the normal-prior posterior with SciPy quadrature."""
    if not math.isfinite(prior_sd) or prior_sd <= 0:
        raise ValueError('Prior standard deviation must be positive and finite')
    observations = training_groups(groups, training)
    arrays = [(np.log([r['baseline_share'] for r in g]),
               np.array([r['x'] for r in g]), counts) for g, counts in observations]

    def score(beta):
        return float(-beta/prior_sd**2 + sum(
            np.dot(counts,x)-counts.sum()*np.dot(softmax(base+beta*x),x)
            for base,x,counts in arrays))

    bound = prior_sd
    while score(-bound) < 0 or score(bound) > 0:
        bound *= 2
        if bound > 1e6:
            raise ValueError('Could not bracket posterior mode')
    mode = float(root_scalar(score,bracket=(-bound,bound),method='brentq',xtol=1e-13).root)
    information = 1/prior_sd**2
    width = max(len(x) for _,x,_ in arrays)
    centered_x = np.zeros((len(arrays),width))
    probabilities = np.zeros_like(centered_x)
    totals, observed_x = [], []
    for i,(base,x,counts) in enumerate(arrays):
        p = softmax(base+mode*x)
        centered = x-np.dot(p,x)
        information += counts.sum()*np.dot(p,centered**2)
        centered_x[i,:len(x)] = centered
        probabilities[i,:len(x)] = p
        totals.append(counts.sum())
        observed_x.append(np.dot(counts,centered))
    totals,observed_x = np.array(totals),np.array(observed_x)
    log_probabilities = np.full_like(probabilities,-np.inf)
    np.log(probabilities,out=log_probabilities,where=probabilities>0)

    @lru_cache(maxsize=8192)
    def log_relative(beta):
        delta = beta-mode
        shifts = delta*centered_x
        if np.max(np.abs(shifts)) < .5:
            log_z = np.log1p(np.sum(probabilities*np.expm1(shifts),axis=1))
        else:
            log_z = logsumexp(log_probabilities+shifts,axis=1)
        return float(-.5*delta*(beta+mode)/prior_sd**2 +
                     np.sum(delta*observed_x-totals*log_z))

    posterior = Posterior(mode,1/math.sqrt(information),log_relative)
    posterior.normalizer, error = quad(posterior.density,-np.inf,np.inf,epsabs=1e-8,epsrel=1e-8)
    mean_z = quad(lambda z:z*posterior.density(z),-np.inf,np.inf,epsabs=1e-8,epsrel=1e-8)[0]/posterior.normalizer
    variance_z = quad(lambda z:(z-mean_z)**2*posterior.density(z),-np.inf,np.inf,epsabs=1e-8,epsrel=1e-8)[0]/posterior.normalizer
    lower,upper = -12.0,12.0
    while posterior.cdf(lower) > .025:
        lower *= 2
    while posterior.cdf(upper) < .975:
        upper *= 2
    interval = [posterior.center+posterior.scale*root_scalar(
        lambda z:posterior.cdf(z)-q,bracket=(lower,upper),method='brentq',xtol=1e-9).root
        for q in (.025,.975)]
    relative_error = error/posterior.normalizer
    if not math.isfinite(relative_error) or relative_error > 1e-6:
        raise ValueError('Posterior integration did not reach the required accuracy')
    result = dict(prior='Normal(0, prior_sd)',prior_sd=prior_sd,
                  posterior_mode=mode,posterior_mean=float(mode+posterior.scale*mean_z),
                  posterior_sd=float(posterior.scale*math.sqrt(variance_z)),
                  credible_interval_95=interval,
                  probability_beta_positive=float(1-posterior.cdf(-mode/posterior.scale)),
                  integration_method='scipy.integrate.quad; quad_vec for predictions',
                  normalization_relative_error=float(relative_error),
                  numpy_version=np.__version__,scipy_version=scipy.__version__)
    return posterior,result


def posterior_shares(group, posterior):
    """Integrate normalized destination probabilities over the posterior."""
    base = np.log([r['baseline_share'] for r in group])
    x = np.array([r['x'] for r in group])
    values,error = quad_vec(lambda z:softmax(base+(posterior.center+posterior.scale*z)*x)*posterior.density(z),
                            -np.inf,np.inf,epsabs=1e-8,epsrel=1e-8)
    if error/posterior.normalizer > 1e-6:
        raise ValueError('Prediction integration did not reach the required accuracy')
    return (values/posterior.normalizer).tolist()


def run(migration, rents_path, output, prior_sd=.1):
    if output.exists():
        raise ValueError(f'Result folder already exists: {output}. Choose another --run-name.')
    basis = 'approximate_move_year'
    baseline_years = available_baseline_years(migration, basis)
    flows = read_migration(migration, (*baseline_years, 2020, 2021), basis)
    groups = make_baseline(flows, read_rents(rents_path), baseline_years)
    training = {2020: {(o,d):v for (y,o,d),v in flows.items() if y == 2020}}
    test = {(o,d):v for (y,o,d),v in flows.items() if y == 2021}
    mle = fit_poisson(groups, training)
    distribution, posterior = fit_posterior(groups, training, prior_sd)
    ordinary_routes, _ = evaluate(groups, test, mle['beta_per_100_usd'], 2021)
    routes, states = evaluate(groups, test, 0, 2021,
                              share_predictor=lambda group: posterior_shares(group, distribution))
    for row, ordinary in zip(routes, ordinary_routes):
        for key in list(row):
            if 'rent_' in key and key != 'rent_gap_2019_usd':
                row[key.replace('rent_', 'bayesian_')] = row.pop(key)
        row['ordinary_rent_model_share'] = ordinary['rent_model_share']
        row['ordinary_rent_absolute_error_pp'] = ordinary['rent_absolute_error_pp']
    for row in states:
        row['bayesian_mae_pp'] = row.pop('rent_mae_pp')
        if row['winner'] == 'rent':
            row['winner'] = 'bayesian'
    predictions = []
    for origin, group in groups.items():
        bayes = posterior_shares(group, distribution)
        ordinary = shares(group, mle['beta_per_100_usd'])
        predictions.extend(dict(year=2021, origin=origin, destination=r['destination'],
                                baseline_share=r['baseline_share'], ordinary_rent_model_share=p,
                                bayesian_model_share=b) for r,p,b in zip(group,ordinary,bayes))
    add_period_columns(predictions, basis)
    add_period_columns(routes, basis)
    n = len(routes)
    bmae = sum(r['baseline_absolute_error_pp'] for r in routes) / n
    ordinary_mae = sum(r['ordinary_rent_absolute_error_pp'] for r in routes) / n
    bayes_mae = sum(r['bayesian_absolute_error_pp'] for r in routes) / n
    summary = dict(run_id=output.name, year_basis=basis, baseline_years=list(baseline_years),
                   training_years=[2020], test_year=2021, test_irs_filing_period=filing_period(2021,basis),
                   rent_year=2019, posterior=posterior, ordinary_fit=mle, evaluated_routes=n,
                   baseline_mae_pp=bmae, ordinary_rent_mae_pp=ordinary_mae, bayesian_mae_pp=bayes_mae,
                   bayesian_relative_mae_reduction_pct=100*(bmae-bayes_mae)/bmae,
                   states_bayesian_better=sum(r['winner']=='bayesian' for r in states),
                   states_baseline_better=sum(r['winner']=='baseline' for r in states),
                   migration_input_sha256=hashlib.sha256(migration.read_bytes()).hexdigest(),
                   rent_input_sha256=hashlib.sha256(rents_path.read_bytes()).hexdigest())
    output.mkdir(parents=True)
    write_csv(output/'predictions_2021.csv', predictions)
    write_csv(output/'evaluation_routes_2021.csv', routes)
    write_csv(output/'evaluation_states_2021.csv', states)
    grid = np.linspace(distribution.center-8*distribution.scale,distribution.center+8*distribution.scale,501)
    write_csv(output/'coefficient_posterior.csv',
              [dict(beta_per_100_usd=float(beta),posterior_density=float(
                  math.exp(distribution.log_relative(beta))/(distribution.scale*distribution.normalizer)))
               for beta in grid])
    write_csv(output/'migration_model_inputs.csv', add_period_columns([
        dict(year=y,origin=o,destination=d,count=v) for (y,o,d),v in sorted(flows.items())],basis))
    write_csv(output/f'baseline_shares_{min(baseline_years)}-{max(baseline_years)}.csv',
              [dict(origin=o,destination=r['destination'],baseline_pooled_count=r['baseline_count'],
                    baseline_share=r['baseline_share']) for o,g in groups.items() for r in g])
    (output/'model_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    interval = posterior['credible_interval_95']
    write_report(output/'RESULTS.md', 'bayesian_results.md',
                 baseline_start=min(baseline_years), baseline_end=max(baseline_years),
                 baseline_mae=bmae, ordinary_mae=ordinary_mae, bayesian_mae=bayes_mae,
                 reduction=summary['bayesian_relative_mae_reduction_pct'],
                 states_better=summary['states_bayesian_better'], routes=n, prior_sd=prior_sd,
                 posterior_mean=posterior['posterior_mean'], lower=interval[0], upper=interval[1],
                 probability_positive=posterior['probability_beta_positive'],
                 integration_error=posterior['normalization_relative_error'])
    print(f'Bayesian results saved to {output}')
    print(f'Average route error: historical {bmae:.6f}; ordinary rent {ordinary_mae:.6f}; Bayesian rent {bayes_mae:.6f} percentage points')
    print(f'95% credible interval for the rent coefficient: {interval[0]:.6f} to {interval[1]:.6f}')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--migration',type=Path,default=PROCESSED['state_flows']/'state_to_state_2017-2023.csv')
    parser.add_argument('--rents',type=Path,default=DEFAULT_RENTS)
    parser.add_argument('--run-name',default='iteration_03_scipy')
    parser.add_argument('--prior-sd',type=float,default=.1)
    args = parser.parse_args()
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in ('.','..'):
        parser.error('--run-name must be a simple folder name')
    try:
        run(args.migration,args.rents,MODELS/'bayesian'/args.run_name,args.prior_sd)
    except (OSError,ValueError) as exc:
        parser.exit(1,f'Error: {exc}\n')

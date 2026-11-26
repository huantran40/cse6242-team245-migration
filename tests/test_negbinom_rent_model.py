"""Check NB2 gradients, dispersion, simulated recovery, and route scoring."""
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import check_grad
from scipy.stats import nbinom

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from model_rent_migration import shares
from model_rent_migration_negbinom import (
    fit_negbinom, likelihood, marginal_scores, prepare_training,
)


class NegativeBinomialTests(unittest.TestCase):
    def example(self):
        return {'CA':[dict(origin='CA',destination=d,baseline_share=p,x=x)
                      for d,p,x in [('TX',.2,3),('UT',.3,1),('NY',.5,-2)]]}

    def test_gradient_matches_numerical_derivative(self):
        counts = {('CA','TX'):120,('CA','UT'):None,('CA','NY'):80}
        observations = prepare_training(self.example(),{2020:counts})
        error = check_grad(lambda p:likelihood(p,observations)[0],
                           lambda p:likelihood(p,observations)[1],np.array([.1,np.log(.15)]))
        self.assertLess(error,1e-3)

    def test_nb2_mean_and_variance(self):
        mu,alpha = 500,.15
        shape = 1/alpha
        mean,variance = nbinom.stats(shape,shape/(shape+mu),moments='mv')
        self.assertAlmostEqual(mean,mu,places=9)
        self.assertAlmostEqual(variance,mu+alpha*mu**2,places=7)

    def test_missing_destinations_use_same_observed_total(self):
        groups = self.example()
        counts = {('CA','TX'):12,('CA','UT'):None,('CA','NY'):4}
        observed = [groups['CA'][0],groups['CA'][2]]
        mu = 16*np.array(shares(observed,.1))
        expected = np.mean(nbinom.logpmf([12,4],10,10/(10+mu)))
        self.assertAlmostEqual(marginal_scores(groups,counts,.1,'negative_binomial',.1),expected,places=10)

    def test_simulated_parameter_recovery(self):
        group = [dict(origin='CA',destination=str(i),baseline_share=.05,x=float(x))
                 for i,x in enumerate(np.linspace(-3,3,20))]
        groups = {'CA':group}
        rng = np.random.default_rng(245)
        mean = 10000*np.array(shares(group,.13))
        training = {}
        for year in range(60):
            counts = rng.negative_binomial(1/.12,(1/.12)/(1/.12+mean))
            training[year] = {('CA',r['destination']):int(v) for r,v in zip(group,counts)}
        fitted = fit_negbinom(groups,training)
        self.assertAlmostEqual(fitted['beta_per_100_usd'],.13,delta=.04)
        self.assertAlmostEqual(fitted['alpha'],.12,delta=.04)
        self.assertLess(fitted['max_absolute_gradient'],1e-4)

    def test_rejects_fractional_counts(self):
        with self.assertRaises(ValueError):
            prepare_training(self.example(),{2020:{('CA','TX'):1.5,('CA','UT'):2,('CA','NY'):3}})


if __name__=='__main__':
    unittest.main()

"""Check Dirichlet likelihoods, gradients, missingness, and parameter recovery."""
import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import check_grad
from scipy.stats import dirichlet_multinomial

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from model_rent_migration import shares
from model_rent_migration_dirichlet import (
    fit_dirichlet, heldout_log_score, likelihood, prepare_observations,
)


class DirichletRentTests(unittest.TestCase):
    def example(self):
        return {'CA':[dict(origin='CA',destination=d,baseline_share=p,x=x)
                      for d,p,x in [('TX',.2,3),('UT',.3,1),('NY',.5,-2)]]}

    def test_gradient_matches_numerical_derivative(self):
        groups = self.example()
        counts = {('CA','TX'):120,('CA','UT'):None,('CA','NY'):80}
        observations = prepare_observations(groups,counts)
        error = check_grad(lambda p:likelihood(p,observations)[0],
                           lambda p:likelihood(p,observations)[1],np.array([.1,np.log(50)]))
        self.assertLess(error,1e-3)

    def test_missing_destinations_retain_subset_concentration(self):
        groups = self.example()
        counts = {('CA','TX'):12,('CA','UT'):None,('CA','NY'):4}
        p = np.array(shares(groups['CA'],.1))
        expected = dirichlet_multinomial.logpmf([12,4],50*p[[0,2]],16)
        self.assertAlmostEqual(heldout_log_score(groups,counts,.1,50),expected,places=10)

    def test_recovers_overdispersed_simulation(self):
        groups = self.example()
        rng = np.random.default_rng(245)
        probabilities = np.array(shares(groups['CA'],.17))
        training = {}
        for year in range(100):
            counts = rng.multinomial(1000,rng.dirichlet(30*probabilities))
            training[year] = {('CA',row['destination']):int(value)
                              for row,value in zip(groups['CA'],counts)}
        fitted = fit_dirichlet(groups,training)
        self.assertAlmostEqual(fitted['beta_per_100_usd'],.17,delta=.04)
        self.assertAlmostEqual(fitted['concentration'],30,delta=10)
        self.assertLess(fitted['max_absolute_gradient'],1e-3)

    def test_rejects_fractional_counts(self):
        with self.assertRaises(ValueError):
            prepare_observations(self.example(),{('CA','TX'):1.5,('CA','UT'):2,('CA','NY'):3})


if __name__=='__main__':
    unittest.main()

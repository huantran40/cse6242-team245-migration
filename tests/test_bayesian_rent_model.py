"""Check posterior integration, regularization, and destination normalization."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from model_rent_migration import fit_poisson, shares
from model_rent_migration_bayesian import fit_posterior, posterior_shares


class BayesianRentTests(unittest.TestCase):
    def example(self, total=1_000_000):
        group = [dict(origin='CA',destination=d,baseline_share=p,x=x)
                 for d,p,x in [('TX',.2,3),('UT',.3,1),('NY',.5,-2)]]
        counts = {('CA',r['destination']):total*p for r,p in zip(group,shares(group,.17))}
        return {'CA':group}, {2020:counts}

    def test_constant_predictor_returns_normal_prior(self):
        groups, training = self.example()
        for row in groups['CA']:
            row['x'] = 0
        posterior, result = fit_posterior(groups,training)
        self.assertAlmostEqual(result['posterior_mean'],0,places=10)
        self.assertAlmostEqual(result['posterior_sd'],.1,places=9)
        self.assertAlmostEqual(result['credible_interval_95'][0],-.196,delta=.002)
        self.assertLess(result['normalization_relative_error'],1e-6)

    def test_large_training_sample_matches_likelihood_fit(self):
        groups, training = self.example()
        posterior, result = fit_posterior(groups,training)
        fitted = fit_poisson(groups,training)['beta_per_100_usd']
        self.assertAlmostEqual(result['posterior_mean'],fitted,places=4)
        predicted = posterior_shares(groups['CA'],posterior)
        self.assertAlmostEqual(sum(predicted),1,places=12)
        self.assertTrue(all(0 < p < 1 for p in predicted))

    def test_stronger_prior_shrinks_small_sample_effect(self):
        groups, training = self.example(total=10)
        _,weak = fit_posterior(groups,training,prior_sd=1)
        _,strong = fit_posterior(groups,training,prior_sd=.05)
        self.assertLess(abs(strong['posterior_mean']),abs(weak['posterior_mean']))


if __name__ == '__main__':
    unittest.main()

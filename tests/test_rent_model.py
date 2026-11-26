"""Model checks for known-coefficient recovery, holdout separation, and missingness."""
import math
import csv
import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from model_rent_migration import fit_poisson, shares, evaluate, make_baseline, read_migration, filing_period, STATES, available_baseline_years


class RentModelTests(unittest.TestCase):
    def synthetic(self):
        group = [dict(origin='CA',destination=d,baseline_share=p,x=x,rent_gap_2019_usd=x*100)
                 for d,p,x in [('TX',.2,3),('UT',.3,1),('NY',.5,-2)]]
        truth=.17
        counts={('CA',r['destination']):1_000_000*p for r,p in zip(group,shares(group,truth))}
        return {'CA':group},counts,truth

    def test_known_coefficient_and_holdout_separation(self):
        groups,counts,truth=self.synthetic()
        fit=fit_poisson(groups,{2021:counts})
        self.assertAlmostEqual(fit['beta_per_100_usd'],truth,places=9)
        altered_test={('CA',r['destination']):v*1.3 for r,v in zip(groups['CA'],[900,90,10])}
        evaluate(groups,altered_test,fit['beta_per_100_usd'])
        self.assertEqual(fit,fit_poisson(groups,{2021:counts}))

    def test_subset_evaluation_normalizes_both_models(self):
        groups,counts,_=self.synthetic()
        test=dict(counts);test[('CA','UT')]=None
        rows,_=evaluate(groups,test,.17)
        self.assertEqual(len(rows),2)
        for field in ('baseline_share','rent_model_share','actual_share'):
            self.assertAlmostEqual(sum(r[field] for r in rows),1)
        self.assertTrue(all(r['rent_absolute_error_pp']<1e-10 for r in rows))

    def test_two_training_years_keep_separate_destination_sets(self):
        groups,_,truth=self.synthetic()
        first=groups['CA'][:2]
        second=groups['CA']
        annual={2020:{('CA',r['destination']):10000*p for r,p in zip(first,shares(first,truth))},
                2021:{('CA',r['destination']):30000*p for r,p in zip(second,shares(second,truth))}}
        fitted=fit_poisson(groups,annual)
        self.assertAlmostEqual(fitted['beta_per_100_usd'],truth,places=9)
        self.assertEqual(fitted['training_route_years'],5)
        self.assertEqual(fitted['training_origin_years'],2)
        self.assertEqual(fitted['training_years'],[2020,2021])

    def test_approximate_year_mapping_retains_filing_period(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'flows.csv'
            path.write_text('year,origin,destination,count\n2018,CA,TX,10\n2023,CA,TX,20\n')
            flows=read_migration(path,(2017,2022),'approximate_move_year')
            self.assertEqual(flows[(2017,'CA','TX')],10)
            self.assertEqual(flows[(2022,'CA','TX')],20)
            self.assertEqual(filing_period(2022,'approximate_move_year'),
                dict(irs_origin_filing_year=2022,irs_destination_filing_year=2023))
            with self.assertRaises(ValueError):
                read_migration(path,(2017,2022),'destination_filing_year')

    def test_zero_coefficient_equals_baseline(self):
        groups,_,_=self.synthetic()
        baseline=groups['CA']
        for row,share in zip(baseline,shares(baseline,0)):
            self.assertAlmostEqual(row['baseline_share'],share)

    def test_all_available_pre_covid_years_are_pooled(self):
        years=(2016,2017,2018,2019)
        flows={(y,o,d):100 for y in years for o in STATES for d in STATES if o!=d}
        flows[(2016,'CA','TX')]=500
        groups=make_baseline(flows,{s:1000 for s in STATES},years)
        tx=next(r for r in groups['CA'] if r['destination']=='TX')
        self.assertEqual(tx['baseline_count'],800)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'flows.csv'
            path.write_text('year,origin,destination,count\n'+''.join(
                f'{year},CA,TX,100\n' for year in range(2017,2024)))
            self.assertEqual(available_baseline_years(path),years)

    def test_missing_baseline_is_not_imputed_as_zero(self):
        flows={(y,o,d):100 for y in (2017,2018,2019) for o in STATES for d in STATES if o!=d}
        flows[(2018,'CA','UT')]=None
        rents={state:1000 for state in STATES}
        groups=make_baseline(flows,rents)
        self.assertNotIn('UT',[r['destination'] for r in groups['CA']])
        self.assertAlmostEqual(sum(r['baseline_share'] for r in groups['CA']),1)


if __name__=='__main__':
    unittest.main()

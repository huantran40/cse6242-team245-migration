# Bayesian rent-model experiment

Baseline: approximate moving years 2016–2019.
Train on 2020; predict 2021 (IRS 2021–2022). Rents are ACS 2019 median gross rents.
Approximate moving year means destination filing year minus one, not a known move date.

| Model | Average route-share error, percentage points |
| --- | ---: |
| Historical baseline | 0.184138288 |
| Ordinary rent model | 0.179086349 |
| Bayesian rent model | 0.179086349 |

The Bayesian model reduces baseline error by 2.744%
and has lower error for 29 of 51 origins, across 2,538 routes.
Shares are averaged over the coefficient posterior, including normalization for
each coefficient value. Test counts do not enter fitting or the prediction file.
Evaluation renormalizes every model to the same observed test destinations.
Predicted counts use observed outbound totals; overall departures are not forecast.

## Posterior and prior

The coefficient prior is Normal(0, 0.1). With the default SD of 0.1,
the central 95% prior range corresponds approximately to route-weight multipliers
of 0.82–1.22 per $100 of monthly rent savings. This is an illustrative regularizing
prior, selected without optimizing test performance. It is not externally estimated.

Posterior mean coefficient: 0.017981852 per $100.
95% credible interval: [0.017654291, 0.018307777].
Posterior probability of a positive coefficient: 1.00000000.
Positive coefficients favor cheaper destinations relative to historical preferences.

The one-dimensional posterior uses the same conditional multinomial likelihood
as the profiled Poisson model, multiplied by a normal prior. Numerical integration
uses 2,001 grid points, checks the tails, and compares integration resolution.
No MCMC chains or extra dependencies are required. The coefficient grid exports
normalized integration weights, not a random sample or probability density.

## Limits

Credible intervals describe coefficient uncertainty **under this model**. They do
not include uncertain historical shares, rent sampling error, household clustering,
year-to-year shocks, or model misspecification. Treating millions of individuals
as multinomial observations can produce very narrow intervals. These are not
prediction intervals for actual future migration or evidence of causation.
This experiment has one shared coefficient, not state-specific hierarchical effects.

This is a documented exploratory iteration after earlier test outcomes were viewed.
The 2021 target does not use the IRS 2022–2023 matching-method break, although
filing-address timing, suppression, and coverage still limit interpretation.

## Reproduction and removal

From the project root, run:
`python3 src/model_rent_migration_bayesian.py --run-name iteration_03_reproduction`

Remove src/model_rent_migration_bayesian.py, tests/test_bayesian_rent_model.py,
and data/processed/models/bayesian/ to remove the experiment. Its results are
not written to the shared SQLite database. The ordinary model does not import
the Bayesian script. The dedicated documentation is reports/iterations/bayesian/.

Method reference: [Stan guide to posterior prediction](https://mc-stan.org/docs/stan-users-guide/posterior-prediction.html).

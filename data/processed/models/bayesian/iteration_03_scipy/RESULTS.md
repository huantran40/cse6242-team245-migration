# Bayesian rent-model evaluation: 2021

Historical baseline: approximate 2016–2019 moving years.
Train on 2020; test on 2021, using the IRS 2021–2022 comparison.
Rents are ACS 2019 median gross rents.

| Model | Average route-share error, percentage points |
| --- | ---: |
| Historical baseline | 0.184138288 |
| Ordinary rent model | 0.179086349 |
| Bayesian rent model | 0.179086349 |

The Bayesian model reduces baseline error by **2.7436%**, with lower
error for 29 of 51 origins across 2,538 routes.

## Posterior

The rent coefficient prior is Normal(0, 0.1). The default SD of 0.1 gives
an approximate central 95% prior weight-multiplier range of 0.82–1.22 per $100.
This illustrative regularizing prior was not chosen to optimize test performance.

- Posterior mean coefficient per $100: 0.017981852.
- Equal-tailed 95% credible interval: [0.017655128, 0.018308608].
- Estimated probability of a positive coefficient: 1.000000.
- Estimated relative integration error: 2.75e-09.

SciPy integrates a shared coefficient with a conditional multinomial likelihood,
equivalent to the ordinary model's profiled Poisson likelihood. Adaptive quadrature
uses scipy.integrate.quad for moments and probabilities and quad_vec for
destination shares. SciPy's Brent solver locates the mode and credible interval.
There are no random samples or MCMC chains. The exported coefficient CSV contains
posterior density values for plotting, not integration weights or random draws.

## Interpretation

Test counts are excluded from fitting and from the prediction file. Evaluation
renormalizes all models to the same observed destinations. Predicted counts use
observed outbound totals and do not forecast total departures.

The credible interval covers coefficient uncertainty under the assumed model.
It excludes uncertain historical shares, rent sampling error, household clustering,
year-to-year shocks, and omitted predictors. Millions of observations can make
the interval very narrow. It is not an interval for future flows or evidence of
causation. No hierarchical state effects are fitted.

The previous-year convention approximates move timing. This target precedes the
IRS 2022–2023 matching-method break. The study remains an exploratory iteration
after earlier outcomes were inspected.

The Bayesian experiment writes only to its own output folder, never SQLite.
See reports/iterations/bayesian/README.md for reproduction and removal.

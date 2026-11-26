# Negative binomial rent model

Historical baseline: approximate moving years 2016–2019.
Train on 2020; predict 2021 (IRS 2021–2022). Rents remain ACS 2019 median gross rents.

| Model | Average route-share error, percentage points |
| --- | ---: |
| Historical baseline | 0.184138288 |
| Ordinary rent model | 0.179086349 |
| Dirichlet-multinomial rent model | 0.179009133 |
| Negative binomial rent model | 0.179066650 |

The negative binomial model reduces historical-baseline error by 2.7543%.
It has lower error than the baseline for 29 origins and lower
error than the ordinary rent model for 33 origins, out of 51.
The comparison covers 2,538 reported routes.

## Specification

Mean shares retain the historical offset and rent adjustment:
`p = softmax(log(historical_share) + beta * rent_gap / 100)`.
Expected route counts are `mu = observed_outbound_total * p`.
SciPy fits beta and a shared NB2 dispersion by maximum likelihood using 2020.

- Rent coefficient per $100 monthly savings: 0.017938410.
- NB2 dispersion alpha: 0.014746395.
- Variance: `mu + alpha * mu**2`.

The expected counts sum to the known origin total. The independent negative
binomial count distribution does not force simulated counts to sum to that total;
it can also assign positive probability to counts exceeding an origin's total.
This is an NB2 likelihood with a normalized mean, rather than a standard log-linear
NB2 regression with freely estimated origin intercepts. It retains the same
two-parameter comparison structure as the Dirichlet experiment.

## Evaluation

The prediction file excludes test counts. All models use identical reported
test routes with normalized shares. Count means use observed outbound totals;
this is not a forecast of overall departures. Suppressed counts remain unknown.

`model_comparison.csv` reports mean marginal count log probability per route;
higher is better. Poisson uses route count probabilities, NB2 uses negative
binomial probabilities, and Dirichlet-multinomial uses its beta-binomial route
marginals. These scores assess individual route distributions and are not the
joint allocation log scores per origin exported by the Dirichlet experiment.
Marginal scores do not assess the dependence between destination counts.

The historical negative binomial benchmark separately fits dispersion with beta
fixed at zero. Existing Dirichlet results are included only if their years and
input hashes match. The new script does not import or depend on Dirichlet code.

## Limits and reproduction

There is one training year, a shared rent coefficient, and a shared dispersion.
No confidence or credible intervals are calculated. Rent associations are not
causal, historical shares and rents are treated as fixed, and test outcomes have
already been inspected during development. Approximate moving years subtract
one from the IRS destination filing year and are not recorded move dates.

Run `python src/model_rent_migration_negbinom.py --run-name iteration_05_reproduction`
from the project root in the project environment. Existing folders are protected.
This experiment writes only separate files, never SQLite or previous outputs.

Method: [SciPy negative binomial distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nbinom.html).

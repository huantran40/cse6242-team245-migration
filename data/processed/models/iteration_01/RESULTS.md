# Rent-model evaluation: 2022

The **rent model** had the lower mean absolute route-share error.

| Metric | Historical baseline | Rent model |
| --- | ---: | ---: |
| Route mean absolute error (percentage points) | 0.200848 | 0.193437 |
| Equal-origin average MAE (percentage points) | 0.200916 | 0.193555 |
| Origins with lower MAE | 21 | 30 |

Rent-model route MAE reduction relative to baseline: 3.69%.
The comparison covers 2,539 routes across 51 origins.

The rent coefficient fitted on 2021 was 0.021630 per $100
of 2019 monthly rent savings (exp(beta) = 1.021866). This multiplier
applies to unnormalized route weights; final shares are normalized within origin.
It is not a causal estimate or a constant absolute percentage-point effect.

The baseline pools 2017–2019 counts. Rent uses ACS 2019 1-year median gross rent.
Model parameters use 2021 only. 2022 counts are reserved for evaluation and
conditional count predictions, not fitting or model selection. No 2020/2023 flows
are used. The test period is the 2021–2022 IRS filing comparison.

Suppressed/missing pre-period counts exclude a route from baseline support;
missing 2021 observations are omitted during training. Evaluation includes only
supported routes observed in 2022. Both predictions and observed shares are
normalized over exactly that same set within each origin. Counts conditional on
the observed supported outbound total are not forecasts of overall migration.
The coverage CSV lists every excluded route. See MODELING.md for equations,
source documentation, and limits. No causal COVID claim is made.

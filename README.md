# Interstate Migration

Process IRS migration data and compare historical migration patterns with rent-based predictions.

## Usage

Use Python 3.11 or newer. Run commands from the repository root after installing dependencies:

```bash
python -m pip install -r requirements.txt
```

## Migration data

```bash
python src/process_irs.py --geography both --start-year 2017 --end-year 2023
```

Input: IRS state and county outflow CSVs, downloaded or reused from `data/raw/state_flows/` and `data/raw/county_flows/`.

Output: `data/database/migration.sqlite3` and CSVs in `data/processed/state_flows/` and `data/processed/county_flows/`.

CSV columns: `year,origin,destination,count`. Year means destination filing year. Count means individuals. State identifiers are postal abbreviations. County identifiers are five-digit FIPS codes. Blank counts are suppressed or unavailable.

Add `--export-only` to export from the existing database without downloading or ingesting data.

## County labels

```bash
python src/build_county_lookup.py
```

Input: Migration database, `config/county_city_overrides.csv`, CountyAtlas county records, and Census 2023 population estimates. Reference downloads are cached in `data/raw/geography/`.

Output: `county_lookup.csv` and `county_lookup_audit.json` in `data/processed/geography/`, plus the database's `county_lookup` table.

## State rents

```bash
python src/download_state_rents.py
```

Input: Census ACS 2019 median gross rent data, downloaded or reused from `data/raw/rent/acs_2019/`.

Output: `state_rents_2019.csv` and `rent_sources.json` in `data/processed/rent/`.

## Migration models

All models use `data/processed/state_flows/state_to_state_2017-2023.csv`, `data/processed/rent/state_rents_2019.csv`, and their templates in `data/logs/templates/`.

The default baseline pools all available pre-2020 years. Models train on 2020 and predict 2021. These are approximate moving years, calculated as destination filing year minus one. Predicted counts use observed outbound totals.

Run the models separately:

```bash
python src/model_rent_migration.py
python src/model_rent_migration_bayesian.py
python src/model_rent_migration_dirichlet.py
python src/model_rent_migration_negbinom.py
```

| Script | Model | Output folder under data/processed/models/ |
| --- | --- | --- |
| model_rent_migration.py | Poisson | iteration_03_scipy/ |
| model_rent_migration_bayesian.py | Bayesian | bayesian/iteration_03_scipy/ |
| model_rent_migration_dirichlet.py | Dirichlet-multinomial | dirichlet/iteration_04/ |
| model_rent_migration_negbinom.py | Negative binomial | negbinom/iteration_05/ |

Each writes prediction and evaluation CSVs, `model_results.json`, and `RESULTS.txt`. Bayesian output also includes coefficient posterior densities. Dirichlet output includes dispersion statistics.

The Poisson script also writes `data/processed/rent/state_rent_gaps_2019.csv` and stores rents, rent gaps, predictions, and evaluations in SQLite. The negative binomial script optionally reads the Dirichlet model's results for comparison.

Use `--run-name NAME` to select a new output folder when rerunning a model.

`src/project_paths.py` supplies shared folder paths based on the repository location. It has no data inputs or generated files.

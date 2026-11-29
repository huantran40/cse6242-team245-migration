# Interstate Migration

Predict IRS state-to-state migration with separate pre-COVID and post-COVID random forests.

## Requirements

Python 3.12 or newer. Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Visualization

```bash
python -m http.server 8765
```

Open http://localhost:8765/. Both models predict migration after the COVID era using the same 2023 inputs. Select between pre-COVID and post-COVID models. Select a state, set the flow threshold, choose a model, and choose a height variable. CTRL+drag a state to change its rent or population value and see how predictions change. Reset buttons restore defaults. These are scenario predictions without a forecast year.

The prepared visualization files are included in `data/processed/visualization/`. No preparation or model training is needed to view the app.

## Modeling

```bash
python src/prepare_model_data.py
python src/model_random_forest.py --run-name random_forest_02
python src/prepare_visualization.py --model-run random_forest_02
```

Use a new run name each time. The final command replaces the visualization files with predictions from that run. To regenerate them from the included models, use `python src/prepare_visualization.py --model-run random_forest`.

Pre-COVID: 2016-2019. Post-COVID: 2020-2023. Years approximate moves using destination filing year minus one. Counts represent individuals on matched tax returns.

Predictors: rent gap, origin population, destination population, distance, shared border. Rents and populations match the approximate year. The 2020 rents are experimental ACS estimates.

### Inputs and outputs

| Script | Inputs | Outputs |
| --- | --- | --- |
| `process_irs.py` | IRS state or county outflows | `data/database/migration.sqlite3` and flow CSVs in `data/processed/state_flows/` or `data/processed/county_flows/` |
| `download_state_rents.py` | Census rent files | `data/processed/rent/state_rents_2016-2023.csv` |
| `prepare_model_data.py` | IRS flows and Census predictors | `data/processed/state_flows/model_panel_2016-2023.csv` and rent, population, geography CSVs |
| `model_random_forest.py` | Model panel | Models, predictions, grid scores, and importance under `data/processed/models/<run-name>/` and `data/logs/<run-name>.txt` |
| `prepare_visualization.py` | Saved forests and latest prepared state predictors | Prediction JSON and compressed browser models in `data/processed/visualization/` |
| `build_county_lookup.py` | County references, overrides, database | `data/processed/geography/county_lookup.csv` and database table |
| `project_paths.py` | Repository location | Shared paths and predictor names |

Scripts are under `src/`. Paths are resolved from the script location. Models are saved as `pre/model.joblib` and `post/model.joblib`, each with `model.json`. The included models are in `data/processed/models/random_forest/`.

County-to-county data is collected but currently unused in the web application. An archived page exists in `archive/index_archived_1.html`.

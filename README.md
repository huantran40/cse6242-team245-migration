# Interstate Migration

Predict IRS state-to-state migration with separate pre-COVID and post-COVID random forests.

## Run

Python 3.12 or newer. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python src/prepare_model_data.py
python src/model_random_forest.py --run-name random_forest_02
```

Pre-COVID: 2016-2019. Post-COVID: 2020-2023. Years approximate moves using destination filing year minus one. Counts represent individuals on matched tax returns.

Predictors: rent gap, origin population, destination population, distance, shared border. Rents and populations match the approximate year. The 2020 rents are experimental ACS estimates.

## Inputs and outputs

| Script | Inputs | Outputs |
| --- | --- | --- |
| `process_irs.py` | IRS state or county outflows | SQLite database and flow CSVs |
| `download_state_rents.py` | Census rent files | Annual state rent CSV |
| `prepare_model_data.py` | IRS flows and Census predictors | `data/processed/state_flows/model_panel_2016-2023.csv` and predictor CSVs |
| `model_random_forest.py` | Model panel | Models, predictions, grid scores, and importance under `data/processed/models/<run-name>/` and `data/logs/<run-name>.txt` |
| `prepare_visualization.py` | Saved forests and latest prepared state predictors | Prediction JSON and compressed browser models in `data/processed/visualization/` |
| `build_county_lookup.py` | County references, overrides, database | County lookup CSV and database table |
| `project_paths.py` | Repository location | Shared paths |

Scripts are under `src/`. Models are saved as `pre/model.joblib` and `post/model.joblib`, each with `model.json`. The included models are in `data/processed/models/random_forest/`. Each run needs a new name.

County files are retained. The archived page is `index_archived_1.html`.

## Visualization

```bash
python src/prepare_visualization.py
python -m http.server 8765
```

Open `http://localhost:8765/`. Both models start with the same latest prepared inputs. Select a state, set the flow threshold, choose a model, and choose a height variable. Ctrl-drag a state to change its rent or population. The value field provides the same edit by keyboard. Reset buttons restore the baseline. These are model scenarios without a forecast year. Use `--model-run NAME` to export another saved model run.

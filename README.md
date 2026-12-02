# hour-detective

A Baseline model for haggle to predict `hours_spent` on projects

## What it Does :
- Trains a 6 model ensemble on 
`log1p(hours_spent)` using 5fold StratefiedKFold across 3 seeds
models used :
- `LGBMRegressor`
- `XGBRegressor`
- `CatBoostRegressor`
- `HistGradientBoostRegressor`
- `SVR`
- `RidgeCV`

have many activity ratios like :  '`cmmits_per_active_day`, `active_day_ratio`, `active_days_per_author`, `commits_per_author`, `loc_per_author`, `non_max_per_author`, `in_single_day`, `small_effort_index`, `lines_per_active_day`, `lines_per_commit`< `total_churn_lines`  etc

-Fited ensemble weights on outof fold predictions with `scipy.optimize.minimize` converts back with `expm1` and clips predictions to `0.1` - `140.7`

## How to Run :
Put `train.csv` and `test.csv` in the project folder and run :

```bash
python predict.py
```

this creates `predictions.csv`.
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.svm import SVR
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostRegressor

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

drop_cols = ["project_id", "hours_spent",
"log_hours", "hours_bucket", "load_time_ms"]
X = train.drop(columns=drop_cols)
y = np.log1p(train["hours_spent"])
X_test = test.drop(columns=["project_id", "load_time_ms"])

for df in [X, X_test]:
    df["commits_per_active_day"] = df["num_commits"] / (df["active_commit_days"] + 1)
    df["active_day_ratio"] = df["active_commit_days"] / (df["project_span_days"] + 1)
    df["lines_per_active_day"] = df["lines_of_code"] / (df["active_commit_days"] + 1)
    df["lines_per_commit"] = df["lines_of_code"] / (df["num_commits"] + 1)
    df["total_churn_lines"] = df["lines_added_total"] + df["lines_deleted_total"]
    df["effort_score"] = (1 - df["pct_code_in_first_commit"].fillna(0)) * (1 - df["pct_generic_commit_msgs"].fillna(0))
    df["readme_density"] = df["readme_word_count"] / (df["readme_num_headings"] + 1)
    df["real_commits"] = df["num_commits"] * (1 - df["pct_generic_commit_msgs"].fillna(0))

cat_cols = list(X.select_dtypes(include=["object", "string"]).columns)
X[cat_cols] = X[cat_cols].fillna("missing").astype(str)
X_test[cat_cols] = X_test[cat_cols].fillna("missing").astype(str)
X_tree = X.copy()
X_test_tree = X_test.copy()
X_cb = X.copy()
X_test_cb = X_test.copy()
for c in cat_cols:
    X_cb[c] = X_cb[c].astype(object)
    X_test_cb[c] = X_test_cb[c].astype(object)

for c in cat_cols:
    cats = pd.CategoricalDtype(categories=pd.concat([X[c], X_test[c]]).unique())
    X_tree[c] = X_tree[c].astype(cats)
    X_test_tree[c] = X_test_tree[c].astype(cats)

num_cols = [c for c in X.columns if c not in cat_cols]
for c in num_cols:
    m = X[c].astype(float).median()
    use_log = X[c].min() >= 0 and X[c].max() > 5
    for d in [X, X_test]:
        d[c] = d[c].astype(float).fillna(m)
        if use_log:
            d[c] = np.log1p(d[c].clip(lower=0))

pre = ColumnTransformer([
      ("n", StandardScaler(), num_cols),
       ("c", OneHotEncoder(handle_unknown="ignore"), cat_cols)
         ])

preds_svr = np.zeros(len(X_test))
preds_lgb = np.zeros(len(X_test))
preds_xgb = np.zeros(len(X_test))
preds_cb = np.zeros(len(X_test))

oof_svr = np.zeros(len(X))
oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))

for seed in [42, 100, 2026]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

        for fold, (tr, va) in enumerate(skf.split(X,train["hours_bucket"])):
            svr = Pipeline([("p", pre), ("m", SVR(C=0.7, epsilon=0.1))])
            svr.fit(X.iloc[tr], y.iloc[tr])
            oof_svr[va] += svr.predict(X.iloc[va]) / 3
            preds_svr += svr.predict(X_test) / 15

            lgbm = lgb.LGBMRegressor(
                n_estimators=2000,
                learning_rate=0.02,
                num_leaves=18,
                min_child_samples=35,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.55,
                reg_alpha=1.5,
                reg_lambda=6.0,
                random_state=seed + fold,
                verbosity=-1
            )
            lgbm.fit(
                X_tree.iloc[tr], y.iloc[tr],
                eval_set=[(X_tree.iloc[va], y.iloc[va])],
                callbacks=[lgb.early_stopping(100,
                verbose=False)]
            )

            oof_lgb[va] += lgbm.predict(X_tree.iloc[va]) / 3
            preds_lgb += lgbm.predict(X_test_tree) / 15
            
            xgbm = xgb.XGBRegressor(
                n_estimators=2000,
                learning_rate=0.02,
                max_depth=4,
                min_child_weight=15,
                subsample=0.75,
                colsample_bytree=0.55,
                reg_alpha=1.5,
                reg_lambda=6.0,
                enable_categorical=True,
                tree_method="hist",
                early_stopping_rounds=100,
                random_state=seed + fold,
                n_jobs=-1
            )
            
            xgbm.fit(
                X_tree.iloc[tr], y.iloc[tr],
                eval_set=[(X_tree.iloc[va], y.iloc[va])],
                verbose=False
            )
            
            oof_xgb[va] += xgbm.predict(X_tree.iloc[va]) / 3
            preds_xgb += xgbm.predict(X_test_tree) / 15

            cb = CatBoostRegressor(
                iterations=2000,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=5.0,
                random_seed=seed + fold,
                verbose=0
            )
            
            cb.fit(
                X_cb.iloc[tr], y.iloc[tr],
                cat_features=cat_cols,
                eval_set=(X_cb.iloc[va], y.iloc[va]),
                early_stopping_rounds=100,
                verbose=False
            )
            preds_cb += cb.predict(X_test_cb) / 15

oof_blend = 0.35 * oof_lgb + 0.40 * oof_xgb +0.25 * oof_svr
for name, p in [("SVR", oof_svr), ("LGB", oof_lgb), ("XGB", oof_xgb), ("BLEND", oof_blend)]:
    print(name, round(np.sqrt(np.mean((y - np.clip(p, np.log1p(0.1), np.log1p(140.7))) ** 2)), 5))

preds_log = 0.30 * preds_cb + 0.25 * preds_lgb + 0.25 * preds_xgb + 0.20 * preds_svr
preds = np.expm1(preds_log)
preds = np.clip(preds, 0.1, 140.7)

sub = pd.DataFrame({"project_id":
test["project_id"], "hours_spent": preds})
sub.to_csv("predictions.csv", index=False)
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
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor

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
    a = df["num_commit_authors"].clip(lower=1)
    df["active_days_per_author"] = df["active_commit_days"] / a
    df["commits_per_author"] = df["num_commits"] / a
    df["loc_per_author"] = df["lines_of_code"] / a
    df["non_max_per_author"] = (df["lines_added_total"] - df["max_lines_in_one_commit"]).clip(lower=0) / a
    df["has_rewrites"] = (df["lines_deleted_total"] > 0).astype(int)
    df["is_single_day"] = (df["project_span_days"] == 0).astype(int)
    df["small_effort_index"] = np.log1p(df["active_days_per_author"]) + np.log1p(df["non_max_per_author"]) + np.log1p(df["loc_per_author"]) + np.log1p(df["lines_deleted_total"] / a)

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
       ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat_cols)
         ])

preds_svr = np.zeros(len(X_test))
preds_lgb = np.zeros(len(X_test))
preds_xgb = np.zeros(len(X_test))
preds_cb = np.zeros(len(X_test))
preds_ridge = np.zeros(len(X_test))
preds_hgb = np.zeros(len(X_test))

oof_svr = np.zeros(len(X))
oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
oof_cb = np.zeros(len(X))
oof_ridge = np.zeros(len(X))
oof_hgb = np.zeros(len(X))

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
                num_leaves=31,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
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
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.5,
                reg_lambda=5.0,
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
            oof_cb[va] += cb.predict(X_cb.iloc[va]) / 3
            preds_cb += cb.predict(X_test_cb) / 15

            ridge = Pipeline([("p", pre), ("m", RidgeCV(alphas=np.logspace(0, 3, 10)))])
            ridge.fit(X.iloc[tr], y.iloc[tr])
            oof_ridge[va] += ridge.predict(X.iloc[va]) / 3
            preds_ridge += ridge.predict(X_test) / 15

            hgb = HistGradientBoostingRegressor(
                learning_rate=0.03,
                max_iter=450,
                max_leaf_nodes=8,
                min_samples_leaf=60,
                l2_regularization=5.0,
                categorical_features="from_dtype",
                random_state=seed + fold,
            )

            hgb.fit(X_tree.iloc[tr], y.iloc[tr])
            oof_hgb[va] += hgb.predict(X_tree.iloc[va]) / 3
            preds_hgb += hgb.predict(X_test_tree) / 15

OOF = np.column_stack([oof_lgb, oof_xgb, oof_cb, oof_svr, oof_ridge, oof_hgb])
TEST = np.column_stack([preds_lgb, preds_xgb, preds_cb, preds_svr, preds_ridge, preds_hgb])
lo, hi = np.log1p(0.1), np.log1p(140.7)
def loss(w):
    return np.sqrt(np.mean((y - np.clip(OOF @ w, lo, hi)) ** 2))
w = minimize(loss, [1/6]*6, bounds=[(0, 1)]*6, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1}).x
preds_log = TEST @ w
preds = np.expm1(preds_log)
preds = np.clip(preds, 0.1, 140.7)

sub = pd.DataFrame({"project_id":
test["project_id"], "hours_spent": preds})
sub.to_csv("predictions.csv", index=False)
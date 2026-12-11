"""
Is LightGBM really faster than XGBoost?
=======================================
Benchmarks the tree-growth, sampling and regularising policies of XGBoost and
LightGBM on the same data.

Experiment 1 - speed vs accuracy on 120,000 training rows, six configurations.
Experiment 2 - does leaf-wise growth overfit when training data is small?

Reproducible: synthetic data, fixed random seeds, no downloads.
Outputs: bench_speed.csv and bench_overfit.csv (read by figs.py).
Runtime: about 3 minutes on a typical laptop.
"""
import os
import platform
import time

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# one seed everywhere, so every run produces the same data and models
SEED = 42  



# A synthetic binary classification problem: 200,000 x 50 features, 20 carry signal, 10 are combinations of those and 20 are noise. flip_y=0.05 randomly flips 5% of labels, so no model can be perfect; class_sep=0.8 makes the classes overlap a little.
X, y = make_classification(n_samples=200_000, n_features=50, n_informative=20,
                           n_redundant=10, flip_y=0.05, class_sep=0.8,
                           random_state=SEED)

# Split 60 / 15 / 25
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, random_state=SEED)

common = dict(n_estimators=2000, learning_rate=0.1, random_state=SEED, n_jobs=2)
EARLY_STOP = 50 

# Configurations
configs = {
    # Growth policies
    "XGBoost depth-wise": ("xgb", dict(tree_method="hist", grow_policy="depthwise",
                                       max_depth=6)),                 # XGBoost default
    "XGBoost loss-guide": ("xgb", dict(tree_method="hist", grow_policy="lossguide",
                                       max_leaves=63, max_depth=0)),  # leaf-wise in XGBoost; 0 = no depth limit
    "LightGBM leaf-wise": ("lgb", dict(num_leaves=63)),               # LightGBM default
    # Sampling policy: GOSS keeps large-gradient rows and samples the rest
    "LightGBM GOSS":      ("lgb", dict(num_leaves=63, data_sample_strategy="goss")),
    # Regularising policy
    "XGBoost DART":       ("xgb", dict(tree_method="hist", booster="dart", max_depth=6,
                                       rate_drop=0.1, n_estimators=300)),
    "LightGBM DART":      ("lgb", dict(num_leaves=63, boosting_type="dart",
                                       drop_rate=0.1, n_estimators=300)),
}

REPEATS = 3 

rows = []
for name, (lib, policy) in configs.items():
    params = {**common, **policy}  
    dart = "DART" in name
    times = []

    for _ in range(1 if dart else REPEATS):
        t0 = time.perf_counter() 

        if lib == "xgb":
            m = xgb.XGBClassifier(**params, eval_metric="auc",
                                  early_stopping_rounds=None if dart else EARLY_STOP)
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            # best_iteration is zero-based, so +1 gives the number of trees kept
            n_trees = params["n_estimators"] if dart else m.best_iteration + 1
        else:
            m = lgb.LGBMClassifier(**params, verbose=-1)  # verbose=-1 silences training logs
            callbacks = [] if dart else [lgb.early_stopping(EARLY_STOP, verbose=False)]
            m.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va, eval_metric="auc",
                  callbacks=callbacks)
            n_trees = params["n_estimators"] if dart else m.best_iteration_

        times.append(time.perf_counter() - t0)

    secs = float(np.median(times))
    # Accuracy is measured once, on the untouched test set
    auc = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
    rows.append(dict(config=name,
                     seconds=round(secs, 1),                    # median training time
                     seconds_min=round(min(times), 1),          # spread across repeats,
                     seconds_max=round(max(times), 1),          # to show timings are stable
                     trees=int(n_trees),
                     ms_per_tree=round(1000 * secs / n_trees, 1),  # fair speed comparison when
                                                                   # models stop at different points
                     test_auc=round(auc, 4)))
    print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv("bench_speed.csv", index=False)


# Use only 5,000 rows, split 50/50, so models have just 2,500 rows to learn from.
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X[:5000], y[:5000], test_size=0.5,
                                              random_state=SEED)

res = []
for leaves in [4, 8, 16, 32, 64, 128, 256, 512]:
    # A depth-d tree has at most 2^d leaves, so depth = log2(leaves) gives
    # XGBoost the same maximum tree size as LightGBM.
    depth = int(np.log2(leaves))
    models = [
        ("XGBoost depth-wise",
         xgb.XGBClassifier(tree_method="hist", max_depth=depth, n_estimators=300,
                           learning_rate=0.1, random_state=SEED, n_jobs=2)),
        # min_child_samples=5 lets LightGBM build small leaves, as it would on small data
        ("LightGBM leaf-wise",
         lgb.LGBMClassifier(num_leaves=leaves, min_child_samples=5, n_estimators=300,
                            learning_rate=0.1, random_state=SEED, n_jobs=2, verbose=-1)),
        # The same, but with a depth cap: LightGBM's built-in brake on overfitting
        ("LightGBM leaf-wise + max_depth",
         lgb.LGBMClassifier(num_leaves=leaves, max_depth=6, min_child_samples=5,
                            n_estimators=300, learning_rate=0.1, random_state=SEED,
                            n_jobs=2, verbose=-1)),
    ]
    for name, m in models:
        m.fit(Xs_tr, ys_tr)
        # Comparing train AUC with test AUC shows overfitting:
        # a high train score with a falling test score.
        res.append(dict(leaves=leaves, model=name,
                        train_auc=roc_auc_score(ys_tr, m.predict_proba(Xs_tr)[:, 1]),
                        test_auc=roc_auc_score(ys_te, m.predict_proba(Xs_te)[:, 1])))
    print(leaves, flush=True)  # progress indicator

pd.DataFrame(res).to_csv("bench_overfit.csv", index=False)

# Record versions and hardware, so results can be reported and compared fairly
print("\nxgboost", xgb.__version__, "| lightgbm", lgb.__version__, "|",
      platform.processor() or platform.machine(), "|", os.cpu_count(), "cores")
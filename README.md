# Is LightGBM really faster than XGBoost?

Code for the article *"Is LightGBM really faster than XGBoost? The policies behind the myth"*.

LightGBM is often described as "faster than XGBoost". This benchmark tests that claim by comparing the
**policies** each library uses, not the libraries as brands:

| Policy | What it controls | Settings compared |
| --- | --- | --- |
| Growth | Which leaf is split next | XGBoost depth-wise, XGBoost loss-guide, LightGBM leaf-wise |
| Sampling | Which rows each tree learns from | LightGBM GOSS |
| Regularising | Whether earlier trees are dropped | XGBoost DART, LightGBM DART |

## Results (AMD Ryzen 7000-series, both libraries limited to 2 threads)

| Policy | Training time (s) | Trees used | ms per tree | Test ROC AUC |
| --- | --- | --- | --- | --- |
| LightGBM GOSS | 2.9 | 163 | 18 | 0.9720 |
| LightGBM leaf-wise | 5.8 | 482 | 12 | 0.9723 |
| XGBoost depth-wise | 7.3 | 514 | 14 | 0.9724 |
| XGBoost loss-guide (leaf-wise) | 7.4 | 342 | 22 | 0.9725 |
| LightGBM DART | 17.1 | 300 | 57 | 0.9708 |
| XGBoost DART | 37.8 | 300 | 126 | 0.9518 |

Times are the median of 3 runs (DART: 1 run). Your timings will differ with hardware; accuracy figures
should match exactly, because all data and models use fixed seeds.

## Run it yourself

Requires [Miniforge](https://github.com/conda-forge/miniforge) (or any conda that can use conda-forge).

```bash
conda env create -f environment.yml
conda activate boosting
python bench.py   # about 3 minutes; writes bench_speed.csv and bench_overfit.csv
python figs.py    # writes fig1_growth_policies.png and fig2_leaves_auc.png
```

The data is synthetic (`sklearn.datasets.make_classification`, 200,000 rows, 50 features), so nothing
needs downloading.

## Files

| File | Purpose |
| --- | --- |
| `bench.py` | Runs both experiments: speed vs accuracy, and overfitting on small data |
| `figs.py` | Draws the two article figures |
| `environment.yml` | Conda environment (Python 3.12, XGBoost 3, LightGBM 4) |
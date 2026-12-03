# Falcon 9 landing outcomes and launch clustering

A Data Mining coursework project revisited as a reproducible study of Falcon 9 first-stage landing outcomes. It compares logistic regression and XGBoost against a majority-class baseline, and uses K-Means and PCA to explore launch configurations.

## Dataset audit

The supplied class export has 100 rows and 19 columns. Removing the export index and 10 duplicate records leaves **90 launches** from June 2010 to November 2020. There are 60 successful outcomes (Class 1) and 30 other outcomes (Class 0). Class 0 includes 21 records labeled `None …` in the original outcome field, so the task covers all launches in the file, including those without a recorded landing attempt or result.

![Yearly launch counts by landing outcome](results/launch_history.png)

## Chronological holdout

The first 72 launches trained the models. The final 18, from 19 January to 5 November 2020, formed the holdout. Imputation, scaling, and one-hot encoding were fit on training data. Both models use the same seven prespecified configuration fields. Six booster serials occur on both sides of the split, which represents forecasting later launches in a fleet that can reuse boosters.

| Model | Accuracy | Balanced accuracy | Macro F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Majority class | 83.33% | 50.00% | 0.455 | 0.500 |
| Logistic regression | 83.33% | 50.00% | 0.455 | 0.511 |
| XGBoost | 88.89% | 66.67% | 0.719 | 0.544 |

XGBoost correctly classified 16 of 18 launches, including one of the three Class 0 cases. Logistic regression predicted Class 1 for every holdout launch at the default threshold. The holdout contains just three Class 0 launches, so a single prediction changes balanced accuracy by 16.7 percentage points on that class. These results describe this historical holdout and carry substantial sampling uncertainty.

## Launch clustering

K-Means uses the seven configuration inputs without outcome labels or supervised feature selection. Across k = 2–8, the highest silhouette was **0.308 at k = 8**. The clusters contain 4–15 launches apiece. Since the maximum occurred at the upper end of the tested range and separation was modest, the groups are exploratory. The first two PCA components explain **60.79%** of transformed-feature variance and are used for visualization.

![Silhouette scores and PCA projection of K-Means clusters](results/clustering.png)

## Run locally

Use Python 3.10 or 3.11. Create and activate a virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python workflow.py --data "/path/to/SpaceX.csv"
```

The [data notes](data/README.md) describe the required input and its provenance. The CSV is excluded pending redistribution clearance. The run regenerates aggregate JSON and figures in `results/`. Use `--output` to select a different destination. The [notebooks](notebooks/) provide interactive walkthroughs of the same workflow. For notebook use, install JupyterLab and select the environment where you installed the project dependencies.

See the [audit and methodology](docs/audit.md), [historical results](docs/historical-results.md), and machine-readable [dataset audit](results/audit.json), [holdout metrics](results/supervised.json), and [clustering results](results/clustering.json).

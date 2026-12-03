# Historical notebook outputs

These values are transcribed from saved coursework outputs. The two notebooks used a random 80/20 split with seed 42. The [current workflow](../README.md) uses a chronological holdout, different features and a different class mix.

| Notebook | XGBoost accuracy | Logistic regression accuracy | Clustering |
| --- | ---: | ---: | --- |
| `project final.ipynb` | 88.89% | Cell failed with `NameError` for `LogisticRegression` | Experimental code, no saved clustering outputs |
| `project.ipynb` | 88.89% | 83.33% on 18 launches | Saved results for k = 3, including elbow and PCA plots |

The saved logistic regression report in `project.ipynb` gives Class 0 precision 0.60 and recall 0.75 on four examples, and Class 1 precision 0.92 and recall 0.86 on 14 examples. Its reported macro F1 is 0.78.

| Selected feature | Combined importance in `project final.ipynb` | Combined importance in `project.ipynb` |
| --- | ---: | ---: |
| Legs | 0.627685 | 0.621134 |
| ReusedCount | 0.276723 | 0.267734 |
| GridFins | 0.189533 | 0.116874 |
| Launch month | 0.151815 | 0.123160 |
| Serial | 0.131727 | 0.128964 |

Scores are the sum of the two tree-model importance scores. The historical K-Means results use those outcome-selected features and are preserved as part of the coursework record. Sanitized copies of the source notebooks and their saved outputs are in a separate local archive outside this project because the original outputs contain row-level data.

# Data and notebook audit

## Input

- The exported row index obscures 10 exact duplicate records. The workflow drops the index first, then deduplicates. All remaining flight numbers are unique. Date boundaries keep same-day launches together.
- `LandingPad` is missing in 36 original rows and 26 unique launches. All other fields are populated. The missingness and retrospective availability of landing-pad information make it unsuitable for the chosen forecast.
- In all 90 unique records, `Outcome` begins with `True` exactly when `Class = 1`. It directly reveals the label. Class 0 includes 9 explicit false outcomes and 21 `None` outcomes. An attempted-landing-only model would require a separately defined cohort and target.
- `ReusedCount` is constant across repeated rows for each recurring serial and can exceed what was knowable at that booster’s first launch. Its apparent lifetime information makes it unsuitable for a chronological forecast. The class export also contains a repeated payload value of approximately 6104.959 kg consistent with prior mean imputation. The original missingness mask and imputation scope are unavailable, so the workflow excludes payload mass.
- The predictive allowlist uses booster flight count at launch, block generation, grid fins, landing legs, reuse status, orbit, and launch site. These are treated as launch configuration attributes. Flight number and date define ordering, booster serial is used to audit overlap, and site coordinates duplicate site context. Booster version is constant in this Falcon 9 sample. No outliers are deleted.

## Notebook findings

`project final.ipynb` had a private absolute data path, three empty code cells, an unused `merged_importances = pd` assignment, and a missing logistic regression import. Its first clustering plot cell references variables defined only in a later cell. The later cell also uses an older one-hot encoder parameter and treats already ordinal-encoded serials as numeric coordinates for distance calculations.

`project.ipynb` contains the more complete saved analysis, including logistic regression and clustering outputs. Its outputs include local user and temporary-kernel paths. Both notebooks used a seeded random holdout, train-fitted ordinal encoding and training-based combined RF/XGBoost importance for their classifiers. That feature selection itself used training labels, but `ReusedCount` and random splits compromise a later-launch interpretation. Both notebooks’ clustering approaches reuse features selected against the landing target. See [historical results](historical-results.md).

## Rebuilt analysis

The two classifiers use fixed settings and the same chronological split, with one fitted preprocessing pipeline per model. The holdout does not inform feature selection, scaling, imputation, encoding, threshold choice or tuning. The evaluation measures later launches on the observed fleet. Generalization to strictly unseen boosters remains untested.

Clustering fits a separate preprocessing instance to all deduplicated launches for descriptive analysis. Numeric variables are standardized and categorical variables are one-hot encoded. Euclidean K-Means is sensitive to feature representation, including the related grid-fin and landing-leg indicators. Silhouette is evaluated in the full transformed space. PCA is fit afterward for visualization, and profile summaries characterize the discovered groups. Silhouette scores describe this sample, with no out-of-sample or stability claim.

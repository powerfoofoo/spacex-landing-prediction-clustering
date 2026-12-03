# Can we predict whether a Falcon 9 booster will land?

I started this project in my Data Mining class. I wanted to see whether information known before launch, such as the launch site, orbit, and whether the booster had flown before, could help predict a successful first-stage landing. I also explored how launches grouped together based on their configurations.

## What I found

**XGBoost got 16 of the 18 most recent launches right, one more than simply predicting a successful landing every time.** It correctly identified only one of the three launches in the group without a recorded successful landing. With so few examples in that group, the result is best read as a small improvement on this particular test.

| Approach | Correct predictions | Accuracy |
| --- | ---: | ---: |
| Predict a successful landing every time | 15 of 18 | 83.33% |
| Logistic regression | 15 of 18 | 83.33% |
| XGBoost | 16 of 18 | 88.89% |

## How I tested it

I removed 10 duplicate rows from the class dataset, leaving 90 launches between 2010 and 2020. I trained the models on the first 72 launches and tested them on the final 18. That mirrors the question I cared about: how well does a model trained on past launches do on later ones?

I left out the recorded landing outcome and fields that might contain information gathered after launch. The dataset groups failed landings and launches without a recorded landing result together, so that is the group the models were asked to identify.

![Falcon 9 launch counts by year and landing outcome](results/launch_history.png)

## How the launches grouped together

I used K-Means to group launches by features such as booster flight count, orbit, and launch site. The recorded landing outcomes were kept out of this step. Of the options I tried, eight groups scored highest for separation, with a silhouette score of **0.308**. That indicates modest separation, and eight was also the largest number of groups I tested. The chart uses PCA to show the groups in two dimensions.

![Cluster separation scores and a two-dimensional view of the group centers](results/clustering.png)

## Explore the project

- [Notebooks](notebooks/) walk through the data, prediction, and clustering.
- [Detailed results](results/supervised.json) include the confusion matrices and additional model scores.
- [Audit and methods](docs/audit.md) explain the data checks and the choices behind the rebuilt workflow.
- [Original class results](docs/historical-results.md) document the scores and outputs saved in the coursework notebooks.

## Run it locally

Use Python 3.10 or 3.11. Install the dependencies and run the workflow with an authorized copy of the dataset. The repository excludes the CSV because redistribution permission for the class file could not be verified. [Dataset notes](data/README.md)

```bash
python -m pip install -r requirements.txt
python workflow.py --data "/path/to/SpaceX.csv"
```

The workflow writes the audit, model scores, cluster summaries, and charts to `results/`.

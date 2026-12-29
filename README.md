# Machine Failure Prediction

Predicting machine failures from sensor data with LightGBM (AI4I 2020 dataset).

Unplanned machine failures stop production and create quality risk. This project estimates the probability of failure from process data, so that maintenance can be planned before a breakdown.

## Results

LightGBM, 5-fold stratified cross-validation (mean ± standard deviation across folds):

| Metric | Score | Random baseline |
|---|---|---|
| ROC-AUC | 0.9789 ± 0.0044 | 0.50 |
| PR-AUC | 0.8213 ± 0.0359 | 0.034 |

Only about 3.4% of the records are failures, so PR-AUC is the more informative metric here. It ranges from 0.773 to 0.864 across folds, so small differences between models should not be over-interpreted.

## Data

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI Machine Learning Repository (CC BY 4.0). It has 10,000 records and is downloaded automatically by the training script.

Features: product type, air temperature, process temperature, rotational speed, torque and tool wear.

### Avoiding target leakage

The dataset also contains five failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). They describe the failure itself and would not be known in advance, so they are not used as features. An automated test checks that they never reach the model.

## Project structure

```
src/train.py          Data preparation, cross-validation and training
tests/test_train.py   Automated tests
requirements.txt      Dependencies
```

## How to run

```bash
pip install -r requirements.txt
python src/train.py
```

The script prints the cross-validation scores, trains the final model on all data and saves it to `models/model.joblib`.

Run the tests:

```bash
pytest -q
```

## Limitations

- The data is synthetic, so real production data would likely be noisier and harder to predict.
- Each fold contains only about 68 failures, which explains much of the variation in PR-AUC.

## Roadmap

- [x] Baseline model
- [x] Cross-validation and tests
- [ ] Prediction API with FastAPI
- [ ] Docker image
- [ ] Cloud deployment
- [ ] Drift monitoring
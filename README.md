# Machine Failure Prediction

Predicting machine failures from sensor data with LightGBM (AI4I 2020 dataset), served through a FastAPI prediction service, packaged with Docker and deployed on Render.

**[Live demo](https://machine-failure-prediction-chmp.onrender.com)** – open `POST /predict`, click **Try it out**, then **Execute**. The demo runs on a free instance that sleeps when idle, so the first request can take a minute or more.

Unplanned machine failures stop production and create quality risk. This project estimates the probability of failure from process data, so that maintenance can be planned before a breakdown.

![A prediction request in the interactive API documentation, returning a failure probability of 0.8806](docs/api-demo.png)

## Results

LightGBM, 5-fold stratified cross-validation (mean ± standard deviation across folds):

| Metric | Score | Random baseline |
|---|---|---|
| ROC-AUC | 0.9789 ± 0.0044 | 0.50 |
| PR-AUC | 0.8213 ± 0.0359 | 0.034 |

Only about 3.4% of the records are failures, so PR-AUC is the more informative metric here. It ranges from 0.773 to 0.864 across folds, so small differences between models should not be over-interpreted.

## API example

```bash
curl -X POST https://machine-failure-prediction-chmp.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"type": "L", "air_temperature": 300, "process_temperature": 310, "rotational_speed": 1400, "torque": 55, "tool_wear": 210}'
```

```json
{"failure_probability": 0.8806}
```

With lower torque (40 Nm) and a less worn tool (50 min), the predicted probability drops to 0.0011.

Inputs are validated before they reach the model. For example, a temperature sent in Celsius instead of Kelvin is rejected with a 422 error instead of silently producing a wrong prediction.

## Run it locally

With Docker:

```bash
docker build -t machine-failure-api .
docker run --rm -p 8000:8000 machine-failure-api
```

The build downloads the data and trains the model, so it needs an internet connection.

Without Docker:

```bash
pip install -r requirements.txt
python src/train.py
uvicorn api:app --app-dir src
```

In both cases, open `http://127.0.0.1:8000` to try the API in the browser.

Run the tests:

```bash
pytest -q
```

## Data

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI Machine Learning Repository (CC BY 4.0). It has 10,000 records and is downloaded automatically by the training script.

Features: product type, air temperature, process temperature, rotational speed, torque and tool wear.

### Avoiding target leakage

The dataset also contains five failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`). They describe the failure itself and would not be known in advance, so they are not used as features. An automated test checks that they never reach the model.

## Project structure

```
src/train.py          Data preparation, cross-validation and training
src/api.py            Prediction API
tests/                Automated tests for training and API
docs/                 Images used in this README
Dockerfile            Builds the service with a trained model
requirements.txt      Dependencies
```

## Limitations

- The data is synthetic, so real production data would likely be noisier and harder to predict.
- Each fold contains only about 68 failures, which explains much of the variation in PR-AUC.
- The predicted probabilities have not been calibrated, so they are best used to rank risk.
- Range checks catch large input errors, but not plausible values in the wrong unit, such as torque sent in lb-ft instead of Nm.

## Roadmap

- [x] Baseline model
- [x] Cross-validation and tests
- [x] Prediction API with FastAPI
- [x] Docker image
- [x] Cloud deployment
- [ ] Drift monitoring
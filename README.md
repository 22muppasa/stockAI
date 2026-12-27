# stockAI · Evaluating next-session forecasts

Does the previous change in closing price help predict the next one? On a fixed historical sample, carrying the last close forward gave the smaller error.

[Evaluation code](evaluate.py) · [Results and input checksum](results.json) · [Tests](test_evaluate.py)

| Model | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| Last observed close | **1.201527** | **1.725235** |
| Linear regression on the previous change | 1.213802 | 1.739908 |

Errors are in the original close column’s units. The sample comes from [Plotly’s Apple chart CSV](https://github.com/plotly/datasets/blob/master/finance-charts-apple.csv). It has 506 observations. After 100 warm-up rows, the test covers 406 successive targets from July 10, 2015 to February 16, 2017. One symbol in one historical period cannot establish general performance.

## Reproduce the result

Run these commands in a fresh checkout with Python 3.11 or later. The evaluation uses the standard library and reads a local file. No account, API token or package installation is required.

```sh
curl -fL https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv -o prices.csv
python evaluate.py prices.csv --column AAPL.Close
python -m unittest -v test_evaluate
```

Check the printed SHA-256 against [results.json](results.json) because the upstream file can change. To use another CSV, supply an ISO Date column and a positive Close column in ascending order, with one row per session. The code rejects duplicate dates, missing or nonfinite prices and an empty test period.

## Where the time boundary falls

At each close, the model updates its slope and intercept using observed pairs of consecutive changes. It predicts the next change and adds it to the current close. The next row becomes available for fitting only after that forecast. Online centered sums keep the regression update constant in time per observation. The script retains the input and forecasts in memory.

Tests compare each update with a batch least-squares fit and verify that changing a future price cannot change an earlier forecast. A constant sequence of changes uses the mean change because the slope is undefined.

## Earlier neural prototype

The [experimental backend](backend/app) explores Keras, FastAPI and headline sentiment. The earlier training code paired inputs with the same day’s close. This revision shifts the label forward one row and separates the new model cache from older weights. The table above evaluates only the two models in `evaluate.py`.

The neural path depends on live services and has no verified historical sentiment archive. Its training and serving path remains experimental. Use only locally generated model files in an isolated development environment. This project evaluates prediction error and makes no trading recommendations.

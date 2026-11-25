# Forecasting Copper Price Ranges and Testing Trading Strategies

[Zhou Zijie](https://github.com/1Zhouzijie)

## Project Background

Two trading days can end at the same copper price even if the price barely moves on one day and swings widely on the other. This project forecasts how far apart the next day's high and low will be on the London Metal Exchange (LME). At each close, we use the past 20 trading days of copper price ranges to forecast the **relative half-range**. We calculate it by dividing tomorrow's high–low spread by twice today's closing price. We test whether data from other copper exchanges, financial markets, copper miners and downstream firms improve that forecast.

We then ask whether a more accurate range forecast helps select more profitable trades. The range-based strategies use the same forecasts for the closing price, the center of the high–low range and the direction of the next day's open-to-close return. Only the predicted half-range varies. To decide whether to enter, each strategy measures the distance between the forecast close and the forecast center in units of its predicted half-range. A smaller distance makes the trade more likely to qualify. On qualifying days, the direction signal determines whether to buy or sell short at the open. Each position is closed at the end of the session.

## Main Results

**Forecast accuracy.** Ridge regression using the past 20 trading days of LME copper price ranges was the **strongest baseline** for predicting the next day's relative half-range. Across six rolling evaluation periods covering 1,200 trading days, it had the lowest mean absolute error (MAE) among the baselines (**0.281551 percentage points**) and the highest Pearson correlation (**0.5135**). A multiscale convolutional neural network (CNN), trained with auxiliary data from Shanghai and COMEX copper and calibrated on the training sample, reduced MAE to **0.274879**. Replacing 20 individual lag weights with eight weights and adding short convolutional filters brought MAE down to **0.273891**. With this architecture and the New York Stock Exchange holiday calendar held fixed, adding a learned combination of eight downstream firms' stock returns to the sector's median volatility reduced MAE from **0.272951 to 0.271461**. The error fell in five of the six periods. [Forecast results](results/prediction_summary.csv)

**Trading performance.** At a **20% participation budget**, the CNN with market inputs and Ridge each traded 240 days. After a round-trip cost of 5 basis points per trade, their cumulative net returns were **+16.74%** and **+14.31%**, respectively. The difference was 2.43 percentage points, with a paired 95% confidence interval of **[−11.03, +18.64] percentage points**. At a **25% budget**, the same two strategies returned **+5.03%** and **+6.62%**, respectively. [Backtest results](results/trading_summary.csv)

## Reproduction Example

This example trains the CNN using LME data alone and backtests it alongside Ridge and the 20-day mean. From the repository root, use Python 3.12 and a licensed daily CSV at `data/raw/lme.csv` with columns `date,open,high,low,close,volume`. Include all LME trading days from 2015-01-05 through 2025-11-18, plus at least 20 earlier sessions, in ascending date order.

```bash
python -m pip install -r requirements.txt
python -m forecasting.prepare --csv data/raw/lme.csv
python -m forecasting.train --output outputs/copper.csv
python -m trading.backtest --width copper=outputs/copper.csv --out outputs/trading/copper
```

The daily forecasts are in `outputs/copper.csv`. Returns, drawdowns and Sharpe ratios by participation budget are in `outputs/trading/copper/accounts.csv`.

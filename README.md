# Forecasting LME Copper Price Ranges and Testing Their Value for Trade Entry

[Zhou Zijie](https://github.com/1Zhouzijie)

## Project Background

Two trading days can end at the same copper price even if one was quiet and the other saw a wide swing. At each London Metal Exchange (LME) close, we forecast the **relative half-range** of the next trading day. For a next-day high $H_{t+1}$, low $L_{t+1}$ and today’s close $C_t$, the half-range is $(H_{t+1}-L_{t+1})/(2C_t)$. If copper closes at 10,000 today and trades between 9,900 and 10,100 tomorrow, the realized half-range is 1%. We ask how accurately that width can be forecast and whether it helps decide which days to trade.

Our four-branch convolutional neural network (CNN) reads the past 20 LME half-ranges. Its branches capture average levels over different time windows, the age of past price swings, nonlinear relationships with optional sector signals, and short sequences of widening or narrowing ranges. During training, copper prices from Shanghai (SHFE) and New York (COMEX) provide additional examples. Each exchange’s history is paired with its own next-day outcome. The copper-only model therefore needs just LME prices at forecast time.

![Cross-exchange training, the four-branch CNN and training-period calibration](assets/model-architecture.png)

*Figure 1. The top row shows how the network is trained and calibrated. The lower panel shows how a forecast is made after the LME close. Market, demand or supply signals enter the nonlinear branch. The NYSE closure calendar is used in a separate experiment.*

## Main Results

**Forecast accuracy.** We compared the CNN with five interval forecasting methods (CRM, CCRM, BLU, IRF and IMLP) over six rolling periods of 200 LME trading days each. The models used the same evaluation dates and training-period calibration. With copper-only inputs, the five baselines had near-zero correlations for the interval center, compared with 0.2695 to 0.5171 for the half-range. With only LME history as input at forecast time, adding SHFE and COMEX training examples reduced the CNN’s mean absolute error (MAE) from 0.274697 to 0.273891 percentage points. Error fell in five of the six periods.

With cross-exchange training and no holiday calendar, the CNN had the lowest MAE and the highest Pearson correlation in all four input settings. CCRM had the lowest MAE among the five baselines in each setting.

| Input at the LME close | CNN MAE (pp) | CCRM MAE (pp) | CNN Pearson correlation | CCRM Pearson correlation |
| --- | ---: | ---: | ---: | ---: |
| Copper only | 0.273891 | 0.274613 | 0.5183 | 0.5171 |
| Copper + market indicators | 0.273885 | 0.275191 | 0.5181 | 0.5151 |
| Copper + downstream firms (demand) | 0.273570 | 0.276462 | 0.5209 | 0.5138 |
| Copper + miners (supply) | **0.272806** | 0.274986 | **0.5220** | 0.5197 |

**What the external data added.** Mining stocks gave the largest improvement among the three sector inputs. For the supply CNN, adding the published NYSE closure calendar reduced MAE by 14.18% on the 29 days when London traded and New York was closed, and by 0.32% over all 1,200 days. For demand, keeping the calendar and the same eight downstream firms, supplementing median volatility with a combination of stock returns learned during training reduced MAE from 0.272951 to 0.271461 percentage points.

**Trading performance.** The six models and three sectors gave 18 strategies. All used the same forecasts for the next close-to-close return and interval center. A common Ridge forecast of the next open-to-close return set the long or short direction. A trade qualified when the distance between the forecast close and center was small enough relative to the predicted half-range. Each participation budget set an entry threshold using the preceding 126 trading days. On selected days, each strategy entered at the open, exited at the close and paid 5 basis points per round trip. The table uses the forecasts without the holiday calendar.

| Entry rule | 20% budget: net return | 20% budget: max. drawdown | 25% budget: net return | 25% budget: max. drawdown |
| --- | ---: | ---: | ---: | ---: |
| Random entry (median of 10,000 simulations) | −22.86% | −30.70% | −27.76% | −35.27% |
| 20-day mean half-range | +2.95% | −24.11% | −2.20% | −31.46% |
| CNN + market | +16.74% | −18.99% | +5.03% | −26.08% |
| CNN + demand | +2.27% | −21.67% | +7.36% | −25.25% |
| CNN + supply | +4.26% | −20.22% | +5.81% | −27.08% |

All 18 strategies earned higher cumulative net returns and had shallower drawdowns than the random-entry medians at both budgets. Compared with the 20-day mean, 17 of 18 earned higher returns at the 20% budget and all 18 did so at 25%. The supply CNN had the lowest forecast error, while the market CNN earned the highest return of the three CNNs at 20% and the demand CNN led at 25%.

## Reproduction Example

This example runs the LME-only CNN and backtests it alongside Ridge and the 20-day mean. From the repository root, use Python 3.12 and supply a licensed daily file at `data/raw/lme.csv` with columns `date,open,high,low,close,volume`. Include all LME trading days from 2015-01-05 through 2025-11-18 and at least 20 earlier sessions, in ascending date order.

```bash
python -m pip install -r requirements.txt
python -m forecasting.prepare --csv data/raw/lme.csv
python -m forecasting.train --backbone grouped-short --output outputs/copper.csv
python -m trading.backtest --width copper=outputs/copper.csv --out outputs/trading/copper
```

The daily forecasts are saved to `outputs/copper.csv`, and the backtest metrics by budget to `outputs/trading/copper/accounts.csv`. To train with all three exchanges, supply both `--shfe` and `--comex` daily price files. To add a sector, pass `--sector` with a panel of signed changes available at the LME close and `--signals median`.


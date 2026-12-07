# Forecasting LME Copper Price Ranges and Testing Their Value for Trade Entry

[Zhou Zijie](https://github.com/1Zhouzijie)

## Project Background

Two trading days can end at the same copper price even if one was quiet and the other saw a wide swing. At each London Metal Exchange (LME) close, we forecast the **relative half-range** of the next trading day. For a next-day high $H_{t+1}$, low $L_{t+1}$ and today’s close $C_t$, the half-range is $(H_{t+1}-L_{t+1})/(2C_t)$. If copper closes at 10,000 today and trades between 9,900 and 10,100 tomorrow, the realized half-range is 1%. We ask how accurately that width can be forecast and whether it helps decide which days to trade.

Our four-branch convolutional neural network (CNN) reads the past 20 LME half-ranges. Its branches capture average levels over different time windows, the age of past price swings, nonlinear relationships with optional sector signals, and short sequences of widening or narrowing ranges. During training, copper prices from Shanghai (SHFE) and New York (COMEX) provide additional examples. Each exchange’s history is paired with its own next-day outcome. The copper-only model therefore needs just LME prices at forecast time.

![Cross-exchange training, the four-branch CNN and training-period calibration](assets/model-architecture.png)

*Figure 1. The top row shows how the network is trained and calibrated. The lower panel shows how a forecast is made after the LME close. Market, demand or supply signals enter the nonlinear branch. The NYSE closure calendar is used in a separate experiment.*

## Main Results

**Forecast accuracy.** We compared the CNN with five interval forecasting methods (CRM, CCRM, BLU, IRF and IMLP) over six rolling periods of 200 LME trading days each. The models used the same evaluation dates and training-period calibration. With copper-only inputs, the five baselines had near-zero correlations for the interval center, compared with 0.2695 to 0.5171 for the half-range. With only LME history as input at forecast time, adding SHFE and COMEX training examples reduced the CNN’s mean absolute error (MAE) from 0.274697 to 0.273891 percentage points. Error fell in five of the six periods.

The table compares the models after cross-exchange training. Each column adds at most one sector to copper, using the same sector signal across models. Each cell gives **half-range MAE in percentage points (lower is better) / Pearson correlation (higher is better)**. All four columns exclude the holiday calendar.

| Model | Copper only | + Market indicators | + Downstream firms (demand) | + Miners (supply) |
| --- | ---: | ---: | ---: | ---: |
| CRM | 0.276162 / 0.5132 | 0.276079 / 0.5124 | 0.277715 / 0.5107 | 0.276291 / 0.5168 |
| CCRM | 0.274613 / 0.5171 | 0.275191 / 0.5151 | 0.276462 / 0.5138 | 0.274986 / 0.5197 |
| BLU | 0.295351 / 0.4409 | 0.288810 / 0.4415 | 0.295442 / 0.4288 | 0.291590 / 0.4626 |
| IRF | 0.295359 / 0.4337 | 0.290587 / 0.4505 | 0.295616 / 0.4278 | 0.288724 / 0.4604 |
| IMLP | 0.317882 / 0.2695 | 0.304737 / 0.3704 | 0.315103 / 0.3174 | 0.311361 / 0.3495 |
| **Four-branch CNN** | **0.273891 / 0.5183** | **0.273885 / 0.5181** | **0.273570 / 0.5209** | **0.272806 / 0.5220** |

The CNN had the lowest MAE and highest correlation in all four columns. CCRM had the lowest MAE among the five baselines in each column. Mining stocks gave the CNN its largest improvement over copper alone. Against CCRM with the same mining data, the CNN lowered MAE in four of six periods. The pooled reduction was 0.002180 percentage points (paired 95% block-bootstrap interval, −0.000840 to +0.005104).

**Calendar and demand signals.** Adding the published NYSE closure calendar to the supply CNN reduced MAE from 0.202956 to 0.174166 on the 29 days when London traded and New York was closed (a 14.18% reduction). Across all 1,200 days, MAE fell from 0.272806 to 0.271931 (0.32%).

For demand, we held the calendar and the eight downstream firms fixed and varied the two signals entering the CNN. The median describes a typical firm's move. The root mean square (RMS) gives more weight to large moves. Both use the magnitude of each firm's standardized price change. The supervised signal combines signed changes using weights learned on the training data. The last two columns show cumulative net returns under the entry rule below.

| First demand signal | Second demand signal | Half-range MAE (pp) | Pearson correlation | Net return at 20% | Net return at 25% |
| --- | --- | ---: | ---: | ---: | ---: |
| Median | Median | 0.272951 | 0.5232 | +2.27% | +5.43% |
| RMS | RMS | 0.271911 | **0.5284** | +6.75% | +3.88% |
| Median | Supervised | **0.271461** | 0.5257 | +8.36% | +6.10% |
| RMS | Supervised | 0.272026 | 0.5263 | +8.72% | +2.67% |

Replacing the second median with the supervised signal lowered MAE in five of six periods. The paired 95% interval for the MAE reduction was 0.000360 to 0.002693 percentage points. Net return also rose at both budgets, although both paired 95% intervals for the return differences included zero. [Full-sample and per-fold forecast results](results/prediction_summary.csv)

**Trading performance.** The six models and three sectors gave 18 strategies, all using forecasts without the holiday calendar. All used the same forecasts for the next close-to-close return and interval center. A common Ridge forecast of the next open-to-close return set the long or short direction. A trade qualified when the distance between the forecast close and center was small enough relative to the predicted half-range. Each participation budget set a target share of trades in the preceding 126 trading days. The resulting entry threshold stayed fixed for the next 200 days, so the realized share could differ. On selected days, each strategy entered at the open, exited at the close and paid 5 basis points per round trip.

![Median cumulative net return across 18 strategies peaked at +9.61% with a 20% participation budget, followed by +7.44% at 25%. The shaded band spans the lowest to highest strategy return at each budget.](assets/participation-budget-returns.png)

*Figure 2. Across the 20 budgets tested, the 20% and 25% budgets had the highest median cumulative net returns over the 1,200 evaluation days. At every budget from 35% through 100%, all 18 strategies lost money.*

| Participation budget | Profitable strategies | Median cumulative net return | Lowest to highest net return |
| --- | ---: | ---: | ---: |
| 15% | 12 of 18 | +0.84% | −6.18% to +9.77% |
| 20% | 18 of 18 | +9.61% | +2.27% to +18.63% |
| 25% | 17 of 18 | +7.44% | −0.41% to +15.80% |
| 30% | 3 of 18 | −4.68% | −7.72% to +4.81% |

**Returns and drawdowns at 20% and 25%.** The table compares the three sector CNNs with copper-only forecasts and random entry at the same target budgets.

| Entry rule | 20% budget: net return | 20% budget: max. drawdown | 25% budget: net return | 25% budget: max. drawdown |
| --- | ---: | ---: | ---: | ---: |
| Random entry (median of 10,000 simulations) | −22.86% | −30.70% | −27.76% | −35.27% |
| 20-day mean half-range | +2.95% | −24.11% | −2.20% | −31.46% |
| Ridge on copper ranges | +14.31% | −21.81% | +6.62% | −26.08% |
| CNN, copper only | +11.44% | −18.99% | +6.02% | −26.87% |
| CNN + market | +16.74% | −18.99% | +5.03% | −26.08% |
| CNN + demand | +2.27% | −21.67% | +7.36% | −25.25% |
| CNN + supply | +4.26% | −20.22% | +5.81% | −27.08% |

All 18 sector strategies earned higher cumulative net returns and had shallower drawdowns than the random-entry medians at both budgets. Compared with the 20-day mean, 17 of 18 earned higher returns at the 20% budget and all 18 did so at 25%. Of the three sector CNNs, supply had the lowest forecast error, market earned the highest return at 20%, and demand earned the highest at 25%.

[Trading results for all budgets, including trade counts, drawdown, volatility and Sharpe ratios](results/trading_summary.csv)

## Reproduction Example

This example runs the LME-only CNN and backtests it alongside Ridge and the 20-day mean. From the repository root, use Python 3.12 and supply a licensed daily file at `data/raw/lme.csv` with columns `date,open,high,low,close,volume`. Include all LME trading days from 2015-01-05 through 2025-11-18 and at least 20 earlier sessions, in ascending date order.

```bash
python -m pip install -r requirements.txt
python -m forecasting.prepare --csv data/raw/lme.csv
python -m forecasting.train --backbone grouped-short --output outputs/copper.csv
python -m trading.backtest --width copper=outputs/copper.csv --out outputs/trading/copper
```

The daily forecasts are saved to `outputs/copper.csv`, and the backtest metrics by budget to `outputs/trading/copper/accounts.csv`. To train with all three exchanges, supply both `--shfe` and `--comex` daily price files. To add a sector, pass `--sector` with a panel of signed changes available at the LME close and `--signals median`.



#Author: Harsh Singh
#Course: EPAT
#Topic: Mean Reversion / Pairs Trading

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt
from datetime import datetime, timedelta


# ------------------------------------------
# 1. PARAMETERS
# ------------------------------------------
TICKER_A = "COIN"
TICKER_B = "MSTR"

INTERVAL = "5m"
LOOKBACK_DAYS = 50        # Yahoo intraday limit ~60 days

ROLLING_WINDOW = 60
ENTRY_Z = 2.5
EXIT_Z = 0.5


# ------------------------------------------
# 2. DATE RANGE
# ------------------------------------------
END_DATE = datetime.today()
START_DATE = END_DATE - timedelta(days=LOOKBACK_DAYS)


# ------------------------------------------
# 3. DATA LOADER (ROBUST)
# ------------------------------------------
def load_data(ticker_a, ticker_b):
    df_a = yf.download(
        ticker_a,
        start=START_DATE,
        end=END_DATE,
        interval=INTERVAL,
        progress=False
    )
    df_b = yf.download(
        ticker_b,
        start=START_DATE,
        end=END_DATE,
        interval=INTERVAL,
        progress=False
    )

    col_a = "Adj Close" if "Adj Close" in df_a.columns else "Close"
    col_b = "Adj Close" if "Adj Close" in df_b.columns else "Close"

    a = df_a[col_a]
    b = df_b[col_b]

    df = pd.concat([a, b], axis=1)
    df.columns = ["A", "B"]
    return df.dropna()


data = load_data(TICKER_A, TICKER_B)


# ------------------------------------------
# 4. LOG PRICES
# ------------------------------------------
data["logA"] = np.log(data["A"])
data["logB"] = np.log(data["B"])


# ------------------------------------------
# 5. HEDGE RATIO (LOG REGRESSION)
# ------------------------------------------
def calc_beta(y, x):
    x = sm.add_constant(x)
    model = sm.OLS(y, x).fit()
    return model.params[1]


beta = calc_beta(data["logA"], data["logB"])
print(f"Hedge Ratio (Beta): {beta:.4f}")


# ------------------------------------------
# 6. SPREAD & COINTEGRATION TEST
# ------------------------------------------
data["spread"] = data["logA"] - beta * data["logB"]

adf_pvalue = adfuller(data["spread"])[1]
print(f"ADF p-value: {adf_pvalue:.4f}")

if adf_pvalue > 0.05:
    raise ValueError("Spread is NOT cointegrated. Strategy aborted.")


# ------------------------------------------
# 7. Z-SCORE
# ------------------------------------------
data["mean"] = data["spread"].rolling(ROLLING_WINDOW).mean()
data["std"] = data["spread"].rolling(ROLLING_WINDOW).std()
data["zscore"] = (data["spread"] - data["mean"]) / data["std"]


# ------------------------------------------
# 8. TRADING SIGNALS
# ------------------------------------------
data["position"] = 0

data.loc[data["zscore"] > ENTRY_Z, "position"] = -1   # Short A, Long B
data.loc[data["zscore"] < -ENTRY_Z, "position"] = 1   # Long A, Short B
data.loc[data["zscore"].abs() < EXIT_Z, "position"] = 0

data["position"] = data["position"].shift(1)


# ------------------------------------------
# 9. LOG RETURNS (MARKET NEUTRAL)
# ------------------------------------------
data["retA"] = data["logA"].diff()
data["retB"] = data["logB"].diff()

data["strategy_return"] = (
    data["position"] * (data["retA"] - beta * data["retB"])
)


# ------------------------------------------
# 10. EQUITY CURVE & METRICS
# ------------------------------------------
data["equity"] = 1 + data["strategy_return"].fillna(0).cumsum()

total_return = data["equity"].iloc[-1] - 1
sharpe = (
    data["strategy_return"].mean() /
    data["strategy_return"].std()
) * np.sqrt(252 * 78)   # 78 five-min bars/day

max_dd = (data["equity"] / data["equity"].cummax() - 1).min()

print(f"Total Return: {total_return:.2%}")
print(f"Sharpe Ratio: {sharpe:.2f}")
print(f"Max Drawdown: {max_dd:.2%}")


# ------------------------------------------
# 11. PLOTS
# ------------------------------------------
plt.figure(figsize=(12,5))
plt.plot(data["equity"], label="Equity Curve")
plt.title("Pairs Trading Equity Curve (5-min)")
plt.legend()
plt.show()

fig, ax = plt.subplots(2, 1, figsize=(12,8), sharex=True)

ax[0].plot(data["spread"], label="Spread")
ax[0].axhline(data["spread"].mean(), linestyle="--", color="black")
ax[0].legend()

ax[1].plot(data["zscore"], label="Z-score")
ax[1].axhline(ENTRY_Z, linestyle="--", color="red")
ax[1].axhline(-ENTRY_Z, linestyle="--", color="red")
ax[1].axhline(0, color="black")
ax[1].legend()

plt.show()

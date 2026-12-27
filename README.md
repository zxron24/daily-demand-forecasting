import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================
# 1. Generate synthetic daily demand data
# =====================================

np.random.seed(42)

n = 365

dates = pd.date_range(
    start="2025-01-01",
    periods=n,
    freq="D"
)

trend = np.linspace(100, 150, n)

seasonality = 15 * np.sin(
    2 * np.pi * np.arange(n) / 7
)

noise = np.random.normal(0, 5, n)

demand = trend + seasonality + noise

df = pd.DataFrame({
    "date": dates,
    "demand": demand
})

df = df.set_index("date")

# =====================================
# 2. Split training and test data
# =====================================

train = df.iloc[:300]
test = df.iloc[300:]

print("Training observations:", len(train))
print("Testing observations:", len(test))

# =====================================
# 3. Generate forecasts
# Rolling one-step-ahead forecasting
# =====================================

naive = df["demand"].shift(1).iloc[300:]

seasonal_naive = (
    df["demand"].shift(7).iloc[300:]
)

moving_average = (
    df["demand"]
    .shift(1)
    .rolling(window=7)
    .mean()
    .iloc[300:]
)

results = pd.DataFrame({
    "Actual": test["demand"],
    "Naive": naive,
    "Seasonal_Naive": seasonal_naive,
    "Moving_Average": moving_average
})

# =====================================
# 4. Calculate evaluation metrics
# =====================================

def calculate_mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))


def calculate_rmse(actual, predicted):
    return np.sqrt(
        np.mean((actual - predicted) ** 2)
    )


metrics = []

for model in [
    "Naive",
    "Seasonal_Naive",
    "Moving_Average"
]:

    mae = calculate_mae(
        results["Actual"],
        results[model]
    )

    rmse = calculate_rmse(
        results["Actual"],
        results[model]
    )

    metrics.append({
        "Model": model,
        "MAE": mae,
        "RMSE": rmse
    })

metrics_df = pd.DataFrame(metrics)

print("\nModel Evaluation:")
print(metrics_df.round(3).to_string(index=False))

# =====================================
# 5. Identify the best model
# =====================================

best_model = metrics_df.loc[
    metrics_df["MAE"].idxmin()
]

print("\nBest model based on MAE:")
print(best_model["Model"])

# =====================================
# 6. Calculate forecast errors
# =====================================

results["Seasonal_Error"] = (
    results["Actual"] -
    results["Seasonal_Naive"]
)

# =====================================
# 7. Plot forecasts and errors
# =====================================

fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(12, 10)
)

ax1.plot(
    results.index,
    results["Actual"],
    label="Actual Demand"
)

ax1.plot(
    results.index,
    results["Naive"],
    label="Naive Forecast"
)

ax1.plot(
    results.index,
    results["Seasonal_Naive"],
    label="Seasonal Naive"
)

ax1.plot(
    results.index,
    results["Moving_Average"],
    label="Moving Average"
)

ax1.set_title("Daily Demand Forecast Comparison")
ax1.set_ylabel("Demand")
ax1.legend()
ax1.grid(True)

ax2.plot(
    results.index,
    results["Seasonal_Error"],
    label="Seasonal Naive Error"
)

ax2.axhline(
    y=0,
    linestyle="--"
)

ax2.set_title("Forecast Error Analysis")
ax2.set_ylabel("Actual - Forecast")
ax2.set_xlabel("Date")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig("forecasting_results.png", dpi=150)
plt.show()

print("\nForecasting analysis completed.")
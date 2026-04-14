import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

n_days = 730
start_date = datetime(2022, 1, 1)

dates = [start_date + timedelta(days=i) for i in range(n_days)]

trend = np.linspace(100, 150, n_days)
seasonality = 20 * np.sin(2 * np.pi * np.arange(n_days) / 365)
noise = np.random.normal(0, 5, n_days)

sales = trend + seasonality + noise
sales = np.maximum(sales, 0)

data = {
    'date': dates,
    'sales': sales,
    'temperature': 20 + 10 * np.sin(2 * np.pi * np.arange(n_days) / 365) + np.random.normal(0, 3, n_days),
    'humidity': 50 + 20 * np.cos(2 * np.pi * np.arange(n_days) / 365) + np.random.normal(0, 5, n_days),
    'promotion': np.random.choice([0, 1], size=n_days, p=[0.8, 0.2]),
    'holiday': np.zeros(n_days, dtype=int)
}

for i, date in enumerate(dates):
    if date.month == 12 and date.day in [24, 25, 31]:
        data['holiday'][i] = 1
    elif date.month == 1 and date.day == 1:
        data['holiday'][i] = 1

df = pd.DataFrame(data)
df['day_of_week'] = pd.to_datetime(df['date']).dt.dayofweek
df['month'] = pd.to_datetime(df['date']).dt.month
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

df.loc[df['promotion'] == 1, 'sales'] *= 1.3
df.loc[df['holiday'] == 1, 'sales'] *= 1.5
df.loc[df['is_weekend'] == 1, 'sales'] *= 1.1

df.to_csv('timeseries_data.csv', index=False)
print(f"Generated {n_days} days of time series data")
print(df.head(10))
print(f"\nData shape: {df.shape}")
print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")

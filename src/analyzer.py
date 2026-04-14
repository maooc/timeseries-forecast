import pandas as pd
import numpy as np
from scipy import stats

def load_timeseries_data(file_path='data/timeseries_data.csv'):
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    return df

def calculate_rolling_statistics(df, windows=[7, 14, 30]):
    df = df.sort_values('date')
    
    for window in windows:
        shifted_sales = df['sales'].shift(1)
        
        expanding_mean = shifted_sales.expanding(min_periods=1).mean()
        
        rolling_base = shifted_sales.rolling(window=window, min_periods=1)
        
        rolling_mean = rolling_base.mean()
        
        rolling_std_adjusted = rolling_base.std() * np.sqrt(window / (window - 1))
        
        df[f'rolling_mean_{window}'] = rolling_mean.fillna(expanding_mean)
        df[f'rolling_std_{window}'] = rolling_std_adjusted
    
    return df

def calculate_lagged_features(df, lags=[1, 7, 14]):
    df = df.sort_values('date')
    
    for lag in lags:
        df[f'sales_lag_{lag}'] = df['sales'].shift(lag)
    
    return df

def decompose_time_series(df):
    n = len(df)
    t = np.arange(n)
    
    sales = df['sales'].values
    
    trend = np.polyfit(t, sales, 1)
    trend_component = trend[0] * t + trend[1]
    
    detrended = sales - trend_component
    
    period = 365
    
    seasonal_matrix = np.zeros((period, (n + period - 1) // period))
    
    for i in range(n):
        row = i % period
        col = i // period
        seasonal_matrix[row, col] = detrended[i]
    
    seasonal_averages = np.nanmean(np.where(seasonal_matrix != 0, seasonal_matrix, np.nan), axis=1)
    seasonal_averages = np.nan_to_num(seasonal_averages, nan=0)
    
    seasonal_normalized = seasonal_averages - np.mean(seasonal_averages)
    
    seasonal = np.tile(seasonal_normalized, (n + period - 1) // period)[:n]
    
    residual = detrended - seasonal
    
    residual_smoothed = pd.Series(residual).rolling(window=7, center=True, min_periods=1).mean().values
    
    df['trend_component'] = trend_component
    df['seasonal_component'] = seasonal
    df['residual_component'] = residual_smoothed
    
    return df

def calculate_seasonal_indices(df):
    df['day_of_year'] = df['date'].dt.dayofyear
    
    daily_avg = df.groupby('day_of_year')['sales'].mean()
    overall_avg = df['sales'].mean()
    
    seasonal_indices = daily_avg / overall_avg
    
    df['seasonal_index'] = df['day_of_year'].map(seasonal_indices)
    
    return df

def calculate_forecast_accuracy(df, actual_col, predicted_col):
    actual = df[actual_col].dropna()
    predicted = df[predicted_col].dropna()
    
    common_index = actual.index.intersection(predicted.index)
    actual = actual.loc[common_index]
    predicted = predicted.loc[common_index]
    
    mae = np.mean(np.abs(actual - predicted))
    mse = np.mean((actual - predicted) ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - predicted) / (actual + 0.001))) * 100
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape
    }

def calculate_exponential_smoothing(df, alpha=0.3):
    sales = df['sales'].values
    n = len(sales)
    
    smoothed = np.zeros(n)
    smoothed[0] = sales[0]
    
    trend_component = np.zeros(n)
    trend_component[0] = 0
    
    for i in range(1, n):
        smoothed[i] = alpha * sales[i] + (1 - alpha) * smoothed[i-1]
        
        if i > 1:
            trend_component[i] = 0.1 * (smoothed[i] - smoothed[i-1]) + 0.9 * trend_component[i-1]
    
    forecast_adjusted = smoothed + trend_component * 0.5
    
    forecast_clipped = np.clip(forecast_adjusted, sales.min() * 0.5, sales.max() * 1.5)
    
    df['exp_smoothed'] = forecast_clipped
    
    return df

def analyze_autocorrelation(df, max_lag=30):
    sales = df['sales'].values
    n = len(sales)
    mean = np.mean(sales)
    var = np.var(sales)
    
    autocorr = []
    for lag in range(max_lag + 1):
        if lag == 0:
            autocorr.append(1.0)
        else:
            c = np.mean((sales[:-lag] - mean) * (sales[lag:] - mean))
            autocorr.append(c / var)
    
    return pd.DataFrame({
        'lag': range(max_lag + 1),
        'autocorrelation': autocorr
    })

def detect_seasonality(df):
    autocorr_df = analyze_autocorrelation(df, max_lag=60)
    
    peaks = []
    autocorr_values = autocorr_df['autocorrelation'].values
    
    for i in range(1, len(autocorr_values) - 1):
        if autocorr_values[i] > autocorr_values[i-1] and autocorr_values[i] > autocorr_values[i+1]:
            if autocorr_values[i] > 0.3:
                peaks.append(i)
    
    return {
        'detected_seasonal_periods': peaks,
        'strongest_period': peaks[0] if peaks else None
    }

def calculate_moving_average_forecast(df, window=7, forecast_periods=30):
    df = df.sort_values('date')
    
    last_window = df['sales'].tail(window).values
    ma_forecast = np.mean(last_window)
    
    forecast_dates = pd.date_range(
        start=df['date'].max() + pd.Timedelta(days=1),
        periods=forecast_periods,
        freq='D'
    )
    
    forecast_df = pd.DataFrame({
        'date': forecast_dates,
        'forecast': ma_forecast,
        'method': 'moving_average'
    })
    
    return forecast_df

def analyze_weekly_patterns(df):
    weekly_stats = df.groupby('day_of_week').agg({
        'sales': ['mean', 'std', 'min', 'max', 'count']
    }).round(2)
    
    weekly_stats.columns = ['avg_sales', 'std_sales', 'min_sales', 'max_sales', 'count']
    weekly_stats = weekly_stats.reset_index()
    
    overall_mean = df['sales'].mean()
    weekly_stats['relative_performance'] = weekly_stats['avg_sales'] / overall_mean
    
    return weekly_stats

def analyze_monthly_patterns(df):
    monthly_stats = df.groupby('month').agg({
        'sales': ['mean', 'std', 'sum', 'count']
    }).round(2)
    
    monthly_stats.columns = ['avg_sales', 'std_sales', 'total_sales', 'count']
    monthly_stats = monthly_stats.reset_index()
    
    return monthly_stats

def calculate_growth_rate(df):
    df = df.sort_values('date')
    
    df['daily_growth'] = df['sales'].pct_change() * 100
    
    df['weekly_growth'] = df['sales'].pct_change(periods=7) * 100
    
    df['monthly_growth'] = df['sales'].pct_change(periods=30) * 100
    
    return df

def identify_peaks_and_troughs(df, window=7):
    sales = df['sales'].values
    n = len(sales)
    
    peaks = np.zeros(n, dtype=bool)
    troughs = np.zeros(n, dtype=bool)
    
    for i in range(window, n - window):
        window_data = sales[i-window:i+window+1]
        if sales[i] == np.max(window_data):
            peaks[i] = True
        elif sales[i] == np.min(window_data):
            troughs[i] = True
    
    df['is_peak'] = peaks
    df['is_trough'] = troughs
    
    return df

def calculate_volatility_clusters(df, threshold=1.5):
    df = df.sort_values('date')
    
    returns = df['sales'].pct_change().dropna()
    
    std_returns = returns.rolling(window=20).std()
    
    mean_std = std_returns.mean()
    
    high_volatility = std_returns > mean_std * threshold
    
    df['high_volatility'] = False
    df.loc[high_volatility.index, 'high_volatility'] = high_volatility
    
    return df

def generate_forecast_report(df):
    report = {
        'total_observations': len(df),
        'date_range': f"{df['date'].min()} to {df['date'].max()}",
        'avg_sales': df['sales'].mean(),
        'std_sales': df['sales'].std(),
        'min_sales': df['sales'].min(),
        'max_sales': df['sales'].max(),
        'total_sales': df['sales'].sum(),
        'promotion_days': df['promotion'].sum(),
        'holiday_days': df['holiday'].sum(),
        'weekend_days': df['is_weekend'].sum()
    }
    
    return report

import pandas as pd
from src.analyzer import (
    load_timeseries_data,
    calculate_rolling_statistics,
    calculate_lagged_features,
    decompose_time_series,
    calculate_seasonal_indices,
    calculate_exponential_smoothing,
    analyze_autocorrelation,
    detect_seasonality,
    calculate_moving_average_forecast,
    analyze_weekly_patterns,
    analyze_monthly_patterns,
    calculate_growth_rate,
    identify_peaks_and_troughs,
    calculate_volatility_clusters,
    generate_forecast_report
)
from src.visualizer import (
    create_timeseries_visualization,
    create_autocorrelation_plot,
    create_weekly_pattern_visualization
)

def main():
    print("Loading time series data...")
    df = load_timeseries_data()
    
    print("Calculating rolling statistics...")
    df = calculate_rolling_statistics(df)
    
    print("Calculating lagged features...")
    df = calculate_lagged_features(df)
    
    print("Decomposing time series...")
    df = decompose_time_series(df)
    
    print("Calculating seasonal indices...")
    df = calculate_seasonal_indices(df)
    
    print("Calculating exponential smoothing...")
    df = calculate_exponential_smoothing(df)
    
    print("\nAnalyzing autocorrelation...")
    autocorr_df = analyze_autocorrelation(df)
    print("\nAutocorrelation (first 10 lags):")
    print(autocorr_df.head(10))
    
    print("\nDetecting seasonality...")
    seasonality = detect_seasonality(df)
    print(f"\nDetected seasonal periods: {seasonality['detected_seasonal_periods']}")
    print(f"Strongest period: {seasonality['strongest_period']}")
    
    print("\nCalculating moving average forecast...")
    forecast = calculate_moving_average_forecast(df)
    print("\nForecast (first 10 days):")
    print(forecast.head(10))
    
    print("\nAnalyzing weekly patterns...")
    weekly_stats = analyze_weekly_patterns(df)
    print("\nWeekly Statistics:")
    print(weekly_stats)
    
    print("\nAnalyzing monthly patterns...")
    monthly_stats = analyze_monthly_patterns(df)
    print("\nMonthly Statistics:")
    print(monthly_stats)
    
    print("\nCalculating growth rate...")
    df = calculate_growth_rate(df)
    print(f"\nAverage daily growth: {df['daily_growth'].mean():.2f}%")
    print(f"Average weekly growth: {df['weekly_growth'].mean():.2f}%")
    
    print("\nIdentifying peaks and troughs...")
    df = identify_peaks_and_troughs(df)
    print(f"\nNumber of peaks: {df['is_peak'].sum()}")
    print(f"Number of troughs: {df['is_trough'].sum()}")
    
    print("\nCalculating volatility clusters...")
    df = calculate_volatility_clusters(df)
    print(f"\nHigh volatility days: {df['high_volatility'].sum()}")
    
    print("\nGenerating forecast report...")
    report = generate_forecast_report(df)
    print("\nForecast Report:")
    for key, value in report.items():
        print(f"  {key}: {value}")
    
    print("\nCreating visualizations...")
    create_timeseries_visualization(df)
    create_autocorrelation_plot(autocorr_df)
    create_weekly_pattern_visualization(weekly_stats)
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()

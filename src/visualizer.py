import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def create_timeseries_visualization(df):
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    ax1 = axes[0]
    ax1.plot(df['date'], df['sales'], label='Actual Sales', alpha=0.7)
    if 'rolling_mean_7' in df.columns:
        ax1.plot(df['date'], df['rolling_mean_7'], label='7-day MA', linewidth=2)
    if 'rolling_mean_30' in df.columns:
        ax1.plot(df['date'], df['rolling_mean_30'], label='30-day MA', linewidth=2)
    ax1.set_title('Sales with Moving Averages')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Sales')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    if 'trend_component' in df.columns:
        ax2.plot(df['date'], df['trend_component'], label='Trend', linewidth=2)
    if 'seasonal_component' in df.columns:
        ax2.plot(df['date'], df['seasonal_component'], label='Seasonality', alpha=0.7)
    ax2.set_title('Trend and Seasonality Components')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Value')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    if 'residual_component' in df.columns:
        ax3.plot(df['date'], df['residual_component'], label='Residual', alpha=0.7)
        ax3.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    ax3.set_title('Residual Component')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Residual')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('timeseries_decomposition.png', dpi=150)
    plt.close()
    
    print("Time series visualization saved to timeseries_decomposition.png")

def create_autocorrelation_plot(autocorr_df):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.bar(autocorr_df['lag'], autocorr_df['autocorrelation'], width=0.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.axhline(y=0.2, color='red', linestyle='--', alpha=0.5, label='Threshold')
    ax.axhline(y=-0.2, color='red', linestyle='--', alpha=0.5)
    
    ax.set_title('Autocorrelation Function')
    ax.set_xlabel('Lag')
    ax.set_ylabel('Autocorrelation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('autocorrelation.png', dpi=150)
    plt.close()
    
    print("Autocorrelation plot saved to autocorrelation.png")

def create_weekly_pattern_visualization(weekly_stats):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    ax.bar(days, weekly_stats['avg_sales'], color='steelblue', alpha=0.7)
    ax.axhline(y=weekly_stats['avg_sales'].mean(), color='red', linestyle='--', 
               label='Overall Average', linewidth=2)
    
    ax.set_title('Average Sales by Day of Week')
    ax.set_xlabel('Day of Week')
    ax.set_ylabel('Average Sales')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('weekly_patterns.png', dpi=150)
    plt.close()
    
    print("Weekly pattern visualization saved to weekly_patterns.png")

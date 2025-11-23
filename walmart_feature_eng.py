"""
Feature Engineering Script for Walmart Sales Prediction
Creates time-based features and lag values
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def create_time_features(df):
    """
    Create time-based features from date column
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe with Date column
    
    Returns:
    --------
    df : pandas DataFrame
        Dataframe with additional time features
    """
    print("Creating time-based features...")
    
    # Extract date components
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['Week'] = df['Date'].dt.isocalendar().week
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['Quarter'] = df['Date'].dt.quarter
    
    # Is weekend
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
    
    # Month name for better interpretability
    df['MonthName'] = df['Date'].dt.month_name()
    
    # Cyclical features (to capture seasonality better)
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['Week_Sin'] = np.sin(2 * np.pi * df['Week'] / 52)
    df['Week_Cos'] = np.cos(2 * np.pi * df['Week'] / 52)
    
    print(f"Created {len(['Year', 'Month', 'Day', 'Week', 'DayOfWeek', 'DayOfYear', 'Quarter', 'IsWeekend', 'Month_Sin', 'Month_Cos', 'Week_Sin', 'Week_Cos'])} time-based features")
    
    return df

def create_lag_features(df, target_col='Weekly_Sales', lags=[1, 2, 3, 4], groupby_cols=None):
    """
    Create lag features for time series prediction
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe
    target_col : str
        Target column to create lags for
    lags : list
        List of lag periods
    groupby_cols : list or None
        Columns to group by (e.g., ['Store'] for store-specific lags)
    
    Returns:
    --------
    df : pandas DataFrame
        Dataframe with lag features
    """
    print(f"\nCreating lag features for {target_col}...")
    
    df = df.sort_values('Date')
    
    if groupby_cols:
        for lag in lags:
            df[f'{target_col}_Lag_{lag}'] = df.groupby(groupby_cols)[target_col].shift(lag)
            print(f"  Created lag {lag} grouped by {groupby_cols}")
    else:
        for lag in lags:
            df[f'{target_col}_Lag_{lag}'] = df[target_col].shift(lag)
            print(f"  Created lag {lag}")
    
    return df

def create_rolling_features(df, target_col='Weekly_Sales', windows=[4, 8, 12], groupby_cols=None):
    """
    Create rolling window statistics features
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe
    target_col : str
        Target column to create rolling features for
    windows : list
        List of window sizes
    groupby_cols : list or None
        Columns to group by
    
    Returns:
    --------
    df : pandas DataFrame
        Dataframe with rolling features
    """
    print(f"\nCreating rolling window features for {target_col}...")
    
    df = df.sort_values('Date')
    
    if groupby_cols:
        for window in windows:
            # Rolling mean
            df[f'{target_col}_RollingMean_{window}'] = df.groupby(groupby_cols)[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            # Rolling std
            df[f'{target_col}_RollingStd_{window}'] = df.groupby(groupby_cols)[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
            print(f"  Created rolling mean and std with window {window} grouped by {groupby_cols}")
    else:
        for window in windows:
            df[f'{target_col}_RollingMean_{window}'] = df[target_col].rolling(window=window, min_periods=1).mean()
            df[f'{target_col}_RollingStd_{window}'] = df[target_col].rolling(window=window, min_periods=1).std()
            print(f"  Created rolling mean and std with window {window}")
    
    return df

def create_difference_features(df, target_col='Weekly_Sales', periods=[1, 4], groupby_cols=None):
    """
    Create difference features to capture trends
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input dataframe
    target_col : str
        Target column to create differences for
    periods : list
        List of periods for differencing
    groupby_cols : list or None
        Columns to group by
    
    Returns:
    --------
    df : pandas DataFrame
        Dataframe with difference features
    """
    print(f"\nCreating difference features for {target_col}...")
    
    df = df.sort_values('Date')
    
    if groupby_cols:
        for period in periods:
            df[f'{target_col}_Diff_{period}'] = df.groupby(groupby_cols)[target_col].diff(periods=period)
            print(f"  Created difference with period {period} grouped by {groupby_cols}")
    else:
        for period in periods:
            df[f'{target_col}_Diff_{period}'] = df[target_col].diff(periods=period)
            print(f"  Created difference with period {period}")
    
    return df

def feature_engineering_pipeline(input_file='walmart_preprocessed.csv', output_file='walmart_features.csv'):
    """
    Complete feature engineering pipeline
    
    Parameters:
    -----------
    input_file : str
        Input CSV file path
    output_file : str
        Output CSV file path
    
    Returns:
    --------
    df : pandas DataFrame
        Dataframe with all engineered features
    """
    print("="*50)
    print("Feature Engineering Pipeline")
    print("="*50)
    
    # Load preprocessed data
    print(f"\nLoading data from {input_file}...")
    df = pd.read_csv(input_file)
    df['Date'] = pd.to_datetime(df['Date'])
    
    print(f"Initial shape: {df.shape}")
    
    # Check if Store column exists for grouped features
    groupby_cols = ['Store'] if 'Store' in df.columns else None
    
    # Create time features
    df = create_time_features(df)
    
    # Create lag features
    df = create_lag_features(df, target_col='Weekly_Sales', lags=[1, 2, 3, 4, 8, 12], groupby_cols=groupby_cols)
    
    # Create rolling features
    df = create_rolling_features(df, target_col='Weekly_Sales', windows=[4, 8, 12], groupby_cols=groupby_cols)
    
    # Create difference features
    df = create_difference_features(df, target_col='Weekly_Sales', periods=[1, 4], groupby_cols=groupby_cols)
    
    print(f"\nFinal shape: {df.shape}")
    print(f"Total features created: {df.shape[1] - pd.read_csv(input_file).shape[1]}")
    
    # Drop rows with NaN values created by lag/rolling features
    initial_rows = len(df)
    df = df.dropna()
    rows_dropped = initial_rows - len(df)
    print(f"\nDropped {rows_dropped} rows with NaN values from feature engineering")
    print(f"Final data shape: {df.shape}")
    
    # Save featured data
    df.to_csv(output_file, index=False)
    print(f"\nFeature-engineered data saved to: {output_file}")
    
    # Display feature summary
    print("\n" + "="*50)
    print("Feature Summary:")
    print("="*50)
    print(f"Total columns: {len(df.columns)}")
    print("\nAll columns:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")
    
    return df

if __name__ == "__main__":
    # Run feature engineering pipeline
    df = feature_engineering_pipeline()
    
    print("\n" + "="*50)
    print("Feature Engineering Complete!")
    print("="*50)
